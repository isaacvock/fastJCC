"""Empirical-null statistical inference, multimapper interval JCC, and root-cause attribution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numba as nb
import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize_scalar
from scipy.special import gammaln
from scipy.stats import chi2, norm

from .annotation import ReferenceAnnotation
from .bias import FragmentBiasModel
from .io import ObservedJunctionData, QuantificationData


@dataclass
class SampleJCCResult:
    """Complete gene-level, junction-level, and empirical-null diagnostics for one sample."""

    sample_name: str
    library_type: str
    tau0_hat: float
    bias_dispersion_sd: float
    n_calibration_genes: int
    scale_log_median: float
    scale_log_sd: float
    gene_df: pd.DataFrame
    junction_df: pd.DataFrame
    # Raw arrays aligned to annotation.n_genes / annotation.n_junc for fast cohort aggregation
    pred_junc_counts: np.ndarray  # float64[n_junc]
    obs_uniq_junc: np.ndarray  # float64[n_junc]
    obs_mm_junc: np.ndarray  # float64[n_junc]


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR q-values preserving NaN entries."""
    p = np.asarray(pvals, dtype=np.float64)
    q = np.full_like(p, np.nan)
    valid = np.isfinite(p)
    n = int(np.sum(valid))
    if n == 0:
        return q
    pv = np.clip(p[valid], 0.0, 1.0)
    order = np.argsort(pv)
    ranked = pv[order]
    ranks = np.arange(1, n + 1, dtype=np.float64)
    adj = ranked * (float(n) / ranks)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out_valid = np.empty(n, dtype=np.float64)
    out_valid[order] = adj
    q[valid] = out_valid
    return q


@nb.njit(inline="always")
def _splitmix64_next(state: np.uint64) -> Tuple[np.uint64, float]:
    """Thread-local deterministic uniform (0, 1) generator."""
    state = state + np.uint64(0x9E3779B97F4A7C15)
    z = state
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    # Map top 53 bits to (0, 1) open interval
    u = (float(z >> np.uint64(11)) + 0.5) * (1.0 / 9007199254740992.0)
    return state, u


@nb.njit(inline="always")
def _randn_box_muller(state: np.uint64) -> Tuple[np.uint64, float]:
    state, u1 = _splitmix64_next(state)
    state, u2 = _splitmix64_next(state)
    r = np.sqrt(-2.0 * np.log(u1))
    theta = 6.283185307179586 * u2
    return state, r * np.cos(theta)


@nb.njit(inline="always")
def _sample_gamma(state: np.uint64, alpha: float) -> Tuple[np.uint64, float]:
    """Non-recursive Marsaglia-Tsang Gamma(alpha, 1) sampler supporting alpha > 0."""
    if alpha <= 0.0:
        return state, 0.0
    boost = 1.0
    eff_alpha = alpha
    if eff_alpha < 1.0:
        state, u_b = _splitmix64_next(state)
        boost = u_b ** (1.0 / eff_alpha)
        eff_alpha = eff_alpha + 1.0

    d = eff_alpha - (1.0 / 3.0)
    c = 1.0 / np.sqrt(9.0 * d)
    while True:
        state, z = _randn_box_muller(state)
        v = 1.0 + c * z
        if v <= 0.0:
            continue
        v3 = v * v * v
        state, u = _splitmix64_next(state)
        if u < 1.0 - 0.0331 * (z * z) * (z * z):
            return state, d * v3 * boost
        if np.log(u) < 0.5 * z * z + d * (1.0 - v3 + np.log(v3)):
            return state, d * v3 * boost


@nb.njit(inline="always")
def _sample_poisson(state: np.uint64, lam: float) -> Tuple[np.uint64, int]:
    if lam <= 0.0:
        return state, 0
    if lam < 30.0:
        L = np.exp(-lam)
        k = 0
        p = 1.0
        while True:
            k += 1
            state, u = _splitmix64_next(state)
            p *= u
            if p <= L:
                return state, k - 1
    else:
        # Normal-approximated / PTRS accurate for large counts; exact Gamma-Binomial or Ahrens-Dieter
        # Use PTRS (Hoermann 1993) exact transformed rejection for lam >= 30!
        smu = np.sqrt(lam)
        b = 0.931 + 2.53 * smu
        a = -0.059 + 0.02483 * b
        inv_alpha = 1.1239 + 1.1328 / (b - 3.4)
        v_r = 0.9277 - 3.6224 / (b - 2.0)
        while True:
            state, u = _splitmix64_next(state)
            u -= 0.5
            state, v = _splitmix64_next(state)
            us = 0.5 - abs(u)
            k = int(np.floor((2.0 * a / us + b) * u + lam + 0.43))
            if k < 0:
                continue
            if us >= 0.07 and v <= v_r:
                return state, k
            if us < 0.013 and v > us:
                continue
            # Stirling / exact log-factorial acceptance
            kf = float(k)
            # lgamma(k + 1) accurate via Stirling series for k >= 10, exact table for k < 10
            if k < 10:
                lf = 0.0
                for m in range(2, k + 1):
                    lf += np.log(float(m))
            else:
                inv_k = 1.0 / (kf + 1.0)
                kp1 = kf + 1.0
                lf = (
                    (kp1 - 0.5) * np.log(kp1)
                    - kp1
                    + 0.9189385332046727
                    + (1.0 / 12.0) * inv_k
                    - (1.0 / 360.0) * (inv_k * inv_k * inv_k)
                )
            lhs = np.log(v * inv_alpha / (a / (us * us) + b))
            rhs = -lam + kf * np.log(lam) - lf
            if lhs <= rhs:
                return state, k


@nb.njit(inline="always")
def _sample_binomial(state: np.uint64, n: int, p: float) -> Tuple[np.uint64, int]:
    """Exact/BTRS Binomial(n, p) sampler."""
    if n <= 0 or p <= 0.0:
        return state, 0
    if p >= 1.0:
        return state, n
    flipped = False
    if p > 0.5:
        p = 1.0 - p
        flipped = True

    np_mean = float(n) * p
    if n < 25 or np_mean < 10.0:
        # Waiting-time / Bernoulli trials
        acc = 0
        for _ in range(n):
            state, u = _splitmix64_next(state)
            if u < p:
                acc += 1
        return state, (n - acc) if flipped else acc

    # Hoermann (1993) BTRS exact transformed rejection for np >= 10
    q = 1.0 - p
    spq = np.sqrt(np_mean * q)
    b = 1.15 + 2.53 * spq
    a = -0.0873 + 0.0248 * b + 0.01 * p
    c = np_mean + 0.5
    v_r = 0.92 - 4.2 / b
    alpha = (2.83 + 5.1 / b) * spq
    lpq = np.log(p / q)
    m = int(np.floor((float(n) + 1.0) * p))

    # Inline Stirling without nested closure for Numba speed
    while True:
        state, u = _splitmix64_next(state)
        u -= 0.5
        state, v = _splitmix64_next(state)
        us = 0.5 - abs(u)
        k = int(np.floor((2.0 * a / us + b) * u + c))
        if k < 0 or k > n:
            continue
        if us >= 0.07 and v <= v_r:
            return state, (n - k) if flipped else k
        v_scaled = v * alpha / (a / (us * us) + b)
        if v_scaled <= 0.0:
            continue
        # Log acceptance ratio log(P(X=k) / P(X=m))
        # Using exact lgamma via Stirling on x + 1
        vals = (m, n - m, k, n - k)
        lg = np.zeros(4, dtype=np.float64)
        for idx_v in range(4):
            xv = vals[idx_v]
            if xv < 10:
                s_lf = 0.0
                for ii in range(2, xv + 1):
                    s_lf += np.log(float(ii))
                lg[idx_v] = s_lf
            else:
                xp1 = float(xv + 1)
                inv = 1.0 / xp1
                lg[idx_v] = (
                    (xp1 - 0.5) * np.log(xp1)
                    - xp1
                    + 0.9189385332046727
                    + (1.0 / 12.0) * inv
                    - (1.0 / 360.0) * (inv * inv * inv)
                )
        rhs = (lg[0] + lg[1] - lg[2] - lg[3]) + float(k - m) * lpq
        if np.log(v_scaled) <= rhs:
            return state, (n - k) if flipped else k


@nb.njit(cache=True)
def _solve_interval_jcc_1d(
    R: np.ndarray,
    M: np.ndarray,
    C: np.ndarray,
) -> Tuple[float, float]:
    """Minimize sum_j dist(w * C_j, [R_j, R_j + M_j]) over w in [sum(R)/sum(C), sum(R+M)/sum(C)].

    Returns (jcc_interval, best_w). Reduces identically to classic JCC when M == 0.
    """
    K = len(R)
    L_tot = 0.0
    U_tot = 0.0
    C_tot = 0.0
    for j in range(K):
        L_tot += R[j]
        U_tot += R[j] + M[j]
        C_tot += C[j]

    if U_tot <= 0.0:
        return np.nan, 1.0
    if C_tot <= 0.0:
        if L_tot > 0.0:
            return 1.0, 1.0
        return 0.0, 1.0

    w_min = L_tot / C_tot
    w_max = U_tot / C_tot
    if w_max <= w_min + 1e-12:
        w = w_min
        disc = 0.0
        for j in range(K):
            wc = w * C[j]
            lo = R[j]
            hi = R[j] + M[j]
            if wc < lo:
                disc += lo - wc
            elif wc > hi:
                disc += wc - hi
        denom = L_tot if L_tot > 0.0 else U_tot
        return disc / denom, w

    # Evaluate convex piecewise-linear objective at clamped breakpoints
    cands = np.empty(2 * K + 2, dtype=np.float64)
    n_c = 2
    cands[0] = w_min
    cands[1] = w_max
    for j in range(K):
        cj = C[j]
        if cj > 1e-12:
            w1 = R[j] / cj
            if w_min < w1 < w_max:
                cands[n_c] = w1
                n_c += 1
            w2 = (R[j] + M[j]) / cj
            if w_min < w2 < w_max:
                cands[n_c] = w2
                n_c += 1

    best_score = 1e300
    best_w = w_min
    for idx in range(n_c):
        w = cands[idx]
        disc = 0.0
        for j in range(K):
            wc = w * C[j]
            lo = R[j]
            hi = R[j] + M[j]
            if wc < lo:
                disc += lo - wc
            elif wc > hi:
                disc += wc - hi
        denom = w * C_tot
        if denom < L_tot:
            denom = L_tot
        if denom <= 0.0:
            score = 0.0
        else:
            score = disc / denom
        if score < best_score:
            best_score = score
            best_w = w

    if best_score > 2.0:
        best_score = 2.0
    return best_score, best_w


@nb.njit(parallel=True, cache=True)
def _compute_gene_jcc_and_mc_stats(
    gene_junc_indptr: np.ndarray,
    gene_junc_indices: np.ndarray,
    obs_uniq: np.ndarray,
    obs_mm: np.ndarray,
    pred_junc: np.ndarray,
    mm_frac_threshold: float,
    tau0: float,
    effect_gamma: float,
    n_mc_fast: int,
    n_mc_refine: int,
    n_post_draws: int,
    seed: int,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Parallel Numba kernel computing classic JCC, interval JCC, DM null moments & p-values,
    deviance statistic, and Dirichlet posterior credible bounds across all genes.
    """
    n_genes = len(gene_junc_indptr) - 1
    jcc_classic = np.full(n_genes, np.nan, dtype=np.float64)
    jcc_interval = np.full(n_genes, np.nan, dtype=np.float64)
    w_classic_arr = np.ones(n_genes, dtype=np.float64)
    w_interval_arr = np.ones(n_genes, dtype=np.float64)
    n_active_arr = np.zeros(n_genes, dtype=np.int32)
    weighted_obs_arr = np.zeros(n_genes, dtype=np.float64)
    weighted_pred_arr = np.zeros(n_genes, dtype=np.float64)

    null_mean_arr = np.full(n_genes, np.nan, dtype=np.float64)
    null_sd_arr = np.full(n_genes, np.nan, dtype=np.float64)
    p_mc_arr = np.full(n_genes, np.nan, dtype=np.float64)
    deviance_arr = np.full(n_genes, np.nan, dtype=np.float64)
    post_mean_arr = np.full(n_genes, np.nan, dtype=np.float64)
    jcc_lcb_arr = np.full(n_genes, np.nan, dtype=np.float64)
    pep_arr = np.full(n_genes, np.nan, dtype=np.float64)

    omega_min = 1.0 - mm_frac_threshold

    for gi in nb.prange(n_genes):
        js = gene_junc_indptr[gi]
        je = gene_junc_indptr[gi + 1]
        K_all = je - js
        if K_all <= 0:
            continue

        R = np.empty(K_all, dtype=np.float64)
        M = np.empty(K_all, dtype=np.float64)
        C = np.empty(K_all, dtype=np.float64)
        g_wt = np.empty(K_all, dtype=np.float64)

        S_R = 0.0
        S_C = 0.0
        n_act = 0
        for k in range(K_all):
            ji = gene_junc_indices[js + k]
            rk = obs_uniq[ji]
            mk = obs_mm[ji]
            ck = pred_junc[ji]
            R[k] = rk
            M[k] = mk
            C[k] = ck
            om = 1.0 if mk == 0.0 else (rk / (rk + mk))
            if om >= omega_min:
                g_wt[k] = 1.0
                n_act += 1
                S_R += rk
                S_C += ck
            else:
                g_wt[k] = 0.0

        n_active_arr[gi] = n_act
        weighted_obs_arr[gi] = S_R
        weighted_pred_arr[gi] = S_C

        # Interval-censored multimapper JCC across all junctions of the gene
        j_int, w_int = _solve_interval_jcc_1d(R, M, C)
        jcc_interval[gi] = j_int
        w_interval_arr[gi] = w_int

        # Classic g(omega) JCC
        if S_R > 0.0:
            w_cl = (S_R / S_C) if S_C > 0.0 else 1.0
            w_classic_arr[gi] = w_cl
            diff_sum = 0.0
            for k in range(K_all):
                if g_wt[k] > 0.0:
                    diff_sum += abs(w_cl * C[k] - R[k])
            jc = diff_sum / S_R
            jcc_classic[gi] = jc
        else:
            continue

        # Statistical inference requires at least 2 active junctions (df = K_act - 1 >= 1)
        if n_act < 2:
            continue

        R_act = np.empty(n_act, dtype=np.float64)
        p_pred = np.empty(n_act, dtype=np.float64)
        eps = 1e-4 / float(n_act)
        idx_a = 0
        if S_C > 0.0:
            for k in range(K_all):
                if g_wt[k] > 0.0:
                    R_act[idx_a] = R[k]
                    p_pred[idx_a] = (C[k] / S_C) * (1.0 - 1e-4) + eps
                    idx_a += 1
        else:
            # S_R > 0 while S_C == 0: complete misprediction of all active junctions
            unif = 1.0 / float(n_act)
            for k in range(K_all):
                if g_wt[k] > 0.0:
                    R_act[idx_a] = R[k]
                    p_pred[idx_a] = unif
                    idx_a += 1

        N_int = int(round(S_R))
        if N_int < 1:
            N_int = 1
        N_fl = float(N_int)

        # Observed L1 statistic against regularized p_pred (or exact 1.0+ when S_C == 0)
        if S_C <= 0.0:
            obs_stat = 2.0
        else:
            obs_stat = jc

        # Overdispersed Dirichlet-Multinomial deviance T_i ~ chi2_{n_act - 1}
        phi = (N_fl + tau0) / (1.0 + tau0)
        dev_raw = 0.0
        for a in range(n_act):
            ra = R_act[a]
            if ra > 0.0:
                p_hat = ra / N_fl
                dev_raw += 2.0 * ra * np.log(p_hat / p_pred[a])
        if S_C <= 0.0:
            dev_raw = 2.0 * N_fl * np.log(float(n_act) * 1e4)
        deviance_arr[gi] = dev_raw / phi

        # Deterministic per-gene PRNG seed
        state = np.uint64(seed) ^ (np.uint64(gi + 1) * np.uint64(0x9E3779B97F4A7C15))

        # Sequential Dirichlet-Multinomial Monte Carlo for exact L1 null distribution
        exceed = 0
        sum_m1 = 0.0
        sum_m2 = 0.0
        q_draw = np.empty(n_act, dtype=np.float64)

        total_draws = 0
        target_draws = n_mc_fast
        s_idx = 0
        while s_idx < target_draws:
            # Sample q ~ Dirichlet(tau0 * p_pred)
            g_sum = 0.0
            for a in range(n_act):
                state, gv = _sample_gamma(state, tau0 * p_pred[a])
                q_draw[a] = gv
                g_sum += gv
            if g_sum <= 0.0:
                un = 1.0 / float(n_act)
                for a in range(n_act):
                    q_draw[a] = un
            else:
                inv_g = 1.0 / g_sum
                for a in range(n_act):
                    q_draw[a] *= inv_g

            # Sample Multinomial(N_int, q_draw) sequentially via Binomial
            rem_n = N_int
            rem_p = 1.0
            sim_jcc = 0.0
            for a in range(n_act - 1):
                if rem_n <= 0 or rem_p <= 1e-12:
                    cnt = 0
                else:
                    pa = q_draw[a] / rem_p
                    if pa > 1.0:
                        pa = 1.0
                    state, cnt = _sample_binomial(state, rem_n, pa)
                rem_n -= cnt
                rem_p -= q_draw[a]
                sim_jcc += abs((float(cnt) / N_fl) - p_pred[a])
            sim_jcc += abs((float(rem_n) / N_fl) - p_pred[n_act - 1])

            sum_m1 += sim_jcc
            sum_m2 += sim_jcc * sim_jcc
            if sim_jcc >= obs_stat - 1e-12:
                exceed += 1

            s_idx += 1
            total_draws += 1
            if s_idx == n_mc_fast and exceed <= 20 and n_mc_refine > n_mc_fast:
                target_draws = n_mc_refine

        mu0 = sum_m1 / float(total_draws)
        var0 = (sum_m2 / float(total_draws)) - (mu0 * mu0)
        if var0 < 1e-12:
            var0 = 1e-12
        null_mean_arr[gi] = mu0
        null_sd_arr[gi] = np.sqrt(var0)
        p_mc_arr[gi] = float(exceed + 1) / float(total_draws + 1)

        # Conjugate Dirichlet posterior draws q_true ~ Dirichlet(R_act + p_pred) for shot-noise-free JCC*
        post_vals = np.empty(n_post_draws, dtype=np.float64)
        if S_C <= 0.0:
            for d_i in range(n_post_draws):
                post_vals[d_i] = 2.0
        else:
            for d_i in range(n_post_draws):
                g_sum = 0.0
                for a in range(n_act):
                    state, gv = _sample_gamma(state, R_act[a] + p_pred[a])
                    q_draw[a] = gv
                    g_sum += gv
                inv_g = 1.0 / max(g_sum, 1e-300)
                tv2 = 0.0
                for a in range(n_act):
                    tv2 += abs(q_draw[a] * inv_g - p_pred[a])
                post_vals[d_i] = tv2

        post_vals.sort()
        post_mean_arr[gi] = np.mean(post_vals)
        # 5th percentile = one-sided 95% lower credible bound on true discrepancy JCC*
        lcb_idx = int(0.05 * float(n_post_draws))
        if lcb_idx < 0:
            lcb_idx = 0
        elif lcb_idx >= n_post_draws:
            lcb_idx = n_post_draws - 1
        jcc_lcb_arr[gi] = post_vals[lcb_idx]

        n_le_gamma = 0
        for d_i in range(n_post_draws):
            if post_vals[d_i] <= effect_gamma:
                n_le_gamma += 1
        pep_arr[gi] = float(n_le_gamma) / float(n_post_draws)

    return (
        jcc_classic,
        jcc_interval,
        w_classic_arr,
        w_interval_arr,
        n_active_arr,
        weighted_obs_arr,
        weighted_pred_arr,
        null_mean_arr,
        null_sd_arr,
        p_mc_arr,
        deviance_arr,
        post_mean_arr,
        jcc_lcb_arr,
        pep_arr,
    )


def calibrate_empirical_null(
    annotation: ReferenceAnnotation,
    obs_sj: ObservedJunctionData,
    pred_junc: np.ndarray,
    train_tx_indices: np.ndarray,
    mm_frac_threshold: float = 0.25,
    trim_fraction: float = 0.10,
    train_gene_ids: Tuple[str, ...] = (),
) -> Tuple[float, int, float, float]:
    """Estimate sample-specific Dirichlet-Multinomial precision tau_0 and beta=0 scale dispersion
    on held-out expressed single-isoform genes via trimmed maximum likelihood.
    """
    n_tx_per_gene = np.diff(annotation.gene_tx_indptr)
    one_iso_genes = np.flatnonzero(n_tx_per_gene == 1)
    if train_gene_ids:
        train_gene_set = {
            int(annotation.gene_id_to_idx[gid])
            for gid in train_gene_ids
            if gid in annotation.gene_id_to_idx
        }
    else:
        n_total_tx = len(annotation.tx_gene_idx)
        train_gene_set = {
            int(annotation.tx_gene_idx[int(t)])
            for t in train_tx_indices
            if 0 <= int(t) < n_total_tx
        }

    # Prefer strict held-out single-isoform genes; include all if dataset is small (< 20 held-out)
    heldout_genes = [int(g) for g in one_iso_genes if int(g) not in train_gene_set]
    omega_min = 1.0 - mm_frac_threshold

    def _collect_cal_data(cand_genes: List[int]):
        dm_records = []  # (R_vec, p_vec, N_sum)
        log_ratios = []
        sampling_vars = []
        for gi in cand_genes:
            js = int(annotation.gene_junc_indptr[gi])
            je = int(annotation.gene_junc_indptr[gi + 1])
            if je <= js:
                continue
            j_ids = annotation.gene_junc_indices[js:je]
            r_all = obs_sj.uniq_reads[j_ids]
            m_all = obs_sj.mm_reads[j_ids]
            c_all = pred_junc[j_ids]
            om = np.where(m_all == 0.0, 1.0, r_all / np.maximum(1.0, r_all + m_all))
            act = om >= omega_min
            n_act = int(np.sum(act))
            if n_act == 0:
                continue

            sr = float(np.sum(r_all[act]))
            sc = float(np.sum(c_all[act]))
            nov = float(obs_sj.gene_novel_uniq[gi])
            if sr >= 10.0 and sc >= 5.0 and (nov / (sr + nov)) < 0.05:
                log_ratios.append(np.log((sr + 0.5) / (sc + 0.5)))
                sampling_vars.append(1.0 / (sr + 0.5) + 1.0 / (sc + 0.5))

            if n_act >= 2 and sr >= 20.0 and sc > 0.0 and (nov / (sr + nov)) < 0.05:
                r_v = np.round(r_all[act]).astype(np.float64)
                n_sum = float(np.sum(r_v))
                if n_sum >= 20.0:
                    eps = 1e-4 / float(n_act)
                    p_v = (c_all[act] / sc) * (1.0 - 1e-4) + eps
                    dm_records.append((r_v, p_v, n_sum))
        return dm_records, log_ratios, sampling_vars

    dm_records, log_ratios, sampling_vars = _collect_cal_data(heldout_genes)
    if len(dm_records) < 15:
        dm_records, log_ratios, sampling_vars = _collect_cal_data([int(g) for g in one_iso_genes])

    # 1. Scale ratio (beta = 0) robust calibration
    if len(log_ratios) >= 10:
        lr = np.asarray(log_ratios, dtype=np.float64)
        sv = np.asarray(sampling_vars, dtype=np.float64)
        scale_med = float(np.median(lr))
        mad = float(np.median(np.abs(lr - scale_med))) * 1.4826
        excess_var = max(0.05 * 0.05, mad * mad - float(np.median(sv)))
        scale_sd = float(np.sqrt(excess_var))
    else:
        scale_med = 0.0
        scale_sd = 0.25

    # 2. Trimmed Dirichlet-Multinomial MLE for tau_0
    n_cal = len(dm_records)
    if n_cal < 5:
        return 50.0, n_cal, scale_med, scale_sd

    # Flatten into CSR-like vectorized arrays so each log-likelihood evaluation is one gammaln call
    n_vec = np.array([rec[2] for rec in dm_records], dtype=np.float64)
    k_lens = np.array([len(rec[0]) for rec in dm_records], dtype=np.int32)
    gene_rep = np.repeat(np.arange(n_cal, dtype=np.int32), k_lens)
    r_flat = np.concatenate([rec[0] for rec in dm_records])
    p_flat = np.concatenate([rec[1] for rec in dm_records])
    const_gene = gammaln(n_vec + 1.0) - np.bincount(
        gene_rep, weights=gammaln(r_flat + 1.0), minlength=n_cal
    )

    n_keep = max(3, int(round((1.0 - trim_fraction) * n_cal)))

    def _neg_trimmed_ll(log_tau: float) -> float:
        tau = float(np.exp(log_tau))
        alpha_flat = tau * p_flat
        term_j = gammaln(r_flat + alpha_flat) - gammaln(alpha_flat)
        sum_j = np.bincount(gene_rep, weights=term_j, minlength=n_cal)
        ll_per_gene = const_gene + gammaln(tau) - gammaln(n_vec + tau) + sum_j
        # Trim the worst trim_fraction outlier genes (which may harbor unannotated splicing)
        part = np.partition(ll_per_gene, n_cal - n_keep)[n_cal - n_keep :]
        return -float(np.mean(part))

    res = minimize_scalar(
        _neg_trimmed_ll,
        bounds=(np.log(5.0), np.log(2000.0)),
        method="bounded",
        options={"xatol": 1e-3},
    )
    tau0_hat = float(np.exp(res.x))
    return tau0_hat, n_cal, scale_med, scale_sd


def _solve_gene_oracle_jcc(
    annotation: ReferenceAnnotation,
    tx_junc_probs: np.ndarray,
    obs_sj: ObservedJunctionData,
    jcc_interval: np.ndarray,
    n_active_arr: np.ndarray,
    weighted_obs_arr: np.ndarray,
    mm_frac_threshold: float = 0.25,
) -> np.ndarray:
    """Solve convex simplex LP JCC_i^opt = min_{theta in Delta} ||P_tilde_i theta - p_hat_i||_1
    to separate quantifier/UTR misallocation from structurally incomplete reference annotations.
    """
    n_genes = annotation.n_genes
    jcc_opt = np.copy(jcc_interval)
    omega_min = 1.0 - mm_frac_threshold

    # Map tx -> local junc prob dictionary only for multi-isoform genes needing oracle solve
    for gi in range(n_genes):
        if n_active_arr[gi] < 2 or weighted_obs_arr[gi] <= 0.0:
            continue
        ts = int(annotation.gene_tx_indptr[gi])
        te = int(annotation.gene_tx_indptr[gi + 1])
        m_iso = te - ts
        if m_iso <= 1:
            # Single-isoform gene: any positive abundance gives the exact same relative profile
            continue
        cur_jcc = float(jcc_interval[gi])
        if not np.isfinite(cur_jcc) or cur_jcc <= 0.03:
            # Already near zero discrepancy
            continue

        js = int(annotation.gene_junc_indptr[gi])
        je = int(annotation.gene_junc_indptr[gi + 1])
        j_ids = annotation.gene_junc_indices[js:je]
        K_all = len(j_ids)

        r_all = obs_sj.uniq_reads[j_ids]
        m_all = obs_sj.mm_reads[j_ids]
        om = np.where(m_all == 0.0, 1.0, r_all / np.maximum(1.0, r_all + m_all))
        act_mask = om >= omega_min
        act_j_ids = j_ids[act_mask]
        K = len(act_j_ids)
        if K < 2:
            continue

        r_act = r_all[act_mask]
        p_obs = r_act / float(np.sum(r_act))
        j_to_local = {int(jid): k for k, jid in enumerate(act_j_ids)}

        cols = []
        for idx_t in range(ts, te):
            ti = int(annotation.gene_tx_indices[idx_t])
            col = np.zeros(K, dtype=np.float64)
            es = int(annotation.tx_junc_indptr[ti])
            ee = int(annotation.tx_junc_indptr[ti + 1])
            for e_idx in range(es, ee):
                loc = j_to_local.get(int(annotation.tx_junc_indices[e_idx]), -1)
                if loc >= 0:
                    col[loc] = tx_junc_probs[e_idx]
            col_sum = float(np.sum(col))
            if col_sum > 1e-12:
                cols.append(col / col_sum)

        if len(cols) == 0:
            jcc_opt[gi] = 2.0
            continue
        if len(cols) == 1:
            jcc_opt[gi] = min(cur_jcc, float(np.sum(np.abs(cols[0] - p_obs))))
            continue

        P_tilde = np.column_stack(cols)  # shape (K, M_eff)
        # Deduplicate identical normalized splice columns
        P_tilde = np.unique(np.round(P_tilde, 8), axis=1)
        M_eff = P_tilde.shape[1]
        if M_eff == 1:
            jcc_opt[gi] = min(cur_jcc, float(np.sum(np.abs(P_tilde[:, 0] - p_obs))))
            continue

        # Fast check if any single annotated isoform already achieves near-zero JCC
        single_l1 = np.sum(np.abs(P_tilde - p_obs[:, None]), axis=0)
        best_single = float(np.min(single_l1))
        if best_single <= 0.02:
            jcc_opt[gi] = min(cur_jcc, best_single)
            continue

        # LP: variables x = [theta_1..theta_{M_eff}, u_1..u_K] >= 0
        # min sum(u) s.t. sum(theta) = 1, P_tilde @ theta - u <= p_obs, -P_tilde @ theta - u <= -p_obs
        c_obj = np.concatenate([np.zeros(M_eff), np.ones(K)])
        I_k = np.eye(K)
        A_ub = np.vstack(
            [
                np.hstack([P_tilde, -I_k]),
                np.hstack([-P_tilde, -I_k]),
            ]
        )
        b_ub = np.concatenate([p_obs, -p_obs])
        A_eq = np.zeros((1, M_eff + K), dtype=np.float64)
        A_eq[0, :M_eff] = 1.0
        b_eq = np.array([1.0], dtype=np.float64)

        lp_res = linprog(
            c_obj,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=(0.0, None),
            method="highs",
        )
        if lp_res.success:
            jcc_opt[gi] = min(cur_jcc, max(0.0, float(lp_res.fun)))
        else:
            jcc_opt[gi] = min(cur_jcc, best_single)

    return jcc_opt


def compute_sample_jcc_statistics(
    sample_name: str,
    annotation: ReferenceAnnotation,
    quant: QuantificationData,
    obs_sj: ObservedJunctionData,
    bias_model: FragmentBiasModel,
    tx_junc_probs: np.ndarray,
    pred_junc: np.ndarray,
    mm_frac_threshold: float = 0.25,
    effect_gamma: float = 0.20,
    hard_effect_gamma: float = 0.40,
    n_mc_fast: int = 250,
    n_mc_refine: int = 2500,
    n_post_draws: int = 400,
    threads: Optional[int] = None,
    seed: int = 1,
) -> SampleJCCResult:
    """Compute full gene-level and junction-level JCC metrics, p/q-values, credible bounds,
    and failure-mode classifications for a single RNA-seq sample.
    """
    if threads is not None and threads >= 1:
        nb.set_num_threads(threads)

    tau0_hat, n_cal, scale_med, scale_sd = calibrate_empirical_null(
        annotation=annotation,
        obs_sj=obs_sj,
        pred_junc=pred_junc,
        train_tx_indices=bias_model.train_tx_indices,
        mm_frac_threshold=mm_frac_threshold,
        train_gene_ids=bias_model.train_gene_ids,
    )
    bias_disp_sd = float(1.0 / np.sqrt(tau0_hat + 1.0))

    (
        jcc_classic,
        jcc_interval,
        w_classic,
        w_interval,
        n_active,
        weighted_obs,
        weighted_pred,
        null_mean,
        null_sd,
        p_mc,
        deviance,
        post_mean,
        jcc_lcb,
        pep_gamma,
    ) = _compute_gene_jcc_and_mc_stats(
        gene_junc_indptr=annotation.gene_junc_indptr,
        gene_junc_indices=annotation.gene_junc_indices,
        obs_uniq=obs_sj.uniq_reads,
        obs_mm=obs_sj.mm_reads,
        pred_junc=pred_junc,
        mm_frac_threshold=mm_frac_threshold,
        tau0=tau0_hat,
        effect_gamma=effect_gamma,
        n_mc_fast=n_mc_fast,
        n_mc_refine=n_mc_refine,
        n_post_draws=n_post_draws,
        seed=seed,
    )

    # Combine exact Monte Carlo p-value with analytic overdispersed DM deviance tail when MC hits floor
    df_jcc = np.maximum(0, n_active - 1)
    p_dev = np.where(
        (df_jcc >= 1) & np.isfinite(deviance),
        chi2.sf(deviance, df=np.maximum(1, df_jcc)),
        np.nan,
    )
    mc_floor_thresh = 3.0 / float(max(n_mc_refine, n_mc_fast) + 1)
    p_dm = np.where(
        np.isfinite(p_mc),
        np.where(p_mc <= mc_floor_thresh, np.minimum(p_mc, p_dev), p_mc),
        np.nan,
    )
    q_dm = benjamini_hochberg(p_dm)

    z_dm = np.where(
        np.isfinite(jcc_classic) & np.isfinite(null_mean) & (null_sd > 0),
        (jcc_classic - null_mean) / null_sd,
        np.nan,
    )
    delta_jcc = np.where(
        np.isfinite(jcc_interval) & np.isfinite(null_mean),
        np.maximum(0.0, jcc_interval - null_mean),
        np.nan,
    )

    # Beta=0 spliced-to-predicted count scale test (covers single-junction df=0 genes too!)
    has_scale_evidence = (n_active >= 1) & ((weighted_obs >= 10.0) | (weighted_pred >= 10.0))
    log_ratio_scale = np.where(
        has_scale_evidence,
        np.log((weighted_obs + 0.5) / (weighted_pred + 0.5)),
        np.nan,
    )
    se_scale = np.sqrt(
        scale_sd * scale_sd
        + 1.0 / np.maximum(0.5, weighted_obs + 0.5)
        + 1.0 / np.maximum(0.5, weighted_pred + 0.5)
    )
    z_scale = (log_ratio_scale - scale_med) / se_scale
    p_scale = np.where(
        np.isfinite(z_scale),
        2.0 * norm.sf(np.abs(z_scale)),
        np.nan,
    )
    q_scale = benjamini_hochberg(p_scale)

    # Convex simplex oracle JCC_opt for root-cause attribution
    jcc_opt = _solve_gene_oracle_jcc(
        annotation=annotation,
        tx_junc_probs=tx_junc_probs,
        obs_sj=obs_sj,
        jcc_interval=jcc_interval,
        n_active_arr=n_active,
        weighted_obs_arr=weighted_obs,
        mm_frac_threshold=mm_frac_threshold,
    )

    # Gene-level summaries (total counts, TPM, junctions, novel splice-site leakage)
    n_genes = annotation.n_genes
    gene_counts = np.bincount(
        annotation.tx_gene_idx, weights=quant.tx_counts, minlength=n_genes
    )
    gene_tpm = np.bincount(
        annotation.tx_gene_idx, weights=quant.tx_tpm, minlength=n_genes
    )
    n_isoforms = np.diff(annotation.gene_tx_indptr)
    n_annot_junc = np.diff(annotation.gene_junc_indptr)

    # Expressing isoform count (>0 and >=5% relative TPM)
    tx_gene_tpm = gene_tpm[annotation.tx_gene_idx]
    rel_tpm = np.where(tx_gene_tpm > 0, quant.tx_tpm / np.maximum(1e-30, tx_gene_tpm), 0.0)
    n_expr_tx = np.bincount(
        annotation.tx_gene_idx,
        weights=(quant.tx_tpm > 0).astype(np.int32),
        minlength=n_genes,
    ).astype(np.int32)
    n_expr_tx_5p = np.bincount(
        annotation.tx_gene_idx,
        weights=(rel_tpm >= 0.05).astype(np.int32),
        minlength=n_genes,
    ).astype(np.int32)

    # Total unique & multimapping reads per gene across all annotated junctions + jcc_locus
    tot_uniq_junc = np.zeros(n_genes, dtype=np.float64)
    tot_mm_junc = np.zeros(n_genes, dtype=np.float64)
    tot_pred_junc = np.zeros(n_genes, dtype=np.float64)
    jcc_locus = np.full(n_genes, np.nan, dtype=np.float64)

    for gi in range(n_genes):
        js = int(annotation.gene_junc_indptr[gi])
        je = int(annotation.gene_junc_indptr[gi + 1])
        nov_u = float(obs_sj.gene_novel_uniq[gi])
        if je > js:
            j_ids = annotation.gene_junc_indices[js:je]
            ru = obs_sj.uniq_reads[j_ids]
            rm = obs_sj.mm_reads[j_ids]
            cp = pred_junc[j_ids]
            su = float(np.sum(ru))
            sm = float(np.sum(rm))
            sp = float(np.sum(cp))
            tot_uniq_junc[gi] = su
            tot_mm_junc[gi] = sm
            tot_pred_junc[gi] = sp
            if su + nov_u > 0.0:
                if nov_u <= 0.0:
                    jcc_locus[gi] = jcc_interval[gi]
                elif sp <= 0.0:
                    jcc_locus[gi] = 1.0
                else:
                    # Include novel splice-site block with C_novel = 0
                    r_ext = np.append(ru, nov_u)
                    m_ext = np.append(rm, float(obs_sj.gene_novel_mm[gi]))
                    c_ext = np.append(cp, 0.0)
                    j_loc, _ = _solve_interval_jcc_1d(r_ext, m_ext, c_ext)
                    jcc_locus[gi] = j_loc
        elif nov_u > 0.0:
            jcc_locus[gi] = 2.0

    uniq_junc_frac = np.where(
        (tot_uniq_junc + tot_mm_junc) > 0,
        tot_uniq_junc / np.maximum(1.0, tot_uniq_junc + tot_mm_junc),
        1.0,
    )
    novel_sj_reads = obs_sj.gene_novel_uniq
    novel_sj_frac = np.where(
        (tot_uniq_junc + novel_sj_reads) > 0,
        novel_sj_reads / np.maximum(1.0, tot_uniq_junc + novel_sj_reads),
        0.0,
    )

    # Actionable status tier & diagnostic failure cause attribution
    status_list: List[str] = []
    cause_list: List[str] = []
    for gi in range(n_genes):
        na = int(n_active[gi])
        su = float(tot_uniq_junc[gi])
        nov_f = float(novel_sj_frac[gi])
        nov_r = float(novel_sj_reads[gi])
        gc = float(gene_counts[gi])

        if n_annot_junc[gi] == 0 and nov_r < 10.0:
            status_list.append("NO_JUNCTIONS")
            cause_list.append("single_exon_gene")
            continue
        if su < 5.0 and gc < 10.0 and nov_r < 10.0:
            status_list.append("LOW_COVERAGE")
            cause_list.append("unexpressed_or_low_depth")
            continue

        qd = float(q_dm[gi]) if np.isfinite(q_dm[gi]) else 1.0
        lcb = float(jcc_lcb[gi]) if np.isfinite(jcc_lcb[gi]) else 0.0
        j_int_val = float(jcc_interval[gi]) if np.isfinite(jcc_interval[gi]) else 0.0
        j_opt_val = float(jcc_opt[gi]) if np.isfinite(jcc_opt[gi]) else 0.0
        qs = float(q_scale[gi]) if np.isfinite(q_scale[gi]) else 1.0
        lrs = abs(float(log_ratio_scale[gi]) - scale_med) if np.isfinite(log_ratio_scale[gi]) else 0.0

        # Account for multimapper rescue: if interval JCC is small even though classic JCC was high
        mm_rescued = np.isfinite(jcc_classic[gi]) and (jcc_classic[gi] - j_int_val > 0.25) and (j_int_val <= effect_gamma)

        hard_jcc = (not mm_rescued) and (qd < 0.01) and (lcb > hard_effect_gamma) and (j_int_val > hard_effect_gamma)
        warn_jcc = (not mm_rescued) and (qd < 0.05) and (lcb > effect_gamma) and (j_int_val > effect_gamma)
        hard_nov = (nov_r >= 15.0) and (nov_f >= 0.25)
        warn_nov = (nov_r >= 10.0) and (nov_f >= 0.10)
        hard_scale = (qs < 0.001) and (lrs >= np.log(3.0)) and (max(weighted_obs[gi], weighted_pred[gi]) >= 25.0)
        warn_scale = (qs < 0.01) and (lrs >= np.log(2.0)) and (max(weighted_obs[gi], weighted_pred[gi]) >= 20.0)

        if hard_jcc or hard_nov or hard_scale:
            st = "FAIL"
        elif warn_jcc or warn_nov or warn_scale:
            st = "WARN"
        elif na < 2 and su >= 5.0:
            st = "PASS_1JUNC"
        else:
            st = "PASS"
        status_list.append(st)

        if st in ("PASS", "PASS_1JUNC"):
            cause_list.append("compatible_multimapper_rescued" if mm_rescued else "compatible")
        else:
            reasons = []
            if hard_jcc or warn_jcc:
                if int(n_isoforms[gi]) >= 2 and j_opt_val <= max(0.15, 0.45 * j_int_val):
                    reasons.append("quantifier_or_UTR_misallocation")
                else:
                    reasons.append("incomplete_or_incompatible_annotation")
            if hard_nov or warn_nov:
                reasons.append("unannotated_splicing_at_known_sites")
            if hard_scale or warn_scale:
                if float(log_ratio_scale[gi]) < scale_med:
                    reasons.append("spliced_read_deficit_or_intronic_pileup")
                else:
                    reasons.append("spliced_read_excess_over_abundance")
            cause_list.append(";".join(reasons) if reasons else "incompatible")

    gene_df = pd.DataFrame(
        {
            "sample": sample_name,
            "gene_id": annotation.gene_ids,
            "gene_name": annotation.gene_names,
            "gene_type": annotation.gene_types,
            "chrom": annotation.gene_chroms,
            "strand": annotation.gene_strands,
            "n_isoforms": n_isoforms,
            "n_expressed_isoforms": n_expr_tx,
            "n_expressed_isoforms_5pct": n_expr_tx_5p,
            "gene_count": gene_counts,
            "gene_tpm": gene_tpm,
            "n_annot_junctions": n_annot_junc,
            "n_active_junctions": n_active,
            "df_jcc": df_jcc,
            "uniq_junc_reads": tot_uniq_junc,
            "mm_junc_reads": tot_mm_junc,
            "uniq_junc_fraction": uniq_junc_frac,
            "pred_junc_reads": tot_pred_junc,
            "jcc_classic": jcc_classic,
            "jcc_interval": jcc_interval,
            "jcc_locus": jcc_locus,
            "jcc_null_mean": null_mean,
            "delta_jcc": delta_jcc,
            "jcc_post_mean": post_mean,
            "jcc_lcb": jcc_lcb,
            "z_dm": z_dm,
            "p_dm": p_dm,
            "q_dm": q_dm,
            "pep_gamma": pep_gamma,
            "jcc_opt": jcc_opt,
            "novel_sj_reads": novel_sj_reads,
            "novel_sj_count": obs_sj.gene_novel_count,
            "novel_sj_frac": novel_sj_frac,
            "log_spliced_ratio": log_ratio_scale,
            "q_scale": q_scale,
            "status": status_list,
            "failure_cause": cause_list,
        }
    )

    # Build Junction-Level diagnostic DataFrame with Beta-Binomial Z-residuals z_{i,j}
    n_gj = len(annotation.gene_junc_indices)
    gj_gene_idx = np.repeat(
        np.arange(n_genes, dtype=np.int32), np.diff(annotation.gene_junc_indptr)
    )
    gj_junc_idx = annotation.gene_junc_indices

    j_uniq = obs_sj.uniq_reads[gj_junc_idx]
    j_mm = obs_sj.mm_reads[gj_junc_idx]
    j_pred = pred_junc[gj_junc_idx]
    j_omega = np.where(j_mm == 0.0, 1.0, j_uniq / np.maximum(1.0, j_uniq + j_mm))
    j_scaled_classic = w_classic[gj_gene_idx] * j_pred
    j_scaled_interval = w_interval[gj_gene_idx] * j_pred

    # Signed Beta-Binomial standardized residual z_{i,j}
    g_N = weighted_obs[gj_gene_idx]
    g_SC = weighted_pred[gj_gene_idx]
    p_ij = np.where(g_SC > 0.0, j_pred / np.maximum(1e-12, g_SC), 0.0)
    p_ij_clamped = np.clip(p_ij, 1e-4, 1.0 - 1e-4)
    phi_gj = (g_N + tau0_hat) / (1.0 + tau0_hat)
    denom_z = np.sqrt(np.maximum(1e-12, g_N * p_ij_clamped * (1.0 - p_ij_clamped) * phi_gj))
    z_ij = np.where(
        (g_N > 0.0) & (g_SC > 0.0) & (n_active[gj_gene_idx] >= 2),
        (j_uniq - g_N * p_ij) / denom_z,
        np.nan,
    )

    junc_strands_char = ["+" if int(s) > 0 else "-" for s in annotation.junc_strands]
    junction_df = pd.DataFrame(
        {
            "sample": sample_name,
            "gene_id": [annotation.gene_ids[g] for g in gj_gene_idx],
            "gene_name": [annotation.gene_names[g] for g in gj_gene_idx],
            "junction_id": annotation.gene_junc_labels,
            "chrom": [annotation.junc_chroms[j] for j in gj_junc_idx],
            "start": annotation.junc_starts[gj_junc_idx],
            "end": annotation.junc_ends[gj_junc_idx],
            "strand": [junc_strands_char[j] for j in gj_junc_idx],
            "uniq_reads": j_uniq,
            "mm_reads": j_mm,
            "frac_unique": j_omega,
            "pred_cov": j_pred,
            "scaled_cov_classic": j_scaled_classic,
            "scaled_cov_interval": j_scaled_interval,
            "z_residual": z_ij,
            "gene_jcc_classic": jcc_classic[gj_gene_idx],
            "gene_jcc_interval": jcc_interval[gj_gene_idx],
            "gene_q_dm": q_dm[gj_gene_idx],
            "gene_status": [status_list[g] for g in gj_gene_idx],
            "transcripts": annotation.gene_junc_tx_strs,
        }
    )

    return SampleJCCResult(
        sample_name=sample_name,
        library_type=bias_model.library_type,
        tau0_hat=tau0_hat,
        bias_dispersion_sd=bias_disp_sd,
        n_calibration_genes=n_cal,
        scale_log_median=scale_med,
        scale_log_sd=scale_sd,
        gene_df=gene_df,
        junction_df=junction_df,
        pred_junc_counts=pred_junc,
        obs_uniq_junc=obs_sj.uniq_reads,
        obs_mm_junc=obs_sj.mm_reads,
    )
