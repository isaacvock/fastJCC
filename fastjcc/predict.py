"""Numba-accelerated parallel kernel for exact sequenced-mate splice-junction probabilities."""

from __future__ import annotations

import numba as nb
import numpy as np

from .annotation import ReferenceAnnotation
from .bias import FragmentBiasModel, VLMM_ORDERS, compute_tx_vlmm_profiles


@nb.njit(inline="always")
def _interp_exp_grid(val_01: float, exp_grid: np.ndarray) -> float:
    max_idx = len(exp_grid) - 1
    x = val_01 * float(max_idx)
    if x <= 0.0:
        return exp_grid[0]
    if x >= float(max_idx):
        return exp_grid[max_idx]
    idx = int(x)
    frac = x - float(idx)
    return exp_grid[idx] + frac * (exp_grid[idx + 1] - exp_grid[idx])


@nb.njit(inline="always")
def _interp_dfrag(flen: float, l_min: int, d_frag: np.ndarray) -> float:
    x = flen - float(l_min)
    max_idx = len(d_frag) - 1
    if x <= 0.0:
        return d_frag[0]
    if x >= float(max_idx):
        return d_frag[max_idx]
    idx = int(x)
    frac = x - float(idx)
    return d_frag[idx] + frac * (d_frag[idx + 1] - d_frag[idx])


@nb.njit(cache=True)
def _predict_single_tx_pe(
    seq: np.ndarray,
    junc_positions: np.ndarray,
    l_min: int,
    l_max: int,
    d_frag: np.ndarray,
    r1_surv: np.ndarray,
    r2_surv: np.ndarray,
    vlmm_fivep: np.ndarray,
    vlmm_threep: np.ndarray,
    vlmm_orders: np.ndarray,
    exp_gc_grid: np.ndarray,
    exp_pos_grid: np.ndarray,
    min_overhang: int,
    block_size: int,
) -> np.ndarray:
    """Compute P_{t,j} = N_{t,j} / Z_t for all junctions on one paired-end transcript."""
    L = len(seq)
    n_j = len(junc_positions)
    out = np.zeros(n_j, dtype=np.float64)
    if L < 2 or n_j == 0:
        return out

    alpha5, alpha3 = compute_tx_vlmm_profiles(
        seq, vlmm_fivep, vlmm_threep, vlmm_orders, True
    )
    # Center log-rates per transcript to prevent overflow/underflow (cancels identically in N_tj / Z_t)
    m5 = np.mean(alpha5)
    m3 = np.mean(alpha3)
    A5 = np.exp(np.clip(alpha5 - m5, -40.0, 40.0))
    A3 = np.exp(np.clip(alpha3 - m3, -40.0, 40.0))

    gc_pref = np.zeros(L + 1, dtype=np.int32)
    acc_gc = 0
    for idx_b in range(L):
        b = seq[idx_b]
        if b == 1 or b == 2:
            acc_gc += 1
        gc_pref[idx_b + 1] = acc_gc

    # Handle transcripts shorter than l_min gracefully without uniform-fallback explosion
    short_tx = L < l_min
    if short_tx:
        l_lo = max(2 * min_overhang, min(L, 35))
        if l_lo > L:
            l_lo = L
        l_hi = L
    else:
        l_lo = l_min
        l_hi = L if L < l_max else l_max

    inv_2L = 0.5 / float(L)

    # 1. Partition function Z_t
    Z_t = 0.0
    if block_size <= 1 or L <= 512 or short_tx:
        for s in range(0, L - l_lo + 1):
            a5 = A5[s]
            gc_s = gc_pref[s]
            e_hi = s + l_hi - 1
            if e_hi >= L:
                e_hi = L - 1
            for e in range(s + l_lo - 1, e_hi + 1):
                flen = e - s + 1
                df = 1.0 if short_tx else d_frag[flen - l_min]
                gc_val = float(gc_pref[e + 1] - gc_s) / float(flen)
                rel_val = float(s + e + 1) * inv_2L
                w = (
                    a5
                    * A3[e]
                    * df
                    * _interp_exp_grid(gc_val, exp_gc_grid)
                    * _interp_exp_grid(rel_val, exp_pos_grid)
                )
                Z_t += w
    else:
        b = block_size
        n_blk = (L + b - 1) // b
        A5_blk = np.zeros(n_blk, dtype=np.float64)
        A3_blk = np.zeros(n_blk, dtype=np.float64)
        S5_bar = np.zeros(n_blk, dtype=np.float64)
        E3_bar = np.zeros(n_blk, dtype=np.float64)
        blk_s = np.zeros(n_blk, dtype=np.int32)
        blk_e = np.zeros(n_blk, dtype=np.int32)
        for u in range(n_blk):
            us = u * b
            ue = us + b
            if ue > L:
                ue = L
            blk_s[u] = us
            blk_e[u] = ue
            s5 = 0.0
            s3 = 0.0
            ws5 = 0.0
            we3 = 0.0
            for idx_p in range(us, ue):
                pf = float(idx_p)
                a5p = A5[idx_p]
                a3p = A3[idx_p]
                s5 += a5p
                s3 += a3p
                ws5 += pf * a5p
                we3 += pf * a3p
            A5_blk[u] = s5
            A3_blk[u] = s3
            S5_bar[u] = (ws5 / s5) if s5 > 0.0 else (0.5 * float(us + ue - 1))
            E3_bar[u] = (we3 / s3) if s3 > 0.0 else (0.5 * float(us + ue - 1))

        for u in range(n_blk):
            us = blk_s[u]
            ue = blk_e[u]  # exclusive
            v_min_pos = us + l_lo - 1
            if v_min_pos >= L:
                break
            v_lo = v_min_pos // b
            v_max_pos = (ue - 1) + l_hi - 1
            if v_max_pos >= L:
                v_max_pos = L - 1
            v_hi = v_max_pos // b

            s_mid = S5_bar[u]
            s_mid_i = int(s_mid + 0.5)
            if s_mid_i < 0:
                s_mid_i = 0
            elif s_mid_i >= L:
                s_mid_i = L - 1
            gc_us = gc_pref[s_mid_i]
            a5_b = A5_blk[u]

            for v in range(v_lo, v_hi + 1):
                vs = blk_s[v]
                ve = blk_e[v]
                l_pair_min = vs - (ue - 1) + 1
                l_pair_max = (ve - 1) - us + 1
                if l_pair_max < l_lo or l_pair_min > l_hi:
                    continue

                e_mid = E3_bar[v]
                e_mid_i = int(e_mid + 0.5)
                if e_mid_i < 0:
                    e_mid_i = 0
                elif e_mid_i >= L:
                    e_mid_i = L - 1
                flen_mid = e_mid - s_mid + 1.0
                if flen_mid < 1.0:
                    flen_mid = 1.0
                span_i = e_mid_i - s_mid_i + 1
                if span_i >= 1:
                    gc_val = float(gc_pref[e_mid_i + 1] - gc_us) / float(span_i)
                else:
                    gc_val = 0.5
                rel_val = (s_mid + e_mid + 1.0) * inv_2L
                smooth = _interp_exp_grid(gc_val, exp_gc_grid) * _interp_exp_grid(
                    rel_val, exp_pos_grid
                )

                if l_pair_min >= l_lo and l_pair_max <= l_hi:
                    Z_t += a5_b * A3_blk[v] * _interp_dfrag(flen_mid, l_min, d_frag) * smooth
                else:
                    sub_acc = 0.0
                    for s in range(us, ue):
                        a5 = A5[s]
                        e0 = s + l_lo - 1
                        if e0 < vs:
                            e0 = vs
                        e1 = s + l_hi - 1
                        if e1 >= ve:
                            e1 = ve - 1
                        for e in range(e0, e1 + 1):
                            sub_acc += a5 * A3[e] * d_frag[(e - s + 1) - l_min]
                    Z_t += sub_acc * smooth

    if Z_t <= 0.0:
        return out

    # 2. Sequenced-mate overhang integration around each splice junction p_j
    len_r1 = len(r1_surv)
    len_r2 = len(r2_surv)
    max_pos_r1 = len_r1 - 1
    while max_pos_r1 > 0 and r1_surv[max_pos_r1] <= 0.0:
        max_pos_r1 -= 1
    max_pos_r2 = len_r2 - 1
    while max_pos_r2 > 0 and r2_surv[max_pos_r2] <= 0.0:
        max_pos_r2 -= 1

    if block_size <= 1 or L <= 512 or short_tx:
        for j in range(n_j):
            p_j = int(junc_positions[j])
            s_max_j = p_j - min_overhang + 1
            e_min_j = p_j + min_overhang
            if s_max_j < 0 or e_min_j >= L:
                out[j] = 0.0
                continue

            N_tj = 0.0
            s_strip1 = p_j + min_overhang + 1 - max_pos_r1
            if s_strip1 < 0:
                s_strip1 = 0

            for s in range(s_strip1, s_max_j + 1):
                r1_req = p_j + min_overhang - s + 1
                q1 = r1_surv[r1_req] if r1_req <= max_pos_r1 else 0.0
                e_lo = s + l_lo - 1
                if e_lo < e_min_j:
                    e_lo = e_min_j
                e_hi = s + l_hi - 1
                if e_hi >= L:
                    e_hi = L - 1
                if e_lo > e_hi:
                    continue

                a5 = A5[s]
                gc_s = gc_pref[s]
                for e in range(e_lo, e_hi + 1):
                    r2_req = e - p_j + min_overhang
                    q2 = r2_surv[r2_req] if r2_req <= max_pos_r2 else 0.0
                    p_span = q1 + q2 - q1 * q2
                    if p_span <= 0.0:
                        continue
                    flen = e - s + 1
                    df = 1.0 if short_tx else d_frag[flen - l_min]
                    gc_val = float(gc_pref[e + 1] - gc_s) / float(flen)
                    rel_val = float(s + e + 1) * inv_2L
                    w = (
                        a5
                        * A3[e]
                        * df
                        * _interp_exp_grid(gc_val, exp_gc_grid)
                        * _interp_exp_grid(rel_val, exp_pos_grid)
                    )
                    N_tj += w * p_span

            s_upper_strip2 = s_strip1 - 1
            if s_upper_strip2 > s_max_j:
                s_upper_strip2 = s_max_j

            if s_upper_strip2 >= 0 and max_pos_r2 > 0:
                e_strip2_max = p_j - min_overhang + max_pos_r2
                if e_strip2_max >= L:
                    e_strip2_max = L - 1
                for e in range(e_min_j, e_strip2_max + 1):
                    r2_req = e - p_j + min_overhang
                    q2 = r2_surv[r2_req] if r2_req <= max_pos_r2 else 0.0
                    if q2 <= 0.0:
                        continue
                    s_lo = e - l_hi + 1
                    if s_lo < 0:
                        s_lo = 0
                    s_hi = e - l_lo + 1
                    if s_hi > s_upper_strip2:
                        s_hi = s_upper_strip2
                    if s_lo > s_hi:
                        continue

                    a3 = A3[e] * q2
                    gc_e1 = gc_pref[e + 1]
                    for s in range(s_lo, s_hi + 1):
                        flen = e - s + 1
                        df = 1.0 if short_tx else d_frag[flen - l_min]
                        gc_val = float(gc_e1 - gc_pref[s]) / float(flen)
                        rel_val = float(s + e + 1) * inv_2L
                        w = (
                            A5[s]
                            * a3
                            * df
                            * _interp_exp_grid(gc_val, exp_gc_grid)
                            * _interp_exp_grid(rel_val, exp_pos_grid)
                        )
                        N_tj += w

            prob = N_tj / Z_t
            if prob > 1.0:
                prob = 1.0
            elif prob < 0.0:
                prob = 0.0
            out[j] = prob
    else:
        # Factored 1-bp VLMM + 1-bp overhang block quadrature:
        # sum_{s in Bu, e in Bv} A5[s]*A3[e]*(q1(s) + (1-q1(s))*q2(e))
        # == Q1[u]*A3_blk[v] + (A5_blk[u] - Q1[u])*Q2[v]
        b = block_size
        n_blk = (L + b - 1) // b
        for j in range(n_j):
            p_j = int(junc_positions[j])
            s_max_j = p_j - min_overhang + 1
            e_min_j = p_j + min_overhang
            if s_max_j < 0 or e_min_j >= L:
                out[j] = 0.0
                continue

            s_r1_lo = p_j + min_overhang + 2 - len_r1
            if s_r1_lo < 0:
                s_r1_lo = 0
            e_r2_hi = p_j - min_overhang + len_r2 - 1
            if e_r2_hi >= L:
                e_r2_hi = L - 1

            u_max = s_max_j // b
            v_min = e_min_j // b
            u_r1_lo = s_r1_lo // b
            v_r2_hi = e_r2_hi // b

            # Precompute 1D block sums Q1_blk[u] and A5_valid_blk[u] for u <= u_max
            n_u = u_max + 1
            Q1_blk = np.zeros(n_u, dtype=np.float64)
            A5_rem_blk = np.zeros(n_u, dtype=np.float64)
            for u in range(n_u):
                us = blk_s[u]
                ue = blk_e[u]
                if ue - 1 > s_max_j:
                    ue = s_max_j + 1
                q1_acc = 0.0
                rem_acc = 0.0
                for s in range(us, ue):
                    a5 = A5[s]
                    r1_req = p_j + min_overhang - s + 1
                    q1 = r1_surv[r1_req] if r1_req < len_r1 else 0.0
                    q1_acc += a5 * q1
                    rem_acc += a5 * (1.0 - q1)
                Q1_blk[u] = q1_acc
                A5_rem_blk[u] = rem_acc

            # Precompute 1D block sums Q2_blk[v] and A3_valid_blk[v] for v >= v_min
            Q2_blk = np.zeros(n_blk, dtype=np.float64)
            A3_val_blk = np.zeros(n_blk, dtype=np.float64)
            for v in range(v_min, n_blk):
                vs = blk_s[v]
                ve = blk_e[v]
                if vs < e_min_j:
                    vs = e_min_j
                q2_acc = 0.0
                a3_acc = 0.0
                for e in range(vs, ve):
                    a3 = A3[e]
                    a3_acc += a3
                    if e <= e_r2_hi:
                        r2_req = e - p_j + min_overhang
                        q2 = r2_surv[r2_req] if r2_req < len_r2 else 0.0
                        q2_acc += a3 * q2
                Q2_blk[v] = q2_acc
                A3_val_blk[v] = a3_acc

            N_tj = 0.0
            # Strip 1 in block space: u in [u_r1_lo, u_max] where Q1_blk[u] > 0 or Q2_blk[v] > 0
            u_global_lo = (e_min_j - l_hi + 1) // b
            if u_global_lo < 0:
                u_global_lo = 0

            for u in range(u_global_lo, n_u):
                q1_b = Q1_blk[u]
                rem_b = A5_rem_blk[u]
                if q1_b <= 0.0 and rem_b <= 0.0:
                    continue
                us = blk_s[u]
                ue = blk_e[u]

                v_lo = (us + l_lo - 1) // b
                if v_lo < v_min:
                    v_lo = v_min
                v_max_pos = (ue - 1) + l_hi - 1
                if v_max_pos >= L:
                    v_max_pos = L - 1
                v_hi = v_max_pos // b
                if q1_b <= 0.0 and v_hi > v_r2_hi:
                    v_hi = v_r2_hi
                if v_lo > v_hi:
                    continue

                s_mid = S5_bar[u]
                s_mid_i = int(s_mid + 0.5)
                if s_mid_i < 0:
                    s_mid_i = 0
                elif s_mid_i >= L:
                    s_mid_i = L - 1
                gc_us = gc_pref[s_mid_i]

                for v in range(v_lo, v_hi + 1):
                    q2_b = Q2_blk[v]
                    if q1_b <= 0.0 and q2_b <= 0.0:
                        continue
                    vs = blk_s[v]
                    ve = blk_e[v]
                    l_pair_min = vs - (ue - 1) + 1
                    l_pair_max = (ve - 1) - us + 1
                    if l_pair_max < l_lo or l_pair_min > l_hi:
                        continue

                    e_mid = E3_bar[v]
                    e_mid_i = int(e_mid + 0.5)
                    if e_mid_i < 0:
                        e_mid_i = 0
                    elif e_mid_i >= L:
                        e_mid_i = L - 1
                    flen_mid = e_mid - s_mid + 1.0
                    if flen_mid < 1.0:
                        flen_mid = 1.0
                    span_i = e_mid_i - s_mid_i + 1
                    gc_val = (
                        float(gc_pref[e_mid_i + 1] - gc_us) / float(span_i)
                        if span_i >= 1
                        else 0.5
                    )
                    rel_val = (s_mid + e_mid + 1.0) * inv_2L
                    smooth = _interp_exp_grid(gc_val, exp_gc_grid) * _interp_exp_grid(
                        rel_val, exp_pos_grid
                    )

                    # Interior full block (neither clipped by s_max_j/e_min_j nor by l_lo/l_hi)
                    if (
                        l_pair_min >= l_lo
                        and l_pair_max <= l_hi
                        and (ue - 1) <= s_max_j
                        and vs >= e_min_j
                    ):
                        pair_mass = q1_b * A3_val_blk[v] + rem_b * q2_b
                        N_tj += pair_mass * _interp_dfrag(flen_mid, l_min, d_frag) * smooth
                    else:
                        # Exact 1-bp evaluation on boundary-straddling 4x4 block
                        s_end_b = ue if (ue - 1) <= s_max_j else (s_max_j + 1)
                        e_beg_b = vs if vs >= e_min_j else e_min_j
                        sub_acc = 0.0
                        for s in range(us, s_end_b):
                            a5 = A5[s]
                            r1_req = p_j + min_overhang - s + 1
                            q1 = r1_surv[r1_req] if r1_req < len_r1 else 0.0
                            e0 = s + l_lo - 1
                            if e0 < e_beg_b:
                                e0 = e_beg_b
                            e1 = s + l_hi - 1
                            if e1 >= ve:
                                e1 = ve - 1
                            for e in range(e0, e1 + 1):
                                r2_req = e - p_j + min_overhang
                                q2 = r2_surv[r2_req] if r2_req < len_r2 else 0.0
                                p_span = q1 + q2 - q1 * q2
                                if p_span > 0.0:
                                    sub_acc += (
                                        a5
                                        * A3[e]
                                        * d_frag[(e - s + 1) - l_min]
                                        * p_span
                                    )
                        N_tj += sub_acc * smooth

            prob = N_tj / Z_t
            if prob > 1.0:
                prob = 1.0
            elif prob < 0.0:
                prob = 0.0
            out[j] = prob

    return out


@nb.njit(cache=True)
def _predict_single_tx_se(
    seq: np.ndarray,
    junc_positions: np.ndarray,
    eff_frag_len: int,
    r1_surv: np.ndarray,
    vlmm_fivep: np.ndarray,
    vlmm_threep: np.ndarray,
    vlmm_orders: np.ndarray,
    exp_gc_grid: np.ndarray,
    exp_pos_grid: np.ndarray,
    min_overhang: int,
) -> np.ndarray:
    """Compute P_{t,j} = N_{t,j} / Z_t for all junctions on one single-end transcript."""
    L = len(seq)
    n_j = len(junc_positions)
    out = np.zeros(n_j, dtype=np.float64)
    if L < 2 or n_j == 0:
        return out

    alpha5, _ = compute_tx_vlmm_profiles(
        seq, vlmm_fivep, vlmm_threep, vlmm_orders, False
    )
    m5 = np.mean(alpha5)
    A5 = np.exp(np.clip(alpha5 - m5, -40.0, 40.0))

    gc_pref = np.zeros(L + 1, dtype=np.int32)
    acc_gc = 0
    for idx_b in range(L):
        b = seq[idx_b]
        if b == 1 or b == 2:
            acc_gc += 1
        gc_pref[idx_b + 1] = acc_gc

    len_r1 = len(r1_surv)
    start_weights = np.zeros(L, dtype=np.float64)
    Z_t = 0.0
    inv_L = 1.0 / float(L)

    for s in range(L):
        rem = L - s
        # Probability read fits inside transcript: P(R <= rem) = 1 - P(R >= rem + 1)
        p_fit = 1.0 - (r1_surv[rem + 1] if (rem + 1) < len_r1 else 0.0)
        if p_fit <= 0.0:
            continue
        e_eff = s + eff_frag_len - 1
        if e_eff >= L:
            e_eff = L - 1
        span = e_eff - s + 1
        gc_val = float(gc_pref[e_eff + 1] - gc_pref[s]) / float(span)
        rel_val = (float(s) + 0.5 * float(span)) * inv_L
        w = (
            A5[s]
            * _interp_exp_grid(gc_val, exp_gc_grid)
            * _interp_exp_grid(rel_val, exp_pos_grid)
        )
        start_weights[s] = w
        Z_t += w * p_fit

    if Z_t <= 0.0:
        return out

    for j in range(n_j):
        p_j = int(junc_positions[j])
        s_max_j = p_j - min_overhang + 1
        e_min_j = p_j + min_overhang
        if s_max_j < 0 or e_min_j >= L:
            continue
        s_min_j = p_j + min_overhang + 2 - len_r1
        if s_min_j < 0:
            s_min_j = 0
        N_tj = 0.0
        for s in range(s_min_j, s_max_j + 1):
            w = start_weights[s]
            if w <= 0.0:
                continue
            r_req = p_j + min_overhang - s + 1
            rem1 = L - s + 1
            p_ge_req = r1_surv[r_req] if r_req < len_r1 else 0.0
            p_gt_rem = r1_surv[rem1] if rem1 < len_r1 else 0.0
            p_span = p_ge_req - p_gt_rem
            if p_span > 0.0:
                N_tj += w * p_span
        prob = N_tj / Z_t
        if prob > 1.0:
            prob = 1.0
        out[j] = prob

    return out


@nb.njit(parallel=True, cache=True)
def _predict_batch_kernel(
    active_txs: np.ndarray,
    seq_flat: np.ndarray,
    tx_seq_indptr: np.ndarray,
    tx_junc_indptr: np.ndarray,
    tx_junc_pos: np.ndarray,
    is_paired: bool,
    l_min: int,
    l_max: int,
    d_frag: np.ndarray,
    r1_surv: np.ndarray,
    r2_surv: np.ndarray,
    vlmm_fivep: np.ndarray,
    vlmm_threep: np.ndarray,
    vlmm_orders: np.ndarray,
    exp_gc_grid: np.ndarray,
    exp_pos_grid: np.ndarray,
    min_overhang: int,
    block_size: int,
    out_tx_junc_probs: np.ndarray,
) -> None:
    """Parallel Numba kernel evaluating P_{t,j} across all active multi-exon transcripts."""
    n_active = len(active_txs)
    for idx in nb.prange(n_active):
        ti = active_txs[idx]
        j_s = tx_junc_indptr[ti]
        j_e = tx_junc_indptr[ti + 1]
        if j_e <= j_s:
            continue
        seq_s = tx_seq_indptr[ti]
        seq_e = tx_seq_indptr[ti + 1]
        if seq_e <= seq_s:
            continue

        seq = seq_flat[seq_s:seq_e]
        jpos = tx_junc_pos[j_s:j_e]

        if is_paired:
            probs = _predict_single_tx_pe(
                seq,
                jpos,
                l_min,
                l_max,
                d_frag,
                r1_surv,
                r2_surv,
                vlmm_fivep,
                vlmm_threep,
                vlmm_orders,
                exp_gc_grid,
                exp_pos_grid,
                min_overhang,
                block_size,
            )
        else:
            probs = _predict_single_tx_se(
                seq,
                jpos,
                l_min,
                r1_surv,
                vlmm_fivep,
                vlmm_threep,
                vlmm_orders,
                exp_gc_grid,
                exp_pos_grid,
                min_overhang,
            )

        out_tx_junc_probs[j_s:j_e] = probs


def predict_junction_probabilities(
    annotation: ReferenceAnnotation,
    bias_model: FragmentBiasModel,
    active_tx_mask: np.ndarray | None = None,
    min_overhang: int = 3,
    block_size: int = 4,
    threads: int | None = None,
) -> np.ndarray:
    """Compute per-(transcript, junction) spanning probabilities P_{t,j} in [0, 1].

    Returns an array of shape (len(annotation.tx_junc_indices),) aligned with
    annotation.tx_junc_indptr and annotation.tx_junc_indices.
    """
    if annotation.seq_flat is None or annotation.tx_seq_indptr is None:
        raise RuntimeError(
            "annotation.load_sequences(fasta_path) must be called before predict_junction_probabilities."
        )

    if threads is not None and threads >= 1:
        nb.set_num_threads(threads)

    has_junc = np.diff(annotation.tx_junc_indptr) > 0
    if active_tx_mask is not None:
        mask = has_junc & np.asarray(active_tx_mask, dtype=bool)
    else:
        mask = has_junc

    active_txs = np.flatnonzero(mask).astype(np.int32)
    out_probs = np.zeros(len(annotation.tx_junc_indices), dtype=np.float64)
    if len(active_txs) == 0:
        return out_probs

    d_frag = np.exp(bias_model.log_fraglen_prob)
    exp_gc_grid = np.exp(bias_model.gc_spline_grid)
    exp_pos_grid = np.exp(bias_model.relpos_spline_grid)

    _predict_batch_kernel(
        active_txs=active_txs,
        seq_flat=annotation.seq_flat,
        tx_seq_indptr=annotation.tx_seq_indptr,
        tx_junc_indptr=annotation.tx_junc_indptr,
        tx_junc_pos=annotation.tx_junc_pos,
        is_paired=bias_model.is_paired,
        l_min=int(bias_model.min_frag_len),
        l_max=int(bias_model.max_frag_len),
        d_frag=d_frag,
        r1_surv=bias_model.read1_survival,
        r2_surv=bias_model.read2_survival,
        vlmm_fivep=bias_model.vlmm_fivep_logratio,
        vlmm_threep=bias_model.vlmm_threep_logratio,
        vlmm_orders=VLMM_ORDERS,
        exp_gc_grid=exp_gc_grid,
        exp_pos_grid=exp_pos_grid,
        min_overhang=int(min_overhang),
        block_size=int(block_size),
        out_tx_junc_probs=out_probs,
    )
    return out_probs


def aggregate_predicted_junction_counts(
    annotation: ReferenceAnnotation,
    tx_junc_probs: np.ndarray,
    tx_counts: np.ndarray,
    strand_specific: bool = True,
) -> np.ndarray:
    """Compute predicted junction-spanning fragment counts C_j = sum_{t ni j} n_t P_{t,j}."""
    n_tx = annotation.n_tx
    n_junc = annotation.n_junc
    junc_repeats = np.diff(annotation.tx_junc_indptr)
    tx_for_edge = np.repeat(np.arange(n_tx, dtype=np.int32), junc_repeats)
    edge_counts = tx_counts[tx_for_edge] * tx_junc_probs
    pred_junc = np.bincount(
        annotation.tx_junc_indices, weights=edge_counts, minlength=n_junc
    ).astype(np.float64)

    if not strand_specific:
        # In unstranded mode, collapse opposite-strand identical coordinates just like jcc
        for cand_list in annotation.unstranded_junc_map.values():
            if len(cand_list) > 1:
                tot = sum(float(pred_junc[j]) for j in cand_list)
                for j in cand_list:
                    pred_junc[j] = tot

    return pred_junc
