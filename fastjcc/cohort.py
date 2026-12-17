"""Multi-sample and multi-condition cohort aggregation for JCC diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

from .annotation import ReferenceAnnotation
from .stats import SampleJCCResult, benjamini_hochberg


@dataclass
class CohortJCCResult:
    """Aggregated gene-level cohort metrics, condition comparisons, and per-sample QC summary."""

    sample_qc_df: pd.DataFrame
    cohort_gene_df: pd.DataFrame
    sample_results: List[SampleJCCResult]
    bias_models: Optional[List[Any]] = None


def aggregate_cohort_results(
    annotation: ReferenceAnnotation,
    sample_results: Sequence[SampleJCCResult],
    conditions: Optional[Sequence[str]] = None,
    effect_gamma: float = 0.20,
    hard_effect_gamma: float = 0.40,
) -> CohortJCCResult:
    """Aggregate per-sample JCC statistics across replicates and biological conditions."""
    S = len(sample_results)
    if S == 0:
        raise ValueError("sample_results must contain at least one SampleJCCResult.")

    if conditions is not None and len(conditions) != S:
        raise ValueError(
            f"conditions length ({len(conditions)}) must match sample_results ({S})."
        )
    cond_list = (
        [str(c) for c in conditions]
        if conditions is not None
        else ["cohort"] * S
    )
    unique_conds = list(dict.fromkeys(cond_list))
    has_multi_cond = len(unique_conds) >= 2

    # 1. Sample-level QC summary table
    qc_rows = []
    for s_idx, res in enumerate(sample_results):
        gdf = res.gene_df
        eval_mask = gdf["df_jcc"] >= 1
        expr_eval = eval_mask & (gdf["uniq_junc_reads"] >= 20)
        n_eval = int(np.sum(expr_eval))
        med_jcc = (
            float(np.nanmedian(gdf.loc[expr_eval, "jcc_interval"]))
            if n_eval > 0
            else np.nan
        )
        n_warn = int(np.sum(gdf["status"] == "WARN"))
        n_fail = int(np.sum(gdf["status"] == "FAIL"))
        n_tested = int(
            np.sum(gdf["status"].isin(["PASS", "PASS_1JUNC", "WARN", "FAIL"]))
        )
        qc_rows.append(
            {
                "sample": res.sample_name,
                "condition": cond_list[s_idx],
                "library_type": res.library_type,
                "tau0_hat": res.tau0_hat,
                "bias_dispersion_sd": res.bias_dispersion_sd,
                "n_calibration_genes": res.n_calibration_genes,
                "scale_log_median": res.scale_log_median,
                "scale_log_sd": res.scale_log_sd,
                "n_multi_junc_genes_ge20": n_eval,
                "median_jcc_interval_ge20": med_jcc,
                "n_tested_genes": n_tested,
                "n_warn_genes": n_warn,
                "n_fail_genes": n_fail,
                "frac_flagged": (n_warn + n_fail) / max(1, n_tested),
            }
        )
    sample_qc_df = pd.DataFrame(qc_rows)

    # 2. Extract (S, n_genes) matrices for vectorized aggregation
    n_genes = annotation.n_genes
    tau_vec = np.array([r.tau0_hat for r in sample_results], dtype=np.float64)

    N_mat = np.vstack([r.gene_df["uniq_junc_reads"].to_numpy(dtype=np.float64) for r in sample_results])
    cnt_mat = np.vstack([r.gene_df["gene_count"].to_numpy(dtype=np.float64) for r in sample_results])
    tpm_mat = np.vstack([r.gene_df["gene_tpm"].to_numpy(dtype=np.float64) for r in sample_results])
    j_cl_mat = np.vstack([r.gene_df["jcc_classic"].to_numpy(dtype=np.float64) for r in sample_results])
    j_in_mat = np.vstack([r.gene_df["jcc_interval"].to_numpy(dtype=np.float64) for r in sample_results])
    j_lc_mat = np.vstack([r.gene_df["jcc_locus"].to_numpy(dtype=np.float64) for r in sample_results])
    dj_mat = np.vstack([r.gene_df["delta_jcc"].to_numpy(dtype=np.float64) for r in sample_results])
    null_sd_mat = np.vstack(
        [
            np.where(
                np.isfinite(r.gene_df["z_dm"]) & (np.abs(r.gene_df["z_dm"]) > 1e-9),
                (r.gene_df["jcc_classic"] - r.gene_df["jcc_null_mean"]) / r.gene_df["z_dm"],
                0.10,
            )
            for r in sample_results
        ]
    )
    j_op_mat = np.vstack([r.gene_df["jcc_opt"].to_numpy(dtype=np.float64) for r in sample_results])
    nov_f_mat = np.vstack([r.gene_df["novel_sj_frac"].to_numpy(dtype=np.float64) for r in sample_results])
    nov_r_mat = np.vstack([r.gene_df["novel_sj_reads"].to_numpy(dtype=np.float64) for r in sample_results])
    p_dm_mat = np.vstack([r.gene_df["p_dm"].to_numpy(dtype=np.float64) for r in sample_results])
    p_sc_mat = np.vstack([r.gene_df["q_scale"].to_numpy(dtype=np.float64) for r in sample_results])
    stat_mat = [r.gene_df["status"].tolist() for r in sample_results]
    cause_mat = [r.gene_df["failure_cause"].tolist() for r in sample_results]

    # Harmonic Dirichlet-Multinomial effective sample size w_{s, i} = (N * tau0) / (N + tau0)
    W_mat = (N_mat * tau_vec[:, None]) / np.maximum(1.0, N_mat + tau_vec[:, None])

    def _wmean(val_mat: np.ndarray, weights: np.ndarray) -> np.ndarray:
        valid = np.isfinite(val_mat) & (weights > 0)
        w_eff = np.where(valid, weights, 0.0)
        v_eff = np.where(valid, val_mat, 0.0)
        w_sum = np.sum(w_eff, axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(w_sum > 0, np.sum(w_eff * v_eff, axis=0) / w_sum, np.nan)

    w_jcc_classic = _wmean(j_cl_mat, W_mat)
    w_jcc_interval = _wmean(j_in_mat, W_mat)
    w_jcc_locus = _wmean(j_lc_mat, np.maximum(W_mat, np.where(nov_r_mat > 0, 1.0, 0.0)))
    w_delta_jcc = _wmean(dj_mat, W_mat)
    w_jcc_opt = _wmean(j_op_mat, W_mat)

    tot_junc_plus_nov = N_mat + nov_r_mat
    w_novel_frac = _wmean(nov_f_mat, tot_junc_plus_nov)
    w_novel_frac = np.where(np.isfinite(w_novel_frac), w_novel_frac, 0.0)

    expr_sample_mask = (N_mat >= 5.0) | (cnt_mat >= 10.0) | (nov_r_mat >= 10.0)
    n_expr_samples = np.sum(expr_sample_mask, axis=0).astype(np.int32)
    tot_uniq_junc = np.sum(N_mat, axis=0)
    tot_novel_reads = np.sum(nov_r_mat, axis=0)
    mean_tpm = np.mean(tpm_mat, axis=0)

    # Stouffer harmonic-information-weighted meta-analytic p/q-values across samples
    p_valid = np.isfinite(p_dm_mat) & (W_mat > 0)
    p_clipped = np.clip(np.where(p_valid, p_dm_mat, 0.5), 1e-15, 1.0 - 1e-15)
    z_per_sample = norm.ppf(1.0 - p_clipped)
    sqrt_w = np.where(p_valid, np.sqrt(W_mat), 0.0)
    w_denom = np.sqrt(np.sum(np.where(p_valid, W_mat, 0.0), axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        z_cohort = np.where(
            w_denom > 0,
            np.sum(sqrt_w * z_per_sample, axis=0) / w_denom,
            np.nan,
        )
    cohort_p_dm = np.where(np.isfinite(z_cohort), norm.sf(z_cohort), np.nan)
    cohort_q_dm = benjamini_hochberg(cohort_p_dm)

    # 3. Directional junction sign-consistency, systematic JCC, and between-replicate empirical JCC
    systematic_jcc = np.full(n_genes, np.nan, dtype=np.float64)
    sign_consistency = np.full(n_genes, np.nan, dtype=np.float64)
    replicate_jcc = np.full(n_genes, np.nan, dtype=np.float64)

    obs_u_all = np.vstack([r.obs_uniq_junc for r in sample_results])  # (S, n_junc)
    pred_c_all = np.vstack([r.pred_junc_counts for r in sample_results])  # (S, n_junc)

    cond_to_sidx: Dict[str, List[int]] = {}
    for s_i, c_name in enumerate(cond_list):
        cond_to_sidx.setdefault(c_name, []).append(s_i)

    for gi in range(n_genes):
        js = int(annotation.gene_junc_indptr[gi])
        je = int(annotation.gene_junc_indptr[gi + 1])
        K = je - js
        if K < 2:
            continue
        j_ids = annotation.gene_junc_indices[js:je]
        R_sub = obs_u_all[:, j_ids]  # (S, K)
        C_sub = pred_c_all[:, j_ids]  # (S, K)
        R_sum = np.sum(R_sub, axis=1)
        C_sum = np.sum(C_sub, axis=1)
        w_g = W_mat[:, gi]

        usable = (R_sum >= 5.0) & (C_sum > 0.0) & (w_g > 0.0)
        n_us = int(np.sum(usable))
        if n_us == 0:
            continue

        p_obs_s = R_sub[usable] / R_sum[usable, None]
        p_prd_s = C_sub[usable] / C_sum[usable, None]
        w_us = w_g[usable]
        w_tot = float(np.sum(w_us))

        diff_s = p_obs_s - p_prd_s  # (n_us, K)
        mean_diff_vec = np.sum(diff_s * (w_us / w_tot)[:, None], axis=0)
        sys_l1 = float(np.sum(np.abs(mean_diff_vec)))
        mean_l1 = float(np.sum((w_us / w_tot) * np.sum(np.abs(diff_s), axis=1)))
        systematic_jcc[gi] = sys_l1
        sign_consistency[gi] = (sys_l1 / mean_l1) if mean_l1 > 1e-9 else 1.0

        # Within-condition (or within-cohort) empirical replicate-to-centroid JCC
        rep_num = 0.0
        rep_den = 0.0
        for s_indices in cond_to_sidx.values():
            loc_mask = [s_i for s_i in s_indices if R_sum[s_i] >= 10.0 and w_g[s_i] > 0.0]
            if len(loc_mask) >= 2:
                r_c = R_sub[loc_mask]
                rs_c = R_sum[loc_mask]
                p_c = r_c / rs_c[:, None]
                w_c = w_g[loc_mask]
                wc_tot = float(np.sum(w_c))
                centroid = np.sum(p_c * (w_c / wc_tot)[:, None], axis=0)
                # Bias-correct n/(n-1) so 2 replicates vs centroid matches pairwise replicate spread
                m_rep = float(len(loc_mask))
                factor = np.sqrt(m_rep / (m_rep - 1.0))
                devs = factor * np.sum(np.abs(p_c - centroid[None, :]), axis=1)
                rep_num += float(np.sum(w_c * devs))
                rep_den += wc_tot
        if rep_den > 0.0:
            replicate_jcc[gi] = min(2.0, rep_num / rep_den)

    excess_over_rep = np.where(
        np.isfinite(systematic_jcc) & np.isfinite(replicate_jcc),
        np.maximum(0.0, systematic_jcc - replicate_jcc),
        np.nan,
    )

    # Per-gene flag persistence counts
    n_warn_fail = np.zeros(n_genes, dtype=np.int32)
    n_fail_only = np.zeros(n_genes, dtype=np.int32)
    dominant_causes: List[str] = []
    for gi in range(n_genes):
        wf = 0
        fo = 0
        c_counts: Dict[str, int] = {}
        for s_i in range(S):
            st = stat_mat[s_i][gi]
            if st in ("WARN", "FAIL"):
                wf += 1
                if st == "FAIL":
                    fo += 1
                for part in cause_mat[s_i][gi].split(";"):
                    if part and part != "compatible":
                        c_counts[part] = c_counts.get(part, 0) + 1
        n_warn_fail[gi] = wf
        n_fail_only[gi] = fo
        if c_counts:
            sorted_c = sorted(c_counts.items(), key=lambda kv: (-kv[1], kv[0]))
            dominant_causes.append(";".join(k for k, _ in sorted_c))
        else:
            dominant_causes.append("compatible")

    persistence_frac = np.where(
        n_expr_samples > 0,
        n_warn_fail.astype(np.float64) / np.maximum(1, n_expr_samples).astype(np.float64),
        0.0,
    )

    # 4. Condition-specific summaries & Differential JCC test
    cond_cols: Dict[str, np.ndarray] = {}
    max_cond_diff_delta_jcc = np.full(n_genes, np.nan, dtype=np.float64)
    max_cond_diff_novel_sj = np.full(n_genes, np.nan, dtype=np.float64)
    p_cond_diff = np.full(n_genes, np.nan, dtype=np.float64)
    p_novel_diff = np.full(n_genes, np.nan, dtype=np.float64)

    cond_status_per_gene: Dict[str, List[str]] = {}
    if has_multi_cond:
        cond_dj_means = []
        cond_dj_vars = []
        cond_nov_means = []
        cond_nov_reads_sums = []
        cond_depth_sums = []

        for c_name in unique_conds:
            s_idx_arr = np.array(cond_to_sidx[c_name], dtype=np.int32)
            w_c = W_mat[s_idx_arr]
            n_c = N_mat[s_idx_arr]
            nov_r_c = nov_r_mat[s_idx_arr]

            c_jcc = _wmean(j_in_mat[s_idx_arr], w_c)
            c_dj = _wmean(dj_mat[s_idx_arr], w_c)
            c_nov = _wmean(nov_f_mat[s_idx_arr], n_c + nov_r_c)
            c_nov = np.where(np.isfinite(c_nov), c_nov, 0.0)
            c_depth = np.sum(n_c, axis=0)

            # Condition Stouffer meta-q
            pv_c = np.isfinite(p_dm_mat[s_idx_arr]) & (w_c > 0)
            pc_clip = np.clip(np.where(pv_c, p_dm_mat[s_idx_arr], 0.5), 1e-15, 1.0 - 1e-15)
            zc_s = norm.ppf(1.0 - pc_clip)
            wd_c = np.sqrt(np.sum(np.where(pv_c, w_c, 0.0), axis=0))
            with np.errstate(invalid="ignore", divide="ignore"):
                zc = np.where(
                    wd_c > 0,
                    np.sum(np.where(pv_c, np.sqrt(w_c), 0.0) * zc_s, axis=0) / wd_c,
                    np.nan,
                )
            qc = benjamini_hochberg(np.where(np.isfinite(zc), norm.sf(zc), np.nan))

            cond_cols[f"jcc_{c_name}"] = c_jcc
            cond_cols[f"delta_jcc_{c_name}"] = c_dj
            cond_cols[f"q_dm_{c_name}"] = qc
            cond_cols[f"novel_sj_frac_{c_name}"] = c_nov
            cond_cols[f"uniq_junc_reads_{c_name}"] = c_depth

            # Variance of condition mean delta_jcc combining DM null variance and empirical replicate spread
            valid_dj = np.isfinite(dj_mat[s_idx_arr]) & (w_c > 0)
            w_eff = np.where(valid_dj, w_c, 0.0)
            w_sum = np.sum(w_eff, axis=0)
            th_var = np.where(
                w_sum > 0,
                np.sum((w_eff ** 2) * (null_sd_mat[s_idx_arr] ** 2), axis=0)
                / np.maximum(1e-12, w_sum ** 2),
                np.nan,
            )
            if len(s_idx_arr) >= 2:
                resid = np.where(valid_dj, dj_mat[s_idx_arr] - c_dj[None, :], 0.0)
                n_v = np.sum(valid_dj, axis=0)
                emp_var = np.where(
                    (n_v >= 2) & (w_sum > 0),
                    np.sum(w_eff * (resid ** 2), axis=0)
                    / np.maximum(1e-12, w_sum * np.maximum(1, n_v - 1)),
                    0.0,
                )
                c_var = np.maximum(th_var, emp_var)
            else:
                c_var = th_var

            cond_dj_means.append(c_dj)
            cond_dj_vars.append(c_var)
            cond_nov_means.append(c_nov)
            cond_nov_reads_sums.append(np.sum(nov_r_c, axis=0))
            cond_depth_sums.append(c_depth)

            # Per-condition pass/fail label: CLEAN_PASS requires genuinely low discrepancy
            c_st = []
            for gi in range(n_genes):
                tot_c_nov = float(nov_r_c[:, gi].sum())
                if c_depth[gi] < 15.0 and tot_c_nov < 10.0:
                    c_st.append("LOW_COV")
                elif (
                    (np.isfinite(qc[gi]) and qc[gi] < 0.05 and np.isfinite(c_dj[gi]) and c_dj[gi] > effect_gamma)
                    or (c_nov[gi] >= 0.12 and tot_c_nov >= 12.0)
                ):
                    c_st.append("FLAGGED")
                elif (not np.isfinite(c_jcc[gi]) or c_jcc[gi] <= 0.35) and c_nov[gi] < 0.08:
                    c_st.append("CLEAN_PASS")
                else:
                    c_st.append("MODERATE")
            cond_status_per_gene[c_name] = c_st

        # Compute max pairwise difference across conditions where gene has >= 20 junction reads
        n_cond = len(unique_conds)
        for gi in range(n_genes):
            best_z = 0.0
            best_z_nov = 0.0
            best_diff_dj = np.nan
            best_diff_nov = np.nan
            for a in range(n_cond):
                da = cond_depth_sums[a][gi]
                na_nov = cond_nov_reads_sums[a][gi]
                tot_a = da + na_nov
                if tot_a < 20.0:
                    continue
                for b in range(a + 1, n_cond):
                    db = cond_depth_sums[b][gi]
                    nb_nov = cond_nov_reads_sums[b][gi]
                    tot_b = db + nb_nov
                    if tot_b < 20.0:
                        continue
                    pa_n = float(cond_nov_means[a][gi])
                    pb_n = float(cond_nov_means[b][gi])
                    d_nov = abs(pa_n - pb_n)
                    if np.isnan(best_diff_nov) or d_nov > best_diff_nov:
                        best_diff_nov = d_nov
                    p_pool = (na_nov + nb_nov) / (tot_a + tot_b)
                    if 0.0 < p_pool < 1.0:
                        # Overdispersed two-proportion Z-statistic (phi_nov=2.0 conservative floor)
                        se_nov = np.sqrt(2.0 * p_pool * (1.0 - p_pool) * (1.0 / tot_a + 1.0 / tot_b))
                        zn = d_nov / max(1e-6, se_nov)
                        if zn > best_z_nov:
                            best_z_nov = zn

                    if da >= 20.0 and db >= 20.0:
                        ma = cond_dj_means[a][gi]
                        mb = cond_dj_means[b][gi]
                        if np.isfinite(ma) and np.isfinite(mb):
                            diff_val = abs(float(ma) - float(mb))
                            if np.isnan(best_diff_dj) or diff_val > best_diff_dj:
                                best_diff_dj = diff_val
                            se = np.sqrt(max(1e-6, float(cond_dj_vars[a][gi]) + float(cond_dj_vars[b][gi])))
                            zv = diff_val / se
                            if zv > best_z:
                                best_z = zv
            max_cond_diff_delta_jcc[gi] = best_diff_dj
            max_cond_diff_novel_sj[gi] = best_diff_nov
            if np.isfinite(best_diff_dj):
                p_cond_diff[gi] = 2.0 * norm.sf(best_z)
            if np.isfinite(best_diff_nov):
                p_novel_diff[gi] = 2.0 * norm.sf(best_z_nov)

    q_cond_diff = benjamini_hochberg(p_cond_diff)
    q_novel_diff = benjamini_hochberg(p_novel_diff)

    # 5. Final intelligent cohort-level classification
    n_annot_junc = np.diff(annotation.gene_junc_indptr)
    cohort_status: List[str] = []
    cohort_category: List[str] = []

    n_isoforms_arr = np.diff(annotation.gene_tx_indptr)

    def _infer_cohort_cause(gi_idx: int) -> str:
        dom = dominant_causes[gi_idx]
        if dom != "compatible":
            return dom
        reasons = []
        sj = float(systematic_jcc[gi_idx]) if np.isfinite(systematic_jcc[gi_idx]) else 0.0
        jo = float(w_jcc_opt[gi_idx]) if np.isfinite(w_jcc_opt[gi_idx]) else sj
        nf = float(w_novel_frac[gi_idx])
        if sj > effect_gamma:
            if int(n_isoforms_arr[gi_idx]) >= 2 and jo <= max(0.15, 0.45 * sj):
                reasons.append("quantifier_or_UTR_misallocation")
            else:
                reasons.append("incomplete_or_incompatible_annotation")
        if nf >= 0.10:
            reasons.append("unannotated_splicing_at_known_sites")
        return ";".join(reasons) if reasons else "cohort_pooled_incompatibility"

    for gi in range(n_genes):
        if n_annot_junc[gi] == 0 and tot_novel_reads[gi] < 15.0:
            cohort_status.append("NO_JUNCTIONS")
            cohort_category.append("single_exon_gene")
            continue
        if n_expr_samples[gi] == 0 or (tot_uniq_junc[gi] < 10.0 and tot_novel_reads[gi] < 10.0):
            cohort_status.append("LOW_COVERAGE")
            cohort_category.append("unexpressed_or_low_depth")
            continue

        c_qd = float(cohort_q_dm[gi]) if np.isfinite(cohort_q_dm[gi]) else 1.0
        sys_j = float(systematic_jcc[gi]) if np.isfinite(systematic_jcc[gi]) else 0.0
        w_dj = float(w_delta_jcc[gi]) if np.isfinite(w_delta_jcc[gi]) else 0.0
        nov_f = float(w_novel_frac[gi])
        nov_tot = float(tot_novel_reads[gi])
        pers = float(persistence_frac[gi])
        s_cons = float(sign_consistency[gi]) if np.isfinite(sign_consistency[gi]) else 1.0
        min_q_scale = float(np.nanmin(p_sc_mat[:, gi])) if np.any(np.isfinite(p_sc_mat[:, gi])) else 1.0

        # Check condition-specific asymmetry first: requires CLEAN_PASS in one condition and FLAGGED in another
        is_cond_specific = False
        if has_multi_cond:
            c_states = [cond_status_per_gene[c][gi] for c in unique_conds]
            has_pass = "CLEAN_PASS" in c_states
            has_flag = "FLAGGED" in c_states
            q_cd = float(q_cond_diff[gi]) if np.isfinite(q_cond_diff[gi]) else 1.0
            q_nd = float(q_novel_diff[gi]) if np.isfinite(q_novel_diff[gi]) else 1.0
            d_dj = float(max_cond_diff_delta_jcc[gi]) if np.isfinite(max_cond_diff_delta_jcc[gi]) else 0.0
            d_nv = float(max_cond_diff_novel_sj[gi]) if np.isfinite(max_cond_diff_novel_sj[gi]) else 0.0
            if has_pass and has_flag and ((q_cd < 0.05 and d_dj >= effect_gamma) or (q_nd < 0.05 and d_nv >= 0.10)):
                is_cond_specific = True

        hard_sys = (c_qd < 0.01 and sys_j > hard_effect_gamma and w_dj > effect_gamma) or (
            nov_f >= 0.25 and nov_tot >= 25.0
        )
        warn_sys = (c_qd < 0.05 and sys_j > effect_gamma and w_dj > 0.5 * effect_gamma) or (
            nov_f >= 0.10 and nov_tot >= 15.0
        ) or (min_q_scale < 0.001 and n_warn_fail[gi] >= max(1, int(0.5 * n_expr_samples[gi])))

        if is_cond_specific:
            cohort_status.append("CONDITION_SPECIFIC_FLAG")
            cohort_category.append(f"condition_specific:{_infer_cohort_cause(gi)}")
        elif hard_sys:
            if n_expr_samples[gi] >= 3 and pers < 0.4 and s_cons < 0.55:
                cohort_status.append("SPORADIC_WARN")
                cohort_category.append(f"sample_outlier:{_infer_cohort_cause(gi)}")
            else:
                cohort_status.append("CONSTITUTIVE_FAIL")
                cohort_category.append(_infer_cohort_cause(gi))
        elif warn_sys:
            if n_expr_samples[gi] >= 3 and pers < 0.35 and s_cons < 0.50:
                cohort_status.append("SPORADIC_WARN")
                cohort_category.append(f"sample_outlier:{_infer_cohort_cause(gi)}")
            else:
                cohort_status.append("CONSTITUTIVE_WARN")
                cohort_category.append(_infer_cohort_cause(gi))
        else:
            cohort_status.append("PASS")
            cohort_category.append("compatible")

    base_cols = {
        "gene_id": annotation.gene_ids,
        "gene_name": annotation.gene_names,
        "gene_type": annotation.gene_types,
        "chrom": annotation.gene_chroms,
        "strand": annotation.gene_strands,
        "n_isoforms": np.diff(annotation.gene_tx_indptr),
        "n_annot_junctions": n_annot_junc,
        "n_expressed_samples": n_expr_samples,
        "mean_gene_tpm": mean_tpm,
        "total_uniq_junc_reads": tot_uniq_junc,
        "weighted_jcc_classic": w_jcc_classic,
        "weighted_jcc_interval": w_jcc_interval,
        "weighted_jcc_locus": w_jcc_locus,
        "systematic_jcc": systematic_jcc,
        "sign_consistency": sign_consistency,
        "replicate_jcc": replicate_jcc,
        "excess_over_replicate_jcc": excess_over_rep,
        "weighted_delta_jcc": w_delta_jcc,
        "weighted_jcc_opt": w_jcc_opt,
        "cohort_z_dm": z_cohort,
        "cohort_p_dm": cohort_p_dm,
        "cohort_q_dm": cohort_q_dm,
        "total_novel_sj_reads": tot_novel_reads,
        "weighted_novel_sj_frac": w_novel_frac,
        "n_samples_flagged": n_warn_fail,
        "n_samples_fail": n_fail_only,
        "persistence_frac": persistence_frac,
    }
    if has_multi_cond:
        base_cols.update(cond_cols)
        base_cols["max_cond_diff_delta_jcc"] = max_cond_diff_delta_jcc
        base_cols["max_cond_diff_novel_sj"] = max_cond_diff_novel_sj
        base_cols["p_cond_diff"] = p_cond_diff
        base_cols["q_cond_diff"] = q_cond_diff
        base_cols["q_novel_diff"] = q_novel_diff

    base_cols["cohort_status"] = cohort_status
    base_cols["cohort_failure_cause"] = cohort_category

    cohort_gene_df = pd.DataFrame(base_cols)
    return CohortJCCResult(
        sample_qc_df=sample_qc_df,
        cohort_gene_df=cohort_gene_df,
        sample_results=list(sample_results),
    )
