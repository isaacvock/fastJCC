"""Diagnostic visualization utilities for single-sample and cohort JCC analyses."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .cohort import CohortJCCResult
from .stats import SampleJCCResult


def plot_sample_overview(
    result: SampleJCCResult,
    out_path: str | Path,
    dpi: int = 180,
) -> Path:
    """Generate a 4-panel sample QC & statistical attribution summary figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr

    out_path = Path(out_path)
    gdf = result.gene_df
    jdf = result.junction_df

    fig, axes = plt.subplots(2, 2, figsize=(13, 10.5))
    fig.suptitle(
        f"fastJCC Sample Diagnostics: {result.sample_name} "
        f"(lib={result.library_type}, $\\hat{{\\tau}}_0$={result.tau0_hat:.1f}, "
        f"$\\hat{{\\sigma}}_{{\\mathrm{{bias}}}}$={result.bias_dispersion_sd:.3f})",
        fontsize=13,
        fontweight="bold",
    )

    # Panel A: Observed vs Scaled Predicted Junction Coverage (sqrt-scale, matching Soneson Fig 2A)
    ax = axes[0, 0]
    j_sub = jdf[(jdf["uniq_reads"] > 0) | (jdf["scaled_cov_interval"] > 0)].copy()
    if len(j_sub) > 0:
        x_sq = np.sqrt(j_sub["uniq_reads"].to_numpy())
        y_sq = np.sqrt(j_sub["scaled_cov_interval"].to_numpy())
        low_map = j_sub["frac_unique"].to_numpy() < 0.75
        ax.scatter(
            x_sq[~low_map],
            y_sq[~low_map],
            s=5,
            alpha=0.25,
            color="#1f2937",
            label="Unique >= 75%",
            rasterized=True,
        )
        if np.any(low_map):
            ax.scatter(
                x_sq[low_map],
                y_sq[low_map],
                s=7,
                alpha=0.5,
                color="#dc2626",
                label="Unique < 75%",
                rasterized=True,
            )
        lim = float(max(np.max(x_sq), np.max(y_sq), 1.0)) * 1.03
        ax.plot([0, lim], [0, lim], color="#2563eb", lw=1.2, ls="--")
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)

        hi_m = ~low_map
        if np.sum(hi_m) >= 5:
            pear = float(np.corrcoef(j_sub["uniq_reads"][hi_m], j_sub["scaled_cov_interval"][hi_m])[0, 1])
            spear = float(spearmanr(j_sub["uniq_reads"][hi_m], j_sub["scaled_cov_interval"][hi_m]).statistic)
            ax.text(
                0.04,
                0.93,
                f"Pearson r = {pear:.3f}\nSpearman $\\rho$ = {spear:.3f}",
                transform=ax.transAxes,
                va="top",
                fontsize=9.5,
                bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#cbd5e1", "alpha": 0.9},
            )
        ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    ax.set_xlabel("$\\sqrt{\\mathrm{Observed\\ unique\\ junction\\ reads}}$")
    ax.set_ylabel("$\\sqrt{\\mathrm{Scaled\\ predicted\\ junction\\ coverage}}$")
    ax.set_title("A. Junction-Level Concordance")

    # Panel B: JCC vs Junction Depth with Empirical-Null Decision Regimes
    ax = axes[0, 1]
    g_eval = gdf[(gdf["df_jcc"] >= 1) & (gdf["uniq_junc_reads"] >= 1) & gdf["jcc_interval"].notna()]
    colors_st = {"PASS": "#64748b", "WARN": "#f59e0b", "FAIL": "#dc2626"}
    for st_label, alpha_v, sz in [("PASS", 0.25, 8), ("WARN", 0.65, 13), ("FAIL", 0.80, 16)]:
        sub = g_eval[g_eval["status"] == st_label]
        if len(sub) > 0:
            ax.scatter(
                np.log10(sub["uniq_junc_reads"] + 1.0),
                sub["jcc_interval"],
                s=sz,
                alpha=alpha_v,
                color=colors_st[st_label],
                label=f"{st_label} (n={len(sub):,})",
                rasterized=True,
            )
    ax.axhline(0.20, color="#f59e0b", ls=":", lw=1.0)
    ax.axhline(0.40, color="#dc2626", ls="--", lw=1.0)
    ax.set_xlabel("$\\log_{10}(\\mathrm{Unique\\ junction\\ reads} + 1)$")
    ax.set_ylabel("Interval JCC score")
    ax.set_ylim(-0.03, 2.05)
    ax.set_title("B. Depth-Calibrated Statistical Filtering")
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)

    # Panel C: Quantifier Misallocation vs Structural Annotation Failure (JCC vs JCC_opt)
    ax = axes[1, 0]
    g_multi = gdf[
        (gdf["n_isoforms"] >= 2)
        & (gdf["df_jcc"] >= 1)
        & (gdf["uniq_junc_reads"] >= 25)
        & gdf["jcc_interval"].notna()
        & gdf["jcc_opt"].notna()
    ]
    if len(g_multi) > 0:
        for st_label, col, al in [("PASS", "#94a3b8", 0.25), ("WARN", "#f59e0b", 0.65), ("FAIL", "#dc2626", 0.80)]:
            sub = g_multi[g_multi["status"] == st_label]
            if len(sub) > 0:
                ax.scatter(
                    sub["jcc_interval"],
                    sub["jcc_opt"],
                    s=14,
                    alpha=al,
                    color=col,
                    label=st_label,
                    rasterized=True,
                )
        ax.plot([0, 2], [0, 2], color="#334155", ls="--", lw=1.0)
        ax.text(
            0.97,
            0.06,
            "UTR / Quantifier Misallocation\n($JCC$ high, $JCC_{\\mathrm{opt}}$ low)",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.5,
            color="#1e40af",
            bbox={"boxstyle": "round,pad=0.25", "fc": "#eff6ff", "ec": "#93c5fd"},
        )
        ax.text(
            0.05,
            0.93,
            "Structural Annotation Failure\n($JCC_{\\mathrm{opt}} \\approx JCC$ high)",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.5,
            color="#991b1b",
            bbox={"boxstyle": "round,pad=0.25", "fc": "#fef2f2", "ec": "#fca5a5"},
        )
    ax.set_xlim(-0.03, 2.05)
    ax.set_ylim(-0.03, 2.05)
    ax.set_xlabel("Observed JCC ($\\mathrm{jcc\\_interval}$)")
    ax.set_ylabel("Oracle Best-Mixture JCC ($JCC^{\\mathrm{opt}}$)")
    ax.set_title("C. Root-Cause Attribution (Multi-Isoform Genes $\\geq 25$ SJ Reads)")

    # Panel D: Failure-cause counts among WARN / FAIL genes
    ax = axes[1, 1]
    flagged = gdf[gdf["status"].isin(["WARN", "FAIL"])]
    cause_counts: dict[str, int] = {}
    for c_str in flagged["failure_cause"]:
        for part in str(c_str).split(";"):
            if part and part != "compatible":
                cause_counts[part] = cause_counts.get(part, 0) + 1
    if cause_counts:
        items = sorted(cause_counts.items(), key=lambda kv: kv[1])
        labels = [k.replace("_", " ") for k, _ in items]
        vals = [v for _, v in items]
        bars = ax.barh(labels, vals, color="#2563eb", alpha=0.85)
        ax.bar_label(bars, padding=4, fontsize=9)
        ax.set_xlim(0, max(vals) * 1.18)
    else:
        ax.text(0.5, 0.5, "No flagged genes", ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel("Number of WARN / FAIL genes")
    ax.set_title("D. Flagged Locus Root-Cause Breakdown")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path


def plot_cohort_overview(
    cohort: CohortJCCResult,
    out_path: str | Path,
    dpi: int = 180,
) -> Path:
    """Generate a 4-panel cohort stability, attribution, and condition-differential figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    cdf = cohort.cohort_gene_df
    qdf = cohort.sample_qc_df

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5))
    fig.suptitle(
        f"fastJCC Cohort Diagnostics ({len(qdf)} Samples across {qdf['condition'].nunique()} Condition(s))",
        fontsize=13,
        fontweight="bold",
    )

    # Panel A: Per-sample empirical null precision tau_0 & flagged gene rate
    ax = axes[0, 0]
    x_pos = np.arange(len(qdf))
    cond_names = qdf["condition"].tolist()
    uniq_c = list(dict.fromkeys(cond_names))
    palette = ["#2563eb", "#dc2626", "#059669", "#7c3aed", "#d97706"]
    c_map = {c: palette[i % len(palette)] for i, c in enumerate(uniq_c)}
    bar_cols = [c_map[c] for c in cond_names]
    bars = ax.bar(x_pos, qdf["tau0_hat"], color=bar_cols, alpha=0.85)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(
        [f"{s}\n({c})" for s, c in zip(qdf["sample"], qdf["condition"])],
        rotation=25,
        ha="right",
        fontsize=8.5,
    )
    ax.bar_label(bars, fmt="%.0f", padding=3, fontsize=8.5)
    ax.set_ylabel("Empirical-null precision $\\hat{\\tau}_0$ (higher = tighter fit)")
    ax.set_title("A. Sample Coverage-Bias Model Fidelity ($\\hat{\\tau}_0$)")

    # Panel B: Systematic JCC vs Between-Replicate Empirical JCC
    ax = axes[0, 1]
    sub_rep = cdf[
        (cdf["total_uniq_junc_reads"] >= 50)
        & cdf["systematic_jcc"].notna()
        & cdf["replicate_jcc"].notna()
    ]
    st_colors = {
        "PASS": ("#94a3b8", 0.25, 8),
        "SPORADIC_WARN": ("#a855f7", 0.65, 14),
        "CONSTITUTIVE_WARN": ("#f59e0b", 0.70, 14),
        "CONDITION_SPECIFIC_FLAG": ("#2563eb", 0.85, 18),
        "CONSTITUTIVE_FAIL": ("#dc2626", 0.85, 18),
    }
    for st_name, (col, al, sz) in st_colors.items():
        part = sub_rep[sub_rep["cohort_status"] == st_name]
        if len(part) > 0:
            ax.scatter(
                part["replicate_jcc"],
                part["systematic_jcc"],
                s=sz,
                alpha=al,
                color=col,
                label=f"{st_name} ({len(part):,})",
                rasterized=True,
            )
    ax.plot([0, 1.5], [0, 1.5], color="#334155", ls="--", lw=1.0)
    ax.set_xlim(-0.02, 1.55)
    ax.set_ylim(-0.03, 2.05)
    ax.set_xlabel("Between-replicate empirical JCC (technical + bio spread)")
    ax.set_ylabel("Cohort systematic JCC ($\\|\\bar{\\delta}_i\\|_1$)")
    ax.set_title("B. Model Discrepancy vs. Replicate Reproducibility")
    if len(sub_rep) > 0:
        ax.legend(loc="upper right", fontsize=8, frameon=True)

    # Panel C: Condition comparison (if >= 2 conditions) or Sign-Consistency vs Systematic JCC
    ax = axes[1, 0]
    if len(uniq_c) >= 2:
        c0, c1 = uniq_c[0], uniq_c[1]
        col0 = f"delta_jcc_{c0}"
        col1 = f"delta_jcc_{c1}"
        d0 = f"uniq_junc_reads_{c0}"
        d1 = f"uniq_junc_reads_{c1}"
        sub_c = cdf[
            (cdf[d0] >= 25) & (cdf[d1] >= 25) & cdf[col0].notna() & cdf[col1].notna()
        ]
        for st_name, (col, al, sz) in st_colors.items():
            part = sub_c[sub_c["cohort_status"] == st_name]
            if len(part) > 0:
                ax.scatter(
                    part[col0],
                    part[col1],
                    s=sz,
                    alpha=al,
                    color=col,
                    label=st_name,
                    rasterized=True,
                )
        ax.plot([0, 2], [0, 2], color="#334155", ls="--", lw=1.0)
        ax.set_xlim(-0.03, 2.0)
        ax.set_ylim(-0.03, 2.0)
        ax.set_xlabel(f"Excess JCC ($\\Delta JCC$) in {c0}")
        ax.set_ylabel(f"Excess JCC ($\\Delta JCC$) in {c1}")
        ax.set_title(f"C. Condition-Specific JCC Comparison ({c0} vs. {c1})")
    else:
        sub_sc = cdf[(cdf["total_uniq_junc_reads"] >= 50) & cdf["sign_consistency"].notna()]
        ax.scatter(
            sub_sc["sign_consistency"],
            sub_sc["systematic_jcc"],
            s=10,
            alpha=0.35,
            color="#2563eb",
            rasterized=True,
        )
        ax.set_xlabel("Junction residual sign consistency across samples")
        ax.set_ylabel("Systematic JCC")
        ax.set_title("C. Replicate Directional Consistency")

    # Panel D: Cohort classification & root-cause summary
    ax = axes[1, 1]
    flagged_c = cdf[
        cdf["cohort_status"].isin(
            ["CONSTITUTIVE_FAIL", "CONSTITUTIVE_WARN", "CONDITION_SPECIFIC_FLAG", "SPORADIC_WARN"]
        )
    ]
    st_counts = flagged_c["cohort_status"].value_counts()
    if len(st_counts) > 0:
        labels = list(st_counts.index)[::-1]
        vals = [int(st_counts[k]) for k in labels]
        bcols = [st_colors.get(k, ("#2563eb", 0.8, 10))[0] for k in labels]
        bars = ax.barh(labels, vals, color=bcols, alpha=0.85)
        ax.bar_label(bars, padding=4, fontsize=9)
        ax.set_xlim(0, max(vals) * 1.2)
    else:
        ax.text(0.5, 0.5, "No flagged cohort genes", ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel("Number of genes")
    ax.set_title("D. Cohort Locus Status Breakdown")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path
