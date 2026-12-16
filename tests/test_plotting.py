"""Tests for diagnostic overview plotting functions."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from fastjcc.annotation import load_annotation
from fastjcc.bias import FragmentBiasModel, SPLINE_GRID_SIZE
from fastjcc.cohort import aggregate_cohort_results
from fastjcc.io import ObservedJunctionData, QuantificationData
from fastjcc.plot import plot_cohort_overview, plot_sample_overview
from fastjcc.predict import (
    aggregate_predicted_junction_counts,
    predict_junction_probabilities,
)
from fastjcc.stats import compute_sample_jcc_statistics
from .test_fastjcc import _create_synthetic_genome_and_gtf


def test_sample_and_cohort_plots(tmp_path: Path):
    fa_path, gtf_path, _ = _create_synthetic_genome_and_gtf(tmp_path)
    ann = load_annotation(gtf_path)
    ann.load_sequences(fa_path)

    r_surv = np.ones(102, dtype=np.float64)
    r_surv[101] = 0.0
    dens = np.ones(51, dtype=np.float64) / 51.0
    bias = FragmentBiasModel(
        library_type="ISF",
        is_paired=True,
        strand_specific=True,
        min_frag_len=150,
        max_frag_len=200,
        mean_frag_len=175.0,
        log_fraglen_prob=np.log(dens),
        read1_survival=r_surv,
        read2_survival=r_surv,
        vlmm_fivep_logratio=np.zeros((21, 3, 64)),
        vlmm_threep_logratio=np.zeros((21, 3, 64)),
        gc_spline_grid=np.zeros(SPLINE_GRID_SIZE),
        relpos_spline_grid=np.zeros(SPLINE_GRID_SIZE),
        spline_coefs=np.zeros(8),
        train_tx_indices=np.array([0, 1], dtype=np.int32),
        n_train_fragments=500,
    )
    tx_probs = predict_junction_probabilities(ann, bias, block_size=4, threads=1)
    tx_counts = np.full(ann.n_tx, 150.0, dtype=np.float64)
    pred_j = aggregate_predicted_junction_counts(ann, tx_probs, tx_counts, strand_specific=True)

    rng = np.random.default_rng(77)
    results = []
    for s_i, cond in enumerate(["C1", "C2"]):
        obs_u = rng.poisson(np.maximum(1.0, pred_j)).astype(np.float64)
        obs_sj = ObservedJunctionData(
            uniq_reads=obs_u,
            mm_reads=np.zeros_like(obs_u),
            gene_novel_uniq=np.zeros(ann.n_genes),
            gene_novel_mm=np.zeros(ann.n_genes),
            gene_novel_count=np.zeros(ann.n_genes, dtype=np.int32),
        )
        q_data = QuantificationData(
            tx_counts=tx_counts,
            tx_tpm=tx_counts * 10.0,
            n_matched=ann.n_tx,
            n_input_rows=ann.n_tx,
            source_format="RSEM",
        )
        res = compute_sample_jcc_statistics(
            sample_name=f"S{s_i}",
            annotation=ann,
            quant=q_data,
            obs_sj=obs_sj,
            bias_model=bias,
            tx_junc_probs=tx_probs,
            pred_junc=pred_j,
            threads=1,
            seed=s_i + 1,
        )
        results.append(res)

    s_png = plot_sample_overview(results[0], tmp_path / "sample.png")
    assert s_png.exists() and s_png.stat().st_size > 5000

    coh = aggregate_cohort_results(ann, results, conditions=["C1", "C2"])
    c_png = plot_cohort_overview(coh, tmp_path / "cohort.png")
    assert c_png.exists() and c_png.stat().st_size > 5000
