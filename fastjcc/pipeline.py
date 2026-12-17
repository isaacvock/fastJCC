"""High-level orchestration APIs for single-sample and multi-sample cohort JCC analysis."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .annotation import ReferenceAnnotation, load_annotation
from .bias import FragmentBiasModel, fit_bias_model
from .cohort import CohortJCCResult, aggregate_cohort_results
from .io import (
    load_quantifications,
    load_star_sj,
    scan_bam_for_bias_and_sj,
)
from .predict import (
    aggregate_predicted_junction_counts,
    predict_junction_probabilities,
)
from .stats import SampleJCCResult, compute_sample_jcc_statistics


@dataclass
class SampleSpec:
    """Input specification for one sample in a cohort run."""

    sample: str
    bam: Optional[str | Path]
    quant: str | Path
    sj: Optional[str | Path] = None
    condition: str = "cohort"
    bias_model: Optional[str | Path | FragmentBiasModel] = None


def _build_active_tx_mask(
    annotation: ReferenceAnnotation,
    tx_counts: np.ndarray,
    obs_uniq_junc: np.ndarray,
) -> np.ndarray:
    """Identify all multi-exon transcripts belonging to expressed genes (count > 0 or SJ > 0)
    so both predicted junction counts and per-gene oracle JCC_opt evaluate all sibling isoforms.
    """
    n_genes = annotation.n_genes
    gene_counts = np.bincount(
        annotation.tx_gene_idx, weights=tx_counts, minlength=n_genes
    )
    gene_has_sj = np.zeros(n_genes, dtype=bool)
    for gi in range(n_genes):
        js = int(annotation.gene_junc_indptr[gi])
        je = int(annotation.gene_junc_indptr[gi + 1])
        if je > js:
            if np.any(obs_uniq_junc[annotation.gene_junc_indices[js:je]] > 0):
                gene_has_sj[gi] = True

    active_genes = (gene_counts > 0) | gene_has_sj
    return active_genes[annotation.tx_gene_idx] & (
        np.diff(annotation.tx_junc_indptr) > 0
    )


def analyze_sample(
    gtf: str | Path | ReferenceAnnotation,
    fasta: str | Path,
    bam: Optional[str | Path],
    quant: str | Path,
    sj: Optional[str | Path] = None,
    sample_name: Optional[str] = None,
    bias_model: Optional[str | Path | FragmentBiasModel] = None,
    library_type: str = "auto",
    mm_frac_threshold: float = 0.25,
    effect_gamma: float = 0.20,
    hard_effect_gamma: float = 0.40,
    min_overhang: int = 3,
    block_size: int = 4,
    max_train_genes: int = 200,
    threads: int = 4,
    seed: int = 1,
    verbose: bool = True,
) -> Tuple[SampleJCCResult, FragmentBiasModel]:
    """Run full JCC bias fitting, junction prediction, and empirical-null inference on one sample."""
    t_start = time.perf_counter()
    if sample_name is None:
        if bam is not None:
            sample_name = Path(bam).stem
        elif sj is not None:
            sample_name = Path(sj).stem
        else:
            sample_name = Path(quant).stem

    if isinstance(gtf, ReferenceAnnotation):
        ann = gtf
        if ann.seq_flat is None:
            if verbose:
                print(f"[fastJCC] Loading transcript sequences from {fasta}...", flush=True)
            ann.load_sequences(fasta)
    else:
        if verbose:
            print(f"[fastJCC] Parsing reference annotation {gtf}...", flush=True)
        t0 = time.perf_counter()
        ann = load_annotation(gtf)
        if verbose:
            print(
                f"[fastJCC] Parsed {ann.n_genes:,} genes, {ann.n_tx:,} transcripts, "
                f"{ann.n_junc:,} splice junctions ({time.perf_counter() - t0:.2f}s).",
                flush=True,
            )
            print(f"[fastJCC] Extracting spliced transcript sequences from {fasta}...", flush=True)
        t0 = time.perf_counter()
        ann.load_sequences(fasta)
        if verbose:
            print(f"[fastJCC] Loaded {len(ann.seq_flat):,} transcript bases ({time.perf_counter() - t0:.2f}s).", flush=True)

    t0 = time.perf_counter()
    q_data = load_quantifications(quant, ann)

    loaded_bias: Optional[FragmentBiasModel] = None
    if bias_model is not None:
        if isinstance(bias_model, FragmentBiasModel):
            loaded_bias = bias_model
        else:
            loaded_bias = FragmentBiasModel.load_npz(bias_model)

    if loaded_bias is not None and sj is not None:
        bias_mod = loaded_bias
        obs_sj = load_star_sj(sj, ann, strand_specific=bias_mod.strand_specific)
        if verbose:
            print(
                f"[fastJCC] [{sample_name}] Reused cached bias model ({bias_mod.library_type}) & SJ table "
                f"(matched_tx={q_data.n_matched:,}/{q_data.n_input_rows:,} [{q_data.source_format}], "
                f"{time.perf_counter() - t0:.2f}s).",
                flush=True,
            )
    else:
        if bam is None:
            raise ValueError(
                f"Sample '{sample_name}' omitted 'bam', which requires both 'bias_model' and 'sj' to be provided."
            )
        need_sj = sj is None
        bam_sum = scan_bam_for_bias_and_sj(
            bam_path=bam,
            annotation=ann,
            need_sj=need_sj,
            library_type=loaded_bias.library_type if loaded_bias is not None else library_type,
            target_well_covered_genes=max_train_genes,
            threads=threads,
            seed=seed,
        )
        if sj is not None:
            obs_sj = load_star_sj(
                sj,
                ann,
                strand_specific=(
                    loaded_bias.strand_specific
                    if loaded_bias is not None
                    else bam_sum.strand_specific
                ),
            )
        else:
            assert bam_sum.observed_sj is not None
            obs_sj = bam_sum.observed_sj

        if verbose:
            print(
                f"[fastJCC] [{sample_name}] Library={bam_sum.library_type} "
                f"(strand_conf={bam_sum.strand_confidence:.3f}), median_rlen={bam_sum.median_read_length}bp, "
                f"matched_tx={q_data.n_matched:,}/{q_data.n_input_rows:,} ({q_data.source_format}), "
                f"training_frags={len(bam_sum.frag_tx_idx):,} ({time.perf_counter() - t0:.2f}s).",
                flush=True,
            )
        if loaded_bias is not None:
            bias_mod = loaded_bias
        else:
            t_b = time.perf_counter()
            bias_mod = fit_bias_model(
                annotation=ann,
                bam_summary=bam_sum,
                max_train_genes=max_train_genes,
                seed=seed,
            )
            if verbose:
                print(
                    f"[fastJCC] [{sample_name}] Fitted bias model ({time.perf_counter() - t_b:.2f}s).",
                    flush=True,
                )

    t0 = time.perf_counter()
    active_mask = _build_active_tx_mask(ann, q_data.tx_counts, obs_sj.uniq_reads)
    tx_probs = predict_junction_probabilities(
        annotation=ann,
        bias_model=bias_mod,
        active_tx_mask=active_mask,
        min_overhang=min_overhang,
        block_size=block_size,
        threads=threads,
    )
    pred_junc = aggregate_predicted_junction_counts(
        annotation=ann,
        tx_junc_probs=tx_probs,
        tx_counts=q_data.tx_counts,
        strand_specific=bias_mod.strand_specific,
    )
    if verbose:
        print(
            f"[fastJCC] [{sample_name}] Fitted bias (flen=[{bias_mod.min_frag_len}, {bias_mod.max_frag_len}], "
            f"mean={bias_mod.mean_frag_len:.1f}bp) & predicted {int(np.sum(active_mask)):,} active multi-exon "
            f"transcripts ({time.perf_counter() - t0:.2f}s).",
            flush=True,
        )

    t0 = time.perf_counter()
    res = compute_sample_jcc_statistics(
        sample_name=sample_name,
        annotation=ann,
        quant=q_data,
        obs_sj=obs_sj,
        bias_model=bias_mod,
        tx_junc_probs=tx_probs,
        pred_junc=pred_junc,
        mm_frac_threshold=mm_frac_threshold,
        effect_gamma=effect_gamma,
        hard_effect_gamma=hard_effect_gamma,
        threads=threads,
        seed=seed,
    )
    if verbose:
        n_fail = int(np.sum(res.gene_df["status"] == "FAIL"))
        n_warn = int(np.sum(res.gene_df["status"] == "WARN"))
        print(
            f"[fastJCC] [{sample_name}] Calibrated empirical null tau0={res.tau0_hat:.1f} "
            f"(SD={res.bias_dispersion_sd:.3f} on {res.n_calibration_genes} 1-isoform genes); "
            f"WARN={n_warn}, FAIL={n_fail} ({time.perf_counter() - t0:.2f}s | total={time.perf_counter() - t_start:.2f}s).",
            flush=True,
        )
    return res, bias_mod


def analyze_cohort(
    gtf: str | Path | ReferenceAnnotation,
    fasta: str | Path,
    samples: Sequence[SampleSpec],
    library_type: str = "auto",
    mm_frac_threshold: float = 0.25,
    effect_gamma: float = 0.20,
    hard_effect_gamma: float = 0.40,
    min_overhang: int = 3,
    block_size: int = 4,
    max_train_genes: int = 200,
    threads: int = 4,
    seed: int = 1,
    verbose: bool = True,
) -> CohortJCCResult:
    """Analyze a multi-sample / multi-condition cohort sharing one in-memory reference index."""
    if len(samples) == 0:
        raise ValueError("samples must contain at least one SampleSpec.")

    t_cohort = time.perf_counter()
    if isinstance(gtf, ReferenceAnnotation):
        ann = gtf
        if ann.seq_flat is None:
            ann.load_sequences(fasta)
    else:
        if verbose:
            print(f"[fastJCC] Loading reference annotation & sequences once for {len(samples)} samples...", flush=True)
        t0 = time.perf_counter()
        ann = load_annotation(gtf)
        ann.load_sequences(fasta)
        if verbose:
            print(
                f"[fastJCC] Indexed {ann.n_genes:,} genes, {ann.n_tx:,} transcripts, "
                f"{ann.n_junc:,} junctions ({time.perf_counter() - t0:.2f}s).",
                flush=True,
            )

    sample_results: List[SampleJCCResult] = []
    bias_models: List[FragmentBiasModel] = []
    conditions: List[str] = []
    for idx, spec in enumerate(samples):
        res, b_mod = analyze_sample(
            gtf=ann,
            fasta=fasta,
            bam=spec.bam,
            quant=spec.quant,
            sj=spec.sj,
            sample_name=spec.sample,
            bias_model=spec.bias_model,
            library_type=library_type,
            mm_frac_threshold=mm_frac_threshold,
            effect_gamma=effect_gamma,
            hard_effect_gamma=hard_effect_gamma,
            min_overhang=min_overhang,
            block_size=block_size,
            max_train_genes=max_train_genes,
            threads=threads,
            seed=seed + idx,
            verbose=verbose,
        )
        sample_results.append(res)
        bias_models.append(b_mod)
        conditions.append(spec.condition)

    t0 = time.perf_counter()
    cohort_res = aggregate_cohort_results(
        annotation=ann,
        sample_results=sample_results,
        conditions=conditions,
        effect_gamma=effect_gamma,
        hard_effect_gamma=hard_effect_gamma,
    )
    cohort_res.bias_models = bias_models
    if verbose:
        counts = cohort_res.cohort_gene_df["cohort_status"].value_counts().to_dict()
        print(
            f"[fastJCC] Cohort aggregation complete ({time.perf_counter() - t0:.2f}s | "
            f"total={time.perf_counter() - t_cohort:.2f}s): {counts}",
            flush=True,
        )
    return cohort_res
