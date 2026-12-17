"""Command-line interface for fastJCC (single-sample `run` and multi-sample `cohort`)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List

import pandas as pd

from . import __version__
from .pipeline import SampleSpec, analyze_cohort, analyze_sample


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--gtf", required=True, help="Path to reference GTF (.gtf or .gtf.gz).")
    parser.add_argument("--fasta", required=True, help="Path to reference genome FASTA (.fa).")
    parser.add_argument(
        "-o", "--outdir", required=True, help="Output directory for TSV diagnostic tables."
    )
    parser.add_argument(
        "--library-type",
        default="auto",
        choices=["auto", "ISF", "ISR", "IU", "SF", "SR", "U"],
        help="RNA-seq strandedness / pairing format (default: auto-detected from BAM).",
    )
    parser.add_argument(
        "--mm-frac-threshold",
        type=float,
        default=0.25,
        help="Max multimapper fraction for classic g(omega) step weight (default: 0.25 -> omega >= 0.75).",
    )
    parser.add_argument(
        "--effect-gamma",
        type=float,
        default=0.20,
        help="Minimum true population JCC* threshold for WARN flagging (default: 0.20).",
    )
    parser.add_argument(
        "--hard-effect-gamma",
        type=float,
        default=0.40,
        help="Minimum true population JCC* threshold for FAIL hard filtering (default: 0.40).",
    )
    parser.add_argument(
        "--min-overhang",
        type=int,
        default=3,
        help="Minimum annotated splice overhang in bp matching aligner (default: 3).",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=4,
        help="Partition-function block quadrature size in bp (1 for exact 1-bp, default: 4).",
    )
    parser.add_argument(
        "--max-train-genes",
        type=int,
        default=200,
        help="Maximum single-isoform training genes used for bias fitting (default: 200).",
    )
    parser.add_argument(
        "-t", "--threads", type=int, default=4, help="Number of CPU threads (default: 4)."
    )
    parser.add_argument("--seed", type=int, default=1, help="Random seed (default: 1).")
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Save 4-panel diagnostic overview PNG figure(s) to --outdir.",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress progress messages.")


def _parse_manifest(manifest_path: str | Path) -> List[SampleSpec]:
    p = Path(manifest_path)
    sep = "," if p.suffix.lower() == ".csv" else "\t"
    df = pd.read_csv(p, sep=sep)
    required = {"sample", "quant"}
    if not required.issubset(set(df.columns)):
        raise ValueError(
            f"Cohort manifest {p} must contain columns {sorted(required)}; got {list(df.columns)}."
        )
    has_bam = "bam" in df.columns
    has_sj = "sj" in df.columns
    has_cond = "condition" in df.columns
    has_bias = "bias_model" in df.columns
    specs: List[SampleSpec] = []
    for _, row in df.iterrows():
        bam_val = None
        if has_bam and pd.notna(row["bam"]) and str(row["bam"]).strip() != "":
            bam_val = str(row["bam"]).strip()
        sj_val = None
        if has_sj and pd.notna(row["sj"]) and str(row["sj"]).strip() != "":
            sj_val = str(row["sj"]).strip()
        bias_val = None
        if has_bias and pd.notna(row["bias_model"]) and str(row["bias_model"]).strip() != "":
            bias_val = str(row["bias_model"]).strip()
        cond_val = (
            str(row["condition"]).strip()
            if (has_cond and pd.notna(row["condition"]) and str(row["condition"]).strip() != "")
            else "cohort"
        )
        specs.append(
            SampleSpec(
                sample=str(row["sample"]).strip(),
                bam=bam_val,
                quant=str(row["quant"]).strip(),
                sj=sj_val,
                condition=cond_val,
                bias_model=bias_val,
            )
        )
    return specs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fastjcc",
        description="Fast, strand-aware, statistically calibrated Junction Coverage Compatibility (JCC) analysis.",
    )
    parser.add_argument("--version", action="version", version=f"fastjcc {__version__}")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    # Single-sample subcommand
    p_run = sub.add_parser("run", help="Analyze a single RNA-seq sample.")
    _add_common_args(p_run)
    p_run.add_argument(
        "--bam",
        default=None,
        help="Path to genome-aligned BAM file (optional when both --load-bias and --sj are provided).",
    )
    p_run.add_argument(
        "--quant",
        required=True,
        help="Path to transcript abundance file (RSEM, Salmon, kallisto, StringTie, or TSV).",
    )
    p_run.add_argument(
        "--sj",
        default=None,
        help="Optional path to STAR SJ.out.tab or 6-col SJ TSV (extracted from BAM if omitted).",
    )
    p_run.add_argument("--sample", default=None, help="Sample name (default: BAM/quant stem).")
    p_run.add_argument(
        "--load-bias",
        default=None,
        help="Optional path to pre-fitted <sample>.bias_model.npz to skip BAM bias fitting.",
    )
    p_run.add_argument(
        "--save-bias",
        action="store_true",
        help="Save fitted fragment bias model parameters as <sample>.bias_model.npz.",
    )

    # Multi-sample cohort subcommand
    p_coh = sub.add_parser(
        "cohort",
        help="Analyze a multi-sample / multi-condition cohort from a sample manifest TSV/CSV.",
    )
    _add_common_args(p_coh)
    p_coh.add_argument(
        "--manifest",
        required=True,
        help="TSV/CSV manifest with columns: sample, quant, and bam (or sj + bias_model), plus optional condition.",
    )
    p_coh.add_argument(
        "--write-per-sample",
        action="store_true",
        help="Also write individual per-sample gene and junction TSVs into <outdir>/samples/.",
    )
    p_coh.add_argument(
        "--save-bias-dir",
        default=None,
        help="Optional directory to write per-sample <sample>.bias_model.npz files.",
    )

    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    verbose = not args.quiet

    if args.subcommand == "run":
        res, bias_mod = analyze_sample(
            gtf=args.gtf,
            fasta=args.fasta,
            bam=args.bam,
            quant=args.quant,
            sj=args.sj,
            sample_name=args.sample,
            bias_model=args.load_bias,
            library_type=args.library_type,
            mm_frac_threshold=args.mm_frac_threshold,
            effect_gamma=args.effect_gamma,
            hard_effect_gamma=args.hard_effect_gamma,
            min_overhang=args.min_overhang,
            block_size=args.block_size,
            max_train_genes=args.max_train_genes,
            threads=args.threads,
            seed=args.seed,
            verbose=verbose,
        )
        prefix = res.sample_name
        gene_out = outdir / f"{prefix}.gene_jcc.tsv"
        junc_out = outdir / f"{prefix}.junction_jcc.tsv"
        qc_out = outdir / f"{prefix}.sample_qc.tsv"

        res.gene_df.to_csv(gene_out, sep="\t", index=False, float_format="%.6g")
        res.junction_df.to_csv(junc_out, sep="\t", index=False, float_format="%.6g")
        pd.DataFrame(
            [
                {
                    "sample": res.sample_name,
                    "library_type": res.library_type,
                    "min_frag_len": bias_mod.min_frag_len,
                    "max_frag_len": bias_mod.max_frag_len,
                    "mean_frag_len": bias_mod.mean_frag_len,
                    "n_train_genes": len(bias_mod.train_tx_indices),
                    "n_train_fragments": bias_mod.n_train_fragments,
                    "tau0_hat": res.tau0_hat,
                    "bias_dispersion_sd": res.bias_dispersion_sd,
                    "n_calibration_genes": res.n_calibration_genes,
                    "scale_log_median": res.scale_log_median,
                    "scale_log_sd": res.scale_log_sd,
                }
            ]
        ).to_csv(qc_out, sep="\t", index=False, float_format="%.6g")

        if args.save_bias:
            bias_mod.save_npz(outdir / f"{prefix}.bias_model.npz")
        if args.plot:
            from .plot import plot_sample_overview

            plot_sample_overview(res, outdir / f"{prefix}.diagnostics.png")
        if verbose:
            print(f"[fastJCC] Wrote {gene_out}, {junc_out}, and {qc_out}.", flush=True)
        return 0

    if args.subcommand == "cohort":
        specs = _parse_manifest(args.manifest)
        cohort_res = analyze_cohort(
            gtf=args.gtf,
            fasta=args.fasta,
            samples=specs,
            library_type=args.library_type,
            mm_frac_threshold=args.mm_frac_threshold,
            effect_gamma=args.effect_gamma,
            hard_effect_gamma=args.hard_effect_gamma,
            min_overhang=args.min_overhang,
            block_size=args.block_size,
            max_train_genes=args.max_train_genes,
            threads=args.threads,
            seed=args.seed,
            verbose=verbose,
        )
        coh_gene_out = outdir / "cohort.gene_jcc.tsv"
        coh_qc_out = outdir / "cohort.sample_qc.tsv"
        cohort_res.cohort_gene_df.to_csv(coh_gene_out, sep="\t", index=False, float_format="%.6g")
        cohort_res.sample_qc_df.to_csv(coh_qc_out, sep="\t", index=False, float_format="%.6g")

        if args.save_bias_dir:
            b_dir = Path(args.save_bias_dir)
            b_dir.mkdir(parents=True, exist_ok=True)
            for s_res, b_mod in zip(
                cohort_res.sample_results, getattr(cohort_res, "bias_models", [])
            ):
                b_mod.save_npz(b_dir / f"{s_res.sample_name}.bias_model.npz")

        if args.write_per_sample:
            s_dir = outdir / "samples"
            s_dir.mkdir(parents=True, exist_ok=True)
            for s_res in cohort_res.sample_results:
                s_res.gene_df.to_csv(
                    s_dir / f"{s_res.sample_name}.gene_jcc.tsv",
                    sep="\t",
                    index=False,
                    float_format="%.6g",
                )
                s_res.junction_df.to_csv(
                    s_dir / f"{s_res.sample_name}.junction_jcc.tsv",
                    sep="\t",
                    index=False,
                    float_format="%.6g",
                )
        if args.plot:
            from .plot import plot_cohort_overview, plot_sample_overview

            plot_cohort_overview(cohort_res, outdir / "cohort.diagnostics.png")
            if args.write_per_sample:
                s_dir = outdir / "samples"
                s_dir.mkdir(parents=True, exist_ok=True)
                for s_res in cohort_res.sample_results:
                    plot_sample_overview(
                        s_res, s_dir / f"{s_res.sample_name}.diagnostics.png"
                    )
        if verbose:
            print(f"[fastJCC] Wrote {coh_gene_out} and {coh_qc_out}.", flush=True)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
