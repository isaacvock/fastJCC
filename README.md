# fastJCC

**fastJCC** is a high-performance, strand-aware, and statistically calibrated Python + Numba implementation of the **Junction Coverage Compatibility (JCC)** framework (inspired by Soneson et al., *Life Science Alliance* 2019 and Love et al., *Nature Biotechnology* 2016).

## Key Features

- **Orders-of-magnitude faster**:
  - Eliminates redundant per-transcript BAM fetches during prediction, Bioconductor `BSgenome` package dependencies, and per-run SQLite `TxDb` builds.
  - Supports both coordinate-sorted/indexed BAMs (`.bam` + `.bai`) and unsorted/unindexed STAR BAMs out of the box.
  - Factors 5'/3' Variable-Length Markov Model (VLMM) priming bias into $O(L)$ 2-bit rolling integer lookups, $O(L)$ GC prefix sums, orthonormalized natural cubic splines, and parallel Numba weighted-centroid block quadrature.
- **Biophysically exact**:
  - Auto-detects library strandedness (`ISR`, `ISF`, `IU`, `SR`, `SF`, `U`) and models empirical mate read-length survival distributions $G_R(r)$ (supporting adapter-trimmed variable read lengths).
  - Models sequenced mate overhangs and overlapping-mate deduplication matching STAR `SJ.out.tab` rather than counting unsequenced inner mate gaps.
  - Rescues non-canonical annotated introns (`strand = 0` in `SJ.out.tab`) and handles short transcripts cleanly without `L < maxsize` uniform-fallback explosions.
- **Multimapper robustness & novel splice-site leakage**:
  - Reports both classic $g(\omega_j)$ JCC (`jcc_classic`) and interval-censored multimapper JCC (`jcc_interval` over $[R_j, R_j + M_j]$), plus unannotated splice-site leakage (`novel_sj_reads`, `novel_sj_frac`, `jcc_locus`).
- **Calibrated empirical-null statistics & root-cause attribution**:
  - Fits an internal empirical-null Dirichlet-Multinomial precision $\hat{\tau}_0$ via trimmed MLE on held-out single-isoform multi-exon genes to produce depth- and exon-count-calibrated $p$/$q$-values (`p_dm`, `q_dm`), shot-noise-debiased excess JCC (`delta_jcc`), and 95% posterior lower credible bounds (`jcc_lcb`).
  - Solves the convex simplex oracle $JCC_i^{\text{opt}}$ per gene to separate **UTR/quantifier misallocation** (`jcc` high, `jcc_opt` low) from **incomplete/incompatible reference splice graphs** (both high), alongside junction-level Beta-Binomial Z-residuals ($z_{i,j}$) and $\beta = 0$ spliced-count ratio tests (`q_scale`) covering single-junction genes.
  - Multi-sample & multi-condition cohort mode (`fastjcc cohort`) aggregates directional junction discrepancies across replicates (`systematic_jcc`, `sign_consistency`), compares against between-replicate empirical junction variability (`replicate_jcc`), and detects condition-specific annotation failures (`CONDITION_SPECIFIC_FLAG`).

## Installation

```bash
pip install -e .
```

## CLI Usage

### 1. Single Sample (`fastjcc run`)

```bash
fastjcc run \
  --gtf gencode.v50.primary_strict.gtf \
  --fasta GRCh38.no_alt.fa \
  --bam sample1.bam \
  --sj sample1-SJ.out.tab \
  --quant sample1.isoforms.results \
  --sample sample1 \
  --threads 8 \
  --plot \
  -o results/sample1
```

*(If `--sj` is omitted, splice-junction counts are extracted directly from `--bam`.)*

### 2. Multi-Sample / Multi-Condition Cohort (`fastjcc cohort`)

Create a TSV/CSV manifest with columns `sample`, `bam`, `quant`, and optional `sj` and `condition`:

```tsv
sample	condition	bam	sj	quant
SRR33475864	cond1	align/SRR33475864.bam	align/SRR33475864-SJ.out.tab	rsem/SRR33475864.isoforms.results
SRR33475863	cond1	align/SRR33475863.bam	align/SRR33475863-SJ.out.tab	rsem/SRR33475863.isoforms.results
SRR33475855	cond2	align/SRR33475855.bam	align/SRR33475855-SJ.out.tab	rsem/SRR33475855.isoforms.results
```

Then run:

```bash
fastjcc cohort \
  --gtf gencode.v50.primary_strict.gtf \
  --fasta GRCh38.no_alt.fa \
  --manifest manifest.tsv \
  --threads 8 \
  --write-per-sample \
  --plot \
  -o results/cohort_jcc
```

## Recommended Decision Tiers

- **`PASS` / `PASS_1JUNC`**: `q_dm >= 0.05` or `jcc_lcb <= 0.20` (and `novel_sj_frac < 0.10`, `q_scale >= 0.01`). Compatible within baseline bias-model + sampling variability.
- **`WARN`**: `q_dm < 0.05` and `jcc_lcb > 0.20` (or `10% <= novel_sj_frac < 25%`). Statistically significant moderate discrepancy ($\ge 10\%$ excess junction flux misallocated).
- **`FAIL`**: `q_dm < 0.01` and `jcc_lcb > 0.40` (or `novel_sj_frac >= 0.25`, or `q_scale < 0.001` with $>3\times$ spliced-count deficit). High-confidence locus incompatibility; inspect `failure_cause` (`quantifier_or_UTR_misallocation`, `incomplete_or_incompatible_annotation`, `unannotated_splicing_at_known_sites`, or `spliced_read_deficit_or_intronic_pileup`).
