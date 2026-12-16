# fastJCC

**fastJCC** is a high-performance, strand-aware, and statistically calibrated Python + Numba implementation of the **Junction Coverage Compatibility (JCC)** framework (inspired by Soneson et al., *Life Science Alliance* 2019 and Love et al., *Nature Biotechnology* 2016).

## Key Improvements Over `jcc` + `alpine`

- **Orders-of-magnitude faster (~5–15s per human sample vs. days)**:
  - Eliminates redundant per-transcript BAM fetches during prediction, Bioconductor `BSgenome` requirements, and per-run SQLite `TxDb` builds.
  - Supports both coordinate-sorted/indexed BAMs (`.bam` + `.bai`) and unsorted/unindexed STAR BAMs out of the box.
  - Factors 5'/3' Variable-Length Markov Model (VLMM) priming bias to $O(L)$ 2-bit rolling integer lookups, $O(L)$ GC prefix sums, pre-tabulated natural cubic splines, exact 1-bp sequenced-mate overhang integration around splice junctions, and parallel Numba block-quadrature partition functions.
- **Biophysically exact**:
  - Auto-detects library strandedness (`ISR`, `ISF`, `IU`, `SR`, `SF`, `U`) and handles variable/trimmed read-length distributions via empirical mate survival functions $G_R(r)$.
  - Models sequenced mate overhangs and overlapping-mate deduplication matching STAR `SJ.out.tab` rather than counting unsequenced inner mate gaps.
  - Handles short transcripts seamlessly without `L < maxsize` uniform-fallback errors.
- **Rich metrics & multimapper robustness**:
  - Reports both classic $g(\omega_j)$ JCC (`jcc_classic`) and interval-censored multimapper JCC (`jcc_interval` over $[R_j, R_j + M_j]$), plus unannotated splice-site leakage (`novel_sj_frac`, `jcc_locus`).
- **Calibrated statistical inference & root-cause attribution**:
  - Fits an internal empirical-null Dirichlet-Multinomial precision $\hat{\tau}_0$ on held-out single-isoform multi-exon genes to produce depth- and exon-count-calibrated $p$/$q$-values (`p_dm`, `q_dm`), shot-noise-debiased excess JCC (`delta_jcc`), and 95% posterior lower credible bounds (`jcc_lcb`).
  - Solves the convex simplex oracle $JCC_i^{\text{opt}}$ per gene to separate **UTR/quantifier misallocation** (`jcc` high, `jcc_opt` low) from **incomplete/incompatible reference splice graphs** (both high), alongside junction-level Beta-Binomial Z-residuals ($z_{i,j}$) and $\beta = 0$ spliced-count ratio tests (`q_scale`) covering single-junction genes.
  - Multi-sample & multi-condition cohort mode (`fastjcc cohort`) aggregates directional junction discrepancies across replicates, measures between-replicate junction stability, and identifies condition-specific annotation failures.
