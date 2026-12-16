# fastJCC

**fastJCC** is a fast, strand-aware, and statistically calibrated Python + Numba implementation of the **Junction Coverage Compatibility (JCC)** framework (inspired by Soneson et al., *Life Science Alliance* 2019 and Love et al., *Nature Biotechnology* 2016).

At a high level, **fastJCC** asks a simple internal-consistency question for every gene:
> *"If the transcript abundance estimates and reference isoform structures for this gene are accurate, do the splice-junction read counts they predict actually match the splice-junction reads observed in the genome alignment?"*

When predicted and observed junction counts disagree beyond normal sequencing noise, the isoform-level estimates at that locus are unreliable—typically due to missing/unannotated splice isoforms, misannotated 5'/3' UTRs pulling reads onto the wrong isoform, or paralog mappability dropouts.

---

## Key Features

- **Fast (~30–60s per human sample vs. days in `jcc` + `alpine`)**:
  - Reads standard `.gtf` and `.fa`/`.fai` files directly (no Bioconductor `BSgenome` packages or temporary SQLite databases) and eliminates redundant per-transcript BAM queries during prediction.
  - Works out of the box on **both** coordinate-sorted/indexed BAMs (`.bam` + `.bai`) and unsorted/unindexed STAR BAMs.
- **Accurate library & read modeling**:
  - Automatically detects library strandedness and pairing (`ISF`, `ISR`, `IU`, `SF`, `SR`, `U`) and accounts for variable/adapter-trimmed read lengths.
  - Models actual sequenced read overhangs across splice junctions (matching STAR `SJ.out.tab`) rather than counting unsequenced inner mate gaps, rescues non-canonical (`strand = 0`) annotated introns, and handles short transcripts cleanly.
- **Multimapper-aware & unannotated-splicing-aware**:
  - Reports both the original paper's JCC score (`jcc_classic`) and an interval-aware score (`jcc_interval`) that accounts for multimapping junction reads without letting a single stray multimapper hide a real discrepancy, alongside unannotated splice-site usage (`novel_sj_frac`, `jcc_locus`).
- **Principled statistics & root-cause attribution**:
  - Uses single-isoform multi-exon genes in the same sample as built-in controls to measure normal coverage noise, producing calibrated $p$-values and FDR $q$-values (`p_dm`, `q_dm`) as well as noise-corrected JCC estimates (`delta_jcc`, `jcc_lcb`).
  - Separates **quantifier/UTR misassignment** from **missing/incompatible reference annotations** (`jcc_opt`, `failure_cause`) and aggregates replicates and biological conditions in cohort mode (`fastjcc cohort`).

---

## Installation

```bash
pip install -e .
```

---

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

*(Supports RSEM, Salmon, kallisto, StringTie, or custom TSV/CSV quantification tables automatically. If `--sj` is omitted, splice-junction counts are counted directly from `--bam`.)*

### 2. Multi-Sample / Multi-Condition Cohort (`fastjcc cohort`)

Create a TSV or CSV manifest with `sample`, `bam`, `quant`, and optional `sj` and `condition` columns:

```tsv
sample	condition	bam	sj	quant
SRR33475864	CondA	align/SRR33475864.bam	align/SRR33475864-SJ.out.tab	rsem/SRR33475864.isoforms.results
SRR33475863	CondA	align/SRR33475863.bam	align/SRR33475863-SJ.out.tab	rsem/SRR33475863.isoforms.results
SRR33475855	CondB	align/SRR33475855.bam	align/SRR33475855-SJ.out.tab	rsem/SRR33475855.isoforms.results
```

Run across the cohort (parsing the reference GTF and FASTA only once):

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

---

## Output Files & Column Reference

### Overview of Generated Files

| Mode | File | What It Contains |
| :--- | :--- | :--- |
| **`run`** | `<sample>.gene_jcc.tsv` | **Main single-sample table** (one row per gene): JCC scores, $p$/$q$-values, filter status, and likely cause of any mismatch. |
| **`run`** | `<sample>.junction_jcc.tsv` | **Junction-level breakdown** (one row per annotated junction per gene): observed vs. predicted counts and signed residuals showing *which* junction disagreed. |
| **`run`** | `<sample>.sample_qc.tsv` | **One-row sample QC summary**: detected strandedness, fragment length stats, and how tightly the bias model fit single-isoform control genes. |
| **`run`** | `<sample>.diagnostics.png` | *(With `--plot`)* 4-panel visual summary of junction agreement, depth-calibrated calls, and failure types. |
| **`run`** | `<sample>.bias_model.npz` | *(With `--save-bias`)* Compressed NumPy archive of fitted fragment-length, sequence, GC, and positional bias curves. |
| **`cohort`** | `cohort.gene_jcc.tsv` | **Main cohort table** (one row per gene): replicate-combined JCC scores, cohort $q$-values, replicate consistency, condition comparisons, and cohort filter calls. |
| **`cohort`** | `cohort.sample_qc.tsv` | **Per-sample QC comparison** (one row per sample): library parameters, baseline model noise, and flagged-gene counts across all samples. |
| **`cohort`** | `cohort.diagnostics.png` | *(With `--plot`)* 4-panel cohort overview comparing sample quality, replicate reproducibility vs. model error, and condition differences. |
| **`cohort`** | `samples/<sample>.*` | *(With `--write-per-sample`)* Individual `<sample>.gene_jcc.tsv` and `<sample>.junction_jcc.tsv` tables (plus `.diagnostics.png` if `--plot` is set). |

---

### 1. Single-Sample Gene Table (`<sample>.gene_jcc.tsv`)

All JCC scores live on a **`0` to `2` scale**: **`0`** means the predicted junction read proportions match the observed proportions perfectly, **`0.40`** means roughly **20%** of the gene's junction reads land on different junctions than predicted (JCC is twice the fraction of misallocated junction reads), and **`2.0`** means completely non-overlapping predicted vs. observed junctions.

#### Gene & Expression Metadata
- **`sample`**: Sample identifier.
- **`gene_id`**: Gene ID from the GTF (e.g., `ENSG00000125971`).
- **`gene_name`**: Human-readable gene symbol (falls back to `gene_id` if absent from the GTF).
- **`gene_type`**: Gene biotype from the GTF (e.g., `protein_coding`, `lncRNA`).
- **`chrom`**, **`strand`**: Chromosome/contig name and annotated gene strand (`+` or `-`).
- **`n_isoforms`**: Total number of transcripts annotated to this gene in the GTF.
- **`n_expressed_isoforms`**: Number of isoforms with estimated `TPM > 0` in this sample.
- **`n_expressed_isoforms_5pct`**: Number of isoforms accounting for at least 5% of the gene's total TPM (useful for seeing how many major isoforms are actively competing).
- **`gene_count`**: Total estimated fragment/read count summed across all isoforms of the gene from the input quantification file.
- **`gene_tpm`**: Total TPM summed across all isoforms of the gene.

#### Splice-Junction Coverage Summary
- **`n_annot_junctions`**: Number of distinct splice junctions annotated across all isoforms of the gene (`0` for single-exon genes).
- **`n_active_junctions`**: Number of annotated junctions passing the unique-mappability threshold (`>= 75%` unique reads by default; junctions with `0` reads are kept active so false-positive predicted junctions are still penalized).
- **`df_jcc`**: Degrees of freedom available for comparing relative junction ratios (`max(0, n_active_junctions - 1)`). A gene with only 1 active junction has `df_jcc = 0` because rescaling a single junction always matches its own total; those genes are evaluated via `q_scale` and `novel_sj_frac` instead.
- **`uniq_junc_reads`**: Total uniquely mapped reads observed across all annotated junctions of the gene.
- **`mm_junc_reads`**: Total multimapping reads observed across all annotated junctions of the gene.
- **`uniq_junc_fraction`**: Fraction of junction-spanning reads in the gene that mapped uniquely (`uniq_junc_reads / (uniq_junc_reads + mm_junc_reads)`).
- **`pred_junc_reads`**: Total unscaled junction-spanning reads predicted from the isoform abundances and fragment bias model before gene-level rescaling.

#### JCC Discrepancy Scores (`0` to `2` scale)
- **`jcc_classic`**: Original Soneson et al. JCC score ($\beta = 1$), comparing relative predicted vs. observed unique read counts across active junctions (`frac_unique >= 0.75`).
- **`jcc_interval`**: **Recommended primary JCC score.** Treats each junction's true read count as lying anywhere between `uniq_reads` and `uniq_reads + mm_reads`. When there are no multimappers (`mm_junc_reads == 0`), `jcc_interval` is identical to `jcc_classic`; when multimappers are present, it avoids penalizing genuinely low-mappability junctions while still catching junctions predicted to have hundreds of reads that actually have ~0 unique or multimapping reads.
- **`jcc_locus`**: Extended JCC score that also penalizes unannotated ("novel") splice junctions sharing the gene's known donor/acceptor sites (for which the reference annotation predicts 0 reads). Equals `jcc_interval` when `novel_sj_reads == 0`.

#### Statistical Calibration & Noise-Adjusted Effect Sizes
- **`jcc_null_mean`**: The JCC score expected by random chance alone for a clean gene with this exact read depth (`uniq_junc_reads`), junction count, and sample baseline noise. Low-coverage genes with many exons naturally have higher `jcc_null_mean`.
- **`delta_jcc`**: **Excess JCC above background noise** (`max(0, jcc_interval - jcc_null_mean)`). Centers the score near `0` across both low-depth and high-depth genes.
- **`jcc_post_mean`**: Estimated underlying ("true" infinite-depth) JCC after smoothing out low-count sampling noise.
- **`jcc_lcb`**: **95% lower confidence bound on the true JCC** (one-sided 5th percentile). For example, `jcc_lcb = 0.45` means we are 95% confident the true underlying JCC exceeds `0.45` even after accounting for read-count noise.
- **`z_dm`**: Standardized Z-score measuring how many standard deviations `jcc_classic` sits above `jcc_null_mean`.
- **`p_dm`**, **`q_dm`**: Raw $p$-value and Benjamini–Hochberg FDR-adjusted $q$-value testing whether the gene's junction mismatch exceeds normal single-isoform coverage noise in this sample.
- **`pep_gamma`**: Probability that the gene's true underlying JCC is actually harmless (`<= --effect-gamma`, default `0.20`). Small values (e.g., `< 0.05`) indicate high confidence that the mismatch is both real and biologically non-trivial.

#### Root-Cause Diagnostics
- **`jcc_opt`**: **Best-case ("oracle") JCC** achievable if reads were redistributed across the gene's existing annotated isoforms in whatever proportions fit the junctions best:
  - If `jcc_interval` is **high** (e.g., `0.90`) but `jcc_opt` is **low** (e.g., `0.04`), the GTF *does* contain compatible isoform structure(s), meaning the quantifier (e.g., RSEM/Salmon) assigned reads to the wrong isoform—most often because of uneven or misannotated UTR coverage.
  - If **both** `jcc_interval` and `jcc_opt` are **high**, *no* combination of the annotated isoforms in the GTF can explain the observed junction counts (missing splice isoform or exon mappability dropout).
- **`novel_sj_reads`**: Number of uniquely mapped reads supporting unannotated splice junctions (absent from the GTF) that splice directly from or into an annotated splice site of this gene.
- **`novel_sj_count`**: Number of distinct unannotated splice junctions sharing a splice site with this gene (`>= 1` unique read).
- **`novel_sj_frac`**: Share of the gene's total unique spliced reads coming from unannotated splice junctions (`novel_sj_reads / (uniq_junc_reads + novel_sj_reads)`).
- **`log_spliced_ratio`**: Natural log ratio of total observed spliced reads to total predicted spliced reads (`log((obs + 0.5) / (pred + 0.5))`). Catches genes (including 2-exon single-junction genes) where overall gene abundance comes from unspliced/intronic/UTR pileups with far fewer spliced reads than expected (or vice versa).
- **`q_scale`**: FDR-adjusted $q$-value testing whether `log_spliced_ratio` deviates unusually far from single-isoform control genes in this sample.

#### Decision Summary Columns
- **`status`**: Overall reliability call for the gene in this sample:
  - `PASS`: Multi-junction gene whose observed and predicted junction counts agree within normal noise and effect tolerances.
  - `PASS_1JUNC`: Expressed single-junction gene (`df_jcc = 0`) that passes novel-splicing and total spliced-read ratio checks.
  - `WARN`: Moderate, statistically significant mismatch (`q_dm < 0.05` and `jcc_lcb > 0.20`, `10–25%` novel splicing, or $>2\times$ spliced-count ratio shift at `q_scale < 0.01`). Treat isoform estimates with caution.
  - `FAIL`: Severe, high-confidence mismatch (`q_dm < 0.01` and `jcc_lcb > 0.40`, `>= 25%` novel splicing, or $>3\times$ spliced-count ratio mismatch at `q_scale < 0.001`). Recommended filter mask for isoform-level analyses.
  - `LOW_COVERAGE`: Too few reads (`< 5` junction reads and `< 10` gene reads) to evaluate reliably.
  - `NO_JUNCTIONS`: Single-exon gene with no annotated or novel splice junctions.
- **`failure_cause`**: Semicolon-separated plain-text tag(s) explaining *why* a gene received `WARN` or `FAIL`:
  - `compatible` / `compatible_multimapper_rescued`: Passed (in the latter case, high `jcc_classic` was explained by multimapping reads in `jcc_interval`).
  - `quantifier_or_UTR_misallocation`: Annotated splice isoforms *can* fit the junctions (`jcc_opt` is low), so the abundance estimator assigned expression to the wrong isoform.
  - `incomplete_or_incompatible_annotation`: No mixture of the GTF's isoforms can match the observed junction ratios (`jcc_opt` is also high; caused by missing isoforms or paralog mappability gaps).
  - `unannotated_splicing_at_known_sites`: High read traffic across unannotated splice junctions attached to the gene's exons (`novel_sj_frac >= 10%`).
  - `spliced_read_deficit_or_intronic_pileup`: Far fewer spliced junction reads were observed than predicted from the gene's total transcript count.
  - `spliced_read_excess_over_abundance`: Substantially more spliced junction reads were observed than predicted from the gene's estimated transcript counts.

---

### 2. Single-Sample Junction Table (`<sample>.junction_jcc.tsv`)

Use this file to zoom into a flagged gene and see *which specific intron(s)* caused the mismatch.

- **`sample`**, **`gene_id`**, **`gene_name`**: Sample and parent gene identifiers.
- **`junction_id`**: Per-gene junction label ordered by genomic coordinate (`J1`, `J2`, ...).
- **`chrom`**, **`start`**, **`end`**, **`strand`**: 1-based closed genomic coordinates of the intron (matching STAR `SJ.out.tab` coordinates directly).
- **`uniq_reads`**, **`mm_reads`**: Observed uniquely mapping and multimapping reads spanning this intron.
- **`frac_unique`**: Fraction of reads at this junction that mapped uniquely (`1.0` if `mm_reads == 0`).
- **`pred_cov`**: Raw (unscaled) number of junction-spanning reads predicted from the bias model and isoform counts.
- **`scaled_cov_classic`**, **`scaled_cov_interval`**: Predicted junction coverage after rescaling the gene's total predicted junction flux to match its observed total (under `jcc_classic` and `jcc_interval`, respectively). Directly comparable to `uniq_reads`.
- **`z_residual`**: **Signed standardized residual** measuring how far `uniq_reads` sits above or below `scaled_cov_classic` relative to expected noise:
  - Large **negative** values (e.g., `z_residual < -3`): **"Ghost" predicted junction**—an isoform containing this junction was assigned high abundance, but far fewer spliced reads were actually observed.
  - Large **positive** values (e.g., `z_residual > +3`): **Under-predicted active junction**—many spliced reads span this junction, but isoforms containing it were given too little abundance.
- **`gene_jcc_classic`**, **`gene_jcc_interval`**, **`gene_q_dm`**, **`gene_status`**: Parent gene's summary scores for convenient filtering without joining tables.
- **`transcripts`**: Comma-separated list of all annotated `transcript_id`s in this gene that include this splice junction.

---

### 3. Sample QC Tables (`<sample>.sample_qc.tsv` & `cohort.sample_qc.tsv`)

- **`sample`**, **`condition`**: Sample name and biological condition label *(cohort mode)*.
- **`library_type`**: Auto-detected (or user-specified) sequencing format:
  - `ISF` / `ISR` / `IU`: Paired-end **I**nward — **S**tranded **F**orward (Read 1 matches RNA sense strand), **S**tranded **R**everse (dUTP/TruSeq; Read 2 matches RNA sense strand), or **U**nstranded.
  - `SF` / `SR` / `U`: Single-end — **S**tranded **F**orward, **S**tranded **R**everse, or **U**nstranded.
- **`min_frag_len`**, **`max_frag_len`**, **`mean_frag_len`** *(single-sample QC)*: 2.5th percentile, 97.5th percentile, and mean RNA fragment length (bp) estimated on single-isoform genes.
- **`n_train_genes`**, **`n_train_fragments`** *(single-sample QC)*: Number of single-isoform genes and aligned fragments used to fit the sequence/GC/positional bias model.
- **`tau0_hat`**: **Baseline model precision** estimated on held-out single-isoform multi-exon genes. **Higher = tighter fit** (typical well-behaved RNA-seq libraries fall around `40–150`; severely degraded or 3'-biased libraries drop much lower).
- **`bias_dispersion_sd`**: Same baseline noise expressed on an intuitive standard-deviation scale (`1 / sqrt(tau0_hat + 1)`—e.g., `0.11` means ~11% baseline spread in junction proportions on clean single-isoform control genes).
- **`n_calibration_genes`**: Number of held-out single-isoform multi-exon genes used to estimate `tau0_hat`.
- **`scale_log_median`**, **`scale_log_sd`**: Typical log ratio (and spread) between observed and predicted total spliced counts across single-isoform genes, used to calibrate `q_scale`.
- **`n_multi_junc_genes_ge20`**, **`median_jcc_interval_ge20`** *(cohort QC)*: Count and median `jcc_interval` among multi-junction genes with at least 20 unique junction reads.
- **`n_tested_genes`**, **`n_warn_genes`**, **`n_fail_genes`**, **`frac_flagged`** *(cohort QC)*: Number of expressed spliced genes evaluated, counts of `WARN` and `FAIL` genes, and overall fraction flagged (`(WARN + FAIL) / tested`).

---

### 4. Multi-Sample Cohort Gene Table (`cohort.gene_jcc.tsv`)

Combines statistical evidence across replicates so true systematic annotation problems stand out clearly from single-sample noise.

#### Cohort Expression & Weighted JCC Summaries
- **`gene_id`**, **`gene_name`**, **`gene_type`**, **`chrom`**, **`strand`**, **`n_isoforms`**, **`n_annot_junctions`**: Same gene metadata as the single-sample table.
- **`n_expressed_samples`**: Number of samples in which the gene had sufficient coverage to be evaluated (`>= 5` junction reads, `>= 10` gene reads, or `>= 10` novel junction reads).
- **`mean_gene_tpm`**: Average gene TPM across all samples in the cohort.
- **`total_uniq_junc_reads`**: Total uniquely mapped annotated-junction reads summed across all samples.
- **`weighted_jcc_classic`**, **`weighted_jcc_interval`**, **`weighted_jcc_locus`**, **`weighted_delta_jcc`**, **`weighted_jcc_opt`**: Precision-weighted average of each per-sample metric across expressed samples (giving higher weight to deeper, cleaner samples while capping ultra-deep samples so one outlier cannot dominate).

#### Replicate Consistency & Empirical Reproducibility Metrics
- **`systematic_jcc`**: JCC computed after averaging the *signed* junction errors (`observed_prop - predicted_prop`) across samples first. Random errors that bounce up in one sample and down in another cancel out toward `0`, whereas true annotation bugs stay large.
- **`sign_consistency`**: Ratio of `systematic_jcc` to the average per-sample JCC (`0` to `1` scale). Values near **`1.0`** mean the **exact same junctions fail in the exact same direction** in every replicate; low values (`< 0.5`) indicate erratic sample-to-sample noise.
- **`replicate_jcc`**: **Model-free replicate noise benchmark** (`0` to `2` scale). Measures how much the *observed* junction read proportions vary from replicate to replicate within the same condition—no bias model or isoform quantifier involved.
- **`excess_over_replicate_jcc`**: How much larger the model mismatch is than natural replicate-to-replicate variability (`max(0, systematic_jcc - replicate_jcc)`). High values prove the observed junction data are highly reproducible across replicates while the isoform model is systematically wrong.
- **`cohort_z_dm`**, **`cohort_p_dm`**, **`cohort_q_dm`**: Combined meta-analytic Z-score, $p$-value, and FDR $q$-value pooling statistical evidence across all samples.
- **`total_novel_sj_reads`**, **`weighted_novel_sj_frac`**: Total unannotated splice-site reads summed across the cohort and overall fraction of spliced reads at the locus that are unannotated.
- **`n_samples_flagged`**, **`n_samples_fail`**, **`persistence_frac`**: Number of samples calling the gene `WARN`/`FAIL`, number calling `FAIL`, and fraction of expressed samples flagged (`n_samples_flagged / n_expressed_samples`).

#### Multi-Condition Columns *(included automatically when 2+ `condition` labels are present in `--manifest`)*
- **`jcc_<cond>`**, **`delta_jcc_<cond>`**, **`q_dm_<cond>`**, **`novel_sj_frac_<cond>`**, **`uniq_junc_reads_<cond>`**: Condition-specific `jcc_interval`, noise-subtracted excess JCC, combined FDR $q$-value, unannotated splicing fraction, and total unique junction reads within each condition `<cond>`.
- **`max_cond_diff_delta_jcc`**: Largest absolute difference in `delta_jcc` between any pair of conditions where the gene has `>= 20` junction reads in both.
- **`max_cond_diff_novel_sj`**: Largest absolute jump in `novel_sj_frac` between any pair of expressed conditions.
- **`p_cond_diff`**, **`q_cond_diff`**: $p$-value and FDR $q$-value testing whether `delta_jcc` differs significantly between conditions beyond within-condition replicate variance.
- **`q_novel_diff`**: FDR $q$-value testing whether unannotated splice-site usage (`novel_sj_frac`) shifts significantly between conditions.

#### Cohort Decision Columns
- **`cohort_status`**: Final cohort-wide classification for filtering or flagging:
  - `PASS`: Consistent between observed junctions and isoform predictions across the cohort.
  - `CONSTITUTIVE_WARN`: Moderate systematic mismatch across samples (`cohort_q_dm < 0.05` and `systematic_jcc > 0.20`, or `10–25%` novel splicing).
  - `CONSTITUTIVE_FAIL`: Strong, reproducible mismatch across samples (`cohort_q_dm < 0.01` and `systematic_jcc > 0.40`, or `>= 25%` novel splicing). **Primary exclusion/caution list for downstream isoform analyses.**
  - `CONDITION_SPECIFIC_FLAG`: Passes cleanly in at least one biological condition (`JCC <= 0.35`, `novel_sj_frac < 8%`) while failing significantly in another (`q_cond_diff < 0.05` or `q_novel_diff < 0.05`)—flagging condition-specific unannotated splicing that could confound differential analyses between those conditions.
  - `SPORADIC_WARN`: Triggered in a minority of replicates with low directional consistency (`sign_consistency < 0.55`), indicating an isolated sample glitch rather than a broken gene annotation.
  - `LOW_COVERAGE` / `NO_JUNCTIONS`: Insufficient spliced reads across the cohort, or single-exon gene.
- **`cohort_failure_cause`**: Dominant root-cause tag(s) across the cohort (same plain-text categories as `failure_cause`, prefixed with `condition_specific:` or `sample_outlier:` when applicable).
