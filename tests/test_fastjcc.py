"""Unit and integration test suite for fastJCC."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pysam
import pytest

from fastjcc.annotation import load_annotation
from fastjcc.bias import FragmentBiasModel, SPLINE_GRID_SIZE, fit_bias_model
from fastjcc.cli import main as cli_main
from fastjcc.cohort import aggregate_cohort_results
from fastjcc.io import (
    ObservedJunctionData,
    QuantificationData,
    load_quantifications,
    load_star_sj,
    scan_bam_for_bias_and_sj,
)
from fastjcc.predict import (
    aggregate_predicted_junction_counts,
    predict_junction_probabilities,
)
from fastjcc.stats import (
    _solve_interval_jcc_1d,
    compute_sample_jcc_statistics,
)


def _create_synthetic_genome_and_gtf(tmp_path: Path):
    """Create a deterministic synthetic 2-chromosome FASTA + GTF covering:
    - 25 single-isoform multi-exon genes (+ and - strands) for bias & empirical-null calibration
    - GENE_ZADH2: 2 isoforms with distinct splice junctions (quantifier misallocation test)
    - GENE_INCOMP: 2 isoforms that cannot span an observed splice ratio (structural failure test)
    - GENE_1JUNC: 1-junction gene (beta=0 scale test & novel splice-site leakage test)
    - GENE_SHORT: very short 120bp 2-exon gene (< min_frag_len stability test)
    """
    rng = np.random.default_rng(42)
    bases = np.array(list("ACGT"))
    chr1_len = 250_000
    seq_chars = bases[rng.integers(0, 4, size=chr1_len)]
    chr1_seq = "".join(seq_chars)

    fa_path = tmp_path / "synth.fa"
    with open(fa_path, "wt", encoding="utf-8") as fh:
        fh.write(">chr1\n")
        for i in range(0, chr1_len, 80):
            fh.write(chr1_seq[i : i + 80] + "\n")
    pysam.faidx(str(fa_path))

    gtf_lines = []

    def _add_tx(gid: str, tid: str, strand: str, exons: list[tuple[int, int]]):
        g_s = min(s for s, _ in exons)
        g_e = max(e for _, e in exons)
        gtf_lines.append(
            f'chr1\tsynth\tgene\t{g_s}\t{g_e}\t.\t{strand}\t.\tgene_id "{gid}"; gene_name "{gid}"; gene_type "protein_coding";\n'
        )
        for s, e in exons:
            gtf_lines.append(
                f'chr1\tsynth\texon\t{s}\t{e}\t.\t{strand}\t.\tgene_id "{gid}"; transcript_id "{tid}"; gene_name "{gid}";\n'
            )

    # 25 single-isoform 4-exon genes spaced every 6000 bp
    cursor = 2000
    for idx in range(25):
        st = "+" if (idx % 2 == 0) else "-"
        exons = [
            (cursor, cursor + 299),
            (cursor + 600, cursor + 899),
            (cursor + 1300, cursor + 1599),
            (cursor + 2000, cursor + 2499),
        ]
        _add_tx(f"G_1ISO_{idx:02d}", f"TX_1ISO_{idx:02d}", st, exons)
        cursor += 6000

    # GENE_ZADH2: TX_Z1 uses junction (cursor+300..cursor+599), TX_Z2 uses (cursor+400..cursor+599)
    _add_tx(
        "GENE_ZADH2",
        "TX_Z1",
        "+",
        [(cursor, cursor + 299), (cursor + 600, cursor + 1599)],
    )
    _add_tx(
        "GENE_ZADH2",
        "TX_Z2",
        "+",
        [(cursor + 100, cursor + 399), (cursor + 600, cursor + 1599)],
    )
    cursor += 4000

    # GENE_INCOMP: 3 junctions where both annotated isoforms require J1 & J2 together,
    # so observing reads on J1 & J3 with 0 on J2 is outside the convex cone of P!
    _add_tx(
        "GENE_INCOMP",
        "TX_INC1",
        "-",
        [
            (cursor, cursor + 299),
            (cursor + 600, cursor + 899),
            (cursor + 1200, cursor + 1499),
            (cursor + 1800, cursor + 2199),
        ],
    )
    _add_tx(
        "GENE_INCOMP",
        "TX_INC2",
        "-",
        [
            (cursor + 50, cursor + 299),
            (cursor + 600, cursor + 899),
            (cursor + 1200, cursor + 1499),
        ],
    )
    cursor += 4000

    # GENE_1JUNC: single-junction gene
    _add_tx(
        "GENE_1JUNC",
        "TX_1J",
        "+",
        [(cursor, cursor + 399), (cursor + 800, cursor + 1399)],
    )
    cursor += 3000

    # GENE_SHORT: 120bp total spliced length (60bp + 60bp)
    _add_tx(
        "GENE_SHORT",
        "TX_SHORT",
        "-",
        [(cursor, cursor + 59), (cursor + 200, cursor + 259)],
    )

    gtf_path = tmp_path / "synth.gtf"
    gtf_path.write_text("".join(gtf_lines), encoding="utf-8")
    return fa_path, gtf_path, chr1_len


def test_annotation_strand_and_junction_offsets(tmp_path: Path):
    fa_path, gtf_path, _ = _create_synthetic_genome_and_gtf(tmp_path)
    ann = load_annotation(gtf_path)
    ann.load_sequences(fa_path)

    # Check + strand 4-exon gene (widths: 300, 300, 300, 500 -> total 1400)
    t_plus = ann.resolve_tx_idx("TX_1ISO_00")
    assert ann.tx_lengths[t_plus] == 1400
    js_p = ann.tx_junc_indptr[t_plus]
    je_p = ann.tx_junc_indptr[t_plus + 1]
    assert list(ann.tx_junc_pos[js_p:je_p]) == [299, 599, 899]

    # Check - strand 4-exon gene (genomic widths: 300, 300, 300, 500 -> 5'->3' widths: 500, 300, 300, 300)
    # Genomic junction 0 is between genomic exon 0 (300bp) and exon 1 -> RNA offset = 1400 - 300 - 1 = 1099
    t_minus = ann.resolve_tx_idx("TX_1ISO_01")
    assert ann.tx_lengths[t_minus] == 1400
    js_m = ann.tx_junc_indptr[t_minus]
    je_m = ann.tx_junc_indptr[t_minus + 1]
    assert list(ann.tx_junc_pos[js_m:je_m]) == [1099, 799, 499]

    # Verify reverse complement of - strand sequence
    with pysam.FastaFile(str(fa_path)) as fa:
        ex_s = ann.exon_starts[ann.tx_exon_indptr[t_minus] : ann.tx_exon_indptr[t_minus + 1]]
        ex_e = ann.exon_ends[ann.tx_exon_indptr[t_minus] : ann.tx_exon_indptr[t_minus + 1]]
        raw_genomic = "".join(fa.fetch("chr1", int(s) - 1, int(e)) for s, e in zip(ex_s, ex_e))
    comp = str.maketrans("ACGT", "TGCA")
    expected_rc = raw_genomic.translate(comp)[::-1]
    code_to_base = "ACGTN"
    seq_arr = ann.seq_flat[ann.tx_seq_indptr[t_minus] : ann.tx_seq_indptr[t_minus + 1]]
    extracted = "".join(code_to_base[int(c)] for c in seq_arr)
    assert extracted == expected_rc


def test_quadrature_matches_exact_1bp_and_short_tx_bounds(tmp_path: Path):
    fa_path, gtf_path, _ = _create_synthetic_genome_and_gtf(tmp_path)
    ann = load_annotation(gtf_path)
    ann.load_sequences(fa_path)

    # Construct nontrivial non-uniform bias model (GC peak, positional slope, VLMM motif, variable R)
    l_min, l_max = 160, 360
    grid_l = np.arange(l_min, l_max + 1, dtype=np.float64)
    dens = np.exp(-0.5 * ((grid_l - 250.0) / 35.0) ** 2)
    dens /= np.sum(dens)

    # Variable trimmed read lengths between 100 and 150 bp
    r_surv = np.ones(152, dtype=np.float64)
    r_surv[100:151] = np.linspace(1.0, 0.05, 51)
    r_surv[151] = 0.0

    rng = np.random.default_rng(7)
    vlmm5 = rng.normal(0.0, 0.18, size=(21, 3, 64))
    vlmm3 = rng.normal(0.0, 0.18, size=(21, 3, 64))
    gx = np.linspace(0.0, 1.0, SPLINE_GRID_SIZE)
    gc_curve = -1.5 * ((gx - 0.52) ** 2)
    pos_curve = 0.4 * (gx - 0.5)

    bias = FragmentBiasModel(
        library_type="ISR",
        is_paired=True,
        strand_specific=True,
        min_frag_len=l_min,
        max_frag_len=l_max,
        mean_frag_len=250.0,
        log_fraglen_prob=np.log(dens),
        read1_survival=r_surv,
        read2_survival=r_surv,
        vlmm_fivep_logratio=vlmm5,
        vlmm_threep_logratio=vlmm3,
        gc_spline_grid=gc_curve,
        relpos_spline_grid=pos_curve,
        spline_coefs=np.zeros(8),
        train_tx_indices=np.empty(0, dtype=np.int32),
        n_train_fragments=5000,
    )

    p_exact = predict_junction_probabilities(ann, bias, block_size=1, threads=2)
    p_quad4 = predict_junction_probabilities(ann, bias, block_size=4, threads=2)

    assert np.all((p_exact >= 0.0) & (p_exact <= 1.0))
    assert np.all((p_quad4 >= 0.0) & (p_quad4 <= 1.0))
    # 4-bp factored quadrature must match exact 1-bp integration within < 1.5e-3 everywhere
    max_err = float(np.max(np.abs(p_exact - p_quad4)))
    assert max_err < 1.5e-3, f"Max quadrature error {max_err} exceeded tolerance"

    # Short 120bp transcript (< l_min=160) must still yield valid probability in (0, 1]
    t_short = ann.resolve_tx_idx("TX_SHORT")
    js_s = ann.tx_junc_indptr[t_short]
    assert 0.0 < p_quad4[js_s] <= 1.0


def test_interval_multimapper_jcc_and_strand0_rescue(tmp_path: Path):
    # 1. Zero multimappers -> interval JCC equals classic JCC identically
    R = np.array([80.0, 20.0, 50.0])
    M = np.array([0.0, 0.0, 0.0])
    C = np.array([40.0, 40.0, 70.0])
    j_int, w_int = _solve_interval_jcc_1d(R, M, C)
    w_cl = R.sum() / C.sum()
    j_cl = np.sum(np.abs(w_cl * C - R)) / R.sum()
    assert np.isclose(j_int, j_cl, atol=1e-12)

    # 2. Low-mappability junction where predicted count falls inside [R_j, R_j + M_j] -> 0 penalty
    R_lowmap = np.array([100.0, 10.0])
    M_lowmap = np.array([0.0, 90.0])
    C_lowmap = np.array([50.0, 50.0])
    j_int_lm, _ = _solve_interval_jcc_1d(R_lowmap, M_lowmap, C_lowmap)
    assert np.isclose(j_int_lm, 0.0, atol=1e-12)

    # 3. Single spurious multimapper masking false-positive predicted junction (R_2=0, M_2=1, C_2=500)
    # Classic JCC sets omega_2 = 0 < 0.75 -> g=0 -> falsely gives JCC_classic = 0.0!
    # Interval JCC catches the massive 499-read discrepancy (~1.0)!
    R_mask = np.array([100.0, 0.0])
    M_mask = np.array([0.0, 1.0])
    C_mask = np.array([100.0, 500.0])
    j_int_mask, _ = _solve_interval_jcc_1d(R_mask, M_mask, C_mask)
    assert j_int_mask > 0.80

    # 4. Verify STAR strand=0 non-canonical annotated intron rescue & novel splice-site leakage
    fa_path, gtf_path, _ = _create_synthetic_genome_and_gtf(tmp_path)
    ann = load_annotation(gtf_path)
    g_1j = ann.gene_id_to_idx["GENE_1JUNC"]
    j_idx = int(ann.gene_junc_indices[ann.gene_junc_indptr[g_1j]])
    j_s = int(ann.junc_starts[j_idx])
    j_e = int(ann.junc_ends[j_idx])

    sj_file = tmp_path / "test.SJ.out.tab"
    # Row 1: strand=0 at annotated intron (j_s, j_e) -> must be rescued!
    # Row 2: unannotated acceptor j_e + 500 sharing donor j_s -> must record novel_sj_reads!
    sj_file.write_text(
        f"chr1\t{j_s}\t{j_e}\t0\t0\t1\t75\t0\t50\n"
        f"chr1\t{j_s}\t{j_e + 500}\t1\t1\t0\t25\t0\t50\n",
        encoding="utf-8",
    )
    obs = load_star_sj(sj_file, ann, strand_specific=True)
    assert obs.uniq_reads[j_idx] == 75.0
    assert obs.gene_novel_uniq[g_1j] == 25.0
    assert obs.gene_novel_count[g_1j] == 1


def test_empirical_null_attribution_and_cohort_differential_flags(tmp_path: Path):
    fa_path, gtf_path, chr1_len = _create_synthetic_genome_and_gtf(tmp_path)
    ann = load_annotation(gtf_path)
    ann.load_sequences(fa_path)

    # Flat uniform paired-end bias model to generate clean ground-truth probabilities
    r_surv = np.ones(102, dtype=np.float64)
    r_surv[101] = 0.0
    l_min, l_max = 150, 250
    dens = np.ones(l_max - l_min + 1, dtype=np.float64) / (l_max - l_min + 1)
    bias = FragmentBiasModel(
        library_type="ISF",
        is_paired=True,
        strand_specific=True,
        min_frag_len=l_min,
        max_frag_len=l_max,
        mean_frag_len=200.0,
        log_fraglen_prob=np.log(dens),
        read1_survival=r_surv,
        read2_survival=r_surv,
        vlmm_fivep_logratio=np.zeros((21, 3, 64)),
        vlmm_threep_logratio=np.zeros((21, 3, 64)),
        gc_spline_grid=np.zeros(SPLINE_GRID_SIZE),
        relpos_spline_grid=np.zeros(SPLINE_GRID_SIZE),
        spline_coefs=np.zeros(8),
        train_tx_indices=np.array([0, 1, 2], dtype=np.int32),
        n_train_fragments=1000,
    )
    tx_probs = predict_junction_probabilities(ann, bias, block_size=4, threads=2)

    # Simulate 4 samples across 2 conditions: CondA (s0, s1) and CondB (s2, s3)
    rng = np.random.default_rng(123)
    sample_results = []
    conds = ["CondA", "CondA", "CondB", "CondB"]

    for s_idx, cond in enumerate(conds):
        tx_counts = np.zeros(ann.n_tx, dtype=np.float64)
        # 25 single-isoform genes with realistic DM overdispersion (true tau0 = 80)
        for idx in range(25):
            ti = ann.resolve_tx_idx(f"TX_1ISO_{idx:02d}")
            tx_counts[ti] = 400.0

        # GENE_ZADH2: True expressed isoform is TX_Z1 (200 frags), but quantifier wrongly gives
        # 180 to TX_Z2 and 20 to TX_Z1 in ALL samples (constitutive quantifier/UTR misallocation!)
        t_z1 = ann.resolve_tx_idx("TX_Z1")
        t_z2 = ann.resolve_tx_idx("TX_Z2")
        tx_counts[t_z1] = 20.0
        tx_counts[t_z2] = 180.0

        # GENE_INCOMP: Condition-specific structural failure!
        # In CondA: compatible (follows TX_INC1); in CondB: J1 & J3 high while middle J2 == 0!
        t_inc1 = ann.resolve_tx_idx("TX_INC1")
        tx_counts[t_inc1] = 300.0

        t_1j = ann.resolve_tx_idx("TX_1J")
        tx_counts[t_1j] = 200.0

        pred_j = aggregate_predicted_junction_counts(ann, tx_probs, tx_counts, strand_specific=True)

        # Generate observed SJ counts from true generative model
        true_tx_counts = tx_counts.copy()
        true_tx_counts[t_z1] = 200.0
        true_tx_counts[t_z2] = 0.0
        true_exp_j = aggregate_predicted_junction_counts(
            ann, tx_probs, true_tx_counts, strand_specific=True
        )

        obs_u = np.zeros(ann.n_junc, dtype=np.float64)
        for gi in range(ann.n_genes):
            js = int(ann.gene_junc_indptr[gi])
            je = int(ann.gene_junc_indptr[gi + 1])
            if je <= js:
                continue
            j_ids = ann.gene_junc_indices[js:je]
            mu_v = true_exp_j[j_ids]
            tot_mu = float(np.sum(mu_v))
            if tot_mu <= 0:
                continue
            n_tot = int(rng.poisson(tot_mu))
            if n_tot <= 0:
                continue
            p_true = mu_v / tot_mu
            q_dir = rng.dirichlet(80.0 * np.maximum(1e-4, p_true))
            obs_u[j_ids] = rng.multinomial(n_tot, q_dir).astype(np.float64)

        if cond == "CondB":
            # Induce structural splice-graph failure on GENE_INCOMP in CondB only (middle junction J2=0)
            g_inc = ann.gene_id_to_idx["GENE_INCOMP"]
            j_ids_inc = ann.gene_junc_indices[
                ann.gene_junc_indptr[g_inc] : ann.gene_junc_indptr[g_inc + 1]
            ]
            obs_u[j_ids_inc[0]] = 160.0
            obs_u[j_ids_inc[1]] = 0.0
            obs_u[j_ids_inc[2]] = 160.0

        quant_data = QuantificationData(
            tx_counts=tx_counts,
            tx_tpm=tx_counts * 10.0,
            n_matched=ann.n_tx,
            n_input_rows=ann.n_tx,
            source_format="RSEM",
        )
        obs_sj = ObservedJunctionData(
            uniq_reads=obs_u,
            mm_reads=np.zeros_like(obs_u),
            gene_novel_uniq=np.zeros(ann.n_genes),
            gene_novel_mm=np.zeros(ann.n_genes),
            gene_novel_count=np.zeros(ann.n_genes, dtype=np.int32),
        )
        res = compute_sample_jcc_statistics(
            sample_name=f"S{s_idx}",
            annotation=ann,
            quant=quant_data,
            obs_sj=obs_sj,
            bias_model=bias,
            tx_junc_probs=tx_probs,
            pred_junc=pred_j,
            threads=2,
            seed=10 + s_idx,
        )
        sample_results.append(res)

        # Verify single-sample attribution on GENE_ZADH2: high JCC, near-zero oracle JCC_opt!
        gdf = res.gene_df.set_index("gene_id")
        z_row = gdf.loc["GENE_ZADH2"]
        assert z_row["status"] == "FAIL"
        assert z_row["jcc_opt"] < 0.05
        assert "quantifier_or_UTR_misallocation" in z_row["failure_cause"]

        # Verify false-positive control: clean single-isoform genes must NOT be FAIL
        clean_fails = sum(
            1 for idx in range(25) if gdf.loc[f"G_1ISO_{idx:02d}", "status"] == "FAIL"
        )
        assert clean_fails == 0

        if cond == "CondB":
            inc_row = gdf.loc["GENE_INCOMP"]
            assert inc_row["status"] == "FAIL"
            assert inc_row["jcc_opt"] > 0.45
            assert "incomplete_or_incompatible_annotation" in inc_row["failure_cause"]

    # Cohort aggregation check
    cohort = aggregate_cohort_results(ann, sample_results, conditions=conds)
    cdf = cohort.cohort_gene_df.set_index("gene_id")

    assert cdf.loc["GENE_ZADH2", "cohort_status"] == "CONSTITUTIVE_FAIL"
    assert cdf.loc["GENE_ZADH2", "sign_consistency"] > 0.95
    assert cdf.loc["GENE_INCOMP", "cohort_status"] == "CONDITION_SPECIFIC_FLAG"
    assert cdf.loc["G_1ISO_05", "cohort_status"] == "PASS"


def test_end_to_end_bam_and_cli(tmp_path: Path):
    """Create a real reverse-stranded (ISR) paired-end BAM without .bai index and test CLI `run`."""
    fa_path, gtf_path, chr1_len = _create_synthetic_genome_and_gtf(tmp_path)
    ann = load_annotation(gtf_path)

    bam_path = tmp_path / "unsorted_isr.bam"
    header = {"HD": {"VN": "1.6", "SO": "unsorted"}, "SQ": [{"LN": chr1_len, "SN": "chr1"}]}
    rng = np.random.default_rng(99)

    with pysam.AlignmentFile(str(bam_path), "wb", header=header) as out_bam:
        q_idx = 0
        # Emit 40 ISR paired-end fragments on each of the first 10 single-isoform genes
        for g_i in range(10):
            ti = ann.resolve_tx_idx(f"TX_1ISO_{g_i:02d}")
            tx_st = int(ann.tx_strands[ti])
            ex_s = ann.exon_starts[ann.tx_exon_indptr[ti] : ann.tx_exon_indptr[ti + 1]]
            ex_e = ann.exon_ends[ann.tx_exon_indptr[ti] : ann.tx_exon_indptr[ti + 1]]
            # Place Read 1 & Read 2 spliced or within exons 0 and 1
            for _ in range(40):
                q_idx += 1
                qname = f"frag_{q_idx}"
                # Left genomic alignment inside exon 0 (100bp), right genomic alignment spanning exon 1->2
                left_pos0 = int(ex_s[0]) - 1 + int(rng.integers(10, 150))
                ex1_len = int(ex_e[1] - ex_s[1] + 1)
                intron1_len = int(ex_s[2] - ex_e[1] - 1)
                right_pos0 = int(ex_e[1]) - 50  # 50M + intron1_len N + 50M

                a_left = pysam.AlignedSegment()
                a_left.query_name = qname
                a_left.query_sequence = "A" * 100
                a_left.reference_id = 0
                a_left.reference_start = left_pos0
                a_left.mapping_quality = 255
                a_left.cigartuples = [(0, 100)]
                a_left.next_reference_id = 0
                a_left.next_reference_start = right_pos0
                a_left.query_qualities = pysam.qualitystring_to_array("F" * 100)
                a_left.set_tag("NH", 1)

                a_right = pysam.AlignedSegment()
                a_right.query_name = qname
                a_right.query_sequence = "A" * 100
                a_right.reference_id = 0
                a_right.reference_start = right_pos0
                a_right.mapping_quality = 255
                a_right.cigartuples = [(0, 50), (3, intron1_len), (0, 50)]
                a_right.next_reference_id = 0
                a_right.next_reference_start = left_pos0
                a_right.query_qualities = pysam.qualitystring_to_array("F" * 100)
                a_right.set_tag("NH", 1)

                # For ISR: on '+' transcript, Read 1 is reverse (right) and Read 2 is forward (left)
                # On '-' transcript, Read 1 is forward (left) and Read 2 is reverse (right)
                if tx_st > 0:
                    # a_right is R1 (-), a_left is R2 (+)
                    a_right.flag = 0x1 | 0x2 | 0x10 | 0x40
                    a_left.flag = 0x1 | 0x2 | 0x20 | 0x80
                else:
                    # a_left is R1 (+), a_right is R2 (-)
                    a_left.flag = 0x1 | 0x2 | 0x20 | 0x40
                    a_right.flag = 0x1 | 0x2 | 0x10 | 0x80

                out_bam.write(a_left)
                out_bam.write(a_right)

    quant_path = tmp_path / "quant.sf"
    rows = [{"Name": tid, "Length": int(ann.tx_lengths[i]), "EffectiveLength": 200.0, "TPM": 10.0, "NumReads": 40.0} for i, tid in enumerate(ann.tx_ids)]
    pd.DataFrame(rows).to_csv(quant_path, sep="\t", index=False)

    out_dir = tmp_path / "cli_out"
    rc = cli_main(
        [
            "run",
            "--gtf",
            str(gtf_path),
            "--fasta",
            str(fa_path),
            "--bam",
            str(bam_path),
            "--quant",
            str(quant_path),
            "-o",
            str(out_dir),
            "--sample",
            "test_isr",
            "--save-bias",
            "-t",
            "2",
            "--quiet",
        ]
    )
    assert rc == 0
    qc_df = pd.read_csv(out_dir / "test_isr.sample_qc.tsv", sep="\t")
    assert qc_df.loc[0, "library_type"] == "ISR"
    gene_df = pd.read_csv(out_dir / "test_isr.gene_jcc.tsv", sep="\t")
    assert len(gene_df) == ann.n_genes

    # Verify BAM-free cached re-run using saved .bias_model.npz + 6-col SJ TSV
    bias_npz = out_dir / "test_isr.bias_model.npz"
    assert bias_npz.exists()
    junc_df = pd.read_csv(out_dir / "test_isr.junction_jcc.tsv", sep="\t")
    sj_6col = tmp_path / "cached_sj.tsv"
    junc_df[["chrom", "start", "end", "strand", "uniq_reads", "mm_reads"]].to_csv(
        sj_6col, sep="\t", index=False, header=False
    )
    cached_dir = tmp_path / "cli_cached_out"
    rc_cached = cli_main(
        [
            "run",
            "--gtf",
            str(gtf_path),
            "--fasta",
            str(fa_path),
            "--quant",
            str(quant_path),
            "--sj",
            str(sj_6col),
            "--load-bias",
            str(bias_npz),
            "-o",
            str(cached_dir),
            "--sample",
            "test_isr",
            "-t",
            "2",
            "--quiet",
        ]
    )
    assert rc_cached == 0
    cached_gene_df = pd.read_csv(cached_dir / "test_isr.gene_jcc.tsv", sep="\t")
    np.testing.assert_allclose(
        gene_df["jcc_interval"].fillna(-1.0).to_numpy(),
        cached_gene_df["jcc_interval"].fillna(-1.0).to_numpy(),
        rtol=1e-5,
        atol=1e-6,
    )
