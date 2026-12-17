"""Loaders for isoform quantifications, STAR SJ.out.tab, and indexed/unindexed BAMs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import pysam

from .annotation import ReferenceAnnotation


@dataclass
class QuantificationData:
    """Aligned transcript-level abundance arrays indexed by annotation transcript index."""

    tx_counts: np.ndarray  # float64[n_tx]
    tx_tpm: np.ndarray  # float64[n_tx]
    n_matched: int
    n_input_rows: int
    source_format: str


@dataclass
class ObservedJunctionData:
    """Observed unique and multimapping counts per annotated junction + novel splice leakage."""

    uniq_reads: np.ndarray  # float64[n_junc]
    mm_reads: np.ndarray  # float64[n_junc]
    gene_novel_uniq: np.ndarray  # float64[n_genes]
    gene_novel_mm: np.ndarray  # float64[n_genes]
    gene_novel_count: np.ndarray  # int32[n_genes]


@dataclass
class BamSampleSummary:
    """Training fragments, empirical read-length survival curves, and auto-detected library format."""

    library_type: str  # 'ISF', 'ISR', 'IU', 'SF', 'SR', 'U'
    is_paired: bool
    strand_specific: bool
    strand_confidence: float
    median_read_length: int
    max_read_length: int
    read1_survival: np.ndarray  # float64[max_read_length + 2], P(R1 >= r) for r >= 0
    read2_survival: np.ndarray  # float64[max_read_length + 2], P(R2 >= r) for r >= 0
    # Extracted compatible training fragments on single-isoform genes (0-based RNA [s, e] inclusive)
    frag_tx_idx: np.ndarray  # int32[n_frags]
    frag_start: np.ndarray  # int32[n_frags]
    frag_end: np.ndarray  # int32[n_frags]
    candidate_tx_indices: np.ndarray  # int32[n_candidates]
    observed_sj: Optional[ObservedJunctionData] = None


def load_quantifications(
    quant_path: str | Path,
    annotation: ReferenceAnnotation,
    tx_col: Optional[str] = None,
    count_col: Optional[str] = None,
    tpm_col: Optional[str] = None,
) -> QuantificationData:
    """Load RSEM, Salmon, kallisto, StringTie, or custom TSV/CSV transcript quantifications."""
    quant_path = Path(quant_path)
    sep = "," if quant_path.suffix.lower() == ".csv" else "\t"
    df = pd.read_csv(quant_path, sep=sep)
    cols = set(df.columns)

    source_format = "custom"
    if tx_col is None:
        if {"transcript_id", "expected_count", "TPM"}.issubset(cols):
            tx_col, count_col, tpm_col = "transcript_id", "expected_count", "TPM"
            source_format = "RSEM"
        elif {"Name", "NumReads", "TPM"}.issubset(cols):
            tx_col, count_col, tpm_col = "Name", "NumReads", "TPM"
            source_format = "Salmon"
        elif {"target_id", "est_counts", "tpm"}.issubset(cols):
            tx_col, count_col, tpm_col = "target_id", "est_counts", "tpm"
            source_format = "kallisto"
        elif {"transcript", "count", "TPM"}.issubset(cols):
            tx_col, count_col, tpm_col = "transcript", "count", "TPM"
            source_format = "jcc_table"
        elif {"t_name", "cov", "FPKM"}.issubset(cols):
            tx_col = "t_name"
            source_format = "StringTie"
        else:
            for cand in ("transcript_id", "transcript", "tx", "Name", "target_id"):
                if cand in cols:
                    tx_col = cand
                    break
            if tx_col is None:
                raise ValueError(
                    f"Could not auto-detect transcript ID column in {quant_path} (columns: {list(df.columns)})"
                )

    if count_col is None and source_format != "StringTie":
        for cand in ("expected_count", "NumReads", "est_counts", "count", "counts"):
            if cand in cols:
                count_col = cand
                break

    if tpm_col is None and source_format != "StringTie":
        for cand in ("TPM", "tpm", "FPKM", "fpkm"):
            if cand in cols:
                tpm_col = cand
                break

    tx_counts = np.zeros(annotation.n_tx, dtype=np.float64)
    tx_tpm = np.zeros(annotation.n_tx, dtype=np.float64)

    tx_names = df[tx_col].astype(str).tolist()
    if source_format == "StringTie":
        cov_vals = pd.to_numeric(df["cov"], errors="coerce").fillna(0.0).to_numpy()
        tpm_vals = (
            pd.to_numeric(df["TPM"], errors="coerce").fillna(0.0).to_numpy()
            if "TPM" in cols
            else pd.to_numeric(df["FPKM"], errors="coerce").fillna(0.0).to_numpy()
        )
        raw_counts = None
    else:
        if count_col is None and tpm_col is None:
            raise ValueError(
                f"Neither count nor TPM column found in {quant_path} (columns: {list(df.columns)})"
            )
        raw_counts = (
            pd.to_numeric(df[count_col], errors="coerce").fillna(0.0).to_numpy()
            if count_col is not None
            else None
        )
        tpm_vals = (
            pd.to_numeric(df[tpm_col], errors="coerce").fillna(0.0).to_numpy()
            if tpm_col is not None
            else None
        )
        cov_vals = None

    n_matched = 0
    for idx_row, name in enumerate(tx_names):
        ti = annotation.resolve_tx_idx(name)
        if ti < 0:
            continue
        n_matched += 1
        if source_format == "StringTie":
            # Approximate fragment count proportional to coverage * length / 150
            c_val = max(0.0, float(cov_vals[idx_row])) * float(annotation.tx_lengths[ti]) / 150.0
            t_val = max(0.0, float(tpm_vals[idx_row]))
        else:
            c_val = max(0.0, float(raw_counts[idx_row])) if raw_counts is not None else -1.0
            t_val = max(0.0, float(tpm_vals[idx_row])) if tpm_vals is not None else -1.0
            if c_val < 0.0:
                c_val = t_val * float(annotation.tx_lengths[ti]) * 1e-3
            if t_val < 0.0:
                t_val = c_val / max(1.0, float(annotation.tx_lengths[ti]))
        tx_counts[ti] += c_val
        tx_tpm[ti] += t_val

    if raw_counts is not None and tpm_vals is None:
        denom = np.sum(tx_tpm)
        if denom > 0:
            tx_tpm *= 1e6 / denom

    return QuantificationData(
        tx_counts=tx_counts,
        tx_tpm=tx_tpm,
        n_matched=n_matched,
        n_input_rows=len(tx_names),
        source_format=source_format,
    )


def _assign_sj_records_to_annotation(
    records: List[Tuple[str, int, int, int, float, float]],
    annotation: ReferenceAnnotation,
    strand_specific: bool,
) -> ObservedJunctionData:
    """Map (chrom, start_1b, end_1b, strand_code, uniq, mm) records to annotated & novel junctions.

    strand_code: +1 for '+', -1 for '-', 0 for undefined/non-canonical.
    Rescues strand_code == 0 records at annotated coordinates and attributes unannotated
    splice junctions sharing exact donor/acceptor coordinates to the corresponding gene(s).
    """
    uniq_reads = np.zeros(annotation.n_junc, dtype=np.float64)
    mm_reads = np.zeros(annotation.n_junc, dtype=np.float64)
    gene_novel_uniq = np.zeros(annotation.n_genes, dtype=np.float64)
    gene_novel_mm = np.zeros(annotation.n_genes, dtype=np.float64)
    gene_novel_count = np.zeros(annotation.n_genes, dtype=np.int32)

    # Support chr-prefix normalization if needed
    annot_chroms = set(annotation.junc_chroms) | set(annotation.gene_chroms)
    chrom_alias: Dict[str, str] = {}
    for c in annot_chroms:
        chrom_alias[c] = c
        if c.startswith("chr"):
            chrom_alias.setdefault(c[3:], c)
        else:
            chrom_alias.setdefault("chr" + c, c)

    stranded_map = annotation.stranded_junc_map
    unstranded_map = annotation.unstranded_junc_map
    st_sites = annotation.stranded_site_to_genes
    un_sites = annotation.unstranded_site_to_genes

    for raw_chrom, j_start, j_end, st_code, u_cnt, m_cnt in records:
        if u_cnt <= 0 and m_cnt <= 0:
            continue
        chrom = chrom_alias.get(raw_chrom, raw_chrom)

        if strand_specific and st_code != 0:
            j_idx = stranded_map.get((chrom, j_start, j_end, st_code), -1)
            if j_idx >= 0:
                uniq_reads[j_idx] += u_cnt
                mm_reads[j_idx] += m_cnt
                continue
            # Check if coordinate is annotated on the opposite strand? Do NOT merge opposite-strand
            # canonical splice reads in strand-specific mode; check if it is a novel junction on st_code.
            g1 = st_sites.get((chrom, st_code, j_start), ())
            g2 = st_sites.get((chrom, st_code, j_end), ())
            if g1 or g2:
                matched_genes = set(g1) | set(g2)
                weight = 1.0 / len(matched_genes)
                for gi in matched_genes:
                    gene_novel_uniq[gi] += u_cnt * weight
                    gene_novel_mm[gi] += m_cnt * weight
                    if u_cnt >= 1.0:
                        gene_novel_count[gi] += 1
        else:
            # Unstranded library OR STAR strand_code == 0 (non-canonical motif rescue)
            cand_j = unstranded_map.get((chrom, j_start, j_end))
            if cand_j:
                w = 1.0 / len(cand_j) if st_code == 0 else 1.0
                # Note: in unstranded mode, jcc sums across strands and assigns total to each
                # strand's junction entry; for strand_code == 0 in stranded mode, len(cand_j) is 1
                # almost everywhere (or split evenly if sense/antisense share exact intron).
                for j_idx in cand_j:
                    uniq_reads[j_idx] += u_cnt * w
                    mm_reads[j_idx] += m_cnt * w
                continue

            g1 = un_sites.get((chrom, j_start), ())
            g2 = un_sites.get((chrom, j_end), ())
            if g1 or g2:
                matched_genes = set(g1) | set(g2)
                weight = 1.0 / len(matched_genes)
                for gi in matched_genes:
                    gene_novel_uniq[gi] += u_cnt * weight
                    gene_novel_mm[gi] += m_cnt * weight
                    if u_cnt >= 1.0:
                        gene_novel_count[gi] += 1

    return ObservedJunctionData(
        uniq_reads=uniq_reads,
        mm_reads=mm_reads,
        gene_novel_uniq=gene_novel_uniq,
        gene_novel_mm=gene_novel_mm,
        gene_novel_count=gene_novel_count,
    )


def load_star_sj(
    sj_path: str | Path,
    annotation: ReferenceAnnotation,
    strand_specific: bool = True,
) -> ObservedJunctionData:
    """Parse STAR SJ.out.tab into annotated junction counts and novel splice-site leakage."""
    records: List[Tuple[str, int, int, int, float, float]] = []
    with open(sj_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line:
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 6:
                continue
            # Support both raw 9-column STAR SJ.out.tab and 6-column pre-formatted tables
            if len(parts) >= 9 and parts[3] in ("0", "1", "2"):
                chrom = parts[0]
                start = int(parts[1])
                end = int(parts[2])
                sc = int(parts[3])
                st_code = 1 if sc == 1 else (-1 if sc == 2 else 0)
                u_cnt = float(parts[6])
                m_cnt = float(parts[7])
            else:
                if parts[1] == "start":
                    continue
                chrom = parts[0]
                start = int(parts[1])
                end = int(parts[2])
                st_raw = parts[3]
                st_code = 1 if st_raw in ("+", "1") else (-1 if st_raw in ("-", "2") else 0)
                u_cnt = float(parts[4])
                m_cnt = float(parts[5])
            records.append((chrom, start, end, st_code, u_cnt, m_cnt))

    return _assign_sj_records_to_annotation(records, annotation, strand_specific)


def _extract_aligned_blocks_and_introns_1b(
    read: pysam.AlignedSegment,
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Return 1-based closed reference blocks and 1-based closed splice introns ('N' CIGAR=3)."""
    blocks: List[Tuple[int, int]] = []
    introns: List[Tuple[int, int]] = []
    pos = read.reference_start  # 0-based
    if pos < 0 or not read.cigartuples:
        return blocks, introns

    cur_start: Optional[int] = None
    cur_end: int = pos
    for op, length in read.cigartuples:
        if op in (0, 7, 8):  # M, =, X (consumes ref & query)
            if cur_start is None:
                cur_start = pos
            pos += length
            cur_end = pos
        elif op == 2:  # D (deletion, consumes ref, part of same exon block)
            if cur_start is None:
                cur_start = pos
            pos += length
            cur_end = pos
        elif op == 3:  # N (intron splice skip)
            if cur_start is not None and cur_end > cur_start:
                blocks.append((cur_start + 1, cur_end))
                cur_start = None
            introns.append((pos + 1, pos + length))
            pos += length
        # I (1), S (4), H (5), P (6) do not consume reference

    if cur_start is not None and cur_end > cur_start:
        blocks.append((cur_start + 1, cur_end))
    return blocks, introns


def _map_blocks_to_transcript(
    blocks: List[Tuple[int, int]],
    introns: List[Tuple[int, int]],
    ex_starts: np.ndarray,
    ex_ends: np.ndarray,
    tx_strand: int,
    tx_len: int,
) -> Optional[Tuple[int, int]]:
    """Verify exon/intron compatibility and map genomic blocks to 0-based RNA [s, e] inclusive."""
    if not blocks:
        return None
    n_ex = len(ex_starts)

    # Every splice intron in the read must match an exact intron of this transcript
    if introns:
        if n_ex < 2:
            return None
        for i_start, i_end in introns:
            # Binary search for exon ending at i_start - 1
            k = int(np.searchsorted(ex_ends, i_start - 1))
            if (
                k >= n_ex - 1
                or int(ex_ends[k]) != i_start - 1
                or int(ex_starts[k + 1]) != i_end + 1
            ):
                return None

    # Every aligned reference block must lie completely inside an exon of this transcript
    first_b_start = blocks[0][0]
    last_b_end = blocks[-1][1]

    cum_before_first = 0
    first_tx_genomic_offset = -1
    last_tx_genomic_offset = -1

    cum = 0
    b_idx = 0
    n_b = len(blocks)
    for k in range(n_ex):
        es = int(ex_starts[k])
        ee = int(ex_ends[k])
        w = ee - es + 1
        while b_idx < n_b and blocks[b_idx][1] <= ee:
            bs, be = blocks[b_idx]
            if bs < es:
                return None  # Overlaps intron / upstream of exon
            if b_idx == 0:
                first_tx_genomic_offset = cum + (bs - es)
            if b_idx == n_b - 1:
                last_tx_genomic_offset = cum + (be - es)
            b_idx += 1
        if b_idx < n_b and blocks[b_idx][0] <= ee and blocks[b_idx][1] > ee:
            return None  # Spans across exon boundary into intron
        cum += w

    if b_idx != n_b or first_tx_genomic_offset < 0 or last_tx_genomic_offset < 0:
        return None

    if tx_strand > 0:
        return first_tx_genomic_offset, last_tx_genomic_offset
    else:
        s_rna = (tx_len - 1) - last_tx_genomic_offset
        e_rna = (tx_len - 1) - first_tx_genomic_offset
        return s_rna, e_rna


def _build_survival_from_hist(hist: np.ndarray) -> Tuple[np.ndarray, int, int]:
    """Convert non-negative integer-indexed read length histogram to P(R >= r) survival array."""
    nz = np.flatnonzero(hist > 0)
    if len(nz) == 0:
        # Default fallback 100bp
        surv = np.zeros(102, dtype=np.float64)
        surv[:101] = 1.0
        return surv, 100, 100

    max_r = int(nz[-1])
    total = float(np.sum(hist[: max_r + 1]))
    cdf = np.cumsum(hist[: max_r + 1]) / total
    median_r = int(np.searchsorted(cdf, 0.5))

    surv = np.zeros(max_r + 2, dtype=np.float64)
    surv[0] = 1.0
    rev_cum = np.cumsum(hist[1 : max_r + 1][::-1])[::-1] / total
    surv[1 : max_r + 1] = rev_cum
    surv[max_r + 1] = 0.0
    return surv, median_r, max_r


def scan_bam_for_bias_and_sj(
    bam_path: str | Path,
    annotation: ReferenceAnnotation,
    need_sj: bool = False,
    library_type: str = "auto",
    min_train_len: int = 400,
    max_train_len: int = 10000,
    target_well_covered_genes: int = 200,
    max_frags_per_gene: int = 1500,
    max_stream_records: int = 6_000_000,
    threads: int = 4,
    seed: int = 1,
) -> BamSampleSummary:
    """Extract single-isoform training fragments, library strandedness, read-length distributions,
    and (optionally) splice-junction counts from either indexed (.bai) or unindexed/unsorted BAMs.
    """
    bam_path = str(bam_path)
    rng = np.random.default_rng(seed)

    # Select candidate single-isoform training transcripts (relax bounds on small test GTFs)
    cand_txs = annotation.single_isoform_tx_indices(
        min_length=min_train_len, max_length=max_train_len
    )
    if len(cand_txs) < 30:
        cand_txs = annotation.single_isoform_tx_indices(min_length=150, max_length=25000)

    rlen1_hist = np.zeros(2048, dtype=np.int64)
    rlen2_hist = np.zeros(2048, dtype=np.int64)

    # Strandedness votes: sense_votes counts R1 (or SE read) matching transcript strand
    sense_votes = 0
    antisense_votes = 0
    paired_records = 0
    single_records = 0

    # Collected candidate fragments: (tx_idx, s_rna, e_rna, r1_matches_tx_strand)
    raw_frags: List[Tuple[int, int, int, bool]] = []
    per_tx_count: Dict[int, int] = {}
    well_covered_set: Set[int] = set()

    with pysam.AlignmentFile(bam_path, "rb", threads=max(1, threads)) as bam:
        bam_refs = list(bam.references)
        ref_to_tid = {r: i for i, r in enumerate(bam_refs)}
        alt_ref: Dict[str, int] = {}
        for r, tid in ref_to_tid.items():
            alt_ref[r] = tid
            if r.startswith("chr"):
                alt_ref.setdefault(r[3:], tid)
            else:
                alt_ref.setdefault("chr" + r, tid)

        has_index = False
        if not need_sj:
            try:
                has_index = bam.has_index()
            except ValueError:
                has_index = False

        if has_index and not need_sj:
            # Random-access indexed BAM path (~0.3s)
            shuffled_cands = cand_txs.copy()
            rng.shuffle(shuffled_cands)

            for ti_np in shuffled_cands:
                ti = int(ti_np)
                tid = alt_ref.get(annotation.tx_chroms[ti], -1)
                if tid < 0:
                    continue
                ref_name = bam_refs[tid]
                g_start = int(annotation.tx_genomic_start[ti])
                g_end = int(annotation.tx_genomic_end[ti])
                ex_s = annotation.exon_starts[
                    annotation.tx_exon_indptr[ti] : annotation.tx_exon_indptr[ti + 1]
                ]
                ex_e = annotation.exon_ends[
                    annotation.tx_exon_indptr[ti] : annotation.tx_exon_indptr[ti + 1]
                ]
                tx_st = int(annotation.tx_strands[ti])
                tx_len = int(annotation.tx_lengths[ti])

                mates: Dict[str, pysam.AlignedSegment] = {}
                tx_frags = 0
                for read in bam.fetch(ref_name, max(0, g_start - 1), g_end):
                    flag = read.flag
                    if flag & 0xF04:  # unmapped, secondary, qcfail, dup, supplementary
                        continue
                    qlen = read.query_length
                    if 0 < qlen < 2048:
                        if (flag & 0x80) and not (flag & 0x40):
                            rlen2_hist[qlen] += 1
                        else:
                            rlen1_hist[qlen] += 1

                    if flag & 0x1:  # paired
                        paired_records += 1
                        if (flag & 0x8) or read.reference_id != read.next_reference_id:
                            continue
                        qn = read.query_name
                        other = mates.pop(qn, None)
                        if other is None:
                            mates[qn] = read
                            continue
                        r1, r2 = (other, read) if (other.flag & 0x40) else (read, other)
                        if ((r1.flag & 0x10) != 0) == ((r2.flag & 0x10) != 0):
                            continue
                        b1, i1 = _extract_aligned_blocks_and_introns_1b(r1)
                        b2, i2 = _extract_aligned_blocks_and_introns_1b(r2)
                        m1 = _map_blocks_to_transcript(b1, i1, ex_s, ex_e, tx_st, tx_len)
                        if m1 is None:
                            continue
                        m2 = _map_blocks_to_transcript(b2, i2, ex_s, ex_e, tx_st, tx_len)
                        if m2 is None:
                            continue
                        s_rna = min(m1[0], m2[0])
                        e_rna = max(m1[1], m2[1])
                        if e_rna < s_rna:
                            continue
                        r1_strand = -1 if (r1.flag & 0x10) else 1
                        matches = r1_strand == tx_st
                        if matches:
                            sense_votes += 1
                        else:
                            antisense_votes += 1
                        if tx_frags < max_frags_per_gene:
                            raw_frags.append((ti, s_rna, e_rna, matches))
                            tx_frags += 1
                    else:
                        single_records += 1
                        b1, i1 = _extract_aligned_blocks_and_introns_1b(read)
                        m1 = _map_blocks_to_transcript(b1, i1, ex_s, ex_e, tx_st, tx_len)
                        if m1 is None:
                            continue
                        r_strand = -1 if (read.flag & 0x10) else 1
                        matches = r_strand == tx_st
                        if matches:
                            sense_votes += 1
                        else:
                            antisense_votes += 1
                        if tx_frags < max_frags_per_gene:
                            raw_frags.append((ti, m1[0], m1[1], matches))
                            tx_frags += 1

                if tx_frags >= 25:
                    well_covered_set.add(ti)
                    if (
                        len(well_covered_set) >= target_well_covered_genes
                        and (sense_votes + antisense_votes) >= 2000
                    ):
                        break
            sj_obs = None
        else:
            # Streaming BAM path: works on unsorted STAR BAMs, name-sorted BAMs, and unindexed BAMs!
            # Build 16-kb genomic bin index over single-isoform candidate genes (up to 1500 candidates)
            if len(cand_txs) > 1500:
                sub_idx = rng.choice(len(cand_txs), size=1500, replace=False)
                stream_cands = np.sort(cand_txs[sub_idx])
            else:
                stream_cands = cand_txs

            bin_shift = 14  # 16,384 bp per bin
            tid_bins: Dict[int, Dict[int, List[int]]] = {}
            tx_ex_cache: Dict[int, Tuple[np.ndarray, np.ndarray, int, int, int, int]] = {}
            for ti_np in stream_cands:
                ti = int(ti_np)
                tid = alt_ref.get(annotation.tx_chroms[ti], -1)
                if tid < 0:
                    continue
                gs = int(annotation.tx_genomic_start[ti])
                ge = int(annotation.tx_genomic_end[ti])
                b_lo = max(0, (gs - 1) >> bin_shift)
                b_hi = max(0, ge >> bin_shift)
                bmap = tid_bins.setdefault(tid, {})
                for b in range(b_lo, b_hi + 1):
                    bmap.setdefault(b, []).append(ti)
                tx_ex_cache[ti] = (
                    annotation.exon_starts[
                        annotation.tx_exon_indptr[ti] : annotation.tx_exon_indptr[ti + 1]
                    ],
                    annotation.exon_ends[
                        annotation.tx_exon_indptr[ti] : annotation.tx_exon_indptr[ti + 1]
                    ],
                    int(annotation.tx_strands[ti]),
                    int(annotation.tx_lengths[ti]),
                    gs,
                    ge,
                )

            pending_mates: Dict[Tuple[str, int], pysam.AlignedSegment] = {}
            sj_accum: Dict[Tuple[int, int, int, int], List[float]] = {}
            last_sj_qname = ""
            last_sj_seen: Set[Tuple[int, int, int]] = set()

            seen_tids: Set[int] = set()
            is_unsorted = False
            prev_tid = -1
            prev_pos = -1

            n_rec = 0
            for read in bam.fetch(until_eof=True):
                flag = read.flag
                if flag & 0xF04:
                    continue
                tid = read.reference_id
                if tid < 0:
                    continue
                pos0 = read.reference_start
                n_rec += 1

                if n_rec <= 5000:
                    if tid == prev_tid and pos0 < prev_pos:
                        is_unsorted = True
                    elif tid != prev_tid and tid in seen_tids:
                        is_unsorted = True
                    seen_tids.add(tid)
                    prev_tid = tid
                    prev_pos = pos0

                qlen = read.query_length
                if 0 < qlen < 2048 and n_rec <= 500_000:
                    if (flag & 0x80) and not (flag & 0x40):
                        rlen2_hist[qlen] += 1
                    else:
                        rlen1_hist[qlen] += 1

                if flag & 0x1:
                    paired_records += 1
                else:
                    single_records += 1

                # Optional direct BAM splice-junction counting when SJ.out.tab is not supplied
                if need_sj and read.cigartuples:
                    has_n = False
                    for op, _ in read.cigartuples:
                        if op == 3:
                            has_n = True
                            break
                    if has_n:
                        _, introns_1b = _extract_aligned_blocks_and_introns_1b(read)
                        if introns_1b:
                            qn = read.query_name
                            if qn != last_sj_qname:
                                last_sj_qname = qn
                                last_sj_seen.clear()
                            try:
                                nh = int(read.get_tag("NH"))
                            except KeyError:
                                nh = 1
                            # Transcript strand orientation of read (resolved fully after strandedness check)
                            # Encode read1-normalized strand (+1 if R1 forward / R2 reverse, else -1)
                            is_rev = (flag & 0x10) != 0
                            is_r2 = (flag & 0x80) != 0 and not (flag & 0x40)
                            r1_orient = -1 if (is_rev ^ is_r2) else 1
                            for i_s, i_e in introns_1b:
                                sj_id = (tid, i_s, i_e)
                                if sj_id in last_sj_seen:
                                    continue
                                last_sj_seen.add(sj_id)
                                acc = sj_accum.get((tid, i_s, i_e, r1_orient))
                                if acc is None:
                                    acc = [0.0, 0.0]
                                    sj_accum[(tid, i_s, i_e, r1_orient)] = acc
                                if nh == 1:
                                    acc[0] += 1.0
                                else:
                                    acc[1] += 1.0

                # Fast O(1) bin check for single-isoform training candidates
                if not need_sj or len(well_covered_set) < target_well_covered_genes:
                    bmap = tid_bins.get(tid)
                    if bmap is not None:
                        cands_here = bmap.get(pos0 >> bin_shift)
                        if cands_here:
                            pos1 = pos0 + 1
                            for ti in cands_here:
                                if per_tx_count.get(ti, 0) >= max_frags_per_gene:
                                    continue
                                ex_s, ex_e, tx_st, tx_len, gs, ge = tx_ex_cache[ti]
                                if pos1 > ge or (pos0 + max(qlen, 1)) < gs:
                                    continue
                                if flag & 0x1:
                                    if (flag & 0x8) or tid != read.next_reference_id:
                                        continue
                                    mpos1 = read.next_reference_start + 1
                                    if mpos1 < gs - 500 or mpos1 > ge + 500:
                                        continue
                                    key = (read.query_name, ti)
                                    other = pending_mates.pop(key, None)
                                    if other is None:
                                        if len(pending_mates) > 100_000:
                                            pending_mates.clear()
                                        pending_mates[key] = read
                                        continue
                                    r1, r2 = (
                                        (other, read)
                                        if (other.flag & 0x40)
                                        else (read, other)
                                    )
                                    if ((r1.flag & 0x10) != 0) == ((r2.flag & 0x10) != 0):
                                        continue
                                    b1, i1 = _extract_aligned_blocks_and_introns_1b(r1)
                                    b2, i2 = _extract_aligned_blocks_and_introns_1b(r2)
                                    m1 = _map_blocks_to_transcript(
                                        b1, i1, ex_s, ex_e, tx_st, tx_len
                                    )
                                    if m1 is None:
                                        continue
                                    m2 = _map_blocks_to_transcript(
                                        b2, i2, ex_s, ex_e, tx_st, tx_len
                                    )
                                    if m2 is None:
                                        continue
                                    s_rna = min(m1[0], m2[0])
                                    e_rna = max(m1[1], m2[1])
                                    if e_rna < s_rna:
                                        continue
                                    r1_strand = -1 if (r1.flag & 0x10) else 1
                                    matches = r1_strand == tx_st
                                    if matches:
                                        sense_votes += 1
                                    else:
                                        antisense_votes += 1
                                    raw_frags.append((ti, s_rna, e_rna, matches))
                                    cnt = per_tx_count.get(ti, 0) + 1
                                    per_tx_count[ti] = cnt
                                    if cnt == 25:
                                        well_covered_set.add(ti)
                                else:
                                    b1, i1 = _extract_aligned_blocks_and_introns_1b(read)
                                    m1 = _map_blocks_to_transcript(
                                        b1, i1, ex_s, ex_e, tx_st, tx_len
                                    )
                                    if m1 is None:
                                        continue
                                    r_strand = -1 if (read.flag & 0x10) else 1
                                    matches = r_strand == tx_st
                                    if matches:
                                        sense_votes += 1
                                    else:
                                        antisense_votes += 1
                                    raw_frags.append((ti, m1[0], m1[1], matches))
                                    cnt = per_tx_count.get(ti, 0) + 1
                                    per_tx_count[ti] = cnt
                                    if cnt == 25:
                                        well_covered_set.add(ti)

                # Early exit when SJ.out.tab is already available and bias sample is sufficient
                if not need_sj:
                    if is_unsorted and n_rec >= 1_500_000:
                        if len(well_covered_set) >= target_well_covered_genes or (
                            len(well_covered_set) >= min(60, target_well_covered_genes)
                            and len(raw_frags) >= 8_000
                        ):
                            break
                    if n_rec >= max_stream_records and len(well_covered_set) >= 20:
                        break

    is_paired = paired_records >= single_records
    tot_votes = sense_votes + antisense_votes
    sense_frac = sense_votes / tot_votes if tot_votes > 0 else 0.5

    if library_type == "auto":
        if is_paired:
            if sense_frac >= 0.75:
                resolved_lib = "ISF"
                strand_conf = sense_frac
            elif sense_frac <= 0.25:
                resolved_lib = "ISR"
                strand_conf = 1.0 - sense_frac
            else:
                resolved_lib = "IU"
                strand_conf = 1.0 - 2.0 * abs(sense_frac - 0.5)
        else:
            if sense_frac >= 0.75:
                resolved_lib = "SF"
                strand_conf = sense_frac
            elif sense_frac <= 0.25:
                resolved_lib = "SR"
                strand_conf = 1.0 - sense_frac
            else:
                resolved_lib = "U"
                strand_conf = 1.0 - 2.0 * abs(sense_frac - 0.5)
    else:
        resolved_lib = library_type.upper()
        strand_conf = max(sense_frac, 1.0 - sense_frac)

    strand_specific = resolved_lib in ("ISF", "ISR", "SF", "SR")

    # Filter training fragments strictly to the resolved strand direction
    if resolved_lib in ("ISF", "SF"):
        kept = [(t, s, e) for (t, s, e, m) in raw_frags if m]
    elif resolved_lib in ("ISR", "SR"):
        kept = [(t, s, e) for (t, s, e, m) in raw_frags if not m]
    else:
        kept = [(t, s, e) for (t, s, e, _) in raw_frags]

    if kept:
        arr = np.asarray(kept, dtype=np.int32)
        frag_tx_idx = arr[:, 0]
        frag_start = arr[:, 1]
        frag_end = arr[:, 2]
    else:
        frag_tx_idx = np.empty(0, dtype=np.int32)
        frag_start = np.empty(0, dtype=np.int32)
        frag_end = np.empty(0, dtype=np.int32)

    surv1, med1, max1 = _build_survival_from_hist(rlen1_hist)
    if is_paired and np.sum(rlen2_hist) > 0:
        surv2, med2, max2 = _build_survival_from_hist(rlen2_hist)
    else:
        surv2, med2, max2 = surv1.copy(), med1, max1

    max_r = max(max1, max2)
    if len(surv1) < max_r + 2:
        p1 = np.zeros(max_r + 2, dtype=np.float64)
        p1[: len(surv1)] = surv1
        surv1 = p1
    if len(surv2) < max_r + 2:
        p2 = np.zeros(max_r + 2, dtype=np.float64)
        p2[: len(surv2)] = surv2
        surv2 = p2

    # Finalize direct BAM junction extraction if requested
    sj_obs: Optional[ObservedJunctionData] = None
    if need_sj:
        records_sj: List[Tuple[str, int, int, int, float, float]] = []
        flip = -1 if resolved_lib in ("ISR", "SR") else (1 if resolved_lib in ("ISF", "SF") else 0)
        for (tid, i_s, i_e, r1_orient), (u_c, m_c) in sj_accum.items():
            st_code = r1_orient * flip
            records_sj.append((bam_refs[tid], i_s, i_e, st_code, u_c, m_c))
        sj_obs = _assign_sj_records_to_annotation(records_sj, annotation, strand_specific)

    return BamSampleSummary(
        library_type=resolved_lib,
        is_paired=is_paired,
        strand_specific=strand_specific,
        strand_confidence=float(strand_conf),
        median_read_length=int(round(0.5 * (med1 + med2))) if is_paired else med1,
        max_read_length=max_r,
        read1_survival=surv1,
        read2_survival=surv2,
        frag_tx_idx=frag_tx_idx,
        frag_start=frag_start,
        frag_end=frag_end,
        candidate_tx_indices=cand_txs,
        observed_sj=sj_obs,
    )
