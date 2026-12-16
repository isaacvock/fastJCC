"""Streaming GTF parser, CSR splice-graph index, and fast 2-bit FASTA sequence loader."""

from __future__ import annotations

from dataclasses import dataclass
import gzip
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pysam


# 2-bit DNA lookup table: A=0, C=1, G=2, T=3, ambiguous/N=4
_DNA_LUT = np.full(256, 4, dtype=np.uint8)
_DNA_LUT[ord("A")] = 0
_DNA_LUT[ord("a")] = 0
_DNA_LUT[ord("C")] = 1
_DNA_LUT[ord("c")] = 1
_DNA_LUT[ord("G")] = 2
_DNA_LUT[ord("g")] = 2
_DNA_LUT[ord("T")] = 3
_DNA_LUT[ord("t")] = 3
_DNA_LUT[ord("U")] = 3
_DNA_LUT[ord("u")] = 3

_REVCOMP_TRANS = bytes.maketrans(
    b"ACGTUacgtuNnRrYySsWwKkMmBbDdHhVv",
    b"TGCAAtgcaaNnYyRrSsWwMmKkVvHhDdBb",
)


def _strip_version(identifier: str) -> str:
    dot = identifier.find(".")
    return identifier[:dot] if dot > 0 else identifier


def _extract_gtf_attr(attr_str: str, key: str) -> Optional[str]:
    """Fast substring attribute extraction for GTF key \"value\" pairs."""
    needle = key + ' "'
    idx = attr_str.find(needle)
    if idx < 0:
        # Fallback for Ensembl/custom GTFs without quotes or extra whitespace
        needle2 = key + " "
        idx2 = attr_str.find(needle2)
        if idx2 < 0:
            return None
        start = idx2 + len(needle2)
        while start < len(attr_str) and attr_str[start] in (' ', '"'):
            start += 1
        end = attr_str.find(";", start)
        if end < 0:
            end = len(attr_str)
        return attr_str[start:end].strip().strip('"')
    start = idx + len(needle)
    end = attr_str.find('"', start)
    if end < 0:
        return None
    return attr_str[start:end]


@dataclass
class ReferenceAnnotation:
    """Compact CSR representation of genes, transcripts, exons, and splice junctions."""

    # Gene metadata (length = n_genes)
    gene_ids: List[str]
    gene_names: List[str]
    gene_types: List[str]
    gene_chroms: List[str]
    gene_strands: List[str]
    gene_id_to_idx: Dict[str, int]
    gene_base_to_idx: Dict[str, int]

    # Transcript metadata (length = n_tx)
    tx_ids: List[str]
    tx_gene_idx: np.ndarray  # int32[n_tx]
    tx_chroms: List[str]
    tx_strands: np.ndarray  # int8[n_tx]: +1 for '+', -1 for '-'
    tx_lengths: np.ndarray  # int32[n_tx]
    tx_genomic_start: np.ndarray  # int32[n_tx], 1-based closed
    tx_genomic_end: np.ndarray  # int32[n_tx], 1-based closed
    tx_id_to_idx: Dict[str, int]
    tx_base_to_idx: Dict[str, int]

    # Exons CSR per transcript (sorted by genomic start ascending, 1-based closed)
    tx_exon_indptr: np.ndarray  # int32[n_tx + 1]
    exon_starts: np.ndarray  # int32[n_total_exons]
    exon_ends: np.ndarray  # int32[n_total_exons]

    # Gene -> Transcript CSR
    gene_tx_indptr: np.ndarray  # int32[n_genes + 1]
    gene_tx_indices: np.ndarray  # int32[n_tx]

    # Unique annotated splice junctions (length = n_junc, 1-based closed intron coords)
    junc_chroms: List[str]
    junc_starts: np.ndarray  # int32[n_junc]
    junc_ends: np.ndarray  # int32[n_junc]
    junc_strands: np.ndarray  # int8[n_junc]: +1 for '+', -1 for '-'
    stranded_junc_map: Dict[Tuple[str, int, int, int], int]
    unstranded_junc_map: Dict[Tuple[str, int, int], List[int]]

    # Transcript -> Junction CSR (with 0-based 5'->3' left-exon-end transcript position p_j)
    tx_junc_indptr: np.ndarray  # int32[n_tx + 1]
    tx_junc_indices: np.ndarray  # int32[n_tx_junc]
    tx_junc_pos: np.ndarray  # int32[n_tx_junc], 0-based RNA offset in [0, L_t - 2]

    # Gene -> Junction CSR (sorted by genomic start ascending per gene)
    gene_junc_indptr: np.ndarray  # int32[n_genes + 1]
    gene_junc_indices: np.ndarray  # int32[n_gene_junc]
    gene_junc_labels: List[str]  # e.g. 'J1', 'J2', ...
    gene_junc_tx_strs: List[str]  # comma-joined transcript IDs per (gene, junction)

    # Splice-site lookup for attributing unannotated splice junctions to genes
    stranded_site_to_genes: Dict[Tuple[str, int, int], Tuple[int, ...]]
    unstranded_site_to_genes: Dict[Tuple[str, int], Tuple[int, ...]]

    # Optional 2-bit packed transcript sequences (loaded via load_sequences)
    seq_flat: Optional[np.ndarray] = None  # uint8[total_seq_len]
    tx_seq_indptr: Optional[np.ndarray] = None  # int64[n_tx + 1]

    @property
    def n_genes(self) -> int:
        return len(self.gene_ids)

    @property
    def n_tx(self) -> int:
        return len(self.tx_ids)

    @property
    def n_junc(self) -> int:
        return len(self.junc_starts)

    def resolve_tx_idx(self, tx_id: str) -> int:
        idx = self.tx_id_to_idx.get(tx_id, -1)
        if idx >= 0:
            return idx
        return self.tx_base_to_idx.get(_strip_version(tx_id), -1)

    def single_isoform_tx_indices(
        self,
        min_length: int = 400,
        max_length: int = 10000,
        require_multi_exon: bool = False,
    ) -> np.ndarray:
        """Return transcript indices belonging to single-isoform genes within length bounds."""
        tx_counts_per_gene = np.diff(self.gene_tx_indptr)
        one_iso_genes = np.flatnonzero(tx_counts_per_gene == 1)
        tx_idx = self.gene_tx_indices[self.gene_tx_indptr[one_iso_genes]]
        lengths = self.tx_lengths[tx_idx]
        mask = (lengths >= min_length) & (lengths <= max_length)
        if require_multi_exon:
            n_exons = (
                self.tx_exon_indptr[tx_idx + 1] - self.tx_exon_indptr[tx_idx]
            )
            mask &= n_exons >= 2
        return tx_idx[mask]

    def load_sequences(
        self,
        fasta_path: str | Path,
        tx_mask: Optional[np.ndarray] = None,
    ) -> None:
        """Extract 5'->3' spliced 2-bit sequences for selected (or all) transcripts.

        Reads each required chromosome at most once for ~1s full-human throughput.
        """
        fasta_path = str(fasta_path)
        n_tx = self.n_tx
        if tx_mask is None:
            active = np.ones(n_tx, dtype=bool)
        else:
            active = np.asarray(tx_mask, dtype=bool)

        tx_seq_indptr = np.zeros(n_tx + 1, dtype=np.int64)
        active_lengths = np.where(active, self.tx_lengths.astype(np.int64), 0)
        np.cumsum(active_lengths, out=tx_seq_indptr[1:])
        total_bases = int(tx_seq_indptr[-1])
        seq_flat = np.full(total_bases, 4, dtype=np.uint8)

        # Group active transcripts by chromosome
        chrom_to_txs: Dict[str, List[int]] = {}
        for t in np.flatnonzero(active):
            ti = int(t)
            chrom_to_txs.setdefault(self.tx_chroms[ti], []).append(ti)

        with open(fasta_path, "rb", buffering=16 * 1024 * 1024) as raw_fh:
            fai_path = Path(fasta_path + ".fai")
            if not fai_path.exists():
                pysam.faidx(fasta_path)
            fai_entries: Dict[str, Tuple[int, int, int, int]] = {}
            with open(fai_path, "rt", encoding="utf-8") as fai_fh:
                for line in fai_fh:
                    parts = line.rstrip("\r\n").split("\t")
                    if len(parts) >= 5:
                        fai_entries[parts[0]] = (
                            int(parts[1]),
                            int(parts[2]),
                            int(parts[3]),
                            int(parts[4]),
                        )

            alt_map: Dict[str, str] = {}
            for r in fai_entries:
                if r.startswith("chr"):
                    alt_map[r[3:]] = r
                else:
                    alt_map["chr" + r] = r

            for chrom, t_list in chrom_to_txs.items():
                ref_name = chrom if chrom in fai_entries else alt_map.get(chrom)
                if ref_name is None:
                    continue
                chrom_len, byte_off, line_bases, line_bytes = fai_entries[ref_name]
                n_lines = (chrom_len + line_bases - 1) // line_bases
                byte_span = n_lines * line_bytes
                raw_fh.seek(byte_off)
                chrom_bytes = raw_fh.read(byte_span).translate(None, b"\r\n")
                if len(chrom_bytes) > chrom_len:
                    chrom_bytes = chrom_bytes[:chrom_len]
                actual_len = len(chrom_bytes)

                for ti in t_list:
                    ex_s = int(self.tx_exon_indptr[ti])
                    ex_e = int(self.tx_exon_indptr[ti + 1])
                    if ex_e - ex_s == 1:
                        s0 = max(0, int(self.exon_starts[ex_s]) - 1)
                        e0 = min(actual_len, int(self.exon_ends[ex_s]))
                        raw = chrom_bytes[s0:e0]
                    else:
                        parts_b = [
                            chrom_bytes[
                                max(0, int(self.exon_starts[k]) - 1) : min(
                                    actual_len, int(self.exon_ends[k])
                                )
                            ]
                            for k in range(ex_s, ex_e)
                        ]
                        raw = b"".join(parts_b)

                    if self.tx_strands[ti] < 0:
                        raw = raw.translate(_REVCOMP_TRANS)[::-1]

                    out_s = int(tx_seq_indptr[ti])
                    out_e = int(tx_seq_indptr[ti + 1])
                    expected_len = out_e - out_s
                    arr = _DNA_LUT[np.frombuffer(raw, dtype=np.uint8)]
                    if len(arr) == expected_len:
                        seq_flat[out_s:out_e] = arr
                    elif len(arr) > 0:
                        n_copy = min(len(arr), expected_len)
                        seq_flat[out_s : out_s + n_copy] = arr[:n_copy]

        self.seq_flat = seq_flat
        self.tx_seq_indptr = tx_seq_indptr


def load_annotation(gtf_path: str | Path) -> ReferenceAnnotation:
    """Stream-parse a GTF (.gtf or .gtf.gz) into a ReferenceAnnotation."""
    gtf_path = Path(gtf_path)
    def _open_gtf(p: Path):
        if p.suffix == ".gz":
            return gzip.open(p, "rt", encoding="utf-8", errors="replace")
        return open(p, "rt", encoding="utf-8", errors="replace", buffering=16 * 1024 * 1024)

    gene_id_to_idx: Dict[str, int] = {}
    gene_ids: List[str] = []
    gene_names: List[str] = []
    gene_types: List[str] = []
    gene_chroms: List[str] = []
    gene_strands: List[str] = []

    tx_id_to_idx: Dict[str, int] = {}
    tx_ids: List[str] = []
    tx_gene_list: List[int] = []
    tx_chrom_list: List[str] = []
    tx_strand_list: List[int] = []
    tx_exons_raw: List[List[Tuple[int, int]]] = []

    with _open_gtf(gtf_path) as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            if "\texon\t" not in line and "\tgene\t" not in line:
                continue
            fields = line.rstrip("\r\n").split("\t", 8)
            if len(fields) < 9:
                continue
            ftype = fields[2]
            if ftype != "exon" and ftype != "gene":
                continue

            attrs = fields[8]
            gid = _extract_gtf_attr(attrs, "gene_id")
            if not gid:
                continue

            g_idx = gene_id_to_idx.get(gid, -1)
            if g_idx < 0:
                g_idx = len(gene_ids)
                gene_id_to_idx[gid] = g_idx
                gene_ids.append(gid)
                gname = _extract_gtf_attr(attrs, "gene_name") or gid
                gtype = (
                    _extract_gtf_attr(attrs, "gene_type")
                    or _extract_gtf_attr(attrs, "gene_biotype")
                    or "unknown"
                )
                gene_names.append(gname)
                gene_types.append(gtype)
                gene_chroms.append(fields[0])
                gene_strands.append(fields[6])
            elif ftype == "gene":
                gname = _extract_gtf_attr(attrs, "gene_name")
                if gname and gene_names[g_idx] == gid:
                    gene_names[g_idx] = gname
                continue

            if ftype != "exon":
                continue

            tid = _extract_gtf_attr(attrs, "transcript_id")
            if not tid:
                continue

            start = int(fields[3])
            end = int(fields[4])
            if end < start:
                start, end = end, start

            t_idx = tx_id_to_idx.get(tid, -1)
            if t_idx < 0:
                t_idx = len(tx_ids)
                tx_id_to_idx[tid] = t_idx
                tx_ids.append(tid)
                tx_gene_list.append(g_idx)
                tx_chrom_list.append(fields[0])
                tx_strand_list.append(-1 if fields[6] == "-" else 1)
                tx_exons_raw.append([(start, end)])
            else:
                tx_exons_raw[t_idx].append((start, end))

    n_genes = len(gene_ids)
    n_tx = len(tx_ids)

    gene_base_to_idx: Dict[str, int] = {}
    for idx, gid in enumerate(gene_ids):
        gene_base_to_idx.setdefault(_strip_version(gid), idx)

    tx_base_to_idx: Dict[str, int] = {}
    for idx, tid in enumerate(tx_ids):
        tx_base_to_idx.setdefault(_strip_version(tid), idx)

    tx_gene_idx = np.asarray(tx_gene_list, dtype=np.int32)
    tx_strands = np.asarray(tx_strand_list, dtype=np.int8)
    tx_lengths = np.zeros(n_tx, dtype=np.int32)
    tx_genomic_start = np.zeros(n_tx, dtype=np.int32)
    tx_genomic_end = np.zeros(n_tx, dtype=np.int32)

    # Build sorted exons CSR and unique junctions
    tx_exon_indptr = np.zeros(n_tx + 1, dtype=np.int32)
    flat_exon_starts: List[int] = []
    flat_exon_ends: List[int] = []

    stranded_junc_map: Dict[Tuple[str, int, int, int], int] = {}
    unstranded_junc_map: Dict[Tuple[str, int, int], List[int]] = {}
    junc_chroms: List[str] = []
    junc_starts_list: List[int] = []
    junc_ends_list: List[int] = []
    junc_strands_list: List[int] = []

    tx_junc_indptr = np.zeros(n_tx + 1, dtype=np.int32)
    tx_junc_indices_list: List[int] = []
    tx_junc_pos_list: List[int] = []

    # Track per-(gene, junction) participating transcripts
    gene_to_junc_txs: List[Dict[int, List[str]]] = [
        {} for _ in range(n_genes)
    ]

    # Splice site -> genes sets
    stranded_sites: Dict[Tuple[str, int, int], Set[int]] = {}
    unstranded_sites: Dict[Tuple[str, int], Set[int]] = {}

    for ti in range(n_tx):
        exons = tx_exons_raw[ti]
        if len(exons) > 1:
            exons.sort(key=lambda x: x[0])
            # Deduplicate or merge overlapping exons within the same transcript
            merged: List[Tuple[int, int]] = [exons[0]]
            for s, e in exons[1:]:
                ps, pe = merged[-1]
                if s <= pe + 1:
                    if e > pe:
                        merged[-1] = (ps, e)
                else:
                    merged.append((s, e))
            exons = merged

        tx_genomic_start[ti] = exons[0][0]
        tx_genomic_end[ti] = exons[-1][1]

        total_len = 0
        for s, e in exons:
            flat_exon_starts.append(s)
            flat_exon_ends.append(e)
            total_len += e - s + 1
        tx_lengths[ti] = total_len
        tx_exon_indptr[ti + 1] = len(flat_exon_starts)

        n_ex = len(exons)
        if n_ex >= 2:
            chrom = tx_chrom_list[ti]
            st_int = int(tx_strands[ti])
            gi = int(tx_gene_idx[ti])
            tid_str = tx_ids[ti]
            cum_genomic = 0
            for k in range(n_ex - 1):
                s_k, e_k = exons[k]
                s_next, _ = exons[k + 1]
                cum_genomic += e_k - s_k + 1
                j_start = e_k + 1
                j_end = s_next - 1
                if j_end < j_start:
                    continue

                key = (chrom, j_start, j_end, st_int)
                j_idx = stranded_junc_map.get(key, -1)
                if j_idx < 0:
                    j_idx = len(junc_starts_list)
                    stranded_junc_map[key] = j_idx
                    junc_chroms.append(chrom)
                    junc_starts_list.append(j_start)
                    junc_ends_list.append(j_end)
                    junc_strands_list.append(st_int)
                    unstranded_junc_map.setdefault(
                        (chrom, j_start, j_end), []
                    ).append(j_idx)

                # 0-based RNA coordinate p_j just before splice junction (5'->3')
                if st_int > 0:
                    p_j = cum_genomic - 1
                else:
                    p_j = (total_len - cum_genomic) - 1

                tx_junc_indices_list.append(j_idx)
                tx_junc_pos_list.append(p_j)
                gene_to_junc_txs[gi].setdefault(j_idx, []).append(tid_str)

                # Record exact donor and acceptor splice sites for novel-SJ lookup
                stranded_sites.setdefault((chrom, st_int, j_start), set()).add(gi)
                stranded_sites.setdefault((chrom, st_int, j_end), set()).add(gi)
                unstranded_sites.setdefault((chrom, j_start), set()).add(gi)
                unstranded_sites.setdefault((chrom, j_end), set()).add(gi)

        tx_junc_indptr[ti + 1] = len(tx_junc_indices_list)

    # Build Gene -> Transcript CSR
    gene_tx_counts = np.bincount(tx_gene_idx, minlength=n_genes).astype(np.int32)
    gene_tx_indptr = np.zeros(n_genes + 1, dtype=np.int32)
    np.cumsum(gene_tx_counts, out=gene_tx_indptr[1:])
    gene_tx_indices = np.argsort(tx_gene_idx, kind="stable").astype(np.int32)

    # Build Gene -> Junction CSR (sorted by genomic intron start per gene)
    junc_starts_arr = np.asarray(junc_starts_list, dtype=np.int32)
    junc_ends_arr = np.asarray(junc_ends_list, dtype=np.int32)
    junc_strands_arr = np.asarray(junc_strands_list, dtype=np.int8)

    gene_junc_indptr = np.zeros(n_genes + 1, dtype=np.int32)
    gene_junc_indices_list: List[int] = []
    gene_junc_labels: List[str] = []
    gene_junc_tx_strs: List[str] = []

    for gi in range(n_genes):
        jmap = gene_to_junc_txs[gi]
        if jmap:
            sorted_j = sorted(
                jmap.keys(),
                key=lambda j: (int(junc_starts_arr[j]), int(junc_ends_arr[j])),
            )
            for rank, j_idx in enumerate(sorted_j, start=1):
                gene_junc_indices_list.append(j_idx)
                gene_junc_labels.append(f"J{rank}")
                gene_junc_tx_strs.append(",".join(jmap[j_idx]))
        gene_junc_indptr[gi + 1] = len(gene_junc_indices_list)

    stranded_site_to_genes = {
        k: tuple(sorted(v)) for k, v in stranded_sites.items()
    }
    unstranded_site_to_genes = {
        k: tuple(sorted(v)) for k, v in unstranded_sites.items()
    }

    return ReferenceAnnotation(
        gene_ids=gene_ids,
        gene_names=gene_names,
        gene_types=gene_types,
        gene_chroms=gene_chroms,
        gene_strands=gene_strands,
        gene_id_to_idx=gene_id_to_idx,
        gene_base_to_idx=gene_base_to_idx,
        tx_ids=tx_ids,
        tx_gene_idx=tx_gene_idx,
        tx_chroms=tx_chrom_list,
        tx_strands=tx_strands,
        tx_lengths=tx_lengths,
        tx_genomic_start=tx_genomic_start,
        tx_genomic_end=tx_genomic_end,
        tx_id_to_idx=tx_id_to_idx,
        tx_base_to_idx=tx_base_to_idx,
        tx_exon_indptr=tx_exon_indptr,
        exon_starts=np.asarray(flat_exon_starts, dtype=np.int32),
        exon_ends=np.asarray(flat_exon_ends, dtype=np.int32),
        gene_tx_indptr=gene_tx_indptr,
        gene_tx_indices=gene_tx_indices,
        junc_chroms=junc_chroms,
        junc_starts=junc_starts_arr,
        junc_ends=junc_ends_arr,
        junc_strands=junc_strands_arr,
        stranded_junc_map=stranded_junc_map,
        unstranded_junc_map=unstranded_junc_map,
        tx_junc_indptr=tx_junc_indptr,
        tx_junc_indices=np.asarray(tx_junc_indices_list, dtype=np.int32),
        tx_junc_pos=np.asarray(tx_junc_pos_list, dtype=np.int32),
        gene_junc_indptr=gene_junc_indptr,
        gene_junc_indices=np.asarray(gene_junc_indices_list, dtype=np.int32),
        gene_junc_labels=gene_junc_labels,
        gene_junc_tx_strs=gene_junc_tx_strs,
        stranded_site_to_genes=stranded_site_to_genes,
        unstranded_site_to_genes=unstranded_site_to_genes,
    )
