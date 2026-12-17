"""Strand-aware RNA-seq fragment bias modeling (FLD, 5'/3' VLMM, GC & positional splines)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Optional, Tuple

import numba as nb
import numpy as np
from scipy.stats import gaussian_kde

from .annotation import ReferenceAnnotation
from .io import BamSampleSummary


# Cufflinks / Roberts et al. (2011) / alpine 21-bp VLMM Markov order profile
# Offset index i in 0..20 corresponds to delta = i - 8 around fragment end
VLMM_ORDERS = np.array(
    [0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 0, 0],
    dtype=np.int32,
)

SPLINE_GRID_SIZE = 2049


@dataclass
class FragmentBiasModel:
    """Fitted sample-specific fragment sequence, GC, positional, and length bias model."""

    library_type: str
    is_paired: bool
    strand_specific: bool
    min_frag_len: int
    max_frag_len: int
    mean_frag_len: float
    # log(d_frag(l)) indexed by (l - min_frag_len) for l in [min_frag_len, max_frag_len]
    log_fraglen_prob: np.ndarray  # float64[max_frag_len - min_frag_len + 1]
    # Empirical mate read-length survival functions P(R >= r)
    read1_survival: np.ndarray  # float64[max_r + 2]
    read2_survival: np.ndarray  # float64[max_r + 2]
    # VLMM log-ratio tables: shape (21, 3, 64) -> [pos_i, eff_order (0,1,2), kmer_code (0..63)]
    vlmm_fivep_logratio: np.ndarray  # float64[21, 3, 64]
    vlmm_threep_logratio: np.ndarray  # float64[21, 3, 64]
    # Pre-tabulated natural cubic spline curves on uniform [0, 1] grid of size SPLINE_GRID_SIZE
    gc_spline_grid: np.ndarray  # float64[SPLINE_GRID_SIZE]
    relpos_spline_grid: np.ndarray  # float64[SPLINE_GRID_SIZE]
    spline_coefs: np.ndarray  # float64[8] (4 GC + 4 RelPos)
    train_tx_indices: np.ndarray  # int32[n_train_genes]
    n_train_fragments: int
    train_gene_ids: Tuple[str, ...] = ()

    def save_npz(self, path: str | Path) -> None:
        meta = json.dumps(
            {
                "library_type": self.library_type,
                "is_paired": self.is_paired,
                "strand_specific": self.strand_specific,
                "min_frag_len": self.min_frag_len,
                "max_frag_len": self.max_frag_len,
                "mean_frag_len": self.mean_frag_len,
                "n_train_fragments": self.n_train_fragments,
                "train_gene_ids": list(self.train_gene_ids),
            }
        )
        np.savez_compressed(
            path,
            meta=np.array([meta]),
            log_fraglen_prob=self.log_fraglen_prob,
            read1_survival=self.read1_survival,
            read2_survival=self.read2_survival,
            vlmm_fivep_logratio=self.vlmm_fivep_logratio,
            vlmm_threep_logratio=self.vlmm_threep_logratio,
            gc_spline_grid=self.gc_spline_grid,
            relpos_spline_grid=self.relpos_spline_grid,
            spline_coefs=self.spline_coefs,
            train_tx_indices=self.train_tx_indices,
        )

    @classmethod
    def load_npz(cls, path: str | Path) -> "FragmentBiasModel":
        """Load a previously fitted FragmentBiasModel from a .bias_model.npz archive."""
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(str(archive["meta"][0]))
            return cls(
                library_type=str(meta["library_type"]),
                is_paired=bool(meta["is_paired"]),
                strand_specific=bool(meta["strand_specific"]),
                min_frag_len=int(meta["min_frag_len"]),
                max_frag_len=int(meta["max_frag_len"]),
                mean_frag_len=float(meta["mean_frag_len"]),
                log_fraglen_prob=np.array(archive["log_fraglen_prob"], dtype=np.float64),
                read1_survival=np.array(archive["read1_survival"], dtype=np.float64),
                read2_survival=np.array(archive["read2_survival"], dtype=np.float64),
                vlmm_fivep_logratio=np.array(archive["vlmm_fivep_logratio"], dtype=np.float64),
                vlmm_threep_logratio=np.array(archive["vlmm_threep_logratio"], dtype=np.float64),
                gc_spline_grid=np.array(archive["gc_spline_grid"], dtype=np.float64),
                relpos_spline_grid=np.array(archive["relpos_spline_grid"], dtype=np.float64),
                spline_coefs=np.array(archive["spline_coefs"], dtype=np.float64),
                train_tx_indices=np.array(archive["train_tx_indices"], dtype=np.int32),
                n_train_fragments=int(meta["n_train_fragments"]),
                train_gene_ids=tuple(str(g) for g in meta.get("train_gene_ids", [])),
            )


def natural_cubic_spline_basis(
    x: np.ndarray,
    knots: Tuple[float, ...] = (0.4, 0.5, 0.6),
    boundary_knots: Tuple[float, float] = (0.0, 1.0),
) -> np.ndarray:
    """Evaluate orthonormalized 4-df natural cubic spline basis (no intercept) on [b0, b1]."""
    x = np.asarray(x, dtype=np.float64)
    b0, b1 = boundary_knots
    all_k = [b0] + list(knots)
    K = len(knots)

    def _d(u: np.ndarray, xi: float) -> np.ndarray:
        t1 = np.maximum(0.0, u - xi)
        t2 = np.maximum(0.0, u - b1)
        return (t1 * t1 * t1 - t2 * t2 * t2) / (b1 - xi)

    def _raw_basis(u: np.ndarray) -> np.ndarray:
        d_last = _d(u, all_k[-1])
        cols = [u - b0]
        for k in range(K):
            cols.append(_d(u, all_k[k]) - d_last)
        return np.column_stack(cols)

    # Orthonormalize against a fixed reference grid on [b0, b1] (centered, no intercept)
    ref_u = np.linspace(b0, b1, 257, dtype=np.float64)
    ref_mat = _raw_basis(ref_u)
    ref_mean = np.mean(ref_mat, axis=0)
    ref_centered = ref_mat - ref_mean[None, :]
    _, R_qr = np.linalg.qr(ref_centered, mode="reduced")
    scale = np.sqrt(float(len(ref_u)))

    raw_x = _raw_basis(x) - ref_mean[None, :]
    return np.linalg.solve(R_qr.T, (raw_x * scale).T).T


@nb.njit(cache=True)
def _accumulate_background_kmers(
    seq_flat: np.ndarray,
    tx_seq_indptr: np.ndarray,
    train_txs: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Count background 1-mers, 2-mers, and 3-mers across training transcript sequences."""
    c1 = np.zeros(4, dtype=np.float64)
    c2 = np.zeros(16, dtype=np.float64)
    c3 = np.zeros(64, dtype=np.float64)

    for idx in range(len(train_txs)):
        ti = train_txs[idx]
        s0 = tx_seq_indptr[ti]
        e0 = tx_seq_indptr[ti + 1]
        L = e0 - s0
        for p in range(L):
            b0 = seq_flat[s0 + p]
            if b0 >= 4:
                continue
            c1[b0] += 1.0
            if p >= 1:
                b_prev1 = seq_flat[s0 + p - 1]
                if b_prev1 < 4:
                    c2[(b_prev1 << 2) | b0] += 1.0
                    if p >= 2:
                        b_prev2 = seq_flat[s0 + p - 2]
                        if b_prev2 < 4:
                            c3[(b_prev2 << 4) | (b_prev1 << 2) | b0] += 1.0
    return c1, c2, c3


@nb.njit(cache=True)
def _accumulate_positional_vlmm_counts(
    seq_flat: np.ndarray,
    tx_seq_indptr: np.ndarray,
    frag_tx: np.ndarray,
    frag_pos: np.ndarray,
    is_three_prime: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Accumulate observed positional 1-mer, 2-mer, 3-mer counts around 5' or 3' fragment ends."""
    obs1 = np.zeros((21, 4), dtype=np.float64)
    obs2 = np.zeros((21, 16), dtype=np.float64)
    obs3 = np.zeros((21, 64), dtype=np.float64)

    for f in range(len(frag_tx)):
        ti = frag_tx[f]
        s0 = tx_seq_indptr[ti]
        e0 = tx_seq_indptr[ti + 1]
        L = e0 - s0
        p = frag_pos[f]
        # Follow alpine: exclude exact transcript boundary bases 0 and L-1
        if p <= 0 or p >= L - 1:
            continue

        if not is_three_prime:
            if p < 8 or p + 12 >= L:
                continue
            for i in range(21):
                q = p + (i - 8)
                b0 = seq_flat[s0 + q]
                if b0 >= 4:
                    continue
                obs1[i, b0] += 1.0
                b_m1 = seq_flat[s0 + q - 1] if q >= 1 else 4
                if b_m1 < 4:
                    obs2[i, (b_m1 << 2) | b0] += 1.0
                    b_m2 = seq_flat[s0 + q - 2] if q >= 2 else 4
                    if b_m2 < 4:
                        obs3[i, (b_m2 << 4) | (b_m1 << 2) | b0] += 1.0
        else:
            if p - 12 < 0 or p + 8 >= L:
                continue
            for i in range(21):
                q = p - (i - 8)
                raw0 = seq_flat[s0 + q]
                if raw0 >= 4:
                    continue
                b0 = 3 - raw0
                obs1[i, b0] += 1.0
                raw_m1 = seq_flat[s0 + q + 1] if q + 1 < L else 4
                if raw_m1 < 4:
                    b_m1 = 3 - raw_m1
                    obs2[i, (b_m1 << 2) | b0] += 1.0
                    raw_m2 = seq_flat[s0 + q + 2] if q + 2 < L else 4
                    if raw_m2 < 4:
                        b_m2 = 3 - raw_m2
                        obs3[i, (b_m2 << 4) | (b_m1 << 2) | b0] += 1.0

    return obs1, obs2, obs3


def _build_vlmm_logratio_table(
    obs1: np.ndarray,
    obs2: np.ndarray,
    obs3: np.ndarray,
    bg1: np.ndarray,
    bg2: np.ndarray,
    bg3: np.ndarray,
    pseudocount: float = 1.0,
) -> np.ndarray:
    """Construct (21, 3, 64) log(obs / exp) conditional Markov transition table."""
    table = np.zeros((21, 3, 64), dtype=np.float64)

    # Expected conditional probabilities with pseudocount=1 matching alpine::vlmm.R
    exp0 = (bg1 + pseudocount) / np.sum(bg1 + pseudocount)  # shape (4,)

    bg2_pc = (bg2 + pseudocount).reshape(4, 4)
    exp1 = (bg2_pc / np.sum(bg2_pc, axis=1, keepdims=True)).reshape(16)

    bg3_pc = (bg3 + pseudocount).reshape(16, 4)
    exp2 = (bg3_pc / np.sum(bg3_pc, axis=1, keepdims=True)).reshape(64)

    for i in range(21):
        # Order 0
        o0 = (obs1[i] + pseudocount) / np.sum(obs1[i] + pseudocount)
        table[i, 0, :4] = np.log(o0 / exp0)

        # Order 1
        o1_mat = (obs2[i] + pseudocount).reshape(4, 4)
        o1 = (o1_mat / np.sum(o1_mat, axis=1, keepdims=True)).reshape(16)
        table[i, 1, :16] = np.log(o1 / exp1)

        # Order 2
        o2_mat = (obs3[i] + pseudocount).reshape(16, 4)
        o2 = (o2_mat / np.sum(o2_mat, axis=1, keepdims=True)).reshape(64)
        table[i, 2, :64] = np.log(o2 / exp2)

    return table


@nb.njit(cache=True)
def compute_tx_vlmm_profiles(
    seq: np.ndarray,
    vlmm_fivep: np.ndarray,
    vlmm_threep: np.ndarray,
    vlmm_orders: np.ndarray,
    eval_threep: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute O(L) 5' and 3' VLMM log-bias arrays alpha5[0..L-1] and alpha3[0..L-1]."""
    L = len(seq)
    alpha5 = np.zeros(L, dtype=np.float64)
    alpha3 = np.zeros(L, dtype=np.float64)

    for s in range(L):
        acc = 0.0
        for i in range(21):
            q = s + (i - 8)
            if q < 0 or q >= L:
                continue
            b0 = seq[q]
            if b0 >= 4:
                continue
            target_ord = vlmm_orders[i]
            if target_ord == 0 or q == 0:
                acc += vlmm_fivep[i, 0, b0]
            elif target_ord == 1 or q == 1:
                b1 = seq[q - 1]
                if b1 < 4:
                    acc += vlmm_fivep[i, 1, (b1 << 2) | b0]
                else:
                    acc += vlmm_fivep[i, 0, b0]
            else:
                b1 = seq[q - 1]
                b2 = seq[q - 2]
                if b1 < 4 and b2 < 4:
                    acc += vlmm_fivep[i, 2, (b2 << 4) | (b1 << 2) | b0]
                elif b1 < 4:
                    acc += vlmm_fivep[i, 1, (b1 << 2) | b0]
                else:
                    acc += vlmm_fivep[i, 0, b0]
        alpha5[s] = acc

    if eval_threep:
        for e in range(L):
            acc = 0.0
            for i in range(21):
                q = e - (i - 8)
                if q < 0 or q >= L:
                    continue
                raw0 = seq[q]
                if raw0 >= 4:
                    continue
                b0 = 3 - raw0
                target_ord = vlmm_orders[i]
                if target_ord == 0 or q == L - 1:
                    acc += vlmm_threep[i, 0, b0]
                elif target_ord == 1 or q == L - 2:
                    raw1 = seq[q + 1]
                    if raw1 < 4:
                        acc += vlmm_threep[i, 1, ((3 - raw1) << 2) | b0]
                    else:
                        acc += vlmm_threep[i, 0, b0]
                else:
                    raw1 = seq[q + 1]
                    raw2 = seq[q + 2]
                    if raw1 < 4 and raw2 < 4:
                        acc += vlmm_threep[
                            i, 2, ((3 - raw2) << 4) | ((3 - raw1) << 2) | b0
                        ]
                    elif raw1 < 4:
                        acc += vlmm_threep[i, 1, ((3 - raw1) << 2) | b0]
                    else:
                        acc += vlmm_threep[i, 0, b0]
            alpha3[e] = acc

    return alpha5, alpha3


def _fit_profiled_poisson_splines(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    offset: np.ndarray,
    gene_group: np.ndarray,
    n_groups: int,
    ridge: float = 1e-3,
    max_iter: int = 15,
    tol: float = 1e-8,
) -> np.ndarray:
    """Solve weighted Poisson GLM with per-gene fixed intercepts profiled out analytically.

    Reduces an (8 + n_groups)-parameter GLM to a strictly concave 8x8 Newton system.
    """
    p = X.shape[1]
    beta = np.zeros(p, dtype=np.float64)
    wy = w * y
    Y_g = np.bincount(gene_group, weights=wy, minlength=n_groups)
    valid_g = Y_g > 0
    if not np.any(valid_g):
        return beta

    for _ in range(max_iter):
        lin = offset + X @ beta
        # Stabilize exponentials per gene group
        lin_clipped = np.clip(lin, -50.0, 50.0)
        u = w * np.exp(lin_clipped)
        Z_g = np.bincount(gene_group, weights=u, minlength=n_groups)
        scale_g = np.where(Z_g > 0, Y_g / np.maximum(Z_g, 1e-300), 0.0)
        mu = u * scale_g[gene_group]

        # Gradient: X^T (w*y - mu) - ridge * beta
        grad = X.T @ (wy - mu) - ridge * beta

        # Profiled Hessian: X^T diag(mu) X - sum_g (1/Y_g) (X_g^T mu_g)(X_g^T mu_g)^T + ridge * I
        H = (X * mu[:, None]).T @ X + ridge * np.eye(p)
        G_mat = np.zeros((n_groups, p), dtype=np.float64)
        for col in range(p):
            G_mat[:, col] = np.bincount(gene_group, weights=mu * X[:, col], minlength=n_groups)
        inv_Y = np.where(valid_g, 1.0 / np.maximum(Y_g, 1e-12), 0.0)
        H -= (G_mat * inv_Y[:, None]).T @ G_mat

        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            break

        # Damped step check if needed
        step = np.clip(step, -2.0, 2.0)
        beta += step
        if float(np.max(np.abs(step))) < tol:
            break

    return beta


def fit_bias_model(
    annotation: ReferenceAnnotation,
    bam_summary: BamSampleSummary,
    max_train_genes: int = 200,
    min_frags_per_train_gene: int = 20,
    min_frag_len: Optional[int] = None,
    max_frag_len: Optional[int] = None,
    downsample_zeros: int = 200,
    min_zeros_per_gene: int = 700,
    seed: int = 1,
) -> FragmentBiasModel:
    """Fit full alpine-inspired strand-aware fragment bias model on single-isoform genes."""
    if annotation.seq_flat is None or annotation.tx_seq_indptr is None:
        raise RuntimeError("annotation.load_sequences(fasta_path) must be called before fit_bias_model.")

    rng = np.random.default_rng(seed)
    frag_tx = bam_summary.frag_tx_idx
    frag_s = bam_summary.frag_start
    frag_e = bam_summary.frag_end
    is_paired = bam_summary.is_paired

    # Fallback uniform bias model if almost no training fragments exist
    if len(frag_tx) < 30:
        med_r = max(50, bam_summary.median_read_length)
        l_min = min_frag_len or med_r
        l_max = max_frag_len or max(l_min + 20, int(med_r * 2.5))
        probs = np.ones(l_max - l_min + 1, dtype=np.float64) / (l_max - l_min + 1)
        return FragmentBiasModel(
            library_type=bam_summary.library_type,
            is_paired=is_paired,
            strand_specific=bam_summary.strand_specific,
            min_frag_len=l_min,
            max_frag_len=l_max,
            mean_frag_len=0.5 * (l_min + l_max),
            log_fraglen_prob=np.log(probs),
            read1_survival=bam_summary.read1_survival,
            read2_survival=bam_summary.read2_survival,
            vlmm_fivep_logratio=np.zeros((21, 3, 64), dtype=np.float64),
            vlmm_threep_logratio=np.zeros((21, 3, 64), dtype=np.float64),
            gc_spline_grid=np.zeros(SPLINE_GRID_SIZE, dtype=np.float64),
            relpos_spline_grid=np.zeros(SPLINE_GRID_SIZE, dtype=np.float64),
            spline_coefs=np.zeros(8, dtype=np.float64),
            train_tx_indices=np.empty(0, dtype=np.int32),
            n_train_fragments=len(frag_tx),
        )

    # 1. Empirical fragment length distribution (quantiles 1%..99% for PE, or median R for SE)
    raw_widths = (frag_e - frag_s + 1).astype(np.float64)
    # Filter implausible genomic artifacts (e.g. > 2000 bp unspliced chimeras)
    reasonable = (raw_widths >= 30) & (raw_widths <= 2000)
    if np.sum(reasonable) >= 30:
        clean_widths = raw_widths[reasonable]
    else:
        clean_widths = raw_widths

    if is_paired:
        q_lo, q_hi = np.quantile(clean_widths, [0.025, 0.975])
        l_min = int(min_frag_len) if min_frag_len is not None else max(35, int(np.floor(q_lo)))
        l_max = int(max_frag_len) if max_frag_len is not None else max(l_min + 10, int(np.ceil(q_hi)))
        in_bounds = clean_widths[(clean_widths >= l_min) & (clean_widths <= l_max)]
        if len(in_bounds) >= 20 and np.std(in_bounds) > 1.0:
            kde_sample = (
                rng.choice(in_bounds, size=25000, replace=False)
                if len(in_bounds) > 25000
                else in_bounds
            )
            kde = gaussian_kde(kde_sample)
            grid_l = np.arange(l_min, l_max + 1, dtype=np.float64)
            dens = kde(grid_l) + 1e-6
            dens /= np.sum(dens)
        else:
            grid_l = np.arange(l_min, l_max + 1, dtype=np.float64)
            dens = np.ones_like(grid_l) / len(grid_l)
        mean_frag_len = float(np.sum(grid_l * dens))
        log_fraglen_prob = np.log(dens)
    else:
        # Single-end: model effective fragment window around median read length / ~200bp
        med_r = max(35, bam_summary.median_read_length)
        l_min = med_r
        l_max = med_r
        mean_frag_len = float(med_r)
        log_fraglen_prob = np.zeros(1, dtype=np.float64)

    # Filter fragments to [l_min, l_max] (for PE) and select training single-isoform genes
    if is_paired:
        keep_f = (raw_widths >= l_min) & (raw_widths <= l_max)
        f_tx = frag_tx[keep_f]
        f_s = frag_s[keep_f]
        f_e = frag_e[keep_f]
    else:
        f_tx = frag_tx
        f_s = frag_s
        f_e = np.minimum(
            annotation.tx_lengths[frag_tx] - 1, frag_s + l_min - 1
        ).astype(np.int32)

    uniq_txs, counts_per_tx = np.unique(f_tx, return_counts=True)
    eligible = uniq_txs[
        (counts_per_tx >= min_frags_per_train_gene)
        & (annotation.tx_lengths[uniq_txs] >= l_min + 10)
    ]
    if len(eligible) < 5:
        eligible = uniq_txs[
            (counts_per_tx >= 5) & (annotation.tx_lengths[uniq_txs] >= l_min + 2)
        ]

    if len(eligible) > max_train_genes:
        chosen = rng.choice(eligible, size=max_train_genes, replace=False)
        train_txs = np.sort(chosen).astype(np.int32)
    else:
        train_txs = np.sort(eligible).astype(np.int32)

    if len(train_txs) < 2:
        return FragmentBiasModel(
            library_type=bam_summary.library_type,
            is_paired=is_paired,
            strand_specific=bam_summary.strand_specific,
            min_frag_len=l_min,
            max_frag_len=l_max,
            mean_frag_len=mean_frag_len,
            log_fraglen_prob=log_fraglen_prob,
            read1_survival=bam_summary.read1_survival,
            read2_survival=bam_summary.read2_survival,
            vlmm_fivep_logratio=np.zeros((21, 3, 64), dtype=np.float64),
            vlmm_threep_logratio=np.zeros((21, 3, 64), dtype=np.float64),
            gc_spline_grid=np.zeros(SPLINE_GRID_SIZE, dtype=np.float64),
            relpos_spline_grid=np.zeros(SPLINE_GRID_SIZE, dtype=np.float64),
            spline_coefs=np.zeros(8, dtype=np.float64),
            train_tx_indices=train_txs,
            n_train_fragments=len(f_tx),
        )

    train_set = set(int(x) for x in train_txs)
    in_train = np.array([int(t) in train_set for t in f_tx], dtype=bool)
    f_tx = f_tx[in_train]
    f_s = f_s[in_train]
    f_e = f_e[in_train]

    # Cap fragments per training gene to target_fpbp = 0.4 * L_t (matching alpine::fitBiasModels)
    order_tx = np.argsort(f_tx, kind="stable")
    f_tx = f_tx[order_tx]
    f_s = f_s[order_tx]
    f_e = f_e[order_tx]

    boundaries = np.flatnonzero(np.concatenate(([True], f_tx[1:] != f_tx[:-1], [True])))
    ds_indices = []
    for b_idx in range(len(boundaries) - 1):
        i0 = int(boundaries[b_idx])
        i1 = int(boundaries[b_idx + 1])
        ti = int(f_tx[i0])
        L_t = int(annotation.tx_lengths[ti])
        cap = max(30, int(round(0.4 * L_t)))
        if (i1 - i0) > cap:
            sel = rng.choice(np.arange(i0, i1), size=cap, replace=False)
            ds_indices.append(np.sort(sel))
        else:
            ds_indices.append(np.arange(i0, i1))

    keep_idx = np.concatenate(ds_indices)
    f_tx = f_tx[keep_idx]
    f_s = f_s[keep_idx]
    f_e = f_e[keep_idx]

    # 2. Fit 5' and 3' VLMMs on training single-isoform sequences and observed ends
    bg1, bg2, bg3 = _accumulate_background_kmers(
        annotation.seq_flat, annotation.tx_seq_indptr, train_txs
    )
    obs5_1, obs5_2, obs5_3 = _accumulate_positional_vlmm_counts(
        annotation.seq_flat, annotation.tx_seq_indptr, f_tx, f_s, False
    )
    vlmm_fivep = _build_vlmm_logratio_table(obs5_1, obs5_2, obs5_3, bg1, bg2, bg3)

    if is_paired:
        obs3_1, obs3_2, obs3_3 = _accumulate_positional_vlmm_counts(
            annotation.seq_flat, annotation.tx_seq_indptr, f_tx, f_e, True
        )
        vlmm_threep = _build_vlmm_logratio_table(obs3_1, obs3_2, obs3_3, bg1, bg2, bg3)
    else:
        vlmm_threep = np.zeros((21, 3, 64), dtype=np.float64)

    # 3. Build downsampled Poisson GLM dataset (positive fragments + weighted zero fragments)
    boundaries = np.flatnonzero(np.concatenate(([True], f_tx[1:] != f_tx[:-1], [True])))
    gc_list = []
    relpos_list = []
    y_list = []
    w_list = []
    off_list = []
    grp_list = []

    n_valid_groups = 0
    for b_idx in range(len(boundaries) - 1):
        i0 = int(boundaries[b_idx])
        i1 = int(boundaries[b_idx + 1])
        ti = int(f_tx[i0])
        seq_s = int(annotation.tx_seq_indptr[ti])
        seq_e = int(annotation.tx_seq_indptr[ti + 1])
        seq = annotation.seq_flat[seq_s:seq_e]
        L_t = len(seq)
        l_hi = min(l_max, L_t - 2) if is_paired else min(l_min, L_t - 2)
        if l_hi < l_min:
            continue

        # Exclude s == 0 and e == L_t - 1 as in alpine::fitBiasModels
        s_obs = f_s[i0:i1]
        e_obs = f_e[i0:i1]
        interior = (s_obs > 0) & (e_obs < L_t - 1) & ((e_obs - s_obs + 1) <= l_hi)
        s_obs = s_obs[interior]
        e_obs = e_obs[interior]
        if len(s_obs) < 10:
            continue

        # Collapse duplicate observed (s, e) fragments into counts
        keys_obs = s_obs.astype(np.int64) * L_t + e_obs.astype(np.int64)
        uniq_keys, pos_counts = np.unique(keys_obs, return_counts=True)
        pos_s = (uniq_keys // L_t).astype(np.int32)
        pos_e = (uniq_keys % L_t).astype(np.int32)

        # Total number of valid interior candidate (s, e) pairs for s in [1, L_t - 2], l in [l_min, l_hi]
        # Valid starts s >= 1 with s + l - 1 <= L_t - 2  =>  1 <= s <= L_t - 1 - l -> count = max(0, L_t - 1 - l)
        lengths_possible = np.arange(l_min, l_hi + 1, dtype=np.int64)
        starts_per_len = np.maximum(0, (L_t - 1) - lengths_possible)
        total_cand = int(np.sum(starts_per_len))
        sumzero = max(0, total_cand - len(uniq_keys))
        if sumzero < 10:
            continue

        numzero = min(sumzero, max(min_zeros_per_gene, int(round(sumzero / downsample_zeros))))
        len_probs = starts_per_len / float(total_cand)

        # Sample numzero background fragments rejecting observed keys
        obs_key_set = set(int(k) for k in uniq_keys)
        sampled_lens = rng.choice(lengths_possible, size=int(numzero * 1.15) + 32, p=len_probs)
        max_starts = (L_t - 1) - sampled_lens
        sampled_s = 1 + (rng.random(len(sampled_lens)) * max_starts).astype(np.int64)
        sampled_e = sampled_s + sampled_lens - 1
        cand_keys = sampled_s * L_t + sampled_e

        zero_s_buf = []
        zero_e_buf = []
        seen_zero = set()
        for idx_k, ck in enumerate(cand_keys):
            cki = int(ck)
            if cki not in obs_key_set and cki not in seen_zero:
                seen_zero.add(cki)
                zero_s_buf.append(int(sampled_s[idx_k]))
                zero_e_buf.append(int(sampled_e[idx_k]))
                if len(zero_s_buf) >= numzero:
                    break

        if len(zero_s_buf) == 0:
            continue
        zero_wt = float(sumzero) / float(len(zero_s_buf))

        all_s = np.concatenate([pos_s, np.asarray(zero_s_buf, dtype=np.int32)])
        all_e = np.concatenate([pos_e, np.asarray(zero_e_buf, dtype=np.int32)])
        all_l = all_e - all_s + 1
        all_y = np.concatenate(
            [pos_counts.astype(np.float64), np.zeros(len(zero_s_buf), dtype=np.float64)]
        )
        all_w = np.concatenate(
            [np.ones(len(pos_s), dtype=np.float64), np.full(len(zero_s_buf), zero_wt, dtype=np.float64)]
        )

        # Compute VLMM + fraglen offset, GC content, and relative midpoint position
        alpha5, alpha3 = compute_tx_vlmm_profiles(
            seq, vlmm_fivep, vlmm_threep, VLMM_ORDERS, is_paired
        )
        gc_pref = np.zeros(L_t + 1, dtype=np.int32)
        is_gc = ((seq == 1) | (seq == 2)).astype(np.int32)
        np.cumsum(is_gc, out=gc_pref[1:])

        frag_gc = (gc_pref[all_e + 1] - gc_pref[all_s]).astype(np.float64) / all_l.astype(np.float64)
        frag_relpos = 0.5 * (all_s + all_e + 1).astype(np.float64) / float(L_t)

        if is_paired:
            off = log_fraglen_prob[all_l - l_min] + alpha5[all_s] + alpha3[all_e]
        else:
            off = alpha5[all_s]

        gc_list.append(frag_gc)
        relpos_list.append(frag_relpos)
        y_list.append(all_y)
        w_list.append(all_w)
        off_list.append(off)
        grp_list.append(np.full(len(all_s), n_valid_groups, dtype=np.int32))
        n_valid_groups += 1

    grid_x = np.linspace(0.0, 1.0, SPLINE_GRID_SIZE, dtype=np.float64)
    if n_valid_groups >= 2:
        gc_all = np.concatenate(gc_list)
        relpos_all = np.concatenate(relpos_list)
        y_all = np.concatenate(y_list)
        w_all = np.concatenate(w_list)
        off_all = np.concatenate(off_list)
        grp_all = np.concatenate(grp_list)

        B_gc = natural_cubic_spline_basis(gc_all, knots=(0.4, 0.5, 0.6))
        B_pos = natural_cubic_spline_basis(relpos_all, knots=(0.25, 0.5, 0.75))
        X = np.hstack([B_gc, B_pos])

        spline_coefs = _fit_profiled_poisson_splines(
            X, y_all, w_all, off_all, grp_all, n_valid_groups, ridge=1.0
        )
        B_gc_grid = natural_cubic_spline_basis(grid_x, knots=(0.4, 0.5, 0.6))
        B_pos_grid = natural_cubic_spline_basis(grid_x, knots=(0.25, 0.5, 0.75))
        gc_curve = B_gc_grid @ spline_coefs[:4]
        pos_curve = B_pos_grid @ spline_coefs[4:]
        # Mean-center smooth log-curves for numerical stability (constant shifts cancel in P_tj)
        gc_curve -= float(np.mean(gc_curve))
        pos_curve -= float(np.mean(pos_curve))
        gc_curve = np.clip(gc_curve, -8.0, 8.0)
        pos_curve = np.clip(pos_curve, -8.0, 8.0)
    else:
        spline_coefs = np.zeros(8, dtype=np.float64)
        gc_curve = np.zeros_like(grid_x)
        pos_curve = np.zeros_like(grid_x)

    return FragmentBiasModel(
        library_type=bam_summary.library_type,
        is_paired=is_paired,
        strand_specific=bam_summary.strand_specific,
        min_frag_len=l_min,
        max_frag_len=l_max,
        mean_frag_len=mean_frag_len,
        log_fraglen_prob=log_fraglen_prob,
        read1_survival=bam_summary.read1_survival,
        read2_survival=bam_summary.read2_survival,
        vlmm_fivep_logratio=vlmm_fivep,
        vlmm_threep_logratio=vlmm_threep,
        gc_spline_grid=gc_curve,
        relpos_spline_grid=pos_curve,
        spline_coefs=spline_coefs,
        train_tx_indices=train_txs,
        n_train_fragments=int(len(f_tx)),
        train_gene_ids=tuple(
            str(annotation.gene_ids[int(annotation.tx_gene_idx[int(t)])])
            for t in train_txs
            if 0 <= int(t) < len(annotation.tx_gene_idx)
        ),
    )
