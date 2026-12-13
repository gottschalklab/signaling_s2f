"""
compute_attributions.py

Attributions, seqlets and STAT motif hits for one trained LOCO model (identified by its held-out
condition) and one gene split. These are the inputs of the Figure 5 notebook.

  1. Load the trained model and the gene sequences of the chosen split
  2. Compute InputXGradient attributions (head 2 = fold-change) for the held-out condition
  3. Project attributions to 1D by summing over the 4 ACGT channels
  4. Run recursive_seqlets on positive projections  -> positive seqlet coordinates
  5. Run recursive_seqlets on -1 * projections     -> negative seqlet coordinates
  6. Write FASTA files of extracted seqlet sequences
  7. Run FIMO with STAT family motifs (H12CORE) on both sets
  8. Save seqlet tables and projected attributions per gene

Eval-zero (--zero-signal): the held-out condition's input for one signal (or all signals) is set to 0 before step 2,
so the attributions show what the model uses when that signal is absent. Same checkpoint, no retraining. Full model only.
Channels: pSTAT1, pSTAT3, p65_p38 (p65 and p-p38 together) or all. Other conditions are left unchanged.

Usage (from the repo root, so the data/ paths in the config resolve; needs a GPU and FIMO from MEME Suite):
    python s2f_fold_change/scripts/compute_attributions.py \\
        --config  s2f_fold_change/configs/params_2h_noaug_filt_lt10.yaml \\
        --checkpoint  data/checkpoints/full/WT_IL6_10_2H_Ex1.ckpt \\
        --held-out-condition  WT_IL6_10_2H_Ex1 \\
        --gene-split  test \\
        --outdir  data/attributions/full/WT_IL6_10_2H_Ex1/test

Eval-zero example (same command plus --zero-signal, own output folder):
    python s2f_fold_change/scripts/compute_attributions.py \\
        --config  s2f_fold_change/configs/params_2h_noaug_filt_lt10.yaml \\
        --checkpoint  data/checkpoints/full/WT_IL6_10_2H_Ex1.ckpt \\
        --held-out-condition  WT_IL6_10_2H_Ex1 \\
        --gene-split  test \\
        --zero-signal  pSTAT3 \\
        --outdir  data/attributions/eval_zero/pSTAT3/WT_IL6_10_2H_Ex1/test
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
import scanpy as sc
from captum.attr import InputXGradient
from torch.utils.data import DataLoader
from tangermeme.seqlet import recursive_seqlets


# ── Resolve project root so local package imports work ───────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
WORKDIR = SCRIPT_DIR.parent
sys.path.insert(0, str(WORKDIR))

from s2f_fold_change.data.dataset import AnnDataSeqDataset
from s2f_fold_change.data.loading import get_input_data, _get_counts
from s2f_fold_change.models import S2FModel

# Eval-zero: signaling channels (order of the full model's input: pSTAT1, pSTAT3, p65, p38) -> [first, last) channel
ZERO_SIGNALS = {"pSTAT1": (0, 1), "pSTAT3": (1, 2), "p65_p38": (2, 4), "all": (0, 4)}


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _dict_to_cfg(d: dict):
    class _Cfg:
        pass
    cfg = _Cfg()
    for k, v in d.items():
        setattr(cfg, k, v)
    return cfg


def _load_config(path: str):
    with open(path) as f:
        return _dict_to_cfg(yaml.safe_load(f))


def _extract_stat_motifs(h12core_path: str, out_path: str) -> str:
    """
    Copy only the STAT family motifs from H12CORE into a minimal meme file.
    Returns out_path.
    """
    with open(h12core_path) as fh:
        raw = fh.read()

    # Split on MOTIF lines; keep header + STAT blocks
    blocks = raw.split("\nMOTIF ")
    header = blocks[0]
    stat_blocks = [b for b in blocks[1:] if b.upper().startswith("STAT")]

    if not stat_blocks:
        raise ValueError("No STAT motifs found in H12CORE file.")

    print(f"[motifs] Found {len(stat_blocks)} STAT motif blocks")
    with open(out_path, "w") as fh:
        fh.write(header)
        for b in stat_blocks:
            fh.write("\nMOTIF " + b)
    return out_path


def _one_hot_to_seq(x: torch.Tensor) -> str:
    """Convert a single one-hot tensor [4, L] to a nucleotide string."""
    bases = np.array(['A', 'C', 'G', 'T'])
    arr = x.cpu().numpy()   # [4, L]
    indices = arr.argmax(axis=0)
    return ''.join(bases[indices])


def _write_fasta(seqlets_df: pd.DataFrame, one_hot_seqs: np.ndarray,
                 gene_names: np.ndarray, fasta_path: str,
                 min_len: int = 4) -> int:
    """
    For each row in seqlets_df, extract the subsequence from one_hot_seqs
    and write it as a FASTA entry.

    seqlets_df columns: example_idx, start, end, attribution, p-value
    one_hot_seqs: [n_genes, 4, seq_len]
    gene_names:   [n_genes]

    Returns number of sequences written.
    """
    written = 0
    with open(fasta_path, "w") as fh:
        for _, row in seqlets_df.iterrows():
            g_idx = int(row["example_idx"])
            start = int(row["start"])
            end   = int(row["end"])
            if (end - start) < min_len:
                continue
            gene = gene_names[g_idx]
            subseq_oh = torch.from_numpy(
                one_hot_seqs[g_idx, :, start:end]
            )
            seq_str = _one_hot_to_seq(subseq_oh)
            if "N" in seq_str or len(seq_str) == 0:
                continue
            fh.write(f">{gene}_s{start}_e{end}\n{seq_str}\n")
            written += 1
    print(f"[fasta] Wrote {written} sequences to {fasta_path}")
    return written


def _run_fimo(meme_file: str, fasta_file: str, outdir: str,
              thresh: float = 1e-3, fimo_path: str = "fimo") -> None:
    """Run FIMO; raises on failure."""
    os.makedirs(outdir, exist_ok=True)
    cmd = [
        fimo_path,
        "--thresh", str(thresh),
        "--oc", outdir,
        "--verbosity", "1",
        meme_file,
        fasta_file,
    ]
    print(f"[fimo] Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[fimo] STDERR:\n{result.stderr}")
        raise RuntimeError(f"FIMO failed with exit code {result.returncode}")
    print(f"[fimo] Output saved to {outdir}")


def _join_fimo_to_seqlets(seqlets_df: pd.DataFrame, fimo_outdir: str) -> pd.DataFrame:
    """
    Parse FIMO output and join the best STAT hit per seqlet back to seqlets_df.

    FIMO sequence names have the form  {gene}_s{start}_e{end}
    (matching the FASTA headers written by _write_fasta).

    For each seqlet, the best hit is defined as the one with the lowest
    FIMO p-value.  Seqlets with no FIMO hit get NaN for the hit columns.

    Returns a copy of seqlets_df with added columns:
        fimo_motif_id, fimo_motif_score, fimo_pvalue, fimo_qvalue,
        fimo_strand, fimo_matched_sequence
    """
    fimo_tsv = os.path.join(fimo_outdir, "fimo.tsv")
    if not os.path.exists(fimo_tsv):
        print(f"[join] WARNING: {fimo_tsv} not found — no FIMO hits?")
        out = seqlets_df.copy()
        for col in ("fimo_motif_id", "fimo_motif_score", "fimo_pvalue",
                    "fimo_qvalue", "fimo_strand", "fimo_matched_sequence"):
            out[col] = np.nan
        return out

    # FIMO tsv has a comment header starting with '#'; skip those lines
    fimo = pd.read_csv(fimo_tsv, sep="\t", comment="#")
    # Drop the trailing blank/comment rows that FIMO sometimes appends
    fimo = fimo.dropna(subset=["sequence_name"])

    print(f"[join] FIMO hits loaded: {len(fimo)} rows")

    # Keep best hit per sequence_name (lowest p-value)
    best = (
        fimo.sort_values("p-value")
            .drop_duplicates(subset="sequence_name", keep="first")
            .rename(columns={
                "motif_id":          "fimo_motif_id",
                "score":             "fimo_motif_score",
                "p-value":           "fimo_pvalue",
                "q-value":           "fimo_qvalue",
                "strand":            "fimo_strand",
                "matched_sequence":  "fimo_matched_sequence",
            })[["sequence_name", "fimo_motif_id", "fimo_motif_score",
                "fimo_pvalue", "fimo_qvalue", "fimo_strand",
                "fimo_matched_sequence"]]
    )

    # Build the seqlet key to match FASTA header  {gene}_s{start}_e{end}
    seqlets_df = seqlets_df.copy()
    seqlets_df["sequence_name"] = (
        seqlets_df["gene_name"].astype(str)
        + "_s" + seqlets_df["start"].astype(int).astype(str)
        + "_e" + seqlets_df["end"].astype(int).astype(str)
    )

    merged = seqlets_df.merge(best, on="sequence_name", how="left")
    merged = merged.drop(columns="sequence_name")

    n_hits = merged["fimo_motif_id"].notna().sum()
    print(f"[join] Seqlets with at least one STAT hit: {n_hits} / {len(merged)}")
    return merged


# ─────────────────────────────────────────────────────────────────────────────
# Attribution computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_projected_attributions(
    model: S2FModel,
    seq_ds: AnnDataSeqDataset,
    held_out_cond_idx: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """
    Compute InputXGradient attributions for head 2 (log_fc) for each gene
    in seq_ds, for the held-out condition.

    Returns projected_attrs: np.ndarray [n_genes, seq_len]
        (sum of InputXGradient over the 4 ACGT channels per position)
    """
    model.eval()
    model.to(device)
    n_genes = len(seq_ds)
    seq_len = seq_ds[0][0].shape[-1]   # [4, seq_len]

    projected_all = np.zeros((n_genes, seq_len), dtype=np.float32)

    # Captum wrapper: takes only the sequence as the attributed input;
    # cond_idx is passed as additional_forward_args
    def _forward_head2(x: torch.Tensor, cond_idx: torch.Tensor) -> torch.Tensor:
        """Returns log_fc [B] for head 2."""
        _, log_fc = model(x, cond_idx)
        return log_fc

    ixg = InputXGradient(_forward_head2)

    loader = DataLoader(
        seq_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=(device.type == "cuda"),
    )

    gene_offset = 0
    for batch_idx, batch in enumerate(loader):
        # DFSeqDataset returns (seq,) or seq depending on version; normalise
        if isinstance(batch, (list, tuple)):
            seq = batch[0]
        else:
            seq = batch
        B = seq.shape[0]
        seq = seq.float().to(device)
        seq.requires_grad_(True)

        cond_idx = torch.full((B,), held_out_cond_idx, dtype=torch.long, device=device)

        # InputXGradient attrs: [B, 4, seq_len]
        attrs = ixg.attribute(seq, additional_forward_args=(cond_idx,))

        # Project: sum over 4-channel dimension -> [B, seq_len]
        proj = attrs.sum(dim=1).detach().cpu().numpy()
        projected_all[gene_offset:gene_offset + B] = proj

        gene_offset += B
        torch.cuda.empty_cache()
        if (batch_idx + 1) % 10 == 0:
            print(f"  [attr] batch {batch_idx + 1}/{len(loader)} done")

    print(f"[attr] Finished. projected_all shape: {projected_all.shape}")
    return projected_all


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True,
                        help="Trained model checkpoint (.ckpt) whose held-out condition is --held-out-condition")
    parser.add_argument("--held-out-condition", required=True)
    parser.add_argument("--gene-split", choices=["test", "train"], default="test",
                        help="Which adata.var['dataset'] gene split to compute "
                             "attributions for (default: test)")
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seqlet-threshold", type=float, default=0.005)
    parser.add_argument("--max-seqlet-len", type=int, default=50,
                        help="Max seqlet length (default 50 to capture full STAT motif span)")
    parser.add_argument("--additional-flanks", type=int, default=5)
    parser.add_argument("--fimo-thresh", type=float, default=1e-3)
    parser.add_argument("--fimo-path", default="fimo",
                        help="Path to the fimo executable (MEME Suite); default: fimo on the PATH")
    parser.add_argument("--zero-signal", choices=list(ZERO_SIGNALS), default=None,
                        help="Eval-zero: set this signal (or all) to 0 for the held-out condition before "
                             "computing attributions. Full model only. Default: no change")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    device = torch.device(args.device)
    print(f"[main] device={device}, held_out={args.held_out_condition}")

    # ── Config & data ─────────────────────────────────────────────────────────
    cfg = _load_config(args.config)
    adata = sc.read_h5ad(cfg.adata)
    chrom_sizes = dict(
        pd.read_csv(cfg.chrom_sizes, sep="\t", header=None).values
    )

    # Condition names and trajectories (needed to load the model)
    (
        _, _, _,
        condition_trajs, condition_names, log_size_factors,
        ctrl_cond_idx, _,
    ) = get_input_data(cfg, held_out_condition=args.held_out_condition)

    if args.held_out_condition not in condition_names:
        raise ValueError(
            f"'{args.held_out_condition}' not in condition_names: {condition_names}"
        )
    held_out_cond_idx = condition_names.index(args.held_out_condition)
    print(f"[main] held_out_cond_idx={held_out_cond_idx} -> '{condition_names[held_out_cond_idx]}'")

    # ── Load model ────────────────────────────────────────────────────────────
    ckpt_path = args.checkpoint
    print(f"[main] Loading checkpoint: {ckpt_path}")
    model = S2FModel.load_from_checkpoint(
        ckpt_path,
        condition_trajs=condition_trajs,
        log_size_factors=log_size_factors,
        strict=False,
    )
    model.eval()
    model.to(device)

    # ── Eval-zero: set the chosen signal(s) to 0 for the held-out condition ──
    if args.zero_signal:
        n_channels, n_timepoints = model.stat_encoder.n_channels, model.stat_encoder.n_timepoints
        if n_channels != 4:
            raise ValueError(f"--zero-signal needs the full model (4 signaling channels), this one has {n_channels}")
        first, last = ZERO_SIGNALS[args.zero_signal]
        # each cell's trajectory is stored channel by channel: [pSTAT1 timepoints | pSTAT3 | p65 | p38]
        ablated = condition_trajs.clone()
        ablated[held_out_cond_idx, :, first * n_timepoints:last * n_timepoints] = 0.0
        model.condition_trajs = ablated.to(device)
        print(f"[main] eval-zero: {args.zero_signal} set to 0 for '{args.held_out_condition}' "
              f"(columns {first * n_timepoints}:{last * n_timepoints})")

    # ── Build sequence dataset (selected gene split only) ────────────────────
    split_mask = (adata.var["dataset"] == args.gene_split).to_numpy()
    adata_split = adata[:, split_mask]
    print(f"[main] Building sequence dataset for '{args.gene_split}' genes "
          f"({split_mask.sum()} genes) ...")
    seq_ds = AnnDataSeqDataset(
        adata_split,
        time_point=cfg.time,
        experiment=cfg.experiment,
        promoter_relative_start=int(cfg.promoter_relative_start),
        promoter_relative_end=int(cfg.promoter_relative_end),
        chrom_sizes=chrom_sizes,
        condition_names=condition_names,
        genome="mm10",
        rc=False,
        max_seq_shift=0,
    )
    gene_names = seq_ds.gene_names   # [n_genes]
    n_genes = len(seq_ds)
    seq_len = seq_ds[0][0].shape[-1]
    print(f"[main] n_genes={n_genes}, seq_len={seq_len}")

    # ── Cache all one-hot sequences ───────────────────────────────────────────
    # Shape [n_genes, 4, seq_len] — needed for FASTA extraction
    print("[main] Caching one-hot sequences ...")
    one_hot_seqs = np.zeros((n_genes, 4, seq_len), dtype=np.float32)
    loader_seq = DataLoader(seq_ds, batch_size=256, shuffle=False, num_workers=4)
    offset = 0
    for batch in loader_seq:
        seq = batch[0] if isinstance(batch, (list, tuple)) else batch
        B = seq.shape[0]
        one_hot_seqs[offset:offset + B] = seq.numpy()
        offset += B
    print(f"[main] one_hot_seqs cached: {one_hot_seqs.shape}")

    # ── Compute attributions ──────────────────────────────────────────────────
    print("[main] Computing InputXGradient attributions (head 2) ...")
    projected_attrs = compute_projected_attributions(
        model=model,
        seq_ds=seq_ds,
        held_out_cond_idx=held_out_cond_idx,
        batch_size=args.batch_size,
        device=device,
    )

    # Save projected attributions and gene names
    np.save(os.path.join(args.outdir, "projected_attrs.npy"), projected_attrs)
    np.save(os.path.join(args.outdir, "gene_names.npy"), gene_names)
    print(f"[main] Saved projected_attrs.npy and gene_names.npy to {args.outdir}")

    # ── Call seqlets ──────────────────────────────────────────────────────────
    attrs_tensor = torch.from_numpy(projected_attrs)

    print("[main] Calling recursive_seqlets on positive attributions ...")
    pos_seqlets = recursive_seqlets(
        attrs_tensor,
        threshold=args.seqlet_threshold,
        max_seqlet_len=args.max_seqlet_len,
        additional_flanks=args.additional_flanks,
    )
    print(f"[main] Positive seqlets found: {len(pos_seqlets)}")

    print("[main] Calling recursive_seqlets on negative attributions (flipped) ...")
    neg_seqlets = recursive_seqlets(
        -attrs_tensor,
        threshold=args.seqlet_threshold,
        max_seqlet_len=args.max_seqlet_len,
        additional_flanks=args.additional_flanks,
    )
    print(f"[main] Negative seqlets found: {len(neg_seqlets)}")

    # Map example_idx -> gene name and save tables
    pos_seqlets["gene_name"] = gene_names[pos_seqlets["example_idx"].values]
    neg_seqlets["gene_name"] = gene_names[neg_seqlets["example_idx"].values]

    pos_seqlets.to_csv(os.path.join(args.outdir, "positive_seqlets.tsv"), sep="\t", index=False)
    neg_seqlets.to_csv(os.path.join(args.outdir, "negative_seqlets.tsv"), sep="\t", index=False)
    print(f"[main] Saved seqlet tables to {args.outdir}")

    # ── Write FASTA files ─────────────────────────────────────────────────────
    pos_fa = os.path.join(args.outdir, "positive_seqlets.fa")
    neg_fa = os.path.join(args.outdir, "negative_seqlets.fa")

    _write_fasta(pos_seqlets, one_hot_seqs, gene_names, pos_fa)
    _write_fasta(neg_seqlets, one_hot_seqs, gene_names, neg_fa)

    # ── Extract STAT motifs ───────────────────────────────────────────────────
    import grelu.resources
    h12core_path = os.path.join(
        os.path.dirname(grelu.resources.__file__), "meme", "H12CORE_meme_format.meme"
    )
    stat_meme_path = os.path.join(args.outdir, "STAT_motifs.meme")
    _extract_stat_motifs(h12core_path, stat_meme_path)

    # ── Run FIMO ──────────────────────────────────────────────────────────────
    fimo_pos_dir = os.path.join(args.outdir, "fimo_positive")
    fimo_neg_dir = os.path.join(args.outdir, "fimo_negative")

    _run_fimo(
        meme_file=stat_meme_path,
        fasta_file=pos_fa,
        outdir=fimo_pos_dir,
        thresh=args.fimo_thresh,
        fimo_path=args.fimo_path,
    )
    _run_fimo(
        meme_file=stat_meme_path,
        fasta_file=neg_fa,
        outdir=fimo_neg_dir,
        thresh=args.fimo_thresh,
        fimo_path=args.fimo_path,
    )

    # ── Join FIMO best hit back to seqlets ────────────────────────────────────
    print("[main] Joining FIMO results to seqlets ...")
    pos_annotated = _join_fimo_to_seqlets(pos_seqlets, fimo_pos_dir)
    neg_annotated = _join_fimo_to_seqlets(neg_seqlets, fimo_neg_dir)

    pos_annotated.to_csv(
        os.path.join(args.outdir, "positive_seqlets_with_fimo.tsv"), sep="\t", index=False
    )
    neg_annotated.to_csv(
        os.path.join(args.outdir, "negative_seqlets_with_fimo.tsv"), sep="\t", index=False
    )

    print("\n[main] All done.")
    print(f"  Projected attributions      : {args.outdir}/projected_attrs.npy")
    print(f"  Positive seqlets (all)      : {args.outdir}/positive_seqlets.tsv")
    print(f"  Negative seqlets (all)      : {args.outdir}/negative_seqlets.tsv")
    print(f"  Positive seqlets + FIMO hit : {args.outdir}/positive_seqlets_with_fimo.tsv")
    print(f"  Negative seqlets + FIMO hit : {args.outdir}/negative_seqlets_with_fimo.tsv")
    print(f"  FIMO raw (positive)         : {fimo_pos_dir}/fimo.tsv")
    print(f"  FIMO raw (negative)         : {fimo_neg_dir}/fimo.tsv")


if __name__ == "__main__":
    main()
