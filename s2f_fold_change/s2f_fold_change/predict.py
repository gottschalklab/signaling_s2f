"""Prediction and result-saving utilities for the S2F fold-change model."""

import numpy as np
import pandas as pd
import torch
from typing import List, Optional


def predict_and_save(
    model,
    dataloader,
    condition_names: List[str],
    log_size_factors,
    output_path_prefix: str,
) -> pd.DataFrame:
    """
    Run inference on a dataloader and save per-sample predictions.

    Expected batch format from S2FFoldChangeDataset:
        (seq, cond_idx, stim_count, ctrl_count)

    Saved outputs
    -------------
    {prefix}.csv                 -- long-format per-sample predictions
    {prefix}_log_fc.npy          -- wide array [n_genes, Ncond]
    {prefix}_log_fc_adj.npy      -- wide array [n_genes, Ncond]
    {prefix}_fold_change.npy     -- wide array [n_genes, Ncond] (exp of adj log_fc)
    {prefix}_ctrl_rate.npy       -- wide array [n_genes, Ncond] (predicted ctrl rate)
    {prefix}_stim_count.npy      -- wide array [n_genes, Ncond]
    {prefix}_ctrl_count.npy      -- wide array [n_genes, Ncond]
    {prefix}_gene_names.npy
    {prefix}_condition_names.npy
    {prefix}_log_size_factors.npy

    Args:
        model:               S2FModel (Lightning module), will be set to eval mode.
        dataloader:          DataLoader over S2FFoldChangeDataset; shuffle=False.
        condition_names:     list of condition name strings, length Ncond.
        log_size_factors:    Tensor or array [Ncond].
        output_path_prefix:  path stem for all output files.

    Returns:
        df: long-format DataFrame of predictions.
    """
    model.eval()

    # Normalise log_size_factors to numpy
    if torch.is_tensor(log_size_factors):
        log_size_factors = log_size_factors.detach().cpu().numpy()
    log_size_factors = np.asarray(log_size_factors, dtype=np.float32)

    ctrl_cond_idx = model.ctrl_cond_idx
    log_sf_ctrl = float(log_size_factors[ctrl_cond_idx])

    # Resolve gene names from the dataset's SeqWithCounts base
    dataset = dataloader.dataset
    gene_names_flat = _resolve_gene_names(dataset)

    rows = []
    running_idx = 0

    with torch.no_grad():
        for batch in dataloader:
            seq, cond_idx, stim_count, ctrl_count = batch
            B = seq.shape[0]

            seq = seq.float().to(model.device)
            cond_idx = cond_idx.long().to(model.device)
            stim_count = stim_count.float().to(model.device)
            ctrl_count = ctrl_count.float().to(model.device)

            log_mu_ctrl, log_fc = model(seq, cond_idx)
            # log_fc_adjusted adds the size-factor offset
            log_sf_cond = torch.as_tensor(
                log_size_factors, device=model.device, dtype=torch.float32
            )[cond_idx]
            log_fc_adj = log_fc + log_sf_cond - log_sf_ctrl

            pred_fold_change = torch.exp(log_fc_adj)
            pred_ctrl_rate = torch.exp(log_mu_ctrl + log_sf_ctrl)

            # CPU numpy
            cond_np = cond_idx.cpu().numpy().astype(int)
            stim_np = stim_count.cpu().numpy()
            ctrl_np = ctrl_count.cpu().numpy()
            log_fc_np = log_fc.cpu().numpy()
            log_fc_adj_np = log_fc_adj.cpu().numpy()
            fc_np = pred_fold_change.cpu().numpy()
            ctrl_rate_np = pred_ctrl_rate.cpu().numpy()

            for i in range(B):
                cidx = int(cond_np[i])
                gene_name = (
                    str(gene_names_flat[running_idx + i])
                    if gene_names_flat is not None
                    else f"gene_{running_idx + i}"
                )
                rows.append({
                    "gene_name": gene_name,
                    "cond_idx": cidx,
                    "condition": condition_names[cidx],
                    "true_stim_count": float(stim_np[i]),
                    "true_ctrl_count": float(ctrl_np[i]),
                    "log_fc": float(log_fc_np[i]),
                    "log_fc_adjusted": float(log_fc_adj_np[i]),
                    "predicted_fold_change": float(fc_np[i]),
                    "predicted_ctrl_rate": float(ctrl_rate_np[i]),
                })

            running_idx += B

    df = pd.DataFrame(rows)
    df.to_csv(f"{output_path_prefix}.csv", index=False)
    print(f"Saved predictions CSV: {output_path_prefix}.csv")

    # ── Wide arrays ───────────────────────────────────────────────────────────
    gene_order = pd.Index(sorted(df["gene_name"].unique()), name="gene_name")
    cond_order = list(condition_names)

    def _pivot(col: str) -> np.ndarray:
        return (
            df.pivot_table(
                index="gene_name",
                columns="condition",
                values=col,
                aggfunc="first",
            )
            .reindex(index=gene_order, columns=cond_order)
            .to_numpy(dtype=np.float32)
        )

    log_fc_wide = _pivot("log_fc")
    log_fc_adj_wide = _pivot("log_fc_adjusted")
    fc_wide = _pivot("predicted_fold_change")
    ctrl_rate_wide = _pivot("predicted_ctrl_rate")
    stim_count_wide = _pivot("true_stim_count")
    ctrl_count_wide = _pivot("true_ctrl_count")
    gene_names_out = gene_order.to_numpy()

    np.save(f"{output_path_prefix}_log_fc.npy", log_fc_wide)
    np.save(f"{output_path_prefix}_log_fc_adj.npy", log_fc_adj_wide)
    np.save(f"{output_path_prefix}_fold_change.npy", fc_wide)
    np.save(f"{output_path_prefix}_ctrl_rate.npy", ctrl_rate_wide)
    np.save(f"{output_path_prefix}_stim_count.npy", stim_count_wide)
    np.save(f"{output_path_prefix}_ctrl_count.npy", ctrl_count_wide)
    np.save(f"{output_path_prefix}_gene_names.npy", gene_names_out)
    np.save(
        f"{output_path_prefix}_condition_names.npy",
        np.array(cond_order, dtype=object),
    )
    np.save(f"{output_path_prefix}_log_size_factors.npy", log_size_factors)

    if np.isnan(fc_wide).any():
        print(
            "WARNING: Some gene-condition pairs are missing in the output. "
            "Check that your dataset covers all desired pairs."
        )

    print(f"Saved wide npy arrays: {output_path_prefix}_*.npy")
    return df


# ── Helper ────────────────────────────────────────────────────────────────────

def _resolve_gene_names(dataset) -> Optional[np.ndarray]:
    """
    Walk the dataset wrapper chain to find gene_names, then repeat them to
    match the flat (gene, condition) sample ordering.

    base.gene_names has one entry per unique gene, but base itself (SeqWithCounts)
    may be longer when sequence augmentation (rc / max_seq_shift) is enabled --
    SeqWithCounts repeats each gene's label row `aug_factor` times to align with
    the expanded augmented sequence dataset. That augmentation repeat must be
    accounted for here too, or the flat name array is too short (e.g. for the
    held-out "train" split during LOCO eval, which reuses the augmented
    training dataset) and indexing past the end of it raises IndexError.
    """
    # S2FFoldChangeDataset and _FilteredS2FDataset both have .base (SeqWithCounts)
    base = getattr(dataset, "base", None)
    if base is None:
        return None

    if not hasattr(base, "gene_names"):
        return None

    gene_names = np.asarray(base.gene_names)  # [n_genes]
    n_cond = getattr(dataset, "n_conditions", 1)

    aug_factor, remainder = divmod(len(base), len(gene_names))
    if remainder != 0:
        return None  # unexpected length mismatch; fall back to gene_{i} labels
    base_gene_names = np.repeat(gene_names, aug_factor)  # [len(base)], aligned to base's row order

    return np.repeat(base_gene_names, n_cond)  # [len(base) * n_cond] == len(dataset)
