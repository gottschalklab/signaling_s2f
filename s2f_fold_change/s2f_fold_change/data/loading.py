"""Data-loading utilities for the S2F fold-change model."""

import torch
import numpy as np
import pandas as pd
import scanpy as sc
from typing import Optional, Tuple, Dict, List

from scipy.sparse import issparse
from scipy.special import logsumexp

from .dataset import AnnDataSeqDataset, SeqWithCounts, S2FFoldChangeDataset


def _read_stimulus_csv(path: str) -> np.ndarray:
    """
    Read a per-stimulus trajectory CSV into a float32 numpy array.

    Expected format (produced by 20260528_simulate_trajs.ipynb):
        - Header row with column names: {marker}_{timepoint}, e.g. pSTAT1_0 … p38_90
        - Rows: simulated cells
        - Shape: (n_cells, n_channels * n_timepoints)
        - Column order: all timepoints for marker 1, then marker 2, etc.
    """
    return pd.read_csv(path, header=0).to_numpy().astype(np.float32)


def _normalize_stimulant(raw_stim: str, traj_keys) -> str:
    """
    Map a raw `stimulant` obs value onto a key in config.trajectories.

    Handles both naming conventions seen in practice:
      - already lowercase, '+'-joined combos, e.g. "il6+tnfa"
      - CamelCase concatenated combos, e.g. "IL6TNFa"
    """
    traj_keys = list(traj_keys)
    lower = raw_stim.lower()
    if lower in traj_keys:
        return lower
    base_keys = [k for k in traj_keys if "+" not in k]
    for a in base_keys:
        for b in base_keys:
            if a != b and lower == a + b:
                return f"{a}+{b}"
    raise ValueError(
        f"Could not map stimulant '{raw_stim}' onto any trajectories key. "
        f"Available keys: {traj_keys}"
    )


def _get_counts(adata, time: str, experiment: str, perturbation: Optional[str] = None):
    """
    Filter adata observations to the requested time point (and 0h control),
    sum counts per condition, and compute log size factors.

    Condition grouping is built from the dedicated obs columns (perturbation,
    stimulant, dosage, time, experiment) rather than parsed from the
    'condition' string, so it is agnostic to naming-convention differences
    across datasets (e.g. "il6"/"1h" vs "IL6"/"2H") and how the bio-replicate
    suffix is spelled.

    Args:
        perturbation: if given (e.g. "JAK2i"), keep only conditions whose
            genotype prefix matches this string OR are the 0h control.
            Useful for evaluation-only configs that should not include WT
            stimulated conditions from the same experiment.

    Returns:
        counts:          ndarray [n_genes, Ncond]
        condition_names: list[str]
        log_size_factors: ndarray [Ncond]
    """
    time_lower = adata.obs["time"].astype(str).str.lower()
    obs_filter = (adata.obs["experiment"].astype(str) == experiment) & (
        (time_lower == time.lower()) | (time_lower == "0h")
    )

    print(f"Total obs: {adata.n_obs}, obs matching filters: {obs_filter.sum()}")
    obs_idx = np.where(obs_filter)[0]
    obs_sub = adata.obs.iloc[obs_idx].copy()

    counts_obs_by_gene = adata[obs_idx, :].X
    if issparse(counts_obs_by_gene):
        counts_obs_by_gene = counts_obs_by_gene.tocsr()

    obs_sub["condition_base"] = (
        obs_sub["perturbation"].astype(str) + "_"
        + obs_sub["stimulant"].astype(str) + "_"
        + obs_sub["dosage"].astype(str) + "_"
        + obs_sub["time"].astype(str) + "_"
        + obs_sub["experiment"].astype(str)
    )
    condition_names = obs_sub["condition_base"].unique().tolist()

    if perturbation is not None:
        condition_names = [
            c for c in condition_names
            if c.split("_")[0] == perturbation or "0h" in c.lower()
        ]
        print(f"Filtered to perturbation '{perturbation}': {condition_names}")

    print(f"Conditions to predict: {condition_names}")
    print(f"Number of conditions: {len(condition_names)}")

    log_sf_per_rep = obs_sub["log_size_factor"].to_numpy()

    summed_counts_list = []
    log_sf_base_list = []
    for cond in condition_names:
        rows = np.where(obs_sub["condition_base"].values == cond)[0]
        block = counts_obs_by_gene[rows, :]
        s = block.sum(axis=0)
        summed_counts_list.append(s)
        log_sf_base = logsumexp(log_sf_per_rep[rows])
        log_sf_base_list.append(log_sf_base)

    if issparse(summed_counts_list[0]):
        summed_counts = np.vstack(
            [s.toarray() for s in summed_counts_list]
        ).astype(np.float32)
    else:
        summed_counts = np.vstack(
            [np.asarray(s).reshape(1, -1) for s in summed_counts_list]
        ).astype(np.float32)

    counts = summed_counts.T  # (n_genes, Ncond)
    log_size_factors = np.asarray(log_sf_base_list).astype(np.float32)

    print("Summed counts shape:", counts.shape)
    print("Log size factors:", log_size_factors)

    return counts, condition_names, log_size_factors


def get_input_data(
    config,
    held_out_condition: Optional[str] = None,
) -> Tuple:
    """
    Load all data required to train the S2F fold-change model.

    Args:
        config: object (or wandb.config) with attributes:
            adata, trajectories, chrom_sizes,
            time, experiment,
            promoter_relative_start, promoter_relative_end,
            rc, max_seq_shift
            trajectories: dict mapping stimulant string (as it appears in the
                condition name, e.g. "il6", "il6+tnfa") to a CSV path.
                Each CSV has shape (n_cells, n_channels * n_timepoints) with a
                header row of column names like pSTAT1_0 … p38_90.
        held_out_condition: if given, exclude this condition from training
            datasets and return separate held-out evaluation datasets.

    Returns:
        ds_train, ds_val, ds_test:       S2FFoldChangeDataset
        condition_trajs:                 Tensor [Ncond, Ntrajs, n_channels*T]
        condition_names:                 List[str]
        log_size_factors:                Tensor [Ncond]
        ctrl_cond_idx:                   int  (index of control condition)
        heldout_datasets:                dict {"train","val","test"} or None
    """
    adata = sc.read_h5ad(config.adata)

    if "dataset" in adata.var.columns:
        for split in ("train", "val", "test"):
            n = int((adata.var["dataset"] == split).sum())
            pct = n / adata.n_vars * 100.0 if adata.n_vars > 0 else 0.0
            print(f"  {split:5s}: {n} genes ({pct:.1f}%)")
    else:
        print("[WARNING] adata.var lacks 'dataset'; cannot report split coverage.")

    chrom_sizes = dict(
        pd.read_csv(config.chrom_sizes, sep="\t", header=None).values
    )

    counts, condition_names, log_size_factors_np = _get_counts(
        adata, config.time, config.experiment,
        perturbation=getattr(config, "perturbation", None),
    )
    log_size_factors = torch.as_tensor(log_size_factors_np, dtype=torch.float32)
    assert len(log_size_factors) == len(condition_names)

    # Find the unstimulated control condition ("unstim" in stimulant or "0h" in name)
    ctrl_cond_idx = next(
        i for i, n in enumerate(condition_names)
        if any(p.lower() in ("unstim", "0h") for p in n.split("_"))
    )
    print(f"ctrl_cond_idx={ctrl_cond_idx} -> '{condition_names[ctrl_cond_idx]}'")

    # Resolve held-out condition
    if held_out_condition is not None:
        assert held_out_condition in condition_names, (
            f"held_out_condition '{held_out_condition}' not in {condition_names}"
        )
        held_out_idx = condition_names.index(held_out_condition)
        training_condition_indices = [
            i for i in range(len(condition_names)) if i != held_out_idx
        ]
        print(
            f"\n[LOCO] Holding out: '{held_out_condition}' (index {held_out_idx})"
        )
        print(
            f"[LOCO] Training on: "
            f"{[condition_names[i] for i in training_condition_indices]}\n"
        )
    else:
        held_out_idx = None
        training_condition_indices = None

    train_mask = (adata.var["dataset"] == "train").to_numpy()
    val_mask = (adata.var["dataset"] == "val").to_numpy()
    test_mask = (adata.var["dataset"] == "test").to_numpy()

    counts_train = counts[train_mask, :]
    counts_val = counts[val_mask, :]
    counts_test = counts[test_mask, :]

    ds_args_common = dict(
        time_point=config.time,
        experiment=config.experiment,
        promoter_relative_start=int(
            getattr(config, "upstream", config.promoter_relative_start)
        ),
        promoter_relative_end=int(
            getattr(config, "downstream", config.promoter_relative_end)
        ),
        chrom_sizes=chrom_sizes,
        genome="mm10",
        condition_names=condition_names,
    )
    ds_args_train = dict(
        ds_args_common, rc=bool(config.rc), max_seq_shift=int(config.max_seq_shift)
    )
    ds_args_eval = dict(ds_args_common, rc=False, max_seq_shift=0)

    seq_train = AnnDataSeqDataset(adata[:, train_mask], **ds_args_train)
    seq_val = AnnDataSeqDataset(adata[:, val_mask], **ds_args_eval)
    seq_test = AnnDataSeqDataset(adata[:, test_mask], **ds_args_eval)

    base_train = SeqWithCounts(seq_train, counts_train)
    base_val = SeqWithCounts(seq_val, counts_val)
    base_test = SeqWithCounts(seq_test, counts_test)

    # Build S2FFoldChangeDatasets (training uses all conditions or minus held-out)
    def _make_ds(base, include_idxs):
        """Wrap base in S2FFoldChangeDataset, optionally restricting conditions."""
        if include_idxs is None:
            return S2FFoldChangeDataset(base, ctrl_cond_idx)
        # Create a filtered view by subclassing: easiest is to build a thin wrapper
        return _FilteredS2FDataset(base, ctrl_cond_idx, include_idxs)

    ds_train = _make_ds(base_train, training_condition_indices)
    ds_val = _make_ds(base_val, training_condition_indices)
    ds_test = _make_ds(base_test, training_condition_indices)

    # Held-out evaluation datasets
    if held_out_condition is not None:
        heldout_datasets = {
            "train": _FilteredS2FDataset(base_train, ctrl_cond_idx, [held_out_idx]),
            "val": _FilteredS2FDataset(base_val, ctrl_cond_idx, [held_out_idx]),
            "test": _FilteredS2FDataset(base_test, ctrl_cond_idx, [held_out_idx]),
        }
        for split_name, hds in heldout_datasets.items():
            print(f"[LOCO] Held-out {split_name}: {len(hds)} samples")
    else:
        heldout_datasets = None

    # ── Build condition_trajs tensor ──────────────────────────────────────────
    # config.trajectories: dict mapping stimulant string → CSV path
    # e.g. {"il6": "/path/IL6.csv", "tnfa": "/path/TNFa.csv", ...}
    traj_map: Dict[str, str] = dict(config.trajectories)

    # Load each stimulus CSV once
    loaded_trajs: Dict[str, np.ndarray] = {}
    for stim_key, csv_path in traj_map.items():
        arr = _read_stimulus_csv(csv_path)
        loaded_trajs[stim_key] = arr
        print(f"  loaded '{stim_key}' trajectories: {arr.shape} from {csv_path}")

    some_stim = next(iter(loaded_trajs.values()))
    n_trajs, n_feats = some_stim.shape
    print(f"n_trajs={n_trajs}, n_feats={n_feats}")

    N = len(condition_names)
    cond_w_trajs: Dict[str, Optional[np.ndarray]] = {}

    for cond_name in condition_names:
        parts = cond_name.split("_")
        # stimulant is always parts[1]; control has "unstim" or time=="0h"
        stimulant = parts[1]
        time_field = parts[3]

        if stimulant.lower() == "unstim" or time_field.lower() == "0h":
            cond_w_trajs[cond_name] = None  # filled with zeros below
        else:
            traj_key = _normalize_stimulant(stimulant, loaded_trajs.keys())
            cond_w_trajs[cond_name] = loaded_trajs[traj_key]

    # Replace None (control) with all-zero trajectories
    for cond_name, trajs in cond_w_trajs.items():
        if trajs is None:
            cond_w_trajs[cond_name] = np.zeros((n_trajs, n_feats), dtype=np.float32)

    condition_trajs_np = np.zeros((N, n_trajs, n_feats), dtype=np.float32)
    for i, name in enumerate(condition_names):
        condition_trajs_np[i] = cond_w_trajs[name]
    condition_trajs = torch.from_numpy(condition_trajs_np)
    print("condition_trajs shape:", condition_trajs.shape)

    return (
        ds_train, ds_val, ds_test,
        condition_trajs, condition_names, log_size_factors,
        ctrl_cond_idx, heldout_datasets,
    )


class _FilteredS2FDataset(S2FFoldChangeDataset):
    """
    S2FFoldChangeDataset restricted to a subset of condition indices.

    The global ctrl_cond_idx is preserved so head1 always uses ctrl counts.
    """

    def __init__(self, seq_with_counts: SeqWithCounts, ctrl_cond_idx: int, cond_idxs: List[int]):
        # Call nn.Module / Dataset __init__ directly (skip S2FFoldChangeDataset.__init__)
        from torch.utils.data import Dataset as _Dataset
        _Dataset.__init__(self)
        self.base = seq_with_counts
        _, y0 = self.base[0]
        self.n_conditions_total = int(y0.shape[0])
        self.ctrl_cond_idx = ctrl_cond_idx
        self.cond_idxs = list(cond_idxs)
        # Override n_conditions for __len__ calculation
        self.n_conditions = len(self.cond_idxs)

    def __len__(self):
        return len(self.base) * self.n_conditions

    def __getitem__(self, idx):
        gene_idx = idx // self.n_conditions
        j = idx % self.n_conditions
        cond_idx = self.cond_idxs[j]
        x, y_vec = self.base[gene_idx]
        stim_count = y_vec[cond_idx]
        ctrl_count = y_vec[self.ctrl_cond_idx]
        return x, torch.tensor(cond_idx, dtype=torch.long), stim_count, ctrl_count
