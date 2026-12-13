"""Dataset classes for the S2F fold-change model."""

import torch
import numpy as np
import pandas as pd
from typing import Optional
from torch.utils.data import Dataset
from grelu.data.dataset import DFSeqDataset


def get_promoter_regions(regions, promoter_relative_start, promoter_relative_end, chrom_sizes):
    """
    Compute promoter windows around TSS, respecting strand orientation,
    and clip to chromosome boundaries.

    Args:
        regions: DataFrame with columns Chromosome, Start, End, strand
        promoter_relative_start: bp upstream of TSS
        promoter_relative_end:   bp downstream of TSS
        chrom_sizes: dict {chrom: size}

    Returns:
        DataFrame with columns chrom, start, end (plus other original columns)
    """
    promoters = regions.assign(
        Start=np.where(
            regions["strand"] == "+",
            regions["Start"] - promoter_relative_start,
            regions["End"] - promoter_relative_end,
        ),
        End=np.where(
            regions["strand"] == "+",
            regions["Start"] + promoter_relative_end,
            regions["End"] + promoter_relative_start,
        ),
    )
    promoters["Start"] = np.clip(
        promoters["Start"],
        0,
        promoters["Chromosome"].map(chrom_sizes).astype(int),
    )
    promoters["End"] = np.clip(
        promoters["End"],
        0,
        promoters["Chromosome"].map(chrom_sizes).astype(int),
    )
    promoters = promoters.rename(
        columns={"Chromosome": "chrom", "Start": "start", "End": "end"}
    )
    return promoters


class AnnDataSeqDataset(DFSeqDataset):
    """
    Sequence dataset built from an AnnData object.

    Inherits from grelu's DFSeqDataset; adds gene-name tracking and
    condition metadata.
    """

    def __init__(
        self,
        adata,
        time_point,
        experiment,
        promoter_relative_start,
        promoter_relative_end,
        chrom_sizes,
        condition_names,
        seq_len: Optional[int] = None,
        genome: Optional[str] = None,
        end: str = "both",
        rc: bool = False,
        max_seq_shift: int = 0,
        seed: Optional[int] = None,
        augment_mode: str = "serial",
    ) -> None:

        adata._sanitize()
        regions = adata.var[["Chromosome", "Start", "End", "strand"]]
        promoter_regions = get_promoter_regions(
            regions, promoter_relative_start, promoter_relative_end, chrom_sizes
        )
        self.df = promoter_regions

        self.time_point = time_point
        self.experiment = experiment
        self.condition_names = condition_names
        self.gene_names = adata.var_names.to_numpy()
        self.promoter_relative_start = promoter_relative_start
        self.promoter_relative_end = promoter_relative_end

        super().__init__(
            df=promoter_regions,
            seq_len=promoter_relative_end + promoter_relative_start,
            genome=genome,
            end=end,
            rc=rc,
            max_seq_shift=max_seq_shift,
            seed=seed,
        )

        # DFSeqDataset.__init__ always fetches sequence from `df.iloc[:, :3]`
        # (chrom, start, end) -- the "strand" column never reaches grelu's
        # genome-fetching code, so every gene is read off the plain forward
        # genomic strand. Reverse-complement minus-strand genes here so
        # self.seqs holds each gene's sequence in its own transcriptional
        # (sense) orientation, matching the strand-aware window computed by
        # get_promoter_regions().
        minus_mask = (self.df["strand"] == "-").to_numpy()
        if minus_mask.any():
            from grelu.sequence.utils import reverse_complement

            self.seqs[minus_mask] = reverse_complement(
                self.seqs[minus_mask], input_type="indices"
            )

    def get_n_conditions(self):
        return len(self.condition_names)


class SeqWithCounts(Dataset):
    """
    Pairs a sequence dataset with a count matrix (n_genes x Ncond).

    Handles data augmentation by repeating count rows to match an expanded
    sequence dataset (e.g., when rc=True doubles the dataset length).

    Returns: (seq_tensor, count_vector [Ncond])
    """

    def __init__(self, seq_ds, y):
        self.seq_ds = seq_ds

        # Normalise y to numpy for shape operations
        if torch.is_tensor(y):
            y_np = y.detach().cpu().numpy()
        else:
            y_np = np.asarray(y)

        n_seq = len(self.seq_ds)
        n_y = y_np.shape[0]

        if n_seq != n_y:
            assert n_seq % n_y == 0, (
                f"Cannot align: len(seq_ds)={n_seq} not a multiple of y={n_y}"
            )
            factor = n_seq // n_y
            y_np = np.repeat(y_np, factor, axis=0)

        self.y = torch.as_tensor(y_np, dtype=torch.float32)
        assert len(self.seq_ds) == self.y.shape[0], (
            f"len(seq_ds)={len(self.seq_ds)} vs y={self.y.shape[0]}"
        )

        if hasattr(seq_ds, "gene_names"):
            self.gene_names = seq_ds.gene_names

    def __len__(self):
        return self.y.shape[0]

    def __getitem__(self, idx):
        x = self.seq_ds[idx]
        seq = x[0] if isinstance(x, tuple) else x
        return seq, self.y[idx]


class S2FFoldChangeDataset(Dataset):
    """
    For each (gene, condition) pair returns:
        (seq, cond_idx, stim_count, ctrl_count)

    For the control condition itself:
        stim_count == ctrl_count  (same value, so head2 loss targets 0 log-FC)

    All conditions (including ctrl) are included so head1 trains on ctrl samples
    from every batch.

    Length: n_genes * n_conditions
    """

    def __init__(self, seq_with_counts: SeqWithCounts, ctrl_cond_idx: int):
        self.base = seq_with_counts
        _, y0 = self.base[0]
        self.n_conditions = int(y0.shape[0])
        self.ctrl_cond_idx = ctrl_cond_idx

    def __len__(self):
        return len(self.base) * self.n_conditions

    def __getitem__(self, idx):
        gene_idx = idx // self.n_conditions
        cond_idx = idx % self.n_conditions
        x, y_vec = self.base[gene_idx]
        stim_count = y_vec[cond_idx]
        ctrl_count = y_vec[self.ctrl_cond_idx]
        return x, torch.tensor(cond_idx, dtype=torch.long), stim_count, ctrl_count
