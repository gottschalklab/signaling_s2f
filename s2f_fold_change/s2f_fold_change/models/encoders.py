"""Sequence and STAT trajectory encoders for the S2F fold-change model."""

import contextlib
import os
import re
from pathlib import Path

import torch
import torch.nn as nn
from typing import List, Optional

import grelu.resources
from grelu.model.models import BorzoiPretrainedModel
from peft import get_peft_model, LoraConfig

BORZOI_EMBED_DIM = 1920  # dimension of sequence embedding output by Borzoi

# Pretrained Borzoi weights from the gReLU model zoo on Hugging Face.
# grelu 1.0.10 downloads these from its legacy Weights & Biases model zoo,
# which no longer accepts newly created W&B API keys; the gReLU authors
# migrated the zoo to Hugging Face (gReLU issue #180, v1.1.0). The file
# human_state_dict_rep{N}.h5 is byte-identical to the W&B artifact
# human_state_dict_fold{N} (SHA-256 de8c5568...0ed0e7 for N=0).
BORZOI_HF_REPO = "Genentech/borzoi-model"
BORZOI_HF_REVISION = "9d9e6915f21aba8bfeccca4af2c72deef291af8d"  # pinned commit


class _HFBorzoiArtifact:
    """Stand-in for the W&B artifact object grelu expects: has .download(root)."""

    def __init__(self, fold: int):
        self.fold = fold

    def download(self, root):
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            repo_id=BORZOI_HF_REPO,
            filename=f"human_state_dict_rep{self.fold}.h5",
            revision=BORZOI_HF_REVISION,
        )
        # grelu then loads <root>/fold{N}.h5
        os.symlink(path, Path(root) / f"fold{self.fold}.h5")
        return root


def _hf_get_artifact(name, project, host=None, alias="latest"):
    m = re.fullmatch(r"human_state_dict_fold(\d+)", name)
    if project != "borzoi" or m is None:
        raise ValueError(f"No Hugging Face mapping for W&B artifact {project}/{name}")
    return _HFBorzoiArtifact(int(m.group(1)))


@contextlib.contextmanager
def _borzoi_weights_from_huggingface():
    """
    Make grelu's BorzoiPretrainedModel fetch its weights from Hugging Face
    instead of Weights & Biases (no W&B account or login needed). Only the
    download source changes; grelu's own loading code is untouched.
    """
    original = grelu.resources.get_artifact
    grelu.resources.get_artifact = _hf_get_artifact
    try:
        yield
    finally:
        grelu.resources.get_artifact = original


class STATEncoder(nn.Module):
    """
    Encodes a batch of signaling trajectories into a fixed-size embedding
    for each condition using 1D convolution + attention pooling over trajectories.

    Input:
        trajs: Tensor [Ncond, Ntrajs, D] where D = n_channels * n_timepoints
            (signaling markers concatenated along the last dim, e.g.
             pSTAT1 | pSTAT3 | p65 | p38 for n_channels=4)

    Output:
        Tensor [Ncond, stat_embed_dim]
    """

    def __init__(
        self,
        traj_input_dim: int,
        stat_hidden_dim: int,
        stat_embed_dim: int,
        n_channels: int = 4,
    ):
        super().__init__()
        self.n_channels = n_channels
        self.n_timepoints = traj_input_dim // self.n_channels

        # Stack of 1D convolutions along the time axis; input channels = n_stats = 2
        self.trajectory_encoder = nn.Sequential(
            nn.Conv1d(self.n_channels, stat_hidden_dim, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Conv1d(stat_hidden_dim, stat_hidden_dim, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Conv1d(stat_hidden_dim, stat_embed_dim, kernel_size=7, padding=3),
            nn.GELU(),
        )

        # Attention scorer: maps each trajectory embedding to a scalar weight
        self.attention_scorer = nn.Sequential(
            nn.Linear(stat_embed_dim, stat_hidden_dim),
            nn.Tanh(),
            nn.Linear(stat_hidden_dim, 1),
        )

    def forward(self, trajs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            trajs: [Ncond, Ntrajs, D]
        Returns:
            [Ncond, stat_embed_dim]
        """
        Ncond, Ntrajs, D = trajs.shape
        # Reshape to (Ncond*Ntrajs, n_channels, n_timepoints) for Conv1d
        x = trajs.view(Ncond * Ntrajs, self.n_channels, self.n_timepoints)
        x = self.trajectory_encoder(x)       # [Ncond*Ntrajs, stat_embed_dim, T']
        x = x.mean(dim=-1)                   # [Ncond*Ntrajs, stat_embed_dim]
        h = x.view(Ncond, Ntrajs, -1)        # [Ncond, Ntrajs, stat_embed_dim]

        # Attention pooling over trajectories
        s = self.attention_scorer(h)          # [Ncond, Ntrajs, 1]
        alpha = torch.softmax(s, dim=1)       # [Ncond, Ntrajs, 1]
        return (alpha * h).sum(dim=1)         # [Ncond, stat_embed_dim]


class BorzoiEncoder(nn.Module):
    """
    Wraps BorzoiPretrainedModel with LoRA (via peft) for parameter-efficient fine-tuning.

    forward(x) returns seq_embed [B, BORZOI_EMBED_DIM] by averaging the spatial
    feature map produced by the Borzoi embedding tower.

    Call merge_lora() before saving to fold LoRA deltas into base weights for a
    clean, single-weight checkpoint.
    """

    def __init__(
        self,
        borzoi_fold: int,
        lora_r: int,
        lora_alpha: int,
        lora_dropout: float,
        target_modules: Optional[List[str]] = None,
    ):
        super().__init__()

        if target_modules is None:
            target_modules = ["to_q", "to_k", "to_v", "to_out.0"]

        # Load pre-trained Borzoi; we only use its embedding tower
        with _borzoi_weights_from_huggingface():
            base = BorzoiPretrainedModel(
                n_tasks=1,
                fold=borzoi_fold,
                final_pool_func=None,
            )

        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            bias="none",
        )
        self.borzoi = get_peft_model(base, lora_config)
        self.borzoi.print_trainable_parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: one-hot encoded sequence [B, 4, seq_len]
        Returns:
            seq_embed: [B, BORZOI_EMBED_DIM]
        """
        # The PEFT-wrapped model still exposes the underlying embedding attribute
        feat_map = self.borzoi.base_model.embedding(x)  # [B, BORZOI_EMBED_DIM, L]
        return feat_map.mean(dim=-1)                     # [B, BORZOI_EMBED_DIM]

    def merge_lora(self) -> None:
        """Merge LoRA weights into the base model weights in-place."""
        self.borzoi.merge_adapter()
        self.borzoi.disable_adapter_layers()
