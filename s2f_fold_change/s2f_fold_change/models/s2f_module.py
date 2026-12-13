"""S2F two-head Lightning module for fold-change prediction."""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as L
from typing import List, Optional

from .encoders import BorzoiEncoder, STATEncoder, BORZOI_EMBED_DIM
from .film import FiLM


class S2FModel(L.LightningModule):
    """
    Two-head Sequence-to-Function model.

    Head 1 (unstimulated Poisson):
        log_mu_ctrl = head1(seq_embed)
        log_rate_ctrl = log_mu_ctrl + log_sf[ctrl_cond_idx]
        loss: weighted Poisson NLL on ctrl_count

    Head 2 (fold-change Binomial):
        log_fc = head2(film(seq_embed, stat_embed))   [full model]
              or head2(seq_embed)                      [seq_only]
        log_fc_adjusted = log_fc + log_sf[cond_idx] - log_sf[ctrl_cond_idx]
        log_p   = log_fc_adjusted - softplus(log_fc_adjusted)
        log_1mp = -softplus(log_fc_adjusted)
        loss: weighted Binomial NLL on (stim_count, ctrl_count)
    """

    def __init__(
        self,
        n_conditions: int,
        condition_names: List[str],
        ctrl_cond_idx: int,
        log_size_factors: torch.Tensor,  # [Ncond]
        lr: float,
        # Borzoi / LoRA
        borzoi_fold: int,
        lora_r: int,
        lora_alpha: int,
        lora_dropout: float,
        lora_target_modules: List[str],
        borzoi_lr_scale: float,
        # STAT encoder
        stat_input_dim: int,
        stat_embed_dim: int,
        stat_hidden_dim: int,
        n_stat_channels: int,
        condition_trajs: torch.Tensor,  # [Ncond, Ntrajs, n_stat_channels*T]
        # model variant
        model_type: str = "full",       # "full" or "seq_only"
        # loss weighting
        poisson_weight: float = 1e-3,   # scalar downweight on Poisson head
    ):
        super().__init__()
        # Don't save condition_trajs in hparams (large tensor)
        self.save_hyperparameters(ignore=["condition_trajs", "log_size_factors"])

        self.lr = lr
        self.borzoi_lr_scale = borzoi_lr_scale
        self.n_conditions = n_conditions
        self.condition_names: List[str] = list(condition_names)
        self.ctrl_cond_idx = ctrl_cond_idx
        self.model_type = model_type
        self.poisson_weight = poisson_weight

        self.register_buffer("log_size_factors", log_size_factors)
        self.register_buffer("condition_trajs", condition_trajs)

        # ── Borzoi sequence encoder (LoRA) ────────────────────────────────────
        self.borzoi_encoder = BorzoiEncoder(
            borzoi_fold=borzoi_fold,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=lora_target_modules,
        )

        # ── STAT trajectory encoder ───────────────────────────────────────────
        self.stat_encoder = STATEncoder(
            traj_input_dim=stat_input_dim,
            stat_hidden_dim=stat_hidden_dim,
            stat_embed_dim=stat_embed_dim,
            n_channels=n_stat_channels,
        )

        # ── FiLM modulation ───────────────────────────────────────────────────
        self.film = FiLM(stat_embed_dim=stat_embed_dim, seq_dim=BORZOI_EMBED_DIM)

        # ── Head 1: unstimulated baseline (Poisson) ───────────────────────────
        self.head1 = nn.Sequential(
            nn.Linear(BORZOI_EMBED_DIM, BORZOI_EMBED_DIM // 2),
            nn.GELU(),
            nn.Linear(BORZOI_EMBED_DIM // 2, 1),
        )

        # ── Head 2: fold-change (Binomial) ────────────────────────────────────
        self.head2 = nn.Sequential(
            nn.Linear(BORZOI_EMBED_DIM, BORZOI_EMBED_DIM // 2),
            nn.GELU(),
            nn.Linear(BORZOI_EMBED_DIM // 2, 1),
        )

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor, cond_idx: torch.Tensor):
        """
        Args:
            x:        [B, 4, seq_len]  one-hot encoded sequence
            cond_idx: [B] long         index into condition_trajs
        Returns:
            log_mu_ctrl: [B]  log baseline expression (no size factor)
            log_fc:      [B]  log fold change over control (no size factor offset)
        """
        # Sequence embedding from Borzoi
        seq_embed = self.borzoi_encoder(x.float())  # [B, 1920]

        # Head 1: predict baseline (ctrl)
        log_mu_ctrl = self.head1(seq_embed).squeeze(-1)  # [B]

        # STAT embedding for the requested conditions
        cond_embeds = self.stat_encoder(self.condition_trajs)  # [Ncond, stat_embed_dim]
        stat_embed = cond_embeds[cond_idx]                     # [B, stat_embed_dim]

        # Head 2 input depends on model variant
        if self.model_type == "full":
            head2_input = self.film(seq_embed, stat_embed)  # [B, 1920]
        else:  # seq_only
            head2_input = seq_embed                         # [B, 1920]

        log_fc = self.head2(head2_input).squeeze(-1)  # [B]

        return log_mu_ctrl, log_fc

    # ── Loss helpers ──────────────────────────────────────────────────────────

    def _head1_loss(self, log_mu_ctrl: torch.Tensor, ctrl_count: torch.Tensor) -> torch.Tensor:
        """Poisson NLL for the unstimulated head (uses ctrl_cond_idx size factor)."""
        log_rate = log_mu_ctrl + self.log_size_factors[self.ctrl_cond_idx]
        nll = F.poisson_nll_loss(log_rate, ctrl_count, log_input=True, full=False, reduction="none")
        return nll.mean()

    def _head2_loss(
        self,
        log_fc: torch.Tensor,
        cond_idx: torch.Tensor,
        stim_count: torch.Tensor,
        ctrl_count: torch.Tensor,
    ) -> torch.Tensor:
        """Binomial NLL for the fold-change head."""
        log_fc_adj = (
            log_fc
            + self.log_size_factors[cond_idx]
            - self.log_size_factors[self.ctrl_cond_idx]
        )
        log_p = log_fc_adj - F.softplus(log_fc_adj)
        log_1mp = -F.softplus(log_fc_adj)
        nll = -(stim_count * log_p + ctrl_count * log_1mp)
        return nll.mean()

    # ── Shared step ───────────────────────────────────────────────────────────

    def _shared_step(self, batch, stage: str):
        """
        batch: (seq, cond_idx, stim_count, ctrl_count)
            - All samples contribute to head1 loss.
            - Only stimulated samples (cond_idx != ctrl_cond_idx) contribute to head2 loss.
        """
        x, cond_idx, stim_count, ctrl_count = batch
        x = x.float()
        cond_idx = cond_idx.long()
        stim_count = stim_count.float()
        ctrl_count = ctrl_count.float()

        log_mu_ctrl, log_fc = self.forward(x, cond_idx)

        # Head 1: all samples (Poisson on ctrl_count)
        head1_loss = self._head1_loss(log_mu_ctrl, ctrl_count)

        # Head 2: stimulated samples only
        stim_mask = cond_idx != self.ctrl_cond_idx
        if stim_mask.any():
            head2_loss = self._head2_loss(
                log_fc[stim_mask],
                cond_idx[stim_mask],
                stim_count[stim_mask],
                ctrl_count[stim_mask],
            )
        else:
            head2_loss = torch.tensor(0.0, device=self.device, requires_grad=True)

        total_loss = self.poisson_weight * head1_loss + head2_loss

        on_step = (stage == "train")
        self.log(f"{stage}/head1_loss", head1_loss, on_step=on_step, on_epoch=True, prog_bar=False)
        self.log(f"{stage}/head2_loss", head2_loss, on_step=on_step, on_epoch=True, prog_bar=False)
        self.log(f"{stage}/loss", total_loss, on_step=on_step, on_epoch=True, prog_bar=True)

        return total_loss, log_mu_ctrl, log_fc, cond_idx, stim_count, ctrl_count, stim_mask

    # ── Training / Validation ─────────────────────────────────────────────────

    def training_step(self, batch, batch_idx):
        total_loss, *_ = self._shared_step(batch, "train")
        return total_loss

    def validation_step(self, batch, batch_idx):
        (total_loss, log_mu_ctrl, log_fc,
         cond_idx, stim_count, ctrl_count, stim_mask) = self._shared_step(batch, "val")

        with torch.no_grad():
            # Head 1 Pearson: predicted ctrl rate vs true ctrl_count
            log_rate_ctrl = log_mu_ctrl + self.log_size_factors[self.ctrl_cond_idx]
            r1 = self._pearsonr(
                torch.log1p(ctrl_count),
                torch.log1p(torch.exp(log_rate_ctrl)),
            )
            self.log("val/head1_pearson", r1, on_step=False, on_epoch=True, prog_bar=True)

            # Head 2 Pearson (stimulated only): log1p(stim_count) vs log1p(exp(log_fc_adj+log_rate_ctrl))
            if stim_mask.any():
                log_fc_adj = (
                    log_fc[stim_mask]
                    + self.log_size_factors[cond_idx[stim_mask]]
                    - self.log_size_factors[self.ctrl_cond_idx]
                )
                # predicted stim rate = exp(log_fc_adj + log_rate_ctrl)
                log_rate_ctrl_stim = log_mu_ctrl[stim_mask] + self.log_size_factors[self.ctrl_cond_idx]
                pred_stim_rate = torch.exp(log_fc_adj + log_rate_ctrl_stim)
                r2 = self._pearsonr(
                    torch.log1p(stim_count[stim_mask]),
                    torch.log1p(pred_stim_rate),
                )
            else:
                r2 = torch.tensor(0.0, device=self.device)
            self.log("val/head2_pearson", r2, on_step=False, on_epoch=True, prog_bar=True)

        return total_loss

    # ── Utilities ─────────────────────────────────────────────────────────────

    @staticmethod
    def _pearsonr(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        a = a - a.mean()
        b = b - b.mean()
        return (a * b).mean() / (
            torch.sqrt((a * a).mean() + eps) * torch.sqrt((b * b).mean() + eps)
        )

    # ── Optimizer ─────────────────────────────────────────────────────────────

    def configure_optimizers(self):
        borzoi_params = [p for p in self.borzoi_encoder.parameters() if p.requires_grad]
        other_params = (
            list(self.stat_encoder.parameters())
            + list(self.film.parameters())
            + list(self.head1.parameters())
            + list(self.head2.parameters())
        )
        opt = torch.optim.AdamW(
            [
                {"params": borzoi_params, "lr": self.lr * self.borzoi_lr_scale},
                {"params": other_params, "lr": self.lr},
            ],
            weight_decay=3e-4,
        )
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="max", factor=0.5, patience=8
        )
        return {
            "optimizer": opt,
            "lr_scheduler": {
                "scheduler": sched,
                "monitor": "val/head2_pearson",
                "interval": "epoch",
                "frequency": 1,
            },
        }

    # ── LoRA checkpoint hooks ──────────────────────────────────────────────────

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        """Ensure LoRA adapter state is captured alongside base weights."""
        # Lightning saves state_dict automatically; nothing extra needed for peft,
        # but we tag the checkpoint so we know LoRA is present.
        checkpoint["lora_merged"] = False

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        """No special action needed; peft state restores via state_dict."""
        pass

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        # condition_trajs and log_size_factors are passed explicitly at load
        # time and may differ in size from the checkpoint (e.g. when predicting
        # a different set of conditions).  Drop them so the values set in
        # __init__ are kept.
        for key in ("log_size_factors", "condition_trajs"):
            checkpoint["state_dict"].pop(key, None)

    # ── Export ────────────────────────────────────────────────────────────────

    def merge_and_export(self, path: str) -> None:
        """Merge LoRA weights into the base model and save the full state_dict."""
        self.borzoi_encoder.merge_lora()
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        torch.save(self.state_dict(), path)
        print(f"[S2FModel] Merged weights saved to {path}")
