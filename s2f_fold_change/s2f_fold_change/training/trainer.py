"""Training entrypoint for the S2F fold-change model."""

import os
from typing import Optional

import torch
import wandb
import lightning as L
import torch.multiprocessing as mp
from torch.utils.data import DataLoader
from lightning.pytorch import Trainer
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    LearningRateMonitor,
)

from s2f_fold_change.data import get_input_data
from s2f_fold_change.models import S2FModel
from s2f_fold_change.predict import predict_and_save

mp.set_sharing_strategy("file_system")


def train(
    config,
    model_type: str = "full",
    held_out_condition: Optional[str] = None,
) -> None:
    """
    Full training loop for S2FModel.

    Args:
        config:               Config object (or wandb.config) with all required
                              attributes (see configs/params_1h.yaml for reference).
        model_type:           "full" (uses FiLM) or "seq_only" (sequence only).
        held_out_condition:   Name of a condition to exclude from training
                              (LOCO evaluation). None means use all conditions.
    """
    # ── Load data ─────────────────────────────────────────────────────────────
    (
        ds_train, ds_val, ds_test,
        condition_trajs, condition_names, log_size_factors,
        ctrl_cond_idx, heldout_datasets,
    ) = get_input_data(config, held_out_condition=held_out_condition)

    if wandb.run is not None:
        wandb.config.update(
            {"condition_names_in_order": condition_names, "ctrl_cond_idx": ctrl_cond_idx},
            allow_val_change=True,
        )
        if held_out_condition is not None:
            wandb.config.update(
                {"held_out_condition": held_out_condition}, allow_val_change=True
            )

    # ── Build model ───────────────────────────────────────────────────────────
    model = S2FModel(
        n_conditions=len(condition_names),
        condition_names=condition_names,
        ctrl_cond_idx=ctrl_cond_idx,
        log_size_factors=log_size_factors,
        lr=float(getattr(config, "lr", 1e-4)),
        borzoi_fold=int(config.borzoi_fold),
        lora_r=int(getattr(config, "lora_r", 8)),
        lora_alpha=int(getattr(config, "lora_alpha", 16)),
        lora_dropout=float(getattr(config, "lora_dropout", 0.05)),
        lora_target_modules=list(
            getattr(config, "lora_target_modules", ["to_q", "to_k", "to_v", "to_out.0"])
        ),
        borzoi_lr_scale=float(getattr(config, "borzoi_lr_scale", 0.1)),
        stat_input_dim=int(condition_trajs.shape[-1]),
        stat_embed_dim=int(config.stat_embed_dim),
        stat_hidden_dim=int(getattr(config, "stat_hidden_dim", config.stat_embed_dim)),
        n_stat_channels=int(getattr(config, "n_stat_channels", 4)),
        condition_trajs=condition_trajs,
        model_type=model_type,
        poisson_weight=float(getattr(config, "poisson_weight", 1e-3)),
    )

    # ── Output directory ──────────────────────────────────────────────────────
    outdir = str(getattr(config, "outdir", "./output"))
    final_model_dir = os.path.join(outdir, "final_model")
    os.makedirs(final_model_dir, exist_ok=True)

    # ── Logger & callbacks ────────────────────────────────────────────────────
    if wandb.run is not None:
        wandb_logger = WandbLogger(experiment=wandb.run, log_model=False)
    else:
        wandb_logger = None

    checkpoint_cb = ModelCheckpoint(
        monitor="val/head2_pearson",
        mode="max",
        dirpath=final_model_dir,
        filename="best-epoch{epoch:02d}-step{step}",
        save_weights_only=False,
        save_top_k=1,
    )
    early_stop_cb = EarlyStopping(
        monitor="val/head2_pearson",
        mode="max",
        patience=int(getattr(config, "patience", 20)),
        min_delta=0.001,
    )
    lr_monitor_cb = LearningRateMonitor(logging_interval="epoch")

    # ── DataLoaders ───────────────────────────────────────────────────────────
    batch_size = int(getattr(config, "batch_size", 28))
    g = torch.Generator()
    g.manual_seed(19)

    num_workers = int(getattr(config, "num_workers", 1))

    train_loader = DataLoader(
        ds_train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=g,
        persistent_workers=False,
    )
    val_loader = DataLoader(
        ds_val,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=False,
    )

    # ── Trainer ───────────────────────────────────────────────────────────────
    trainer = Trainer(
        max_epochs=int(getattr(config, "epochs", 50)),
        accelerator="auto",
        devices=1,
        logger=wandb_logger,
        log_every_n_steps=20,
        callbacks=[checkpoint_cb, early_stop_cb, lr_monitor_cb],
        gradient_clip_val=0.5,
        min_epochs=8,
    )

    # Sanity-check batch shapes
    x, cond_idx, stim_count, ctrl_count = next(iter(train_loader))
    print(
        f"Batch shapes — seq:{x.shape}, cond_idx:{cond_idx.shape}, "
        f"stim_count:{stim_count.shape}, ctrl_count:{ctrl_count.shape}"
    )

    trainer.fit(model, train_loader, val_loader)

    print("\n--- Training complete ---")
    print(f"Best checkpoint: {checkpoint_cb.best_model_path}")
    if wandb.run is not None:
        wandb.run.summary["best_model_path"] = checkpoint_cb.best_model_path
        with open(os.path.join(final_model_dir, "wandb_run_id.txt"), "w") as f:
            f.write(wandb.run.id)

    # Merge LoRA and export clean weights
    merged_path = os.path.join(final_model_dir, "merged_weights.pt")
    model.merge_and_export(merged_path)

    # ── LOCO held-out evaluation ──────────────────────────────────────────────
    if heldout_datasets is not None and checkpoint_cb.best_model_path:
        print(f"\n--- LOCO evaluation: held-out '{held_out_condition}' ---")

        best_model = S2FModel.load_from_checkpoint(
            checkpoint_cb.best_model_path,
            condition_trajs=condition_trajs,
            log_size_factors=log_size_factors,
            strict=False,
        )
        best_model.eval()

        for split_name, heldout_ds in heldout_datasets.items():
            heldout_loader = DataLoader(
                heldout_ds,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                persistent_workers=False,
            )
            out_prefix = os.path.join(
                final_model_dir,
                f"heldout_{held_out_condition}_{split_name}_predictions",
            )
            predict_and_save(
                model=best_model,
                dataloader=heldout_loader,
                condition_names=condition_names,
                log_size_factors=log_size_factors,
                output_path_prefix=out_prefix,
            )
            print(f"  [{split_name}] saved to {out_prefix}.csv")
