"""Command-line interface for the S2F fold-change model."""

import os
import sys
from pathlib import Path
from typing import Optional

import typer
import yaml
import torch
import lightning as L

app = typer.Typer(name="s2f", help="S2F fold-change model CLI")


def _load_config(config_path: Path) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _dict_to_cfg(d: dict):
    """Convert a plain dict to an attribute-access object."""
    class _Cfg:
        pass
    cfg = _Cfg()
    for k, v in d.items():
        setattr(cfg, k, v)
    return cfg


@app.command("train")
def train_cmd(
    config: Path = typer.Argument(..., help="Path to YAML config file"),
    model_type: str = typer.Option("full", "--model-type", help="'full' or 'seq_only'"),
    held_out_condition: Optional[str] = typer.Option(
        None, "--held-out-condition", help="Condition name to hold out (LOCO)"
    ),
    # Hyperparameter overrides
    borzoi_fold: Optional[int] = typer.Option(None, "--borzoi-fold"),
    lr: Optional[float] = typer.Option(None, "--lr"),
    batch_size: Optional[int] = typer.Option(None, "--batch-size"),
    epochs: Optional[int] = typer.Option(None, "--epochs"),
    stat_embed_dim: Optional[int] = typer.Option(None, "--stat-embed-dim"),
    lora_r: Optional[int] = typer.Option(None, "--lora-r"),
    lora_alpha: Optional[int] = typer.Option(None, "--lora-alpha"),
    wandb_project: Optional[str] = typer.Option("s2f_fold_change", "--wandb-project"),
    seed: int = typer.Option(19, "--seed"),
    outdir: Path = typer.Option(Path("./output"), "--outdir"),
):
    """Train the S2F fold-change model."""
    import wandb
    from s2f_fold_change.training import train

    L.seed_everything(seed, workers=True)

    config_dict = _load_config(config)

    # Apply CLI overrides
    overrides = {
        "borzoi_fold": borzoi_fold,
        "lr": lr,
        "batch_size": batch_size,
        "epochs": epochs,
        "stat_embed_dim": stat_embed_dim,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "outdir": str(outdir),
    }
    for k, v in overrides.items():
        if v is not None:
            config_dict[k] = v

    config_dict["model_type"] = model_type
    if held_out_condition is not None:
        config_dict["held_out_condition"] = held_out_condition

    os.makedirs(str(outdir), exist_ok=True)

    job_type = "LOCO" if held_out_condition else "train"
    run_name = f"s2f_{model_type}_fold{config_dict.get('borzoi_fold', 0)}"
    if held_out_condition:
        run_name += f"_heldout_{held_out_condition}"

    with wandb.init(
        project=wandb_project or "s2f_fold_change",
        config=config_dict,
        job_type=job_type,
        name=run_name,
    ) as run:
        wandb.config.update({"cwd": os.getcwd()}, allow_val_change=True)
        cfg = wandb.config
        train(cfg, model_type=model_type, held_out_condition=held_out_condition)


@app.command("predict")
def predict_cmd(
    config: Path = typer.Argument(..., help="Path to YAML config file"),
    ckpt_path: Path = typer.Argument(..., help="Path to Lightning checkpoint (.ckpt)"),
    outdir: Path = typer.Option(Path("./predictions"), "--outdir"),
    split: str = typer.Option("test", "--split", help="'train', 'val', or 'test'"),
    batch_size: Optional[int] = typer.Option(None, "--batch-size"),
    num_workers: int = typer.Option(4, "--num-workers"),
    seed: int = typer.Option(19, "--seed"),
):
    """Run prediction with a trained S2FModel checkpoint."""
    import torch
    from torch.utils.data import DataLoader
    from s2f_fold_change.data import get_input_data
    from s2f_fold_change.models import S2FModel
    from s2f_fold_change.predict import predict_and_save

    L.seed_everything(seed, workers=True)

    config_dict = _load_config(config)
    cfg = _dict_to_cfg(config_dict)

    (
        ds_train, ds_val, ds_test,
        condition_trajs, condition_names, log_size_factors,
        ctrl_cond_idx, _,
    ) = get_input_data(cfg)

    dataset = {"train": ds_train, "val": ds_val, "test": ds_test}[split]

    bs = batch_size if batch_size is not None else int(getattr(cfg, "batch_size", 32))
    loader = DataLoader(
        dataset,
        batch_size=bs,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=(num_workers > 0),
        pin_memory=torch.cuda.is_available(),
    )

    model = S2FModel.load_from_checkpoint(
        str(ckpt_path),
        condition_trajs=condition_trajs,
        log_size_factors=log_size_factors,
        strict=False,
    )
    # ctrl_cond_idx / n_conditions / condition_names come from the checkpoint
    # hparams (training conditions) and must be overwritten with the values
    # computed from the current config.
    model.ctrl_cond_idx = ctrl_cond_idx
    model.n_conditions = len(condition_names)
    model.condition_names = list(condition_names)
    model.eval()

    os.makedirs(str(outdir), exist_ok=True)
    out_prefix = os.path.join(str(outdir), f"{split}_predictions")

    print(f"[predict] split={split}, dataset_len={len(dataset)}, conditions={len(condition_names)}")

    predict_and_save(
        model=model,
        dataloader=loader,
        condition_names=condition_names,
        log_size_factors=log_size_factors,
        output_path_prefix=out_prefix,
    )

    print(f"[predict] done. Output: {out_prefix}.*")


if __name__ == "__main__":
    app()
