#!/bin/bash
# Example SLURM array job: train one model 7 times, holding out each stimulated condition in turn (LOCO).
# One array task per held-out condition. Edit the #SBATCH lines for your cluster.
#
# Submit from the repo root (the data/ paths in the configs are relative to it):
#   mkdir -p logs
#   sbatch s2f_fold_change/scripts/slurm/train_loco.sh <config.yaml> <full|seq_only> <run_name>
# Examples (the models in the paper):
#   sbatch s2f_fold_change/scripts/slurm/train_loco.sh s2f_fold_change/configs/params_2h_noaug_filt_lt10.yaml full full
#   sbatch s2f_fold_change/scripts/slurm/train_loco.sh s2f_fold_change/configs/params_2h_noaug_filt_lt10.yaml seq_only seq_only
#   sbatch s2f_fold_change/scripts/slurm/train_loco.sh s2f_fold_change/configs/params_2h_noaug_filt_lt10_no_pSTAT1.yaml full LOFO_no_pSTAT1
#
#SBATCH --job-name=s2f_train_loco
#SBATCH --array=0-6
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=logs/%x-%A-%a.out
#SBATCH --error=logs/%x-%A-%a.err

CONFIG_FILE=$1
MODEL_TYPE=$2      # full or seq_only
RUN_NAME=$3        # output folder name, e.g. full, seq_only, LOFO_no_pSTAT1

# the environment from the README (conda create -n signaling_s2f ...)
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate signaling_s2f

CONDITIONS=(
    "WT_TNFa_10_2H_Ex1"
    "WT_IL6_10_2H_Ex1"
    "WT_IL10_10_2H_Ex1"
    "WT_IFNb_10_2H_Ex1"
    "WT_IL6TNFa_10_2H_Ex1"
    "WT_IL10TNFa_10_2H_Ex1"
    "WT_IFNbTNFa_10_2H_Ex1"
)
HELD_OUT=${CONDITIONS[$SLURM_ARRAY_TASK_ID]}

# a new dated folder per submission, so earlier runs are never overwritten
OUTDIR="results/$(date +%Y%m%d)_${RUN_NAME}_${SLURM_ARRAY_JOB_ID}/loco_${HELD_OUT}"
mkdir -p "${OUTDIR}"
export WANDB_DIR="${OUTDIR}"

echo "Job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname), started $(date)"
echo "Config: ${CONFIG_FILE} | model: ${MODEL_TYPE} | held out: ${HELD_OUT} | output: ${OUTDIR}"

s2f train "${CONFIG_FILE}" \
    --model-type "${MODEL_TYPE}" \
    --held-out-condition "${HELD_OUT}" \
    --outdir "${OUTDIR}"

echo "Finished $(date)"
