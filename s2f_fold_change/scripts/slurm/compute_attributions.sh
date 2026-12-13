#!/bin/bash
# Example SLURM array job: attributions, seqlets and STAT motif hits (scripts/compute_attributions.py) for the
# 7 full-model LOCO checkpoints x 2 gene splits = 14 array tasks. These are the inputs of the Figure 5 notebook.
# Edit the #SBATCH lines for your cluster.
#
# Submit from the repo root:
#   mkdir -p logs
#   sbatch s2f_fold_change/scripts/slurm/compute_attributions.sh
#
# Needs FIMO from the MEME Suite in the environment (see the README).
# Output goes to data/attributions/full/<condition>/<split>/; files already there are overwritten.
#
#SBATCH --job-name=s2f_attributions
#SBATCH --array=0-13
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=logs/%x-%A-%a.out
#SBATCH --error=logs/%x-%A-%a.err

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
SPLITS=("train" "test")
HELD_OUT=${CONDITIONS[$((SLURM_ARRAY_TASK_ID / 2))]}
SPLIT=${SPLITS[$((SLURM_ARRAY_TASK_ID % 2))]}

echo "Job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname), started $(date)"
echo "Held out: ${HELD_OUT} | gene split: ${SPLIT}"

python s2f_fold_change/scripts/compute_attributions.py \
    --config s2f_fold_change/configs/params_2h_noaug_filt_lt10.yaml \
    --checkpoint "data/checkpoints/full/${HELD_OUT}.ckpt" \
    --held-out-condition "${HELD_OUT}" \
    --gene-split "${SPLIT}" \
    --outdir "data/attributions/full/${HELD_OUT}/${SPLIT}"

echo "Finished $(date)"
