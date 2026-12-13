#!/bin/bash
# Example SLURM array job: eval-zero attributions, seqlets and STAT motif hits (scripts/compute_attributions.py
# --zero-signal) for the 7 full-model LOCO checkpoints x 4 zeroed signals x 2 gene splits = 56 array tasks
# (about 10 min each on one GPU). Inputs of the Figure 6 notebook. Edit the #SBATCH lines for your cluster.
#
# Submit from the repo root:
#   mkdir -p logs
#   sbatch s2f_fold_change/scripts/slurm/compute_attributions_eval_zero.sh
#
# Needs FIMO from the MEME Suite in the environment (see the README).
# Output goes to data/attributions/eval_zero/<signal>/<condition>/<split>/; files already there are overwritten.
#
#SBATCH --job-name=s2f_eval_zero
#SBATCH --array=0-55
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
SIGNALS=("pSTAT1" "pSTAT3" "p65_p38" "all")
SPLITS=("train" "test")

# task index -> (condition, signal, split), split varying fastest
i=${SLURM_ARRAY_TASK_ID}
SPLIT=${SPLITS[$(( i % 2 ))]}
SIGNAL=${SIGNALS[$(( (i / 2) % 4 ))]}
HELD_OUT=${CONDITIONS[$(( i / 8 ))]}

echo "Job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname), started $(date)"
echo "Held out: ${HELD_OUT} | zeroed signal: ${SIGNAL} | gene split: ${SPLIT}"

python s2f_fold_change/scripts/compute_attributions.py \
    --config s2f_fold_change/configs/params_2h_noaug_filt_lt10.yaml \
    --checkpoint "data/checkpoints/full/${HELD_OUT}.ckpt" \
    --held-out-condition "${HELD_OUT}" \
    --gene-split "${SPLIT}" \
    --zero-signal "${SIGNAL}" \
    --outdir "data/attributions/eval_zero/${SIGNAL}/${HELD_OUT}/${SPLIT}"

echo "Finished $(date)"
