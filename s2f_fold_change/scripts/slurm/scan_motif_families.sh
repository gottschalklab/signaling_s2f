#!/bin/bash
# Example SLURM array job: IRF and NF-kB/AP-1 motif hits (scripts/scan_motif_families.py) for the 7 full-model
# LOCO models x 2 gene splits = 14 array tasks. Inputs of the Figure 6 notebook. CPU only.
# Run after compute_attributions.sh has finished. Edit the #SBATCH lines for your cluster.
#
# Submit from the repo root:
#   mkdir -p logs
#   sbatch s2f_fold_change/scripts/slurm/scan_motif_families.sh
#
# Needs FIMO from the MEME Suite in the environment (see the README).
# Output goes into data/attributions/full/<condition>/<split>/; files already there are kept, not overwritten.
#
#SBATCH --job-name=s2f_motif_families
#SBATCH --array=0-13
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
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

python s2f_fold_change/scripts/scan_motif_families.py \
    --attr-dir "data/attributions/full/${HELD_OUT}/${SPLIT}"

echo "Finished $(date)"
