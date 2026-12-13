#!/bin/bash
# Example SLURM array job: HOMER known-motif + de novo enrichment for Figure 6, one task per group of signal-dependent
# STAT sites (4 groups = 4 tasks). Each run: target.fa = one group's sites, background.fa = the other three groups pooled
# (findMotifs.pl FASTA mode, vertebrate known motifs, -len 8,10,12). CPU only. Edit the #SBATCH lines for your cluster.
#
# The inputs (data/homer/<run>/target.fa, background.fa and data/homer/runs.txt) are written by notebooks/figures/
# figure6.ipynb with WRITE_FILES = True. Then submit from the repo root:
#   mkdir -p logs
#   sbatch s2f_fold_change/scripts/slurm/run_homer.sh
# and run figure6.ipynb again to make the figures.
#
# Needs HOMER (see the README). Finished runs are skipped, so a resubmit only reruns what failed.
#
#SBATCH --job-name=s2f_homer
#SBATCH --array=0-3
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%A-%a.out
#SBATCH --error=logs/%x-%A-%a.err

# the HOMER environment from the README (conda create -n homer ...)
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate homer

cd data/homer
if [ ! -s runs.txt ]; then
    echo "ERROR: data/homer/runs.txt not found: run figure6.ipynb with WRITE_FILES = True first" >&2
    exit 1
fi
RUN=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" runs.txt)
if [ -z "${RUN}" ] || [ ! -s "${RUN}/target.fa" ] || [ ! -s "${RUN}/background.fa" ]; then
    echo "ERROR: task ${SLURM_ARRAY_TASK_ID}: no run folder with target.fa / background.fa ('${RUN}')" >&2
    exit 1
fi

echo "Job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname), started $(date) | run: ${RUN}"

if [ -s "${RUN}/homer_out/knownResults.txt" ] && [ -s "${RUN}/homer_out/homerResults/motif1.motif" ]; then
    echo "already done, skipping"
    exit 0
fi
rm -rf "${RUN}/homer_out"          # an unfinished earlier attempt

findMotifs.pl "${RUN}/target.fa" fasta "${RUN}/homer_out" -fasta "${RUN}/background.fa" \
    -mset vertebrates -len 8,10,12 -p ${SLURM_CPUS_PER_TASK}

if [ ! -s "${RUN}/homer_out/knownResults.txt" ]; then      # findMotifs.pl can exit 0 without finishing
    echo "ERROR: HOMER did not finish (no knownResults.txt)" >&2
    exit 1
fi
echo "Finished $(date)"
