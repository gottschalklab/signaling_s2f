# signaling_s2f
A signaling-informed sequence-to-function model predicts STAT-specific regulatory logic 

## Abstract

<p align="justify">
Cells interpret dynamic signaling inputs to produce context-specific gene expression, but the gene-level decoding of signaling remains poorly understood. In the case of cytokine signaling, diverse ligands activate overlapping pathways, including signal transducer and activator of transcription (STAT) transcription factors, yet drive distinct gene programs. Here, we present a signaling-informed sequence-to-function (S2F) model that predicts cytokine-induced gene expression from DNA sequence and signaling dynamics. Adding signaling information improved per-gene predictions for genes in held-out conditions compared with a sequence-only model. Ablating individual signaling inputs identified functionally distinct gene groups whose predictions depended on STAT1 or STAT3 signaling. Model attributions highlighted STAT motif-containing sequences that coincided with experimentally observed STAT3 binding. The sequence features prioritized by the model depended on the cytokine condition, and these shifted when individual signaling inputs were perturbed. Sequence context distinguished STAT sites by their signaling dependence, with ISRE and NF-kB motifs flanking STAT motifs that depended on p-STAT1 and p65/p-p38, respectively.  Together, these results show that signaling-informed S2F models can reveal the sequence basis of response specificity, providing a general framework for linking signaling dynamics to gene regulation.
</p>

## Model architecture

<p align="center">
  <img src="images/model_architecture.png" width="700">
</p>

## Repository structure

```
signaling_s2f/
├── s2f_fold_change/          # model package
│   ├── pyproject.toml
│   ├── s2f_fold_change/      # source code (models, data loading, training, prediction)
│   ├── configs/              # training configs (full model + LOFO variants)
│   └── scripts/              # attributions, motif scans, and example SLURM job scripts (slurm/)
├── notebooks/
│   ├── trajectories/         # simulate signaling trajectories, make LOFO variants
│   └── figures/              # one notebook per paper figure
├── images/                   # figures used in this README
└── data/                     # small files are in the repo; the rest is downloaded or regenerated -- see Data below
```

## Installation

```bash
git clone https://github.com/gottschalklab/signaling_s2f.git
cd signaling_s2f

conda create -n signaling_s2f python=3.11 -y
conda activate signaling_s2f

pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
pip install -e s2f_fold_change/
```

The key dependencies are pinned to the versions used for the paper. To reproduce the exact environment (every package), install from the lock file instead of the last line above:

```bash
pip install -r s2f_fold_change/requirements-lock.txt
pip install -e s2f_fold_change/ --no-deps
```

The figure notebooks in `notebooks/figures/` need a few extra packages and a Jupyter kernel:

```bash
pip install seaborn==0.13.2 adjustText==1.4.0 scikit-learn==1.7.2 matplotlib-venn==1.1.2 gseapy==1.1.12 \
    mygene==3.2.2 lxml==6.0.2 statsmodels==0.14.5 pyarrow==24.0.0 logomaker==0.8.7 ipykernel
python -m ipykernel install --user --name signaling_s2f --display-name "signaling_s2f"
```

Computing attributions (see below) also needs FIMO from the MEME Suite, which is installed with conda, not pip:

```bash
conda install -c conda-forge -c bioconda meme=5.5.9
```

The Figure 6 notebook also uses HOMER (motif enrichment and motif logos). Install it in its own environment so it does not
change the packages above, and make sure `homer2` is on your `PATH` when you start Jupyter (or edit `HOMER_BIN` in the notebook):

```bash
conda create -n homer -c bioconda -c conda-forge homer=5.1
```

The model needs the mm10 genome. Install it once with `genomepy`, from UCSC (if it is missing, the model tries to download it on first use, but then `genomepy` first queries other providers, and a temporary outage of one of them stops the run):

```bash
python -c "import genomepy; genomepy.install_genome('mm10', provider='UCSC', annotation=False)"
```

On first use, the pretrained Borzoi weights (~740 MB) are downloaded automatically from the gReLU model zoo on Hugging Face ([`Genentech/borzoi-model`](https://huggingface.co/Genentech/borzoi-model)). No Weights & Biases account is needed.

## Data

All data go in `data/`. They come from four places:

* **In this repository:** held-out predictions of every LOCO model (`predictions/`), the raw single-cell immunofluorescence (`signaling_IF/`), and small gene tables (`RNAseq/all_comparisons_DEG_list.txt`, `RNAseq/gene_id_to_name.csv`, `CUT_RUN/gene_binding_all_sets.tsv`, `CUT_RUN/IL6_reproducible_consensus.bed`).
* **Zenodo** ([10.5281/zenodo.25078301](https://doi.org/10.5281/zenodo.25078301)): the processed RNA-seq counts, the simulated signaling trajectories, and the trained checkpoints of all models (see [Download the data](#download-the-data)).
* **Public sources** (download yourself, see below): mm10 chromosome sizes, the GENCODE annotation, STAT3 / H3K4me3 CUT&RUN, and the BMDM ATAC-seq that the consensus peaks are derived from.
* **Made by the scripts in this repository:** attributions and motif hits (`attributions/`), and the Figure 6 cache and HOMER results (`figure6_cache/`, `homer/`).

```
data/
├── RNAseq/
│   ├── 20260629_RNAseq_counts_7conds_filt_lt10.h5ad   # Zenodo
│   ├── all_comparisons_DEG_list.txt   # DEGs vs Unstim (union over the 7 stimuli), used by the figure notebooks (in the repo)
│   ├── gene_id_to_name.csv            # Ensembl gene ID -> gene name (in the repo)
│   └── annotation/mm10.chrom.sizes    # public: UCSC
├── annotation/          # public: GENCODE mouse release M10 GTF (gencode.vM10.annotation.gtf)
├── ATAC/                # derived consensus peaks from Cilenti et al. 2021, 3 replicates (sorted_noDups_BMDMs_UT_{A,B,C}_ATAC.bed)
├── attributions/        # made by the scripts (see Attributions below)
│   ├── full/            # <condition>/<train|test>/: seqlets with STAT, IRF and NF-kB/AP-1 motif hits
│   └── eval_zero/       # same, with one signal set to 0 at inference: <pSTAT1|pSTAT3|p65_p38|all>/<condition>/<split>/
├── checkpoints/         # Zenodo: trained models, one per held-out condition (e.g. WT_IL6_10_2H_Ex1.ckpt)
│   ├── full/
│   ├── seq_only/
│   └── LOFO/            # no_pSTAT1/, no_pSTAT3/, no_p65_p38/
├── CUT_RUN/             # public (GEO GSE359040): IL6_STAT3_{1,2}_RPGC.bw, H3K4Me3.RPGC.bw;
│                        # in the repo: gene_binding_all_sets.tsv (IL-6 DE class + STAT3 peaks per gene),
│                        # IL6_reproducible_consensus.bed (STAT3 IL-6 consensus peaks)
├── figure6_cache/       # made by figure6.ipynb (WRITE_FILES = True): processed tables and HOMER motif scans
├── homer/               # HOMER inputs and results for Figure 6: c20__<condition>/ (see Reproducing the figures)
├── predictions/         # in the repo: held-out predictions of each LOCO model, used by the figure notebooks
│   ├── full/            # one folder per held-out condition
│   ├── seq_only/
│   └── LOFO/            # no_pSTAT1/, no_pSTAT3/, no_p65_p38/, then one folder per held-out condition
├── signaling_IF/        # in the repo: raw single-cell immunofluorescence, input of the trajectory simulation
│   ├── exp1/
│   └── exp2/
└── trajectories/        # Zenodo: simulated signaling trajectories, one CSV per condition
    ├── full/
    └── LOFO/            # leave-one-factor-out variants
        ├── no_pSTAT1/
        ├── no_pSTAT3/
        └── no_p65_p38/
```

### Download the data

**Zenodo** ([10.5281/zenodo.25078301](https://doi.org/10.5281/zenodo.25078301)). Run from the repository root:

```bash
cd data
for f in checkpoints_full.zip checkpoints_seq_only.zip checkpoints_LOFO.zip trajectories.zip; do
    wget "https://zenodo.org/records/25078302/files/$f?download=1" -O $f
    unzip $f && rm $f
done
wget "https://zenodo.org/records/25078302/files/20260629_RNAseq_counts_7conds_filt_lt10.h5ad?download=1" \
    -O RNAseq/20260629_RNAseq_counts_7conds_filt_lt10.h5ad
cd ..
```

| File | Size | Contents |
|---|---|---|
| `checkpoints_full.zip` | 4.8 GB | 7 full (signaling-informed) models, one per held-out condition |
| `checkpoints_seq_only.zip` | 4.8 GB | 7 sequence-only models |
| `checkpoints_LOFO.zip` | 15 GB | 21 LOFO models: no_pSTAT1, no_pSTAT3, no_p65_p38 × 7 held-out conditions |
| `trajectories.zip` | 65 MB | simulated signaling trajectories (full + 3 LOFO variants) |
| `20260629_RNAseq_counts_7conds_filt_lt10.h5ad` | 15 MB | processed bulk RNA-seq counts (raw data: GEO [GSE359039](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE359039)) |

You only need what you use: e.g. the figure notebooks 1, 3 and 4 need no checkpoints, and Figure 2 only the full models.

**Public files:**

```bash
# mm10 chromosome sizes (UCSC)
mkdir -p data/RNAseq/annotation
wget https://hgdownload.soe.ucsc.edu/goldenPath/mm10/bigZips/mm10.chrom.sizes -O data/RNAseq/annotation/mm10.chrom.sizes

# GENCODE mouse release M10 annotation (Figure 5 gene models)
mkdir -p data/annotation
wget https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_mouse/release_M10/gencode.vM10.annotation.gtf.gz -O - \
    | gunzip > data/annotation/gencode.vM10.annotation.gtf
```

* **STAT3 and H3K4me3 CUT&RUN** (Figure 5): GEO [GSE359040](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE359040). The notebook expects the GEO files without their `GSM…_` prefix:

  ```bash
  mkdir -p data/CUT_RUN && cd data/CUT_RUN
  GEO=https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM10277nnn
  wget $GEO/GSM10277805/suppl/GSM10277805_IL6_STAT3_1_RPGC.bw -O IL6_STAT3_1_RPGC.bw
  wget $GEO/GSM10277806/suppl/GSM10277806_IL6_STAT3_2_RPGC.bw -O IL6_STAT3_2_RPGC.bw
  wget $GEO/GSM10277803/suppl/GSM10277803_H3K4Me3_RPGC.bw -O H3K4Me3.RPGC.bw
  cd ../..
  ```

  The reproducible consensus peak set (`IL6_reproducible_consensus.bed`, STAT3 IL-6, 1,322 peaks called from the
  two replicates above) is in this repository — it is not a GEO supplementary file.
* **Untreated BMDM ATAC-seq peaks** (Figure 6): derived consensus peaks, re-processed in this study from the raw ATAC-seq of Cilenti et al. (2021), *A PGE2-MEF2A axis enables context-dependent control of inflammatory gene expression*, Immunity 54, 1665–1682 ([doi:10.1016/j.immuni.2021.05.016](https://doi.org/10.1016/j.immuni.2021.05.016)); the raw ATAC-seq is in ArrayExpress under [E-MTAB-9252](https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-9252) (the 3 untreated BMDM replicates). They are not supplementary files of that paper: one peak set is called across the 3 untreated replicates, and each file gives that same peak set with its own replicate's read counts. The notebook expects the 3 files in `data/ATAC/` as `sorted_noDups_BMDMs_UT_{A,B,C}_ATAC.bed`, 4 columns without a header (chromosome, start, end, count), with identical coordinates in all 3.

The mm10 genome itself is installed with `genomepy` (see [Installation](#installation)).

### Input formats

* **RNA-seq counts** (`.h5ad`)

  Raw counts, samples × genes (23 samples × 11,927 genes). Required columns:
  * `obs`: `perturbation`, `stimulant`, `dosage`, `time`, `experiment`, `log_size_factor`. Conditions are named `{perturbation}_{stimulant}_{dosage}_{time}_{experiment}`, e.g. `WT_IL6_10_2H_Ex1`.
  * `var`: `Chromosome`, `Start`, `End`, `strand` (gene coordinates, used to extract the promoter-centered sequence) and `dataset` (`train` / `val` / `test` gene split).

* **Signaling trajectories** (`.csv`, one per condition)

  Simulated single-cell signaling trajectories. Rows are simulated cells (1,000); columns are `{marker}_{timepoint}` for timepoints 0–90 min, grouped by marker:
  ```
  pSTAT1_0,pSTAT1_1,...,pSTAT1_90,pSTAT3_0,...,pSTAT3_90,p65_0,...,p65_90,p38_0,...,p38_90
  ```
  The full model uses all 4 markers (364 columns). LOFO variants omit one marker (or p65 and p38 together) and are used with the matching LOFO config.

* **Chromosome sizes** (`mm10.chrom.sizes`)

  Two tab-separated columns: chromosome name and length.

## Simulating signaling trajectories

The trajectories in `data/trajectories/` are what the paper's models were trained on, so you don't need to regenerate them to train a model. The notebooks in `notebooks/trajectories/` show how they were made:

1. **`simulate_trajectories.ipynb`** builds the full trajectories from the single-cell immunofluorescence data in `data/signaling_IF/`. For each marker and stimulus, it fits a gamma pulse to the KDE mode of the measured cells at each timepoint, then simulates 1,000 trajectories by scaling the fitted curve with a log-normal per-cell factor (seed 42). The trajectories are plotted in Figure 1B (`notebooks/figures/figure1.ipynb`).
2. **`subset_trajectories_LOFO.ipynb`** makes the LOFO variants by removing one marker's columns (or p65 and p38 together) from the full trajectories. No values are changed.

Open the notebooks from `notebooks/trajectories/`, since their paths are relative to that folder. By default nothing is saved. To write the CSVs, uncomment the save lines; files go to `data/trajectories_regenerated/`, so the training trajectories are never overwritten.

## Training a model

To train a model, use `s2f train` with a config file. Run all commands from the repository root, since data paths in the configs are relative to it.

```bash
s2f train <config.yaml> [options]
```

* ``<config.yaml>``

  YAML file specifying the data paths, sequence window, and hyperparameters. Configs used in the paper are in `s2f_fold_change/configs/`:

  | Config | Description |
  |---|---|
  | `params_2h_noaug_filt_lt10.yaml` | Main model (all 4 signaling markers) |
  | `params_2h_noaug_filt_lt10_no_pSTAT1.yaml` | LOFO: pSTAT1 removed |
  | `params_2h_noaug_filt_lt10_no_pSTAT3.yaml` | LOFO: pSTAT3 removed |
  | `params_2h_noaug_filt_lt10_no_p65_p38.yaml` | LOFO: p65 and p38 removed |

* ``--model-type``

  `full` (sequence + signaling, default) or `seq_only` (sequence only, ignores signaling trajectories).

* ``--held-out-condition``

  Condition to hold out from training (leave-one-condition-out, LOCO), e.g. `WT_IL6_10_2H_Ex1`. After training, predictions for the held-out condition are written automatically.

* ``--outdir``

  Output directory (default `./output`). The best checkpoint and held-out predictions are saved in `<outdir>/final_model/`. Reusing an existing `--outdir` overwrites its predictions, so use a new directory for each run (e.g. include the date, as in the example below).

* ``--seed``

  Random seed (default 19).

* ``--wandb-project``

  Weights & Biases project name for logging training runs (optional). To train without a W&B account, set `WANDB_MODE=disabled` (or `WANDB_MODE=offline` to log locally).

* Hyperparameter overrides: ``--lr``, ``--batch-size``, ``--epochs``, ``--borzoi-fold``, ``--stat-embed-dim``, ``--lora-r``, ``--lora-alpha``

  Override the corresponding value in the config file.

### Run the code

Train the full model with IL-6 held out:

```bash
s2f train s2f_fold_change/configs/params_2h_noaug_filt_lt10.yaml \
    --model-type full \
    --held-out-condition WT_IL6_10_2H_Ex1 \
    --outdir results/$(date +%Y%m%d)_full/loco_WT_IL6_10_2H_Ex1
```

In the paper, each model was trained 7 times, holding out each stimulated condition in turn:

```
WT_IL6_10_2H_Ex1   WT_IL10_10_2H_Ex1   WT_IFNb_10_2H_Ex1   WT_TNFa_10_2H_Ex1
WT_IL6TNFa_10_2H_Ex1   WT_IL10TNFa_10_2H_Ex1   WT_IFNbTNFa_10_2H_Ex1
```

for each of these models:

| Model | Config | `--model-type` |
|---|---|---|
| Full | `params_2h_noaug_filt_lt10.yaml` | `full` |
| Sequence-only | `params_2h_noaug_filt_lt10.yaml` | `seq_only` |
| LOFO (×3) | `params_2h_noaug_filt_lt10_no_*.yaml` | `full` |

On a SLURM cluster, `s2f_fold_change/scripts/slurm/train_loco.sh` trains all 7 LOCO models of one type as an array job (edit its `#SBATCH` lines for your cluster):

```bash
mkdir -p logs
sbatch s2f_fold_change/scripts/slurm/train_loco.sh s2f_fold_change/configs/params_2h_noaug_filt_lt10.yaml full full
sbatch s2f_fold_change/scripts/slurm/train_loco.sh s2f_fold_change/configs/params_2h_noaug_filt_lt10.yaml seq_only seq_only
sbatch s2f_fold_change/scripts/slurm/train_loco.sh s2f_fold_change/configs/params_2h_noaug_filt_lt10_no_pSTAT1.yaml full LOFO_no_pSTAT1
```

## Predicting with a trained model

```bash
s2f predict <config.yaml> <checkpoint.ckpt> [options]
```

* ``--split``

  Gene split to predict: `train`, `val`, or `test` (default).
* ``--outdir``

  Output directory (default `./predictions`).
* ``--batch-size``, ``--num-workers``, ``--seed``

Outputs are NumPy arrays named `{split}_predictions_*.npy`, including predicted log fold change (`log_fc`, `log_fc_adj`), `fold_change`, gene names, and condition names. Arrays are genes × conditions.

## Loading a trained model

The checkpoints are PyTorch Lightning checkpoints. They contain the trained weights (including the fine-tuned Borzoi
weights) and the model settings; the signaling trajectories and size factors are passed in when loading. From the
repository root:

```python
import yaml
from types import SimpleNamespace
from s2f_fold_change.data import get_input_data
from s2f_fold_change.models import S2FModel

cfg = SimpleNamespace(**yaml.safe_load(open("s2f_fold_change/configs/params_2h_noaug_filt_lt10.yaml")))
(_, _, _, condition_trajs, condition_names, log_size_factors, _, _) = get_input_data(cfg)
model = S2FModel.load_from_checkpoint(
    "data/checkpoints/full/WT_IL6_10_2H_Ex1.ckpt",
    condition_trajs=condition_trajs,
    log_size_factors=log_size_factors,
    strict=False,
).eval()
```

Use the config that matches the checkpoint (e.g. `params_2h_noaug_filt_lt10_no_pSTAT1.yaml` for `checkpoints/LOFO/no_pSTAT1/`).
Building the model downloads the pretrained Borzoi once (see Installation); the checkpoint then replaces its weights.
To read only the weights, without this package: `torch.load(path, map_location="cpu")["state_dict"]`.

## Attributions, seqlets and STAT motif hits

`s2f_fold_change/scripts/compute_attributions.py` makes the inputs of the Figure 5 notebook for one trained LOCO model and one gene split:

1. InputXGradient attributions of the fold-change head for the held-out condition, summed over A/C/G/T (`projected_attrs.npy`, genes × positions; `gene_names.npy`)
2. Seqlets called from the attribution track with `tangermeme` `recursive_seqlets`, once on the positive track and once on the flipped track (`positive_seqlets.tsv`, `negative_seqlets.tsv`)
3. FIMO scan of the seqlets with the STAT motifs from the HOCOMOCO v12 core collection shipped with gReLU, p < 1e-3; the best hit per seqlet is added to the seqlet table (`positive_seqlets_with_fimo.tsv`, `negative_seqlets_with_fimo.tsv`)

Run it from the repo root (it needs a GPU and `fimo`, see Installation):

```bash
python s2f_fold_change/scripts/compute_attributions.py \
    --config s2f_fold_change/configs/params_2h_noaug_filt_lt10.yaml \
    --checkpoint data/checkpoints/full/WT_IL6_10_2H_Ex1.ckpt \
    --held-out-condition WT_IL6_10_2H_Ex1 \
    --gene-split test \
    --outdir data/attributions/full/WT_IL6_10_2H_Ex1/test
```

Figure 5 uses every held-out condition and both gene splits:

```bash
for c in WT_TNFa_10_2H_Ex1 WT_IL6_10_2H_Ex1 WT_IL10_10_2H_Ex1 WT_IFNb_10_2H_Ex1 \
         WT_IL6TNFa_10_2H_Ex1 WT_IL10TNFa_10_2H_Ex1 WT_IFNbTNFa_10_2H_Ex1; do
    for s in train test; do
        python s2f_fold_change/scripts/compute_attributions.py \
            --config s2f_fold_change/configs/params_2h_noaug_filt_lt10.yaml \
            --checkpoint data/checkpoints/full/$c.ckpt \
            --held-out-condition $c --gene-split $s \
            --outdir data/attributions/full/$c/$s
    done
done
```

On a SLURM cluster, `s2f_fold_change/scripts/slurm/compute_attributions.sh` runs all 14 (condition, split) jobs as one array job:

```bash
mkdir -p logs
sbatch s2f_fold_change/scripts/slurm/compute_attributions.sh
```

Other options: `--batch-size` (default 4), `--device`, `--seqlet-threshold` (0.005), `--max-seqlet-len` (50), `--additional-flanks` (5), `--fimo-thresh` (1e-3), `--fimo-path` (default `fimo`). The defaults are the settings used in the paper.

**Reproducibility:** attributions recomputed on a different GPU match the paper's very closely but not bit for bit (r > 0.9999, from floating-point differences between GPU types). Seqlet calling is deterministic, but seqlet boundaries are sensitive to these small differences, so they can shift, and seqlets can appear or disappear. How many of the STAT-hit seqlets are recovered varies between conditions and gene splits. Numbers in Figures 5 and 6 recomputed from regenerated attributions can therefore differ slightly from the paper.

**GPU:** the pinned PyTorch build (2.5.1, CUDA 12.4) runs on GPUs up to the Hopper generation (e.g. A100, L40, RTX A4500). It does not run on the newest Blackwell cards (e.g. RTX PRO 6000), which fail with `CUDA error: no kernel image is available`; on a cluster, request an older GPU type. Training needs a GPU with at least 16 GB of memory (it runs out of memory on 11 GB cards such as the RTX 2080 Ti); running a trained model (e.g. the Figure 2 notebook) works on 11 GB cards.

**Array jobs:** if several tasks start at the same moment, one can occasionally fail right at the start with a `cache.lock` error from `genomepy` (the `.out` log still ends with "Finished", so check the `.err` logs or that each output folder has its files). Resubmit just that task, e.g. `sbatch --array=1 s2f_fold_change/scripts/slurm/compute_attributions.sh`.

### IRF and NF-kB/AP-1 motif hits

Figure 6 also needs IRF and NF-kB/AP-1 hits for the full-model seqlets. `s2f_fold_change/scripts/scan_motif_families.py` adds them to an existing attribution folder (CPU only, no model): it scans the seqlets with the IRF1–9 motifs and the NF-kB (REL, RELB, NFKB1, NFKB2) + AP-1 (FOS, JUN, BATF and ATF3 families) motifs of the same HOCOMOCO collection, p < 1e-3, and writes `<sign>_seqlets_with_irf_fimo.tsv`, `<sign>_seqlets_with_nfkb_ap1_fimo.tsv` and the raw `fimo_<family>_<sign>/fimo.tsv`. Existing files are never overwritten.

```bash
python s2f_fold_change/scripts/scan_motif_families.py --attr-dir data/attributions/full/WT_IL6_10_2H_Ex1/test
```

Run it for all 14 folders after the attribution jobs have finished, or on SLURM: `sbatch s2f_fold_change/scripts/slurm/scan_motif_families.sh`.

### Eval-zero attributions

For Figure 6, the attributions are recomputed with one signal set to 0 for the held-out condition at inference (same trained model, no retraining). Add `--zero-signal` (`pSTAT1`, `pSTAT3`, `p65_p38` or `all`) and use a separate output folder:

```bash
python s2f_fold_change/scripts/compute_attributions.py \
    --config s2f_fold_change/configs/params_2h_noaug_filt_lt10.yaml \
    --checkpoint data/checkpoints/full/WT_IL6_10_2H_Ex1.ckpt \
    --held-out-condition WT_IL6_10_2H_Ex1 \
    --gene-split test \
    --zero-signal pSTAT3 \
    --outdir data/attributions/eval_zero/pSTAT3/WT_IL6_10_2H_Ex1/test
```

Figure 6 uses all 7 held-out conditions × 4 zeroed signals × 2 gene splits (56 runs, about 10 min each on one GPU). On SLURM: `sbatch s2f_fold_change/scripts/slurm/compute_attributions_eval_zero.sh`.

## Reproducing the figures

Each figure has a notebook in `notebooks/figures/`. Open them from that folder (paths are relative to it), with the `signaling_s2f` kernel. By default, the notebooks only display figures; nothing is saved.

| Notebook | Needs |
|---|---|
| `figure1.ipynb` | RNA-seq (h5ad, DEG list), `signaling_IF/`, `trajectories/` |
| `figure2.ipynb` | RNA-seq, `trajectories/`, `checkpoints/full/` (runs the model; a GPU is faster) |
| `figure3.ipynb` | RNA-seq, `predictions/` |
| `figure4.ipynb` | RNA-seq, `predictions/` (incl. LOFO) |
| `figure5.ipynb` | RNA-seq, `predictions/`, `attributions/full/` (STAT hits), `CUT_RUN/`, GENCODE GTF, mm10 chromosome sizes |
| `figure6.ipynb` | RNA-seq, `attributions/full/` (STAT, IRF, NF-kB/AP-1 hits), `attributions/eval_zero/`, `ATAC/`, HOMER |

Figure 6 is built in four steps, because HOMER runs outside the notebook:

1. Make the attributions: `compute_attributions.sh`, `scan_motif_families.sh` and `compute_attributions_eval_zero.sh` (see above).
2. Run `figure6.ipynb` once with `WRITE_FILES = True` (top of the notebook). This saves the processed tables to `data/figure6_cache/` and the HOMER inputs to `data/homer/`.
3. Run HOMER (CPU, 4 runs): `sbatch s2f_fold_change/scripts/slurm/run_homer.sh` from the repository root.
4. Run `figure6.ipynb` again to make the figures.

