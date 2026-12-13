"""
scan_motif_families.py

Adds IRF and NF-kB/AP-1 motif hits to seqlets that scripts/compute_attributions.py already called.
These are inputs of the Figure 6 notebook. CPU only: no model, no GPU, no attributions recomputed.

For each motif family:
  1. Copy the family's motifs from H12CORE (shipped with gReLU) into <family>_motifs.meme
  2. Run FIMO on positive_seqlets.fa and negative_seqlets.fa
  3. Join the best (lowest p-value) hit per seqlet to the seqlet tables

Motif families (H12CORE gene symbols):
  irf       IRF1-IRF9. The IRF motifs are nearly identical (the ISRE is essentially a repeat of AANTGAAA),
            so FIMO cannot tell WHICH IRF a site belongs to: read hits at family level. The per-seqlet
            fimo_motif_id is just the best-scoring motif, not a factor assignment.
  nfkb_ap1  NF-kB (REL, RELB, NFKB1, NFKB2) and AP-1 (FOS, FOSB, FOSL1, FOSL2, JUN, JUNB, JUND, BATF,
            BATF3, ATF3), scanned together because TNF activates both and they often bind composite
            sites. The complete hit list in fimo_nfkb_ap1_<sign>/fimo.tsv lets NF-kB be separated from AP-1.

Output, in --attr-dir (existing files are never overwritten; each step is skipped if its output exists):
  <FAMILY>_motifs.meme                        motifs used (IRF_motifs.meme, NFKB_AP1_motifs.meme)
  fimo_<family>_{positive,negative}/fimo.tsv  every FIMO hit (often several per seqlet)
  {positive,negative}_seqlets_with_<family>_fimo.tsv   seqlets + best hit (NaN columns if no hit)

Usage (from the repo root, after compute_attributions.py has run for that folder; needs FIMO from MEME Suite):
    python s2f_fold_change/scripts/scan_motif_families.py \\
        --attr-dir  data/attributions/full/WT_IL6_10_2H_Ex1/test
"""

import argparse
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

# family -> (H12CORE gene symbols, motif-file prefix)
FAMILIES = {
    "irf": (["IRF1", "IRF2", "IRF3", "IRF4", "IRF5", "IRF6", "IRF7", "IRF8", "IRF9"], "IRF"),
    "nfkb_ap1": (["REL", "RELB", "NFKB1", "NFKB2",
                  "FOS", "FOSB", "FOSL1", "FOSL2", "JUN", "JUNB", "JUND", "BATF", "BATF3", "ATF3"], "NFKB_AP1"),
}
FIMO_COLS = ("fimo_motif_id", "fimo_motif_score", "fimo_pvalue",
             "fimo_qvalue", "fimo_strand", "fimo_matched_sequence")


def extract_family_motifs(h12core_path: str, symbols: list, out_path: Path) -> None:
    """Copy the H12CORE motifs whose gene symbol (motif name before the first '.') is in `symbols`."""
    if out_path.exists():
        print(f"[motifs] {out_path} exists, reusing it")
        return
    blocks = open(h12core_path).read().split("\nMOTIF ")
    wanted = {s.upper() for s in symbols}
    matched = [b for b in blocks[1:] if b.split()[0].split(".")[0].upper() in wanted]
    if not matched:
        raise ValueError(f"No H12CORE motifs found for {symbols}")
    print(f"[motifs] {len(matched)} motifs for {sorted(wanted)}")
    with open(out_path, "w") as fh:
        fh.write(blocks[0])                       # MEME header
        for b in matched:
            fh.write("\nMOTIF " + b)


def run_fimo(meme_file: Path, fasta_file: Path, outdir: Path, thresh: float, fimo_path: str) -> None:
    """Run FIMO unless outdir/fimo.tsv already exists."""
    if (outdir / "fimo.tsv").exists():
        print(f"[fimo] {outdir}/fimo.tsv exists, skipping")
        return
    outdir.mkdir(parents=True, exist_ok=True)
    cmd = [fimo_path, "--thresh", str(thresh), "--oc", str(outdir), "--verbosity", "1",
           str(meme_file), str(fasta_file)]
    print(f"[fimo] {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stderr)
        raise RuntimeError(f"FIMO failed with exit code {result.returncode}")


def join_best_hit(seqlets: pd.DataFrame, fimo_dir: Path) -> pd.DataFrame:
    """Add the best (lowest p-value) FIMO hit per seqlet; same join as compute_attributions.py."""
    fimo_tsv = fimo_dir / "fimo.tsv"
    if not fimo_tsv.exists():
        print(f"[join] WARNING: {fimo_tsv} not found, no hits")
        out = seqlets.copy()
        for col in FIMO_COLS:
            out[col] = np.nan
        return out

    fimo = pd.read_csv(fimo_tsv, sep="\t", comment="#").dropna(subset=["sequence_name"])
    best = (fimo.sort_values("p-value")
                .drop_duplicates(subset="sequence_name", keep="first")
                .rename(columns={"motif_id": "fimo_motif_id", "score": "fimo_motif_score",
                                 "p-value": "fimo_pvalue", "q-value": "fimo_qvalue",
                                 "strand": "fimo_strand", "matched_sequence": "fimo_matched_sequence"})
                [["sequence_name", *FIMO_COLS]])

    seqlets = seqlets.copy()
    # FASTA names written by compute_attributions.py: <gene>_s<start>_e<end>
    seqlets["sequence_name"] = (seqlets["gene_name"].astype(str)
                                + "_s" + seqlets["start"].astype(int).astype(str)
                                + "_e" + seqlets["end"].astype(int).astype(str))
    merged = seqlets.merge(best, on="sequence_name", how="left").drop(columns="sequence_name")
    print(f"[join] seqlets with a hit: {merged['fimo_motif_id'].notna().sum()} / {len(merged)}")
    return merged


def scan_family(attr_dir: Path, family: str, h12core_path: str, thresh: float, fimo_path: str) -> None:
    symbols, prefix = FAMILIES[family]
    print(f"\n=== {family}: {attr_dir} ===")
    meme_path = attr_dir / f"{prefix}_motifs.meme"
    extract_family_motifs(h12core_path, symbols, meme_path)

    for sign in ("positive", "negative"):
        out_tsv = attr_dir / f"{sign}_seqlets_with_{family}_fimo.tsv"
        fimo_dir = attr_dir / f"fimo_{family}_{sign}"
        run_fimo(meme_path, attr_dir / f"{sign}_seqlets.fa", fimo_dir, thresh, fimo_path)
        if out_tsv.exists():
            print(f"[save] {out_tsv} exists, skipping")
            continue
        seqlets = pd.read_csv(attr_dir / f"{sign}_seqlets.tsv", sep="\t")
        join_best_hit(seqlets, fimo_dir).to_csv(out_tsv, sep="\t", index=False)
        print(f"[save] wrote {out_tsv}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attr-dir", required=True,
                        help="Output folder of compute_attributions.py (has positive/negative_seqlets.tsv and .fa)")
    parser.add_argument("--family", choices=[*FAMILIES, "all"], default="all")
    parser.add_argument("--fimo-thresh", type=float, default=1e-3)
    parser.add_argument("--fimo-path", default="fimo",
                        help="Path to the fimo executable (MEME Suite); default: fimo on the PATH")
    args = parser.parse_args()

    attr_dir = Path(args.attr_dir)
    for sign in ("positive", "negative"):
        for ext in ("tsv", "fa"):
            if not (attr_dir / f"{sign}_seqlets.{ext}").exists():
                raise FileNotFoundError(f"{attr_dir}/{sign}_seqlets.{ext} not found: run compute_attributions.py first")

    import grelu.resources
    h12core_path = os.path.join(os.path.dirname(grelu.resources.__file__), "meme", "H12CORE_meme_format.meme")

    for family in (FAMILIES if args.family == "all" else [args.family]):
        scan_family(attr_dir, family, h12core_path, args.fimo_thresh, args.fimo_path)
    print("\ndone")


if __name__ == "__main__":
    main()
