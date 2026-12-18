"""Save per-bout trajectory plots for every acquisition under an experiment directory.

Usage:
    python plot_bouts.py PARENT_DIR CONFIG_YAML

Writes PARENT_DIR/figures/<acquisition>/:
    all_bouts.png        overview, one panel per bout
    bout_NNN_frames_START-END.png   one figure per bout
    bouts.csv            the bout table (start/end frame, length)
and copies the config used to PARENT_DIR/figures/config_used.yaml.
"""
import argparse
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # no windows; just write files
import matplotlib.pyplot as plt

import dlc_tools as dt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parent_dir", type=Path, help="experiment directory containing dlc/")
    ap.add_argument("config", type=Path, help="yaml written by qc_all_acquisitions.ipynb")
    args = ap.parse_args()

    cfg = dt.load_config(args.config)
    acqs = dt.find_acquisitions(args.parent_dir)
    if not acqs:
        raise SystemExit(f"no *_el.h5 files found under {args.parent_dir / 'dlc'}")

    fig_root = args.parent_dir / "figures"
    fig_root.mkdir(exist_ok=True)
    shutil.copy(args.config, fig_root / "config_used.yaml")

    for name, h5 in acqs.items():
        fly_f, catwalk_f, bouts = dt.process_acquisition(h5, cfg)
        out = fig_root / name
        out.mkdir(exist_ok=True)
        for old in out.glob("*.png"):   # bout numbering changes with the params, so clear stale plots
            old.unlink()
        bouts.rename_axis("bout").to_csv(out / "bouts.csv")

        fig = dt.plot_bouts(fly_f, catwalk_f, bouts, suptitle=f"{name}  ({len(bouts)} bouts)")
        fig.savefig(out / "all_bouts.png", dpi=150)
        plt.close(fig)
        for b in bouts.itertuples():
            fig = dt.plot_single_bout(fly_f, catwalk_f, b, suptitle=name)
            fig.savefig(out / f"{dt.bout_name(b)}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)
        print(f"{name}: {len(bouts)} bouts")

    print(f"figures saved under {fig_root}")


if __name__ == "__main__":
    main()
