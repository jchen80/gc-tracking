"""Find fly bouts in every acquisition under a raw_videos folder.

    python detect_bouts.py detect RAW_VIDEOS            find bouts, save the tables
    python detect_bouts.py review RAW_VIDEOS [--acq X]  check the threshold in a window
    python detect_bouts.py clip   RAW_VIDEOS            cut the clips

RAW_VIDEOS holds one folder per camera, named <acquisition>_<lfside|rfside|lbside|rbside>_... or <acquisition>_top,
each with a video and a timestamp file named after the folder. Results go to a "bouts" folder next to RAW_VIDEOS:

    params.yaml                      settings, created with defaults on the first run; edit it to change them
    <acquisition>/side_bouts.csv     each side camera's bouts
    <acquisition>/top_bouts.csv      the bouts of all sides combined, with the matching top camera frames
    <acquisition>/scores/            saved scan of each side video, so it is only read once
    <acquisition>/clips/<view>/      the clips
"""
import argparse
import sys
from pathlib import Path

from fly_bouts import SIDES, TOP, Acquisition, DetectionParams


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["detect", "review", "clip"])
    ap.add_argument("raw_videos", type=Path)
    ap.add_argument("--acq", help="only acquisitions whose name contains this, e.g. experiment_02")
    ap.add_argument("--out", type=Path, help='output folder (default: "bouts" next to RAW_VIDEOS)')
    args = ap.parse_args()

    out_dir = args.out or args.raw_videos.resolve().parent / "bouts"
    params_path = out_dir / "params.yaml"
    if not params_path.exists():
        DetectionParams().save(params_path)
    params = DetectionParams.load(params_path)
    print(f"settings from {params_path}: {params}")

    folders = {name: f for name, f in Acquisition.find_folders(args.raw_videos).items() if (args.acq or "") in name}
    if not folders:
        raise SystemExit("no matching acquisitions found")
    if args.action == "review" and len(folders) > 1:
        raise SystemExit("review shows one acquisition; choose it with --acq:\n  " + "\n  ".join(folders))

    failed = []
    for name, views in folders.items():
        print(name)
        missing = [v for v in [*SIDES, TOP] if v not in views]
        if missing:
            print(f"  WARNING: no folder for {', '.join(missing)}")
        try:
            acq = Acquisition(name, views, params, out_dir)
            if args.action == "detect":
                side, top = acq.detect()
                counts = ", ".join(f"{s} {(side['side'] == s).sum()}" for s in acq.detectors)
                print(f"  bouts: {counts}; combined {len(top)}")
            elif args.action == "clip":
                acq.write_clips()
            else:
                from review_bouts import BoutReviewer
                BoutReviewer(acq, params_path).show()
        except Exception as e:      # one bad acquisition shouldn't stop the rest
            print(f"  FAILED: {type(e).__name__}: {e}")
            failed.append(name)
    if failed:
        raise SystemExit(f"{len(failed)} of {len(folders)} acquisitions failed: {', '.join(failed)}")


if __name__ == "__main__":
    sys.exit(main())
