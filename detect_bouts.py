"""Find fly bouts in every recording under an experiment folder.

    python detect_bouts.py detect EXPERIMENT            find bouts, save the tables
    python detect_bouts.py review EXPERIMENT [--acq X]  check the threshold in a window
    python detect_bouts.py clip   EXPERIMENT            cut the clips

EXPERIMENT is searched at any depth, so recordings can stay in the folders the rig saved them in and be grouped
by whatever the experiment varies, e.g.

    CantonS_gapwidth/CantonS_LD_2.5_mm_white/2026_12_18/rig1_experiment_02/
        rig1_experiment_02_20261218_152714_<lfside|rfside|lbside|rbside|top>_camera.mp4 and ..._camera_timestamps.csv

The folder names are prepended to make the acquisition name: CantonS_LD_2.5_mm_white_rig1_experiment_02_20261218_152714.
One folder per camera also works: <acquisition>_<view>_.../ with a video and timestamp file named after the folder.

detect and clip skip recordings they already finished with the same settings and videos, so after adding recordings
just run them again on EXPERIMENT.

Results go to EXPERIMENT/bouts (or next to EXPERIMENT if it is named raw_videos). The videos are never changed.

    params.yaml                      settings, created with defaults on the first run; edit it to change them
    <acquisition>/side_bouts.csv     each side camera's bouts
    <acquisition>/top_bouts.csv      the bouts of all sides combined, with the matching top camera frames
    <acquisition>/scores/            saved scan of each side video, so it is only read once
    <acquisition>/clips/<view>/      the clips
"""
import argparse
import sys
from pathlib import Path

from fly_bouts import SIDES, TOP, Acquisition, DetectionParams, find_recordings


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["detect", "review", "clip"])
    ap.add_argument("experiment", type=Path, help="folder to search for recordings")
    ap.add_argument("--acq", help="only acquisitions whose name contains this, e.g. LD_2.5_mm or experiment_02")
    ap.add_argument("--out", type=Path, help="output folder (default: EXPERIMENT/bouts)")
    ap.add_argument("--redo", action="store_true", help="also run recordings that are already done")
    args = ap.parse_args()

    experiment = args.experiment.resolve()
    if not experiment.is_dir():
        raise SystemExit(f"no such folder: {experiment}")
    out_dir = args.out or (experiment.parent if experiment.name == "raw_videos" else experiment) / "bouts"
    recordings = {name: v for name, v in find_recordings(experiment, out_dir).items() if (args.acq or "") in name}
    if not recordings:
        raise SystemExit("no matching recordings found")
    if args.action == "review" and len(recordings) > 1:
        raise SystemExit("review shows one acquisition; choose it with --acq:\n  " + "\n  ".join(recordings))

    params_path = out_dir / "params.yaml"
    if not params_path.exists():
        DetectionParams().save(params_path)
    params = DetectionParams.load(params_path)
    print(f"settings from {params_path}: {params}")

    failed, n_skipped = [], 0
    for name, views in recordings.items():
        print(name)
        missing = [v for v in [*SIDES, TOP] if v not in views]
        if missing:
            print(f"  WARNING: no video for {', '.join(missing)}")
        try:
            acq = Acquisition(name, views, params, out_dir)
            if args.action != "review" and not args.redo and acq.is_done(args.action):
                print("  already done")
                n_skipped += 1
                continue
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
    if n_skipped:
        print(f"{n_skipped} of {len(recordings)} recordings were already done (--redo runs them again)")
    if failed:
        raise SystemExit(f"{len(failed)} of {len(recordings)} acquisitions failed: {', '.join(failed)}")


if __name__ == "__main__":
    sys.exit(main())
