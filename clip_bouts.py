"""Cut one video clip per bout for every acquisition under an experiment directory.

Usage:
    python clip_bouts.py PARENT_DIR CONFIG_YAML [--source labeled|raw] [--overwrite]

Writes PARENT_DIR/figures/<acquisition>/clips/bout_NNN_frames_START-END.mp4
(same names as the plots from plot_bouts.py). Clips are re-encoded with ffmpeg so
they start and end on the exact bout frames.

--source labeled (default) cuts the DLC labeled .mp4 in dlc/<acquisition>/
--source raw               cuts the original .avi in raw_videos/<acquisition>/
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import dlc_tools as dt


def find_tool(name):
    """ffmpeg/ffprobe from PATH, else from next to this python (the conda env's bin)."""
    path = shutil.which(name) or str(Path(sys.executable).parent / name)
    if not Path(path).exists():
        raise SystemExit(f"{name} not found; install it with: conda install -c conda-forge ffmpeg")
    return path


def find_video(parent_dir, acq, source):
    if source == "labeled":
        hits = sorted((parent_dir / "dlc" / acq).glob("*_labeled.mp4"))
    else:
        hits = sorted((parent_dir / "raw_videos" / acq).glob("*.avi"))
    return hits[0] if hits else None


def header_fps(ffprobe, video):
    """Frame rate written in the video header. Only used to turn frame numbers into
    seek times within this same file, so it doesn't matter if it differs from the camera's."""
    out = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate",
         "-of", "default=noprint_wrappers=1:nokey=1", str(video)],
        capture_output=True, text=True, check=True).stdout.strip()
    num, den = (int(x) for x in out.split("/"))
    return num / den


def cut_clip(ffmpeg, video, fps, start, end, out_path):
    """Write frames start..end (inclusive) of `video` to out_path."""
    seek = max(0.0, (start - 0.5) / fps)   # half a frame early, so rounding can't skip frame `start`
    cmd = [ffmpeg, "-v", "error", "-y", "-ss", f"{seek:.6f}", "-i", str(video),
           "-frames:v", str(end - start + 1), "-an",
           "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p",
           str(out_path)]
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parent_dir", type=Path, help="experiment directory containing dlc/ and raw_videos/")
    ap.add_argument("config", type=Path, help="yaml written by qc_all_acquisitions.ipynb")
    ap.add_argument("--source", choices=["labeled", "raw"], default="labeled",
                    help="which video to cut (default: labeled)")
    ap.add_argument("--overwrite", action="store_true", help="re-cut clips that already exist")
    args = ap.parse_args()

    ffmpeg, ffprobe = find_tool("ffmpeg"), find_tool("ffprobe")
    cfg = dt.load_config(args.config)
    acqs = dt.find_acquisitions(args.parent_dir)
    if not acqs:
        raise SystemExit(f"no *_el.h5 files found under {args.parent_dir / 'dlc'}")

    for name, h5 in acqs.items():
        video = find_video(args.parent_dir, name, args.source)
        if video is None:
            print(f"{name}: no {args.source} video found, skipping")
            continue
        _, _, bouts = dt.process_acquisition(h5, cfg)
        fps = header_fps(ffprobe, video)
        clip_dir = args.parent_dir / "figures" / name / "clips"
        clip_dir.mkdir(parents=True, exist_ok=True)

        wanted = {f"{dt.bout_name(b)}.mp4" for b in bouts.itertuples()}
        for old in clip_dir.glob("bout_*.mp4"):   # clips from an earlier set of params
            if old.name not in wanted or args.overwrite:
                old.unlink()

        n_cut = 0
        for b in bouts.itertuples():
            out_path = clip_dir / f"{dt.bout_name(b)}.mp4"
            if out_path.exists():
                continue
            cut_clip(ffmpeg, video, fps, b.start, b.end, out_path)
            n_cut += 1
        print(f"{name}: {len(bouts)} bouts, {n_cut} clips written, {len(bouts) - n_cut} already there")

    print(f"clips saved under {args.parent_dir / 'figures'}/<acquisition>/clips")


if __name__ == "__main__":
    main()
