"""Find the bouts where a fly is in view, by background subtraction, in recordings made with
four side cameras and one top camera.

    DetectionParams   the settings, saved as bouts/params.yaml
    Camera            one video and its timestamps
    BoutDetector      scores every frame of one side camera and turns the scores into bouts
    Acquisition       the cameras recorded together: detects, combines the sides, cuts clips

Run it with detect_bouts.py. review_bouts.py has the window for checking the pixel threshold.
"""
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

SIDES = ["lfside", "rfside", "lbside", "rbside"]
TOP = "top"
# e.g. CantonS_rig1_experiment_02_20261205_182706_lbside_white_5.0mm, or ..._top
FOLDER_PATTERN = re.compile(r"(?P<acq>.+)_(?P<view>(?:lf|rf|lb|rb)_?side|top)(?:_.*)?")
CLIP_PATTERN = re.compile(r"bout_\d+_frames_\d+-\d+\.mp4")
MAX_MISSING_S = 5.0      # most time that may be missing from the end of a timestamp file


def find_tool(name):
    """ffmpeg/ffprobe from PATH, else from next to this python (the conda env's bin)."""
    path = shutil.which(name) or str(Path(sys.executable).parent / name)
    if not Path(path).exists():
        raise FileNotFoundError(f"{name} not found; install it with: conda install -c conda-forge ffmpeg")
    return path


# ---------- settings ----------

@dataclass(frozen=True)
class DetectionParams:
    pixel_thresh: int = 32      # brightness change (0-255) that counts as "different from the background"
    min_area: int = 30          # smallest blob that counts as a fly, in pixels of the 1/4-size image
    merge_s: float = 1.0        # detections separated by this much or less are one bout
    min_bout_s: float = 0.5     # bouts shorter than this are dropped (after merging, before padding)
    pad_s: float = 0.5          # added before and after each bout
    n_background: int = 60      # frames used for the background median

    def __post_init__(self):
        if 2 * self.pad_s > self.merge_s:
            raise ValueError("pad_s can be at most half of merge_s, otherwise neighboring bouts would overlap")

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(**yaml.safe_load(f))

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.safe_dump(asdict(self), f, sort_keys=False)


# ---------- one video ----------

class Camera:
    """One MJPEG video and its <video name>_timestamps.csv. Each frame is a separate JPEG in the file,
    so frames are read straight from their position instead of through slow video seeking."""

    def __init__(self, folder, view):
        self.view = view
        self.video = Path(folder) / f"{Path(folder).name}.mp4"
        self.csv = self.video.with_name(f"{self.video.stem}_timestamps.csv")
        for path in (self.video, self.csv):
            if not path.exists():      # also catches a file copied into the wrong camera's folder
                found = [p.name for p in Path(folder).iterdir() if not p.name.startswith(".")]
                raise FileNotFoundError(f"{path.name} is not in its folder (found: {found})")

    @cached_property
    def _frame_index(self):
        """Byte size and position of every frame."""
        out = subprocess.run([find_tool("ffprobe"), "-v", "error", "-select_streams", "v:0",
                              "-show_entries", "stream=codec_name:packet=size,pos", "-of", "csv=p=0", str(self.video)],
                             capture_output=True, text=True, check=True).stdout.split()
        packets, codec = out[:-1], out[-1].strip(",")
        if codec != "mjpeg":
            raise ValueError(f"{self.video.name} is {codec}, expected mjpeg")
        return np.array([line.strip(",").split(",") for line in packets], dtype=np.int64)

    @property
    def n_frames(self):
        return len(self._frame_index)

    def read_jpeg(self, i):
        """The raw bytes of frame i."""
        size, pos = self._frame_index[i]
        with open(self.video, "rb") as f:
            f.seek(pos)
            raw = f.read(size)
        if not raw.startswith(b"\xff\xd8"):      # JPEG start marker
            raise ValueError(f"{self.video.name}: no JPEG at frame {i}")
        return raw

    def read_small(self, i):
        """Frame i in grayscale at 1/4 size, which is fast to decode and averages out pixel noise."""
        return cv2.imdecode(np.frombuffer(self.read_jpeg(i), np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)

    @cached_property
    def times(self):
        """Time of every frame in ns on the computer clock shared by all cameras. Never decreases."""
        recorded = pd.read_csv(self.csv)["timestamp"].to_numpy(np.int64)
        step = int(np.median(np.diff(recorded)))
        n_missing = self.n_frames - len(recorded)
        if n_missing < 0 or n_missing * step > MAX_MISSING_S * 1e9:
            raise ValueError(f"{self.csv.name} has {len(recorded)} rows but the video has {self.n_frames} frames")
        n_back = int((np.diff(recorded) < 0).sum())
        # the clock occasionally steps back by a few ms: hold the previous time until it catches up
        times = np.maximum.accumulate(recorded)
        if n_missing:      # the last rows were never written: continue at the normal frame spacing
            times = np.r_[times, times[-1] + step * np.arange(1, n_missing + 1)]
            print(f"  {self.view}: filled in {n_missing} missing timestamps at the end ({n_missing * step / 1e9:.2f} s)")
        if n_back:
            print(f"  {self.view}: corrected {n_back} backward timestamps")
        return times

    @cached_property
    def frame_s(self):
        """Normal time between frames, in seconds."""
        return float(np.median(np.diff(self.times))) / 1e9

    def frames_between(self, start, end):
        """First and last frame with start <= time <= end (ns), or None if there are none."""
        first = int(np.searchsorted(self.times, start, side="left"))
        last = int(np.searchsorted(self.times, end, side="right")) - 1
        return (first, last) if last >= first else None

    def write_clip(self, first, last, path):
        """Copy frames first..last (inclusive) into a new video without re-encoding them."""
        tmp = path.with_name(f"partial_{path.name}")
        cmd = [find_tool("ffmpeg"), "-v", "error", "-y", "-f", "image2pipe", "-c:v", "mjpeg", "-framerate", f"{1 / self.frame_s:.6f}",
               "-i", "-", "-c", "copy", str(tmp)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p:
            for i in range(first, last + 1):
                p.stdin.write(self.read_jpeg(i))
        if p.returncode:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"ffmpeg failed on {path.name}")
        tmp.rename(path)      # so an interrupted clip is never mistaken for a finished one


# ---------- detection ----------

def largest_blob(diff, thresh):
    """Area of the biggest connected group of pixels above thresh."""
    mask = (diff > thresh).astype(np.uint8)
    if not mask.any():
        return 0
    stats = cv2.connectedComponentsWithStats(mask)[2]
    return stats[1:, cv2.CC_STAT_AREA].max()      # row 0 is everything below thresh


class BoutDetector:
    """Finds the fly in one side camera. Each frame gets a score: 1 + the highest pixel threshold at which
    a blob of at least min_area is still there (0 = no such blob). The fly is in view when
    score > pixel_thresh, so a new pixel_thresh never needs a new scan."""

    def __init__(self, camera, params, cache):
        self.camera, self.params, self.cache = camera, params, Path(cache)
        self._scan = None

    def _cache_key(self):
        return [self.params.min_area, self.params.n_background, self.camera.video.stat().st_size]

    def _load_or_scan(self):
        if self._scan is None and self.cache.exists():
            with np.load(self.cache) as f:
                if list(f["key"]) == self._cache_key():
                    self._scan = f["background"], f["scores"]
        if self._scan is None:
            n = self.camera.n_frames
            with ThreadPoolExecutor() as pool:
                sample = np.linspace(0, n - 1, self.params.n_background).astype(int)
                background = np.median(list(pool.map(self.camera.read_small, sample)), axis=0).astype(np.uint8)
                scores = np.array(list(pool.map(lambda i: self._score(i, background), range(n))), dtype=np.int16)
            self.cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(self.cache, background=background, scores=scores, key=self._cache_key())
            self._scan = background, scores
        return self._scan

    def _score(self, i, background):
        diff = cv2.absdiff(self.camera.read_small(i), background)
        min_area = self.params.min_area
        lo, hi = -1, int(np.partition(diff.ravel(), -min_area)[-min_area])     # fewer than min_area pixels exceed hi
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if largest_blob(diff, mid) >= min_area:
                lo = mid
            else:
                hi = mid
        return lo + 1

    @property
    def background(self):
        return self._load_or_scan()[0]

    @property
    def scores(self):
        return self._load_or_scan()[1]

    def bouts(self, pixel_thresh=None):
        """One row per bout. start_frame/end_frame include the padding; fly_start/fly_end don't."""
        thresh = self.params.pixel_thresh if pixel_thresh is None else pixel_thresh
        times, p = self.camera.times, self.params
        seen = np.flatnonzero(self.scores > thresh)
        breaks = np.flatnonzero(np.diff(times[seen]) > (p.merge_s + self.camera.frame_s) * 1e9)
        rows = []
        for group in np.split(seen, breaks + 1):
            if len(group) == 0 or times[group[-1]] - times[group[0]] < p.min_bout_s * 1e9:
                continue
            pad = int(p.pad_s * 1e9)
            first, last = self.camera.frames_between(times[group[0]] - pad, times[group[-1]] + pad)
            rows.append({"start_frame": first, "end_frame": last, "fly_start": group[0], "fly_end": group[-1],
                         "start_time": times[first], "end_time": times[last], "max_score": self.scores[group].max()})
        columns = ["start_frame", "end_frame", "fly_start", "fly_end", "start_time", "end_time", "max_score"]
        return pd.DataFrame(rows, columns=columns).astype(np.int64)


# ---------- cameras recorded together ----------

def combine_bouts(side_bouts):
    """Union of the side cameras' bouts in time. side_bouts maps side -> table from BoutDetector.bouts."""
    spans = sorted((b.start_time, b.end_time, side) for side, t in side_bouts.items() for b in t.itertuples())
    rows = []
    for start, end, side in spans:
        if rows and start <= rows[-1]["end_time"]:
            rows[-1]["end_time"] = max(rows[-1]["end_time"], end)
            rows[-1]["sides"].add(side)
        else:
            rows.append({"start_time": start, "end_time": end, "sides": {side}})
    for row in rows:
        row["sides"] = "+".join(s for s in SIDES if s in row["sides"])
    return pd.DataFrame(rows, columns=["start_time", "end_time", "sides"])


def clip_name(index, bout):
    return f"bout_{index:03d}_frames_{bout.start_frame}-{bout.end_frame}.mp4"


class Acquisition:
    """The cameras recorded together. Results go to out_dir/<acquisition name>/."""

    def __init__(self, name, folders, params, out_dir):
        self.name, self.params, self.out_dir = name, params, Path(out_dir) / name
        self.cameras = {view: Camera(folder, view) for view, folder in folders.items()}
        self.top = self.cameras.get(TOP)
        self.detectors = {side: BoutDetector(self.cameras[side], params, self.out_dir / "scores" / f"{side}.npz")
                          for side in SIDES if side in self.cameras}
        if not self.detectors:
            raise ValueError("no side cameras found")

    @staticmethod
    def find_folders(raw_dir):
        """{acquisition name: {view: folder}} for every camera folder in raw_dir. Loose files are ignored."""
        found = {}
        for folder in sorted(p for p in Path(raw_dir).iterdir() if p.is_dir()):
            m = FOLDER_PATTERN.fullmatch(folder.name)
            if m is None:
                print(f"skipping folder with unexpected name: {folder.name}")
                continue
            views = found.setdefault(m["acq"], {})
            view = m["view"].replace("_", "")
            if view in views:
                raise ValueError(f"two {view} folders for {m['acq']}")
            views[view] = folder
        return found

    @cached_property
    def t0(self):
        """Time of the first frame of any camera; start_s and end_s in the tables count from here."""
        return min(camera.times[0] for camera in self.cameras.values())

    def side_bouts(self, pixel_thresh=None):
        return {side: d.bouts(pixel_thresh) for side, d in self.detectors.items()}

    def top_bouts(self, side_bouts):
        """Union of the side bouts. With a top camera, also its matching frames (-1 if it wasn't recording)."""
        bouts = combine_bouts(side_bouts)
        if self.top is not None:
            frames = [self.top.frames_between(b.start_time, b.end_time) or (-1, -1) for b in bouts.itertuples()]
            bouts[["start_frame", "end_frame"]] = np.array(frames, dtype=int).reshape(-1, 2)
        return bouts

    def _with_seconds(self, bouts):
        return bouts.assign(start_s=((bouts["start_time"] - self.t0) / 1e9).astype(float).round(3),
                            end_s=((bouts["end_time"] - self.t0) / 1e9).astype(float).round(3))

    def detect(self):
        """Find the bouts and save side_bouts.csv and top_bouts.csv. Returns both tables."""
        sides = self.side_bouts()
        top = self._with_seconds(self.top_bouts(sides))
        side = self._with_seconds(pd.concat([t.rename_axis("bout").reset_index().assign(side=s) for s, t in sides.items()],
                                            ignore_index=True))
        side = side[["side", "bout", *side.columns.drop(["side", "bout"])]]
        self.out_dir.mkdir(parents=True, exist_ok=True)
        side.to_csv(self.out_dir / "side_bouts.csv", index=False)
        top.rename_axis("bout").to_csv(self.out_dir / "top_bouts.csv")
        return side, top

    def write_clips(self):
        """Cut each side camera at its own bouts and the top camera at the union. Clips that already exist
        are kept; clips from earlier settings that no longer match a bout are deleted."""
        tables = self.side_bouts()
        if self.top is not None:
            top = self.top_bouts(tables)
            tables[TOP] = top[top["start_frame"] >= 0]
        for view, bouts in tables.items():
            folder = self.out_dir / "clips" / view
            folder.mkdir(parents=True, exist_ok=True)
            wanted = {clip_name(b.Index, b): b for b in bouts.itertuples()}
            old = [p for p in folder.iterdir() if CLIP_PATTERN.fullmatch(p.name) and p.name not in wanted]
            for path in old:
                path.unlink()
            new = [name for name in wanted if not (folder / name).exists()]
            for name in new:
                self.cameras[view].write_clip(wanted[name].start_frame, wanted[name].end_frame, folder / name)
            print(f"  {view}: {len(new)} clips written, {len(wanted) - len(new)} already there, {len(old)} outdated deleted")
