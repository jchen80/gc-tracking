"""Window for checking by eye that the pixel threshold separates the fly from the noise."""
from dataclasses import replace

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button

from fly_bouts import combine_bouts

HELP = ("drag the red line to try another threshold   |   click a trace to see that frame   |   "
        "left/right arrows: step one frame")


class BoutReviewer:
    """Score of every frame against time, one row per side camera, with the bouts shaded and their union (what the
    top camera is cut at) underneath. Dragging the line only changes the view unless "save" is clicked."""

    def __init__(self, acquisition, params_path):
        self.acq, self.params_path = acquisition, params_path
        self.thresh = acquisition.params.pixel_thresh
        self.sides = list(acquisition.detectors)
        self.selected = None          # (side, frame) on display
        self.dragging = False
        self.shading = []

        n = len(self.sides)
        self.fig = plt.figure(figsize=(16, 2 * n + 2), num=acquisition.name)
        grid = self.fig.add_gridspec(n + 1, 2, width_ratios=[2.2, 1], height_ratios=[2] * n + [1],
                                     left=0.06, right=0.98, top=0.9, bottom=0.08, wspace=0.05, hspace=0.35)
        self.axes, self.lines = {}, {}
        first = None
        for row, side in enumerate(self.sides):
            ax = first = self.fig.add_subplot(grid[row, 0], sharex=first)
            ax.plot(self._seconds(side), acquisition.detectors[side].scores, lw=0.5, color="0.3")
            self.lines[side] = ax.axhline(self.thresh, color="r", lw=1.2)
            ax.set_ylabel(f"{side}\nscore"); ax.set_ylim(bottom=0)
            self.axes[side] = ax
        self.union_ax = self.fig.add_subplot(grid[n, 0], sharex=first)
        self.union_ax.set_yticks([]); self.union_ax.set_ylabel("top\n(union)"); self.union_ax.set_xlabel("time (s)")
        self.image_ax = self.fig.add_subplot(grid[:n, 1]); self.image_ax.axis("off")
        self.image_ax.set_title("click a trace to see that frame", fontsize=10)
        self.save_button = Button(self.fig.add_axes([0.75, 0.04, 0.17, 0.05]), "save threshold")
        self.save_button.on_clicked(self.save)
        self.fig.text(0.06, 0.965, HELP, fontsize=9, color="0.4")

        for event, handler in [("button_press_event", self._press), ("motion_notify_event", self._move),
                               ("button_release_event", self._release), ("key_press_event", self._key)]:
            self.fig.canvas.mpl_connect(event, handler)
        self.update()

    def _seconds(self, side):
        return (self.acq.cameras[side].times - self.acq.t0) / 1e9

    def update(self):
        """Redraw the lines, bouts and union for the current threshold."""
        for artist in self.shading:
            artist.remove()
        self.shading = []
        bouts = self.acq.side_bouts(self.thresh)
        for side, table in bouts.items():
            self.lines[side].set_ydata([self.thresh] * 2)
            self._shade(self.axes[side], table)
            self.axes[side].set_title(f"{len(table)} bouts", fontsize=9, loc="right")
        union = combine_bouts(bouts)
        self._shade(self.union_ax, union)
        self.union_ax.set_title(f"{len(union)} bouts", fontsize=9, loc="right")
        self.fig.suptitle(f"{self.acq.name}    pixel_thresh = {self.thresh}  "
                          f"(saved: {self.acq.params.pixel_thresh})", fontsize=11, y=0.945)
        if self.selected:
            self.show_frame(*self.selected)
        self.fig.canvas.draw_idle()

    def _shade(self, ax, table):
        for b in table.itertuples():
            span = [(t - self.acq.t0) / 1e9 for t in (b.start_time, b.end_time)]
            self.shading.append(ax.axvspan(*span, color="C1", alpha=0.35, lw=0))

    def show_frame(self, side, i):
        self.selected = side, i
        detector = self.acq.detectors[side]
        frame = detector.camera.read_small(i)
        changed = cv2.absdiff(frame, detector.background) > self.thresh
        ax = self.image_ax
        ax.clear(); ax.axis("off")
        ax.imshow(frame, cmap="gray", vmin=0, vmax=255)
        if changed.any():
            ax.contour(changed, levels=[0.5], colors="r", linewidths=0.8)
        scored = detector.scored_frame(i)
        source = "" if scored == i else f" (from frame {scored})"
        ax.set_title(f"{side}, frame {i}, score {detector.scores[i]}{source}", fontsize=10)
        self.fig.canvas.draw_idle()

    def _press(self, event):
        side = next((s for s, ax in self.axes.items() if ax is event.inaxes), None)
        toolbar = self.fig.canvas.toolbar
        if side is None or event.button != 1 or (toolbar is not None and toolbar.mode):      # zooming or panning
            return
        line_y = self.axes[side].transData.transform((0, self.thresh))[1]
        if abs(event.y - line_y) < 6:      # screen pixels
            self.dragging = True
        else:
            self.show_frame(side, int(np.abs(self._seconds(side) - event.xdata).argmin()))

    def _move(self, event):
        if self.dragging and event.inaxes in self.axes.values():
            self.thresh = int(np.clip(round(event.ydata), 1, 254))
            for line in self.lines.values():
                line.set_ydata([self.thresh] * 2)
            self.fig.canvas.draw_idle()

    def _release(self, event):
        if self.dragging:
            self.dragging = False
            self.update()

    def _key(self, event):
        step = {"left": -1, "right": 1}.get(event.key)
        if step and self.selected:
            side, i = self.selected
            self.show_frame(side, int(np.clip(i + step, 0, self.acq.cameras[side].n_frames - 1)))

    def save(self, _event=None):
        """Write the threshold to params.yaml, where it applies to every acquisition in the experiment."""
        self.acq.params = replace(self.acq.params, pixel_thresh=self.thresh)
        self.acq.params.save(self.params_path)
        print(f"saved pixel_thresh = {self.thresh} to {self.params_path}; run 'detect' again to update the bout tables")
        self.update()

    def show(self):
        plt.show()
