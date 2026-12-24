"""Trajectory input and video output for the molecular dynamics exercises."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from scipy.stats import gaussian_kde

OUT = Path(__file__).resolve().parents[1] / "out"
FPS = 40
MODELS = (1, 2, 3)


@dataclass
class Trajectory:
    """Particle vectors and system measurements indexed by time step."""

    box: float
    positions: np.ndarray
    velocities: np.ndarray
    accelerations: np.ndarray
    energy: np.ndarray
    virial: np.ndarray
    temperature: np.ndarray

    @property
    def speeds(self):
        """Speed of each particle at each time step."""
        return np.linalg.norm(self.velocities, axis=-1)


def load_trajectory(path):
    """Trajectory with nine values per particle and three per system."""
    with path.open() as stream:
        marker, steps, count, box = stream.readline().split()
        steps, count, box = int(steps), int(count), float(box)
        if marker != "#" or steps < 1 or count < 2 or not (0 < box < np.inf):
            raise ValueError(f"Invalid trajectory header in {path}")
        rows = np.loadtxt(stream, ndmin=2)

    expected = (steps, 9 * count + 3)
    if rows.shape != expected or not np.isfinite(rows).all():
        raise ValueError(f"Expected a finite {expected} array in {path}")
    particles = rows[:, :-3].reshape(steps, count, 3, 3)
    positions, velocities, accelerations = particles.transpose(2, 0, 1, 3)
    energy, virial, temperature = rows[:, -3:].T
    return Trajectory(
        box, positions, velocities, accelerations, energy, virial, temperature
    )


def arguments(*, compare=False):
    """Command arguments and validated half-open frame range."""
    parser = argparse.ArgumentParser()
    if not compare:
        parser.add_argument("model", type=int, choices=MODELS)
    parser.add_argument("start", type=int)
    parser.add_argument("stop", type=int, help="Exclusive last frame")
    parser.add_argument("name", help="Video name without extension")
    args = parser.parse_args()
    if Path(args.name).name != args.name or not args.name:
        parser.error("Provide a video name without a directory")
    models = MODELS if compare else (args.model,)
    try:
        runs = {i: load_trajectory(OUT / f"md{i}.dat") for i in models}
    except (OSError, ValueError) as error:
        parser.error(f"{error}. Generate trajectories with make run.")
    limit = min(len(run.positions) for run in runs.values())
    if not 0 <= args.start < args.stop <= limit:
        parser.error(f"Expected 0 <= start < stop <= {limit}")
    return runs, range(args.start, args.stop), OUT / f"{args.name}.mp4"


def save_video(fig, frames, output, draw):
    """MP4 stream rendered directly from the Matplotlib canvas."""
    writer = FFMpegWriter(
        fps=FPS, codec="libx264", extra_args=["-pix_fmt", "yuv420p"]
    )
    try:
        with writer.saving(fig, str(output), dpi=100):
            for i in frames:
                draw(i)
                writer.grab_frame()
    finally:
        plt.close(fig)


def animate_speeds(*, compare=False):
    """Speed densities for a single model or all three models."""
    runs, frames, output = arguments(compare=compare)
    speeds = {
        i: run.speeds[frames.start : frames.stop] for i, run in runs.items()
    }
    maximum = max(values.max() for values in speeds.values())
    bins = np.linspace(0, maximum or 1, 21)
    grid = np.linspace(bins[0], bins[-1], 256)
    fig, axes = plt.subplots(
        1,
        len(runs),
        figsize=(6.4 * len(runs), 4.8),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )

    def draw(i):
        for ax, (model, values) in zip(axes[0], speeds.items()):
            sample = values[i - frames.start]
            ax.clear()
            ax.hist(sample, bins=bins, density=True, alpha=0.5)
            if np.ptp(sample) > 0:
                ax.plot(grid, gaussian_kde(sample)(grid))
            ax.set(title=f"MD{model} · Step {i + 1}", xlabel="Speed")
            ax.set_xlim(bins[0], bins[-1])
        axes[0, 0].set_ylabel("Probability density")

    save_video(fig, frames, output, draw)
