"""Three-dimensional particle motion with fading trails."""

import matplotlib.pyplot as plt
import numpy as np
from molecular import FPS, arguments, save_video


def main():
    """Particle trajectories in the simulated cubic box."""
    runs, frames, output = arguments()
    ((model, run),) = runs.items()
    positions = run.positions
    colors = plt.cm.turbo(np.linspace(0, 1, positions.shape[1]))
    trail = 5 * FPS
    fig = plt.figure(figsize=(8, 8), layout="constrained")
    ax = fig.add_subplot(projection="3d")
    limits = (0, run.box)

    def draw(i):
        ax.clear()
        ax.set(
            title=f"MD{model} · Step {i + 1}",
            xlabel="Position (x)",
            ylabel="Position (y)",
            zlabel="Position (z)",
            xlim=limits,
            ylim=limits,
            zlim=limits,
        )
        ax.set_box_aspect((1, 1, 1))
        history = positions[max(0, i - trail) : i]
        if len(history):
            rgba = np.tile(colors, (len(history), 1, 1))
            fade = 1 - np.arange(len(history), 0, -1) / trail
            rgba[:, :, 3] = fade[:, None] ** 2
            ax.scatter(
                *history.reshape(-1, 3).T,
                c=rgba.reshape(-1, 4),
                s=6,
                depthshade=False,
            )
        ax.scatter(*positions[i].T, color="red", s=45)

    save_video(fig, frames, output, draw)


if __name__ == "__main__":
    main()
