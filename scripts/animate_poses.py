#!/usr/bin/env python3
"""Generate frame-by-frame animation of camera poses from ViPE NPZ output.

Usage:
    python scripts/animate_poses.py --input vipe_results/glue/pose/glue.npz
    python scripts/animate_poses.py -i poses.npz --fps 30 --trail 50 --stride 1
"""

import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
import os


def load_poses(npz_path):
    data = np.load(npz_path)
    return data["data"].astype(np.float64)


def animate_poses(
    poses,
    output_path,
    fps=25,
    trail_len=30,
    stride=1,
    frustum_scale=0.006,
    view_elev=25,
    view_azim=-60,
    title="Camera Pose Sequence",
    dpi=150,
    figsize=(10, 8),
):
    trans = poses[:, :3, 3]
    indices = list(range(0, len(poses), stride))

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(projection="3d")

    # Full trajectory (dim reference)
    ax.plot(trans[:, 0], trans[:, 1], trans[:, 2], "grey", lw=0.5, alpha=0.3)
    ax.scatter(*trans[0], c="lime", s=50, label="Start", zorder=5)
    ax.scatter(*trans[-1], c="red", s=50, label="End", zorder=5)

    # Animated elements
    trail_line, = ax.plot([], [], [], "c-", lw=3, alpha=0.8)
    frust_lines = [ax.plot([], [], [], "orange", lw=1.5)[0] for _ in range(4)]
    frust_rect_lines = [ax.plot([], [], [], "orange", lw=1)[0] for _ in range(4)]

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper left")
    ax.view_init(elev=view_elev, azim=view_azim)

    # Pad bounds slightly
    pad = 0.01
    ax.set_xlim(trans[:, 0].min() - pad, trans[:, 0].max() + pad)
    ax.set_ylim(trans[:, 1].min() - pad, trans[:, 1].max() + pad)
    ax.set_zlim(trans[:, 2].min() - pad, trans[:, 2].max() + pad)

    def animate(frame_idx):
        i = indices[frame_idx]
        p = poses[i]
        o = p[:3, 3]
        R = p[:3, :3]
        s = frustum_scale

        # Trail
        start_i = max(0, i - trail_len * stride)
        tr = trans[start_i : i + 1]
        trail_line.set_data(tr[:, 0], tr[:, 1])
        trail_line.set_3d_properties(tr[:, 2])

        # Frustum
        corners = np.array([[1, 1, 1], [-1, 1, 1], [-1, -1, 1], [1, -1, 1]]) * s
        cw = (R @ corners.T).T + o
        for k in range(4):
            frust_lines[k].set_data([o[0], cw[k, 0]], [o[1], cw[k, 1]])
            frust_lines[k].set_3d_properties([o[2], cw[k, 2]])
            nxt = (k + 1) % 4
            frust_rect_lines[k].set_data(
                [cw[k, 0], cw[nxt, 0]], [cw[k, 1], cw[nxt, 1]]
            )
            frust_rect_lines[k].set_3d_properties([cw[k, 2], cw[nxt, 2]])

        ax.set_title(f"{title}  Frame {i}/{len(poses) - 1}")
        return [trail_line] + frust_lines + frust_rect_lines

    ani = FuncAnimation(fig, animate, frames=len(indices), interval=1000 / fps, blit=False)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    ani.save(output_path, writer=FFMpegWriter(fps=fps, bitrate=2500), dpi=dpi)
    plt.close(fig)
    print(f"Animation saved: {output_path} ({len(indices)} frames @ {fps}fps)")


def main():
    parser = argparse.ArgumentParser(description="Generate frame-by-frame pose animation.")
    parser.add_argument("--input", "-i", required=True, help="Path to ViPE pose NPZ file")
    parser.add_argument("--output", "-o", default=None, help="Output MP4 path (default: <input>_anim.mp4)")
    parser.add_argument("--fps", type=int, default=25, help="Frames per second")
    parser.add_argument("--stride", type=int, default=1, help="Frame stride (1 = every frame)")
    parser.add_argument("--trail", type=int, default=30, help="Trail length in frames")
    parser.add_argument("--frustum-scale", type=float, default=0.006, help="Frustum size")
    parser.add_argument("--elev", type=float, default=25, help="Camera elevation angle")
    parser.add_argument("--azim", type=float, default=-60, help="Camera azimuth angle")
    parser.add_argument("--title", default=None, help="Title text")
    parser.add_argument("--dpi", type=int, default=150, help="Output DPI")
    parser.add_argument("--figsize", type=float, nargs=2, default=[10, 8], help="Figure size (width height)")
    args = parser.parse_args()

    if args.output is None:
        base = os.path.splitext(args.input)[0]
        args.output = f"{base}_anim.mp4"

    name = os.path.splitext(os.path.basename(args.input))[0]
    if args.title is None:
        args.title = f"ViPE Camera Pose Sequence — {name}"

    poses = load_poses(args.input)
    print(f"Loaded {len(poses)} poses from {args.input}")

    animate_poses(
        poses,
        output_path=args.output,
        fps=args.fps,
        trail_len=args.trail,
        stride=args.stride,
        frustum_scale=args.frustum_scale,
        view_elev=args.elev,
        view_azim=args.azim,
        title=args.title,
        dpi=args.dpi,
        figsize=tuple(args.figsize),
    )


if __name__ == "__main__":
    main()
