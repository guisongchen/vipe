"""Evaluate SE(3) log-space interpolation quality: leave-one-out CV and smoothness."""

import argparse
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scripts.export_vipe_for_dynhamr import se3_log, se3_exp


def load_original(npz_path):
    data = np.load(npz_path)
    return data["data"].astype(np.float64), data["inds"]


def load_interpolated(json_path):
    with open(json_path, "r") as f:
        d = json.load(f)
    w2c = np.array(d["w2c"], dtype=np.float64)
    c2w = np.linalg.inv(w2c)
    return c2w, np.array(d["intrins"]), d["num_frames"]


def local_interp(p0, p1, t):
    """SE(3) log-space interpolation: pose at fraction t between p0 and p1."""
    delta = p1 @ np.linalg.inv(p0)
    xi = se3_log(delta)
    return se3_exp(xi * t) @ p0


def leave_one_out_errors(poses):
    """For each known frame (excluding edges), reconstruct via neighbors and measure error.

    Known frames at video positions 0, S, 2S, ... . Removing frame i leaves a
    gap of 2S between P[i-1] and P[i+1]; P[i] sits at the midpoint (t=0.5).
    """
    N = poses.shape[0]
    pos_errors = []
    rot_errors = []

    for i in range(1, N - 1):
        p_recon = local_interp(poses[i - 1], poses[i + 1], 0.5)
        delta = np.linalg.inv(p_recon) @ poses[i]
        pos_errors.append(np.linalg.norm(delta[:3, 3]))
        trace = np.clip(np.trace(delta[:3, :3]), -1.0, 3.0)
        rot_errors.append(np.degrees(np.arccos((trace - 1.0) / 2.0)))

    return np.array(pos_errors), np.array(rot_errors)


def compute_velocities(full_poses):
    """SE(3) velocities (twists) between consecutive frames of the full trajectory."""
    N = full_poses.shape[0]
    vels = np.zeros((N - 1, 6))
    for i in range(N - 1):
        delta = full_poses[i + 1] @ np.linalg.inv(full_poses[i])
        vels[i] = se3_log(delta)
    return vels


def smoothness_metrics(full_poses, frame_skip):
    """Compute smoothness metrics on the full interpolated trajectory."""
    vels = compute_velocities(full_poses)

    trans_vel = vels[:, 3:6]
    ang_vel = vels[:, 0:3]
    trans_speed = np.linalg.norm(trans_vel, axis=1)
    ang_speed = np.linalg.norm(ang_vel, axis=1)

    trans_acc = np.diff(trans_vel, axis=0)
    ang_acc = np.diff(ang_vel, axis=0)
    trans_acc_mag = np.linalg.norm(trans_acc, axis=1)
    ang_acc_mag = np.linalg.norm(ang_acc, axis=1)

    trans_jerk = np.diff(trans_acc, axis=0)
    ang_jerk = np.diff(ang_acc, axis=0)
    trans_jerk_mag = np.linalg.norm(trans_jerk, axis=1)
    ang_jerk_mag = np.linalg.norm(ang_jerk, axis=1)

    metrics = {
        "trans_speed_mean": np.mean(trans_speed),
        "trans_speed_std": np.std(trans_speed),
        "trans_speed_max": np.max(trans_speed),
        "ang_speed_mean": np.mean(ang_speed),
        "ang_speed_std": np.std(ang_speed),
        "ang_speed_max": np.max(ang_speed),
        "trans_acc_rms": np.sqrt(np.mean(trans_acc_mag**2)),
        "trans_acc_max": np.max(trans_acc_mag),
        "ang_acc_rms": np.sqrt(np.mean(ang_acc_mag**2)),
        "ang_acc_max": np.max(ang_acc_mag),
        "trans_jerk_rms": np.sqrt(np.mean(trans_jerk_mag**2)),
        "trans_jerk_max": np.max(trans_jerk_mag),
        "ang_jerk_rms": np.sqrt(np.mean(ang_jerk_mag**2)),
        "ang_jerk_max": np.max(ang_jerk_mag),
    }
    return metrics, (trans_speed, ang_speed, trans_acc_mag, ang_acc_mag,
                     trans_jerk_mag, ang_jerk_mag)


def evaluate(orig_poses, orig_inds, interp_poses, frame_skip):
    N_known = orig_poses.shape[0]
    print(f"Known frames:  {N_known}")
    print(f"Full frames:   {interp_poses.shape[0]}")
    print(f"Frame skip:    {frame_skip}")
    print()

    print("Leave-one-out cross-validation:")
    pos_err, rot_err = leave_one_out_errors(orig_poses)
    print(f"  Position error (m):     mean={pos_err.mean():.6f}  "
          f"median={np.median(pos_err):.6f}  max={pos_err.max():.6f}  "
          f"rmse={np.sqrt(np.mean(pos_err**2)):.6f}")
    print(f"  Rotation error (deg):   mean={rot_err.mean():.4f}  "
          f"median={np.median(rot_err):.4f}  max={rot_err.max():.4f}  "
          f"rmse={np.sqrt(np.mean(rot_err**2)):.4f}")
    print()

    print("Smoothness metrics (full interpolated trajectory):")
    sm, _ = smoothness_metrics(interp_poses, frame_skip)
    print(f"  Translational speed:    {sm['trans_speed_mean']:.6f} ± {sm['trans_speed_std']:.6f}  "
          f"(max {sm['trans_speed_max']:.6f})")
    print(f"  Angular speed:          {sm['ang_speed_mean']:.6f} ± {sm['ang_speed_std']:.6f}  "
          f"(max {sm['ang_speed_max']:.6f})")
    print(f"  Translational acc RMS:  {sm['trans_acc_rms']:.6f}  max: {sm['trans_acc_max']:.6f}")
    print(f"  Angular acc RMS:        {sm['ang_acc_rms']:.6f}  max: {sm['ang_acc_max']:.6f}")
    print(f"  Translational jerk RMS: {sm['trans_jerk_rms']:.6f}  max: {sm['trans_jerk_max']:.6f}")
    print(f"  Angular jerk RMS:       {sm['ang_jerk_rms']:.6f}  max: {sm['ang_jerk_max']:.6f}")
    print()

    return pos_err, rot_err, sm


def plot_results(orig_poses, interp_poses, pos_err, rot_err, sm, output_path):
    orig_trans = orig_poses[:, :3, 3]
    interp_trans = interp_poses[:, :3, 3]
    vels = compute_velocities(interp_poses)
    trans_speed = np.linalg.norm(vels[:, 3:6], axis=1)
    ang_speed = np.linalg.norm(vels[:, 0:3], axis=1)
    trans_acc = np.linalg.norm(np.diff(vels[:, 3:6], axis=0), axis=1)
    ang_acc = np.linalg.norm(np.diff(vels[:, 0:3], axis=0), axis=1)

    fig = plt.figure(figsize=(20, 12))
    fig.suptitle("Interpolation Quality: Leave-One-Out CV + Smoothness (glue)",
                 fontsize=14, fontweight="bold")

    ax0 = fig.add_subplot(2, 4, 1, projection="3d")
    ax0.plot(orig_trans[:, 0], orig_trans[:, 1], orig_trans[:, 2],
             "k-", linewidth=1.0, alpha=0.7, label="Original")
    err_sc = ax0.scatter(orig_trans[1:-1, 0], orig_trans[1:-1, 1], orig_trans[1:-1, 2],
                         c=pos_err, cmap="hot", s=8, alpha=0.8)
    ax0.scatter(*orig_trans[0], c="k", s=40, marker="o", zorder=5)
    ax0.scatter(*orig_trans[-1], c="k", s=40, marker="s", zorder=5)
    ax0.set_xlabel("X (m)")
    ax0.set_ylabel("Y (m)")
    ax0.set_zlabel("Z (m)")
    ax0.set_title("Leave-one-out errors (color = m)")
    plt.colorbar(err_sc, ax=ax0, shrink=0.6)

    ax1 = fig.add_subplot(2, 4, 2)
    ax1.semilogy(pos_err, "k-", linewidth=0.5, alpha=0.5)
    ax1.scatter(range(len(pos_err)), pos_err, c=pos_err, cmap="hot",
                s=4, alpha=0.7)
    ax1.axhline(pos_err.mean(), color="r", linestyle="--", linewidth=1,
                label=f"mean={pos_err.mean():.6f}m")
    ax1.axhline(np.median(pos_err), color="b", linestyle=":",
                label=f"median={np.median(pos_err):.6f}m")
    ax1.set_xlabel("Known frame index")
    ax1.set_ylabel("Position error (m)")
    ax1.set_title("Leave-one-out Translation Error")
    ax1.legend(fontsize=7)

    ax2 = fig.add_subplot(2, 4, 3)
    ax2.semilogy(rot_err, "k-", linewidth=0.5, alpha=0.5)
    ax2.scatter(range(len(rot_err)), rot_err, c=rot_err, cmap="hot",
                s=4, alpha=0.7)
    ax2.axhline(rot_err.mean(), color="r", linestyle="--", linewidth=1,
                label=f"mean={rot_err.mean():.4f}°")
    ax2.axhline(np.median(rot_err), color="b", linestyle=":",
                label=f"median={np.median(rot_err):.4f}°")
    ax2.set_xlabel("Known frame index")
    ax2.set_ylabel("Rotation error (deg)")
    ax2.set_title("Leave-one-out Rotation Error")
    ax2.legend(fontsize=7)

    ax3 = fig.add_subplot(2, 4, 4)
    idx = np.arange(len(trans_speed))
    ax3.plot(idx, trans_speed, "b-", linewidth=0.6, alpha=0.7, label="trans")
    ax3_twin = ax3.twinx()
    ax3_twin.plot(idx, ang_speed, "r-", linewidth=0.6, alpha=0.7, label="ang")
    ax3.set_xlabel("Frame")
    ax3.set_ylabel("Translational speed (m/frame)", color="b")
    ax3_twin.set_ylabel("Angular speed (rad/frame)", color="r")
    ax3.set_title("SE(3) Speed (full trajectory)")
    lines1, lab1 = ax3.get_legend_handles_labels()
    lines2, lab2 = ax3_twin.get_legend_handles_labels()
    ax3.legend(lines1 + lines2, lab1 + lab2, fontsize=7)

    ax4 = fig.add_subplot(2, 4, 5)
    idx2 = np.arange(len(trans_acc))
    ax4.plot(idx2, trans_acc, "b-", linewidth=0.6, alpha=0.7)
    ax4.set_xlabel("Frame")
    ax4.set_ylabel("Translational acceleration (m/frame²)")
    ax4.set_title(f"Trans. Acceleration (RMS={sm['trans_acc_rms']:.6f})")

    ax5 = fig.add_subplot(2, 4, 6)
    ax5.plot(idx2, ang_acc, "r-", linewidth=0.6, alpha=0.7)
    ax5.set_xlabel("Frame")
    ax5.set_ylabel("Angular acceleration (rad/frame²)")
    ax5.set_title(f"Ang. Acceleration (RMS={sm['ang_acc_rms']:.6f})")

    ax6 = fig.add_subplot(2, 4, 7)
    ax6.hist(pos_err, bins=50, color="blue", alpha=0.7, edgecolor="none")
    ax6.axvline(pos_err.mean(), color="r", linestyle="--",
                label=f"mean={pos_err.mean():.6f}")
    ax6.set_xlabel("Position error (m)")
    ax6.set_ylabel("Count")
    ax6.set_title("Leave-one-out Error Distribution")
    ax6.legend(fontsize=7)

    ax7 = fig.add_subplot(2, 4, 8)
    ax7.hist(rot_err, bins=50, color="red", alpha=0.7, edgecolor="none")
    ax7.axvline(rot_err.mean(), color="r", linestyle="--",
                label=f"mean={rot_err.mean():.4f}°")
    ax7.set_xlabel("Rotation error (deg)")
    ax7.set_ylabel("Count")
    ax7.set_title("Rotation Error Distribution")
    ax7.legend(fontsize=7)

    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Visualization saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate interpolation quality: leave-one-out CV + smoothness")
    parser.add_argument("--original", "-o",
                        default="vipe_results/glue/pose/glue.npz")
    parser.add_argument("--interpolated", "-i",
                        default="vipe_results/glue_dynhamr/glue/cameras.json")
    parser.add_argument("--output", "-p",
                        default="vipe_results/glue_dynhamr/interp_quality.png")
    parser.add_argument("--frame-skip", type=int, default=3)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    orig_poses, orig_inds = load_original(args.original)
    interp_poses, _, _ = load_interpolated(args.interpolated)

    pos_err, rot_err, sm = evaluate(
        orig_poses, orig_inds, interp_poses, args.frame_skip)

    if not args.no_plot:
        plot_results(orig_poses, interp_poses, pos_err, rot_err, sm, args.output)


if __name__ == "__main__":
    main()
