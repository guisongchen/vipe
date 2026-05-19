"""Evaluate VIPE estimated camera poses against Apple Vision Pro ground truth."""

import argparse
import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def load_gt_poses(hdf5_path):
    """Load ground truth camera poses from Apple Vision Pro HDF5 file.

    Returns (N, 4, 4) float32 array of camera-to-world matrices.
    Apple Vision Pro uses ARKit convention:
        +x right, +y up, +z backward (camera looks along -z).
    """
    with h5py.File(hdf5_path, "r") as f:
        poses = f["transforms/camera"][:]
    return poses


def load_vipe_poses(npz_path):
    """Load VIPE estimated camera poses from NPZ file.

    Returns (N, 4, 4) float32 array of cam2world matrices in OpenCV convention:
        +x right, +y down, +z forward (camera looks along +z).
    """
    data = np.load(npz_path)
    return data["data"], data["inds"]


def ark2opencv(pose):
    """Convert camera-to-world pose from ARKit convention to OpenCV convention.

    ARKit:  +x right, +y up,    +z backward (camera looks along -z)
    OpenCV: +x right, +y down,  +z forward  (camera looks along +z)

    This is a 180-degree rotation around the x-axis:
        X' = X
        Y' = -Y
        Z' = -Z

    For a camera-to-world matrix P = [R | t], the new pose P' is:
        P' = F @ P where F = diag(1, -1, -1)
    """
    F = np.diag([1.0, -1.0, -1.0, 1.0]).astype(pose.dtype)
    return F @ pose


def compute_ate(gt_positions, est_positions):
    """Compute Absolute Trajectory Error (RMSE of translation differences)."""
    diffs = gt_positions - est_positions
    rmse = np.sqrt(np.mean(np.sum(diffs**2, axis=1)))
    return rmse


def compute_rpe(gt_poses, est_poses, delta=1):
    """Compute Relative Pose Error.

    RPE measures the drift in relative pose between frame pairs separated by delta.
    Returns translation RMSE (meters) and rotation RMSE (degrees).
    """
    n = len(gt_poses)
    trans_errors = []
    rot_errors = []

    for i in range(n - delta):
        j = i + delta

        # Relative pose in ground truth: from frame i to frame j
        gt_rel = np.linalg.inv(gt_poses[i]) @ gt_poses[j]
        gt_rel_trans = gt_rel[:3, 3]
        gt_rel_rot = gt_rel[:3, :3]

        # Relative pose in estimation
        est_rel = np.linalg.inv(est_poses[i]) @ est_poses[j]
        est_rel_trans = est_rel[:3, 3]
        est_rel_rot = est_rel[:3, :3]

        # Translation error
        trans_errors.append(np.linalg.norm(gt_rel_trans - est_rel_trans))

        # Rotation error (geodesic distance)
        R_err = gt_rel_rot.T @ est_rel_rot
        trace = np.clip(np.trace(R_err), -1.0, 3.0)
        angle = np.arccos((trace - 1.0) / 2.0)
        rot_errors.append(np.degrees(angle))

    trans_rmse = np.sqrt(np.mean(np.array(trans_errors) ** 2))
    rot_rmse = np.sqrt(np.mean(np.array(rot_errors) ** 2))
    trans_mean = np.mean(trans_errors)
    rot_mean = np.mean(rot_errors)

    return trans_rmse, rot_rmse, trans_mean, rot_mean


def plot_trajectories(gt_poses, vipe_raw, vipe_sim3, vipe_se3,
                      ate_sim3, ate_se3, scale, rpe_results, output_path):
    """Plot trajectory comparison and save to file."""
    gt_trans = gt_poses[:, :3, 3]
    vipe_trans_sim3 = vipe_sim3[:, :3, 3]
    vipe_trans_se3 = vipe_se3[:, :3, 3]

    fig = plt.figure(figsize=(18, 10))
    fig.suptitle("VIPE vs Apple Vision Pro Ground Truth Pose Evaluation", fontsize=14, fontweight="bold")

    # --- 3D trajectory view ---
    ax0 = fig.add_subplot(2, 3, 1, projection="3d")
    ax0.plot(gt_trans[:, 0], gt_trans[:, 1], gt_trans[:, 2], "k-", linewidth=1.2, label="GT")
    ax0.scatter(*gt_trans[0], c="k", s=40, marker="o", zorder=5)
    ax0.plot(vipe_trans_sim3[:, 0], vipe_trans_sim3[:, 1], vipe_trans_sim3[:, 2],
             "r-", linewidth=1.0, label=f"VIPE Sim3 (ATE={ate_sim3:.3f}m)")
    ax0.plot(vipe_trans_se3[:, 0], vipe_trans_se3[:, 1], vipe_trans_se3[:, 2],
             "b--", linewidth=0.8, alpha=0.7, label=f"VIPE SE3 (ATE={ate_se3:.3f}m)")
    ax0.scatter(*vipe_trans_sim3[0], c="r", s=30, marker="^", zorder=5)
    ax0.scatter(*gt_trans[-1], c="k", s=40, marker="s", zorder=5)
    ax0.scatter(*vipe_trans_sim3[-1], c="r", s=30, marker="v", zorder=5)
    ax0.scatter(*vipe_trans_se3[-1], c="b", s=25, marker="v", zorder=5, alpha=0.7)
    ax0.set_xlabel("X (m)")
    ax0.set_ylabel("Y (m)")
    ax0.set_zlabel("Z (m)")
    ax0.set_title("3D Trajectory")
    ax0.legend(fontsize=7, loc="upper left")

    # --- 2D projections ---
    gx, gy, gz = gt_trans[:, 0], gt_trans[:, 1], gt_trans[:, 2]
    vs3 = vipe_trans_sim3
    vs6 = vipe_trans_se3

    for idx, (plane, gt_proj, vip_sim3, vip_se3, xl, yl) in enumerate([
        ("XY (top-down)", (gx, gy), (vs3[:, 0], vs3[:, 1]), (vs6[:, 0], vs6[:, 1]), "X (m)", "Y (m)"),
        ("XZ (side)", (gx, gz), (vs3[:, 0], vs3[:, 2]), (vs6[:, 0], vs6[:, 2]), "X (m)", "Z (m)"),
        ("YZ (front)", (gy, gz), (vs3[:, 1], vs3[:, 2]), (vs6[:, 1], vs6[:, 2]), "Y (m)", "Z (m)"),
    ]):
        ax = fig.add_subplot(2, 3, 2 + idx)
        ax.plot(*gt_proj, "k-", linewidth=1.2, label="GT")
        ax.plot(*vip_sim3, "r-", linewidth=1.0, label="VIPE Sim3")
        ax.plot(*vip_se3, "b--", linewidth=0.8, alpha=0.7, label="VIPE SE3")
        ax.scatter(gt_proj[0][0], gt_proj[1][0], c="k", s=30, marker="o", zorder=5)
        ax.scatter(gt_proj[0][-1], gt_proj[1][-1], c="k", s=30, marker="s", zorder=5)
        ax.scatter(vip_sim3[0][0], vip_sim3[1][0], c="r", s=20, marker="^", zorder=5)
        ax.scatter(vip_sim3[0][-1], vip_sim3[1][-1], c="r", s=20, marker="v", zorder=5)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(plane)
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(fontsize=7)

    # --- Per-frame error plot ---
    ax4 = fig.add_subplot(2, 3, 5)
    frame_err_sim3 = np.linalg.norm(gt_trans - vipe_trans_sim3, axis=1)
    frame_err_se3 = np.linalg.norm(gt_trans - vipe_trans_se3, axis=1)
    frames = np.arange(len(frame_err_sim3))
    ax4.fill_between(frames, 0, frame_err_sim3, alpha=0.4, color="r", label=f"Sim3 ATE={ate_sim3:.4f}m")
    ax4.fill_between(frames, 0, frame_err_se3, alpha=0.3, color="b", label=f"SE3 ATE={ate_se3:.4f}m")
    ax4.set_xlabel("Frame")
    ax4.set_ylabel("Position error (m)")
    ax4.set_title("Per-frame Absolute Position Error")
    ax4.legend(fontsize=7)

    # --- RPE summary bar chart ---
    ax5 = fig.add_subplot(2, 3, 6)
    deltas = [1, 5, 10, 30]
    rpe_trans_sim3 = []
    rpe_trans_se3 = []
    for d in deltas:
        t_s3, _, _, _ = compute_rpe(gt_poses, vipe_sim3, delta=d)
        t_s6, _, _, _ = compute_rpe(gt_poses, vipe_se3, delta=d)
        rpe_trans_sim3.append(t_s3)
        rpe_trans_se3.append(t_s6)

    x = np.arange(len(deltas))
    width = 0.35
    bars1 = ax5.bar(x - width / 2, rpe_trans_sim3, width, color="r", alpha=0.7, label="Sim3")
    bars2 = ax5.bar(x + width / 2, rpe_trans_se3, width, color="b", alpha=0.7, label="SE3")
    for bar in bars1:
        ax5.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.0005,
                 f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=7)
    for bar in bars2:
        ax5.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.0005,
                 f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=7)
    ax5.set_xticks(x)
    ax5.set_xticklabels([f"delta={d}" for d in deltas])
    ax5.set_ylabel("Translation RMSE (m)")
    ax5.set_title("Relative Pose Error (RPE)")
    ax5.legend(fontsize=7)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nVisualization saved to: {output_path}")


def align_umeyama(source, target, with_scale=True):
    """Align source points to target using Umeyama/Procrustes algorithm.

    Returns (scale, rotation_matrix, translation) such that:
        target ≈ scale * source @ R.T + t

    If with_scale is False, uses orthogonal Procrustes (scale=1, SE3).
    """
    mu_s = source.mean(axis=0)
    mu_t = target.mean(axis=0)

    sigma_s = source - mu_s
    sigma_t = target - mu_t

    cov = sigma_s.T @ sigma_t / len(source)
    U, D, Vt = np.linalg.svd(cov)

    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1

    R = U @ S @ Vt

    if with_scale:
        var_s = np.sum(sigma_s**2) / len(source)
        scale = np.trace(np.diag(D) @ S) / var_s
    else:
        scale = 1.0

    t = mu_t - scale * mu_s @ R.T

    return scale, R, t


def evaluate(gt_path, vipe_path, convert_gt_convention=True, delta=1):
    """Run full evaluation."""
    gt_poses = load_gt_poses(gt_path)
    vipe_poses, vipe_inds = load_vipe_poses(vipe_path)

    print(f"GT poses:     {gt_poses.shape}")
    print(f"VIPE poses:   {vipe_poses.shape}")
    print(f"VIPE indices: {vipe_inds[0]} .. {vipe_inds[-1]}")

    # Subset GT to match VIPE frames
    gt_poses = gt_poses[vipe_inds]
    print(f"GT subset:    {gt_poses.shape}")

    # Convert GT from ARKit to OpenCV convention if requested
    if convert_gt_convention:
        gt_poses = np.stack([ark2opencv(p) for p in gt_poses])
        print("Converted GT to OpenCV convention.")

    # Trajectory lengths and statistics
    gt_trans = gt_poses[:, :3, 3]
    vipe_trans = vipe_poses[:, :3, 3]
    gt_path_len = np.sum(np.linalg.norm(np.diff(gt_trans, axis=0), axis=1))
    vipe_path_len = np.sum(np.linalg.norm(np.diff(vipe_trans, axis=0), axis=1))
    print(f"\nTrajectory stats:")
    print(f"  GT path length:   {gt_path_len:.3f} m")
    print(f"  VIPE path length: {vipe_path_len:.3f} m")
    print(f"  GT bbox:          {gt_trans.min(axis=0).round(3)} .. {gt_trans.max(axis=0).round(3)}")
    print(f"  VIPE bbox:        {vipe_trans.min(axis=0).round(3)} .. {vipe_trans.max(axis=0).round(3)}")

    # --- Sim3 alignment ---
    scale, R_align, t_align = align_umeyama(vipe_trans, gt_trans, with_scale=True)
    print(f"\n{'='*50}")
    print(f"Alignment: Sim3 (7-DOF: scale + rotation + translation)")
    print(f"  Scale:      {scale:.6f}")
    print(f"  Translation:{np.array2string(t_align, precision=4)}")

    vipe_aligned = vipe_poses.copy()
    vipe_aligned[:, :3, :3] = scale * vipe_poses[:, :3, :3] @ R_align.T
    vipe_aligned[:, :3, 3] = scale * vipe_poses[:, :3, 3] @ R_align.T + t_align

    ate_rmse = compute_ate(gt_trans, vipe_aligned[:, :3, 3])
    print(f"  ATE (RMSE):  {ate_rmse:.4f} m")

    for d in [1, 5, 10, 30]:
        trans_rmse, rot_rmse, trans_mean, rot_mean = compute_rpe(gt_poses, vipe_aligned, delta=d)
        print(f"  RPE delta={d:2d}: trans_rmse={trans_rmse:.4f}m (mean={trans_mean:.4f}m)  rot_rmse={rot_rmse:.4f}deg (mean={rot_mean:.4f}deg)")

    # --- SE3 alignment (no scale) ---
    scale_se3, R_se3, t_se3 = align_umeyama(vipe_trans, gt_trans, with_scale=False)
    vipe_aligned_se3 = vipe_poses.copy()
    vipe_aligned_se3[:, :3, :3] = vipe_poses[:, :3, :3] @ R_se3.T
    vipe_aligned_se3[:, :3, 3] = vipe_poses[:, :3, 3] @ R_se3.T + t_se3

    print(f"\n{'='*50}")
    print(f"Alignment: SE3 (6-DOF: rotation + translation, no scale)")
    print(f"  Translation:{np.array2string(t_se3, precision=4)}")

    ate_se3 = compute_ate(gt_trans, vipe_aligned_se3[:, :3, 3])
    print(f"  ATE (RMSE):  {ate_se3:.4f} m")

    for d in [1, 5, 10, 30]:
        trans_rmse, rot_rmse, trans_mean, rot_mean = compute_rpe(gt_poses, vipe_aligned_se3, delta=d)
        print(f"  RPE delta={d:2d}: trans_rmse={trans_rmse:.4f}m (mean={trans_mean:.4f}m)  rot_rmse={rot_rmse:.4f}deg (mean={rot_mean:.4f}deg)")

    print(f"\n{'='*50}")
    print("Summary:")
    print(f"  VIPE scale factor vs GT: ~{1/scale:.2f}x (VIPE trajectory is about {1/scale:.1f}x larger than GT)")
    print(f"  ATE Sim3: {ate_rmse:.4f} m")
    print(f"  RPE trans (delta=1): {compute_rpe(gt_poses, vipe_aligned, delta=1)[0]:.4f} m")
    print(f"  RPE rot   (delta=1): {compute_rpe(gt_poses, vipe_aligned, delta=1)[1]:.4f} deg")

    return gt_poses, vipe_poses, vipe_aligned, vipe_aligned_se3, scale, ate_rmse, ate_se3


def evaluate_and_plot(gt_path, vipe_path, output_path, convert_gt_convention=True):
    result = evaluate(gt_path, vipe_path, convert_gt_convention=convert_gt_convention)
    if result is None:
        return
    gt_poses, vipe_poses, vipe_aligned, vipe_aligned_se3, scale, ate_sim3, ate_se3 = result
    gt_trans = gt_poses[:, :3, 3]
    rpe_results = {}
    for d in [1, 5, 10, 30]:
        rpe_results[d] = compute_rpe(gt_poses, vipe_aligned, delta=d)

    plot_trajectories(gt_poses, vipe_poses, vipe_aligned, vipe_aligned_se3,
                      ate_sim3, ate_se3, scale, rpe_results, output_path)


def main():
    parser = argparse.ArgumentParser(description="Evaluate VIPE poses against Apple Vision Pro ground truth")
    parser.add_argument("--gt", default="input/6.hdf5", help="Ground truth HDF5 file")
    parser.add_argument("--vipe", default="outputs/part1/pose/6_part1.npz", help="VIPE estimated poses NPZ")
    parser.add_argument("--output", "-o", default="outputs/part1/eval/trajectory_eval.png",
                        help="Output path for visualization PNG")
    parser.add_argument("--no-convert", action="store_true", help="Don't convert GT to OpenCV convention")
    parser.add_argument("--no-plot", action="store_true", help="Skip visualization, print metrics only")
    args = parser.parse_args()

    if args.no_plot:
        evaluate(args.gt, args.vipe, convert_gt_convention=not args.no_convert)
    else:
        import os
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        evaluate_and_plot(args.gt, args.vipe, args.output,
                          convert_gt_convention=not args.no_convert)


if __name__ == "__main__":
    main()
