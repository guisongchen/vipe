#!/usr/bin/env python3
"""Export ViPE results to Dyn-HaMR's canonical cameras.json format.

Matches the spec in docs/CAMERA_OUTPUT_REQUIREMENTS.md — a single file per sequence:

    cameras.json
      ├── intrins     [4]        [fx, fy, cx, cy] in pixels
      ├── height      scalar     image height (pixels)
      ├── width       scalar     image width (pixels)
      ├── num_frames  scalar     total frame count
      └── w2c         [N, 4, 4]  world-to-camera matrices
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("export_vipe")


# ---------------------------------------------------------------------------
# SE(3) Lie algebra helpers  (numpy, matches lietorch convention)
# ---------------------------------------------------------------------------

def _skew(w: np.ndarray) -> np.ndarray:
    """Skew-symmetric 3x3 matrix from 3-vector."""
    return np.array([
        [0.0, -w[2], w[1]],
        [w[2], 0.0, -w[0]],
        [-w[1], w[0], 0.0],
    ], dtype=w.dtype)


def _so3_log(R: np.ndarray) -> np.ndarray:
    """SO(3) logarithm: rotation matrix -> rotation vector (3,)."""
    cos_theta = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos_theta)

    if np.abs(theta) < 1e-12:
        hat = (R - R.T) * 0.5
        return np.array([hat[2, 1], hat[0, 2], hat[1, 0]], dtype=R.dtype)

    hat = theta / (2.0 * np.sin(theta)) * (R - R.T)
    return np.array([hat[2, 1], hat[0, 2], hat[1, 0]], dtype=R.dtype)


def _so3_exp(omega: np.ndarray) -> np.ndarray:
    """SO(3) exponential: rotation vector (3,) -> rotation matrix."""
    theta2 = np.dot(omega, omega)

    if theta2 < 1e-12:
        w_hat = _skew(omega)
        R = np.eye(3, dtype=omega.dtype) + w_hat + 0.5 * w_hat @ w_hat
    else:
        theta = np.sqrt(theta2)
        w_hat = _skew(omega)
        sin_t = np.sin(theta)
        R = (np.eye(3, dtype=omega.dtype)
             + sin_t / theta * w_hat
             + (1.0 - np.cos(theta)) / theta2 * w_hat @ w_hat)

    U, _, Vt = np.linalg.svd(R)
    return U @ Vt


def se3_log(T: np.ndarray) -> np.ndarray:
    """SE(3) logarithm: 4x4 matrix -> tangent vector [omega; v]  (6,)."""
    R = T[:3, :3]
    t = T[:3, 3]

    omega = _so3_log(R)
    theta2 = np.dot(omega, omega)

    if theta2 < 1e-12:
        w_hat = _skew(omega)
        V_inv = np.eye(3, dtype=T.dtype) - 0.5 * w_hat
    else:
        theta = np.sqrt(theta2)
        w_hat = _skew(omega)
        sin_t = np.sin(theta)
        cos_t = np.cos(theta)
        c = 1.0 / theta2 - (1.0 + cos_t) / (2.0 * theta * sin_t)
        V_inv = np.eye(3, dtype=T.dtype) - 0.5 * w_hat + c * w_hat @ w_hat

    v = V_inv @ t
    return np.concatenate([omega, v])


def se3_exp(xi: np.ndarray) -> np.ndarray:
    """SE(3) exponential: tangent vector [omega; v] (6,) -> 4x4 matrix."""
    omega = xi[:3]
    v = xi[3:]

    R = _so3_exp(omega)
    theta2 = np.dot(omega, omega)

    if theta2 < 1e-12:
        w_hat = _skew(omega)
        V = np.eye(3, dtype=xi.dtype) + 0.5 * w_hat
    else:
        theta = np.sqrt(theta2)
        w_hat = _skew(omega)
        sin_t = np.sin(theta)
        cos_t = np.cos(theta)
        V = (np.eye(3, dtype=xi.dtype)
             + (1.0 - cos_t) / theta2 * w_hat
             + (theta - sin_t) / (theta * theta2) * w_hat @ w_hat)

    t = V @ v
    T = np.eye(4, dtype=xi.dtype)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


# ---------------------------------------------------------------------------
# Pose / intrinsics interpolation
# ---------------------------------------------------------------------------

def interpolate_poses(poses: np.ndarray, frame_skip: int, target_frames: int | None = None) -> np.ndarray:
    """Fill in skipped frames using SE(3) log-space (constant-velocity) interpolation.

    Args:
        poses: known c2w poses  (N_known, 4, 4) — frames 0, S, 2S, ...
        frame_skip: stride used when running run.py
        target_frames: total number of frames needed (e.g. video frame count).
                       When larger than what interpolation naturally yields, tail
                       frames are extrapolated using the last known velocity.

    Returns:
        full c2w poses  (N_full, 4, 4)
    """
    N_known = poses.shape[0]
    if N_known < 2:
        return poses.copy()

    N_interp = (N_known - 1) * frame_skip + 1
    N_full = max(N_interp, target_frames or N_interp)
    full = np.zeros((N_full, 4, 4), dtype=np.float32)

    for i in range(N_known - 1):
        p0 = poses[i]
        p1 = poses[i + 1]
        delta = p1 @ np.linalg.inv(p0)
        xi = se3_log(delta)

        for j in range(frame_skip):
            idx = i * frame_skip + j
            t = j / frame_skip
            full[idx] = se3_exp(xi * t) @ p0

    last_known_idx = (N_known - 1) * frame_skip
    full[last_known_idx] = poses[-1]

    tail_count = N_full - N_interp
    if tail_count > 0:
        p_prev = poses[-2]
        p_last = poses[-1]
        delta = p_last @ np.linalg.inv(p_prev)
        vel = se3_log(delta) / frame_skip

        for j in range(1, tail_count + 1):
            idx = last_known_idx + j
            full[idx] = se3_exp(vel * j) @ p_last

    return full


def interpolate_intrinsics(intrinsics: np.ndarray, frame_skip: int, target_frames: int | None = None) -> np.ndarray:
    """Linearly interpolate per-frame intrinsics to fill skipped frames.

    Args:
        intrinsics: known per-frame intrinsics  (N_known, K)
        frame_skip: stride used when running run.py
        target_frames: total number of frames needed.

    Returns:
        full per-frame intrinsics  (N_full, K)
    """
    N_known = intrinsics.shape[0]
    K = intrinsics.shape[1]

    if N_known < 2:
        return intrinsics.copy()

    N_interp = (N_known - 1) * frame_skip + 1
    N_full = max(N_interp, target_frames or N_interp)
    full = np.zeros((N_full, K), dtype=np.float32)

    for i in range(N_known - 1):
        for j in range(frame_skip):
            idx = i * frame_skip + j
            t = j / frame_skip
            full[idx] = (1.0 - t) * intrinsics[i] + t * intrinsics[i + 1]

    last_known_idx = (N_known - 1) * frame_skip
    full[last_known_idx] = intrinsics[-1]

    tail_count = N_full - N_interp
    if tail_count > 0:
        for j in range(1, tail_count + 1):
            full[last_known_idx + j] = intrinsics[-1]

    return full


def discover_sequences(vipe_dir: Path) -> list[str]:
    pose_dir = vipe_dir / "pose"
    if not pose_dir.is_dir():
        return []
    return sorted(p.stem for p in pose_dir.glob("*.npz"))


def _check_orthonormal(R: np.ndarray, frame_idx: int, tol: float = 1e-3) -> bool:
    resid = np.max(np.abs(R @ R.T - np.eye(3)))
    det = np.linalg.det(R)
    if resid > tol or abs(det - 1.0) > tol:
        logger.warning(f"Frame {frame_idx}: rotation residual={resid:.6f}, det={det:.6f}")
        return False
    return True


def load_c2w_poses(npz_path: Path) -> np.ndarray:
    data = np.load(npz_path)
    assert "data" in data.keys(), f"Missing 'data' key in {npz_path}"
    poses = data["data"]
    assert poses.ndim == 3 and poses.shape[1:] == (4, 4), f"Expected (N,4,4), got {poses.shape}"
    assert poses.dtype == np.float32, f"Expected float32, got {poses.dtype}"
    return poses.copy()


def load_intrinsics(npz_path: Path) -> np.ndarray:
    data = np.load(npz_path)
    assert "data" in data.keys(), f"Missing 'data' key in {npz_path}"
    intrinsics = data["data"]
    assert intrinsics.ndim == 2 and intrinsics.shape[1] >= 4, f"Expected (N,>=4), got {intrinsics.shape}"
    assert intrinsics.dtype == np.float32, f"Expected float32, got {intrinsics.dtype}"
    return intrinsics.copy()


def c2w_to_w2c(poses: np.ndarray) -> np.ndarray:
    return np.linalg.inv(poses)


def get_video_info(rgb_path: Path) -> tuple[int, int, int]:
    """Return (height, width, num_frames) from the video file."""
    import imageio

    reader = imageio.get_reader(str(rgb_path), "ffmpeg")
    try:
        frame = reader.get_data(0)
        h, w = frame.shape[:2]
        n_frames = reader.count_frames() if hasattr(reader, "count_frames") else len(reader)
    finally:
        reader.close()
    return h, w, n_frames


def validate_sequence(
    vipe_dir: Path, name: str, rgb_path: Path, frame_skip: int = 1
) -> tuple[np.ndarray, np.ndarray, int, int] | None:
    logger.info(f"Processing: {name}")

    pose_path = vipe_dir / "pose" / f"{name}.npz"
    intr_path = vipe_dir / "intrinsics" / f"{name}.npz"

    if not pose_path.exists():
        logger.error(f"  Missing: {pose_path}")
        return None
    if not intr_path.exists():
        logger.error(f"  Missing: {intr_path}")
        return None
    if not rgb_path.exists():
        logger.error(f"  Missing RGB: {rgb_path}")
        return None

    try:
        c2w = load_c2w_poses(pose_path)
        intrinsics_per_frame = load_intrinsics(intr_path)
        height, width, video_frames = get_video_info(rgb_path)
    except Exception as e:
        logger.error(f"  Load failed: {e}")
        return None

    N_known = c2w.shape[0]
    if N_known != intrinsics_per_frame.shape[0]:
        logger.error(f"  Frame count mismatch: pose={N_known}, intrinsics={intrinsics_per_frame.shape[0]}")
        return None

    for i in range(N_known):
        _check_orthonormal(c2w[i, :3, :3], i)

    # --- interpolate skipped frames if requested ---
    if frame_skip > 1:
        logger.info(f"  Interpolating: frame_skip={frame_skip},  {N_known} known -> "
                    f"{video_frames} full frames (video has {video_frames})")
        c2w = interpolate_poses(c2w, frame_skip, target_frames=video_frames)
        intrinsics_per_frame = interpolate_intrinsics(intrinsics_per_frame, frame_skip, target_frames=video_frames)

    N_full = c2w.shape[0]
    w2c = c2w_to_w2c(c2w)

    if intrinsics_per_frame.shape[1] > 4:
        logger.warning(f"  Truncating intrinsics from {intrinsics_per_frame.shape[1]} to 4 columns")
        intrinsics_per_frame = intrinsics_per_frame[:, :4]

    intrins = intrinsics_per_frame[0].copy()
    if not np.allclose(intrinsics_per_frame, intrins, rtol=1e-4):
        logger.warning("  Per-frame intrinsics vary — using first frame")

    fx, fy, cx, cy = intrins
    logger.info(f"  {N_full} frames, {width}x{height}  (video has {video_frames} frames)")
    logger.info(f"  intrins: fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}")
    logger.info(f"  -> PASSED")
    return w2c, intrins, height, width


def export_sequence(
    output_path: Path, w2c: np.ndarray, intrins: np.ndarray, height: int, width: int
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "intrins": intrins.tolist(),
        "height": height,
        "width": width,
        "num_frames": len(w2c),
        "w2c": w2c.tolist(),
    }
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)
    logger.info(f"  Exported: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Export ViPE results to Dyn-HaMR canonical cameras.json",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("vipe_dir", type=Path, help="ViPE results directory (e.g. vipe_results/)")
    parser.add_argument("--sequence", "-s", type=str, default=None, help="Export a single sequence")
    parser.add_argument("--output", "-o", type=Path, default=None, help="Output directory (default: <vipe_dir>_dynhamr)")
    parser.add_argument("--frame-skip", type=int, default=1, metavar="N",
                        help="Frame stride used with run.py (e.g. 3). "
                             "Interpolates missing poses via SE3 log-space to produce full-frame output.")
    args = parser.parse_args()

    if not args.vipe_dir.exists():
        logger.error(f"Directory not found: {args.vipe_dir}")
        return 1

    names = discover_sequences(args.vipe_dir)
    if not names:
        logger.error(f"No sequences (pose/*.npz) found in {args.vipe_dir}")
        return 1

    if args.sequence:
        if args.sequence not in names:
            logger.error(f"Sequence '{args.sequence}' not found. Available: {names}")
            return 1
        names = [args.sequence]

    logger.info(f"Found {len(names)} sequence(s): {names}")

    output_dir = args.output or args.vipe_dir.parent / f"{args.vipe_dir.name}_dynhamr"

    passed = 0
    failed = 0
    for name in names:
        rgb_path = args.vipe_dir / "rgb" / f"{name}.mp4"
        result = validate_sequence(args.vipe_dir, name, rgb_path, args.frame_skip)
        if result is None:
            failed += 1
            continue

        w2c, intrins, height, width = result
        export_sequence(output_dir / name / "cameras.json", w2c, intrins, height, width)
        passed += 1

    logger.info(f"\nDone: {passed} passed, {failed} failed")
    if passed > 0:
        logger.info(f"Output: {output_dir}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
