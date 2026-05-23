#!/usr/bin/env python3
"""Export ViPE results to Dyn-HaMR's canonical cameras.json format.

Matches the spec in docs/CAMERA_OUTPUT_REQUIREMENTS.md — a single file per sequence:

    cameras.json
      ├── num_frames  scalar     total frame count
      ├── w2c         [N, 4, 4]  world-to-camera matrices
      ├── intrins     [4]        [fx, fy, cx, cy] in pixels
      ├── height      scalar     image height (pixels)
      └── width       scalar     image width (pixels)
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("export_vipe")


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


def get_video_shape(rgb_path: Path) -> tuple[int, int, int]:
    import imageio

    reader = imageio.get_reader(str(rgb_path), "ffmpeg")
    try:
        frame = reader.get_data(0)
        h, w = frame.shape[:2]
    finally:
        reader.close()
    return h, w


def validate_sequence(
    vipe_dir: Path, name: str, rgb_path: Path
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
        height, width = get_video_shape(rgb_path)
    except Exception as e:
        logger.error(f"  Load failed: {e}")
        return None

    N = c2w.shape[0]
    if N != intrinsics_per_frame.shape[0]:
        logger.error(f"  Frame count mismatch: pose={N}, intrinsics={intrinsics_per_frame.shape[0]}")
        return None

    for i in range(N):
        _check_orthonormal(c2w[i, :3, :3], i)

    w2c = c2w_to_w2c(c2w)

    if intrinsics_per_frame.shape[1] > 4:
        logger.warning(f"  Truncating intrinsics from {intrinsics_per_frame.shape[1]} to 4 columns")
        intrinsics_per_frame = intrinsics_per_frame[:, :4]

    intrins = intrinsics_per_frame[0].copy()
    if not np.allclose(intrinsics_per_frame, intrins, rtol=1e-4):
        logger.warning("  Per-frame intrinsics vary — using first frame")

    fx, fy, cx, cy = intrins
    logger.info(f"  {N} frames, {width}x{height}")
    logger.info(f"  intrins: fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}")
    logger.info(f"  -> PASSED")
    return w2c, intrins, height, width


def export_sequence(
    output_path: Path, w2c: np.ndarray, intrins: np.ndarray, height: int, width: int
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "num_frames": len(w2c),
        "intrins": intrins.tolist(),
        "height": height,
        "width": width,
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
        result = validate_sequence(args.vipe_dir, name, rgb_path)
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
