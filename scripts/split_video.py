#!/usr/bin/env python3
"""Split a video into k equal-duration parts."""

import argparse
import json
import os
import subprocess
import sys


def get_duration(video: str) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", video],
        capture_output=True, text=True, check=True,
    )
    return float(json.loads(result.stdout)["format"]["duration"])


def main():
    parser = argparse.ArgumentParser(description="Split a video into k equal parts")
    parser.add_argument("video", help="Input video file")
    parser.add_argument("k", type=int, help="Number of parts to split into")
    parser.add_argument("--output-dir", "-o", default=None, help="Output directory")
    # Ignore ffmpeg codec copy warnings (e.g., when cutting non-keyframe points)
    parser.add_argument("--reencode", action="store_true", help="Re-encode instead of stream copy (slower but frame-accurate)")
    args = parser.parse_args()

    if not os.path.isfile(args.video):
        print(f"Error: file not found: {args.video}", file=sys.stderr)
        sys.exit(1)

    duration = get_duration(args.video)
    part_dur = duration / args.k

    base, ext = os.path.splitext(os.path.basename(args.video))
    out_dir = args.output_dir or os.path.dirname(args.video) or "."

    for i in range(args.k):
        start = i * part_dur
        out = os.path.join(out_dir, f"{base}_part{i+1}{ext}")
        cmd = [
            "ffmpeg", "-y",
            "-ss", str(start),
            "-i", args.video,
            "-t", str(part_dur),
        ]
        if args.reencode:
            cmd.extend(["-c:v", "libx264", "-preset", "fast", "-crf", "23"])
        else:
            cmd.extend(["-c", "copy"])
        cmd.append(out)
        subprocess.run(cmd, check=True, stderr=subprocess.DEVNULL)
        print(f"  {out}  ({start:.1f}s – {start + part_dur:.1f}s)")

    print(f"Split into {args.k} parts of ~{part_dur:.1f}s each.")


if __name__ == "__main__":
    main()
