# run.py parameter reference

`run.py` uses Hydra, override params with dot-path syntax. Always use `uv run` when executing Python scripts:
```
uv run python run.py key=value key.subkey=value
```

## Stream (input video)

| Param | Default | Description |
|---|---|---|
| `streams=raw_mp4_stream` | — | Use MP4 input (can also use `frame_dir_stream`) |
| `streams.base_path` | `??` | Path to MP4 file or directory of MP4s |
| `streams.frame_start` | `0` | First frame index |
| `streams.frame_end` | `1000` | Last frame index (-1 = all frames) |
| `streams.frame_skip` | `1` | Frame stride (3 = 10fps from 30fps) |
| `streams.cached` | `false` | Pre-buffer frames (use for malformed videos) |

## Pipeline

| Param | Default |
|---|---|
| `pipeline=default` | default pinhole pipeline |

## Pipeline init

| Param | Default | Options |
|---|---|---|
| `pipeline.init.camera_type` | `pinhole` | `pinhole`, `panorama`, `simple_divisional`, `mei` |
| `pipeline.init.intrinsics` | `geocalib` | `geocalib`, `gt` |
| `pipeline.init.instance.kf_gap_sec` | `2.0` | Seconds between SAM keyframes |
| `pipeline.init.instance.add_sky` | `true` | Add sky mask |

## Pipeline SLAM (key params)

| Param | Default | Description |
|---|---|---|
| `pipeline.slam.keyframe_depth` | `unidepth-l` | Monocular depth model for metric scale |
| `pipeline.slam.optimize_intrinsics` | `true` | Auto-optimize intrinsics |
| `pipeline.slam.warmup` | `8` | Warmup frames before keyframing |
| `pipeline.slam.keyframe_thresh` | `4.0` | Motion threshold for new keyframe |
| `pipeline.slam.buffer` | `1024` | Max frames in optimization window |
| `pipeline.slam.beta` | `0.3` | Weight for translation vs rotation in flow |
| `pipeline.slam.frontend_thresh` | `16.0` | Edge creation threshold (frontend) |
| `pipeline.slam.frontend_window` | `25` | Frontend optimization window size |
| `pipeline.slam.visualize` | `false` | Enable rerun visualization |

## Pipeline post-processing

| Param | Default | Options |
|---|---|---|
| `pipeline.post.depth_align_model` | `adaptive_unidepth-l_svda` | Set to `null` for pose-only output |

## Pipeline output

| Param | Default | Description |
|---|---|---|
| `pipeline.output.path` | `vipe_results/` | Output directory |
| `pipeline.output.save_artifacts` | `false` | Save poses, depth, masks, RGB as NPZ/MP4/ZIP |
| `pipeline.output.save_slam_map` | `false` | Save sparse SLAM map for COLMAP conversion |
| `pipeline.output.save_viz` | `true` | Render visualization MP4 videos |
| `pipeline.output.viz_downsample` | `2` | Downsample factor for viz videos |
| `pipeline.output.skip_exists` | `false` | Skip processing if output already exists |

## Common recipes

**Run full video at 10fps (from 30fps):**
```bash
uv run python run.py \
  streams.base_path=input/6.mp4 \
  streams.frame_skip=3 \
  pipeline.output.path=outputs/full \
  pipeline.output.save_artifacts=true
```

**Pose-only (no depth, faster):**
```bash
uv run python run.py \
  streams.base_path=input/6.mp4 \
  streams.frame_skip=3 \
  pipeline.post.depth_align_model=null \
  pipeline.output.path=outputs/pose_only \
  pipeline.output.save_artifacts=true
```

**Process only first 300 frames:**
```bash
uv run python run.py \
  streams.base_path=input/6.mp4 \
  streams.frame_start=0 \
  streams.frame_end=300 \
  pipeline.output.path=outputs/first300
```
