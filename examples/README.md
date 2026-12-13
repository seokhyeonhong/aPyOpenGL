# Examples

Run any example from the repository root:
```bash
python examples/<script_to_run>.py
```

## Overview

| Script | Description |
| --- | --- |
| [`01_app.py`](01_app.py) | Primitives, PBR/normal/displacement textures, skybox cubemap, on-screen text, and instancing |
| [`02_animapp.py`](02_animapp.py) | Basic frame-driven sphere animation loop |
| [`03_obj.py`](03_obj.py) | Loading and rendering `.obj` meshes (`agl.Render.obj`) |
| [`04_bvh.py`](04_bvh.py) | Loading `.bvh` motion data and skeleton rendering |
| [`05_bvh_with_fbx.py`](05_bvh_with_fbx.py) | Driving a skinned FBX character with a BVH motion via joint mapping |
| [`06_fbx_model.py`](06_fbx_model.py) | Loading and displaying an FBX character model |
| [`07_fbx_motion.py`](07_fbx_motion.py) | Playing FBX motion clips on an FBX character with X-ray skeleton toggle |
| [`10_bvh_export.py`](10_bvh_export.py) | Exporting motion sequences back to `.bvh` |
| [`11_debug_and_wireframe.py`](11_debug_and_wireframe.py) | Batched lines/trajectories/point clouds, per-object wireframe & overlay, transparent ghost sorting, and SSBO instancing |
| [`12_offline_render.py`](12_offline_render.py) | Headless MSAA MP4 video, 4K transparent-background (RGBA) PNG, camera JSON state save/load, and orbiting sequence |
| [`13_timeline_and_shadow.py`](13_timeline_and_shadow.py) | Floating Timeline window (`T`) with camera-following, texel-snapped directional shadows |
| [`99_heightmap.py`](99_heightmap.py) | Loading and rendering terrain heightmaps |

*(Note: `07_kinpose.py`, `08_kindisp.py`, and `09_sensors.py` are commented-out WIP templates for `kin`.)*

---

## Recent Feature Examples

### [`11_debug_and_wireframe.py`](11_debug_and_wireframe.py)
Demonstrates batched research visualization primitives and selective wireframe rendering in a single `app.render()` pass:
- `1`: Toggle velocity vectors (`Render.lines`) & 60-frame trajectories (`Render.line_strip`)
- `2`: Toggle 4,000-point colored point cloud (`Render.points`)
- `3`: Cycle terrain rendering mode (`Solid` → `Wireframe` → `Wireframe Overlay`)
- `4`: Toggle wireframe overlay on the skinned character (`RenderOptionsVec.wireframe_overlay`)
- Also showcases transparent ghost sorting (`.alpha(0.45).no_shadow()`) and 300-marker SSBO instancing.

### [`12_offline_render.py`](12_offline_render.py)
Runs completely headlessly (`show_window=False`) using `OffscreenFBO` (`4x` MSAA) and `AppManager.render_offline`:
```bash
python examples/12_offline_render.py --out-dir capture/offline_demo --frames 60 --width 1920 --height 1080 --samples 4
```
Outputs inside `--out-dir` (default `1920x1080`, `crf=16` H.264):
1. `camera_state.json`: Saved camera parameters (`camera.save` / `camera.load`)
2. `capoeira.mp4`: 1080p MSAA MP4 video
3. `figure_4k_rgba.png`: Single-frame `3840x2160` transparent-background (RGBA) PNG figure
4. `orbit_seq/frame_0000.png..frame_0007.png`: Orbiting-camera RGBA PNG sequence using `on_frame`

### [`13_timeline_and_shadow.py`](13_timeline_and_shadow.py)
Opens with the floating **Timeline** window (`T` to toggle, `Space` to play/pause) while the character walks `x = 0 -> 30m`:
- `T`: Toggle Timeline window (frame scrubber, speed `0.1x ~ 4.0x`, `In`/`Out` loop bounds, `Record Range` MP4)
- `1`: Toggle `lights[0].set_follow_camera(...)` (camera-following vs fixed origin shadow frustum)
- `2`: Toggle `lights[0].set_snap_to_texels(...)` (world-space texel snapping ON/OFF)
- `3`: Toggle `lights[0].set_shadow_extent(...)` (`L = 6.0` vs `20.0`)
- `4`: Print `camera.get_state()` JSON dict to console
