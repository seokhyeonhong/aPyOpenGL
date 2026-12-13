# AGENTS.md — aPyOpenGL Agent Guide

`aPyOpenGL` is a Python 3.7+ OpenGL 4.3 framework for 3D character animation, motion processing, and research visualization.

## Conventions
- **Coordinate System**: Right-handed, **Y-up**, meters (`FBX(..., scale=0.01)` and `BVH(..., scale=0.01)` convert cm assets to m).
- **Quaternions**: Scalar-first `(w, x, y, z)`.
- **Transforms Namespace**: `from aPyOpenGL import transforms as trf` — `n_*` modules operate on `numpy.ndarray`; `t_*` modules operate on `torch.Tensor`.
- **Target Python**: Maintain Python 3.7+ compatibility (use `from __future__ import annotations`, no walrus `:=`, no `X | Y` unions without future annotations).

## Public Entry Imports
```python
from aPyOpenGL import agl, transforms as trf
```
Key symbols exposed directly on `agl`:
- App & Lifecycle: `App`, `AppManager`, `OffscreenFBO`, `AGL_PATH`
- Rendering: `Render`, `Camera`, `Light`, `DirectionalLight`, `PointLight`, `Material`, `TextureType`, `Heightmap`
- Motion & Rigging: `FBX`, `BVH`, `Model`, `Motion`, `Pose`, `Skeleton`, `Joint`

## Critical Gotchas (Read Before Writing Code)
1. **Entry Point**: Launch windows with `agl.AppManager.start(app)` and headless renders with `agl.AppManager.render_offline(app, ...)`. There is no `AppManager.run()`.
2. **OpenGL Context Order**: `App.__init__()` creates the GL context. Construct `FBX(...).model()`, `Render.*`, `Heightmap(...)`, `Obj`, and `OffscreenFBO(...)` **inside `App.start()`** (or after `App()` is instantiated), never before `App()` exists.
3. **Hook Separation**:
   - `start()`: load models, build `Render.*` handles, configure UI/timeline (`self.set_total_frames(n)`).
   - `update()`: advance animation / call `self.model.set_pose(pose)` / update dynamic debug buffers (`update_debug(...)`).
   - `render()`: submit 3D meshes, primitives, and debug `lines`/`points` (called **once** per frame via Render Queue).
   - `render_text()`: draw `Render.text` / `Render.text_on_screen`.
   - `render_xray()`: immediate depth-cleared overlays (`Render.skeleton`, debug overlays).
4. **Render Queue & Transparency**: `Render` sorts `alpha < 1.0` items back-to-front automatically after opaque draws. Add `.no_shadow()` (or `.cast_shadow(False)`) on translucent ghost poses, bounding boxes, and markers so they do not pollute the shadow map.
5. **Offline Multi-Shot Cleanup**: When calling `AppManager.render_offline(...)` multiple times in one script, pass `cleanup=False` on earlier calls and `cleanup=True` on the final call.
6. **Transparent Background PNGs**: `transparent_bg=True` clears only empty sky pixels to `alpha = 0`; it does not auto-hide the floor. Call `self.grid.visible(False)` and `self.axis.visible(False)` for cutout figures.
7. **Pre-existing `.pkl` Cache**: Keep `save=False` in automated tests or stage `.fbx` files in `tempfile.TemporaryDirectory()` so `aPyOpenGL/agl/data/` is never modified.

## Quick Task-to-API Map
| Goal | Primary API |
| --- | --- |
| Motion viewer + Timeline window | `agl.App`, `app.set_total_frames(n)`, key `T` (`show_timeline=True`) |
| Trajectories / vectors / point clouds | `agl.Render.line_strip`, `Render.lines(..., ends=...)`, `Render.points`, `.update_debug(...)` |
| Selective wireframe / solid overlay | `.wireframe(True)`, `.wireframe_overlay(True, color=..., alpha=...)` |
| Many markers (>100) | `.instance_num(N).position(pos_Nx3)` (SSBO-backed, no 100-item limit) |
| Moving-character directional shadows | `app.lights[0]` (`follow_camera=True`, `snap_to_texels=True`, `.set_shadow_extent(L)`) |
| 4K / transparent-background figure | `app.save_highres_image(path, width=3840, height=2160, samples=4, transparent_bg=True)` |
| Headless deterministic MP4 / PNG seq | `agl.AppManager.render_offline(app, out_path, num_frames, width=1920, height=1080, ...)` |
| Reproducible camera angle | `app.camera.get_state()`, `set_state(d)`, `save(path)`, `load(path)` |

## More Documentation
- Complete external API signatures & copy-paste recipes: [`docs/API_REFERENCE.md`](docs/API_REFERENCE.md)
- Working example scripts & hotkeys: [`examples/README.md`](examples/README.md)
- Agent workflow skill: [`.agents/skills/apyopengl/SKILL.md`](.agents/skills/apyopengl/SKILL.md)
