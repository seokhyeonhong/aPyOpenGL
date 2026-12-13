---
name: apyopengl
description: >-
  Guide and API reference for writing 3D character animation viewers, motion debugging visualizations,
  4K transparent-background figures, and headless offline MP4 renders using the aPyOpenGL framework.
  Use whenever a task imports or modifies aPyOpenGL scripts, visualizes FBX/BVH motions, or renders research results with agl.
---

# aPyOpenGL Agent Workflow Skill

Use this skill when building or modifying scripts that use `from aPyOpenGL import agl, transforms as trf`.

## Quick Decision Tree

1. **Interactive viewer / UI inspection**:
   - Subclass `agl.App(show_window=True)` and launch with `agl.AppManager.start(app)`.
   - Call `self.set_total_frames(n)` (and optionally `self.show_timeline = True`) in `start()` to connect the floating **Timeline** window (`T` key).
2. **Headless figure or batch video**:
   - Subclass `agl.App(show_window=False)` and run `agl.AppManager.render_offline(app, output_path, num_frames, width=1920, height=1080, samples=4, ...)`.
   - For transparent-background (RGBA) cutouts, hide `self.grid.visible(False)` and `self.axis.visible(False)` and pass `transparent_bg=True`.
   - Chain multiple shots by passing `cleanup=False` on earlier calls and `cleanup=True` on the last call.
3. **Trajectories, vector fields, point clouds, ghosts, or wireframes**:
   - Use `agl.Render.line_strip`, `Render.lines(..., ends=...)`, `Render.points`, `.update_debug(...)` instead of spawning many spheres/cylinders.
   - Use `.alpha(a).no_shadow()` for translucent ghost poses (automatically sorted back-to-front by Render Queue).
   - Use `.wireframe(True)` or `.wireframe_overlay(True, color=..., alpha=...)` for per-object mesh edges.

## Essential Rules

- **OpenGL context order**: Never call `agl.FBX(...).model()`, `agl.Render.*`, `agl.Heightmap(...)`, or `agl.OffscreenFBO(...)` before `agl.App(...)` initializes the OpenGL context. Put GPU asset creation in `App.start()`.
- **Conventions**: Right-handed **Y-up**, meters (`scale=0.01` for cm FBX/BVH), scalar-first `(w, x, y, z)` quaternions, Python 3.7+ compatible syntax.
- **No data pollution**: Use `save=False` on `agl.FBX(...)` or stage assets inside `tempfile.TemporaryDirectory()` during automated tests.

## Detailed References

- Full public API signatures & 5 minimal copy-paste recipes: [`docs/API_REFERENCE.md`](../../../docs/API_REFERENCE.md)
- Root agent overview & gotchas: [`AGENTS.md`](../../../AGENTS.md)
- Runnable examples (`01_app.py` – `13_timeline_and_shadow.py`): [`examples/README.md`](../../../examples/README.md)

## Verification

Before finishing any new `aPyOpenGL` visualization script, verify it headlessly:
1. Run an offscreen pass (`show_window=False`) via `AppManager.render_offline(..., num_frames=3, width=640, height=360, cleanup=True)` into a temporary directory, or render 1 frame and assert `OpenGL.GL.glGetError() == OpenGL.GL.GL_NO_ERROR`.
2. Confirm output files exist with expected dimensions (RGB `(H, W, 3)` or RGBA `(H, W, 4)` when `transparent_bg=True`) and zero files were left inside `aPyOpenGL/agl/data/`.
