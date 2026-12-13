# aPyOpenGL External API Reference

Public API cheatsheet and recipes for `from aPyOpenGL import agl, transforms as trf`.

---

## 1. `agl.App` & `agl.AppManager`

### `agl.App(camera=None, lights=None, fps=30, show_window=True)`
Subclass `agl.App` and override `start()`, `update()`, `render()`, `render_text()`, `render_xray()`, and `key_callback(...)`. Call `super().*()` inside overrides unless intentionally replacing base behavior (e.g. hiding `grid`/`axis` by disabling visibility rather than skipping `super().start()`).

- **Playback & Timeline Methods**:
  - `set_total_frames(total_frames)` — Set frame slider upper bound (`0..N-1`) and default loop Out bound.
  - `set_frame(frame_idx)` — Jump to frame index and sync playback clocks.
  - `set_playback_speed(speed)` — Speed multiplier clamped to `[0.05, 8.0]`.
  - `set_loop_range(start, end, enabled=True)` — Set `[start, end]` loop bounds.
  - `toggle_play()`, `move_frame(offset)`, `toggle_timeline()` (`T` key).
  - `record_range(start_frame, end_frame, video_path=None)` — Deterministically record inclusive `[start_frame, end_frame]` to MP4 and auto-stop.
  - Key state fields: `self.frame`, `self.fps`, `self.playing`, `self.show_timeline`, `self.render_ui`, `self.width`, `self.height`, `self.camera`, `self.lights`, `self.grid`, `self.axis`, `self.ui`.
- **Capture Methods**:
  - `capture_screen() -> np.ndarray` — Current viewport RGB `(H, W, 3)` uint8.
  - `save_image(image, image_path=None) -> str` — Saves RGB or RGBA PNG; default path uses millisecond timestamp.
  - `render_to_image(width=None, height=None, samples=4, transparent_bg=False, include_text=False, include_xray=True) -> np.ndarray` — Offscreen MSAA render (`RGBA` if `transparent_bg=True`, else `RGB`).
  - `save_highres_image(path=None, width=None, height=None, samples=4, transparent_bg=False, include_text=False, include_xray=True) -> str`
  - `start_video(video_path=None) -> str`, `save_video() -> str`, `stop_video() -> str` — Streaming H.264 MP4 recording (`crf=16`).

### `agl.AppManager`
- `AppManager.start(app: App)` — Runs the interactive GLFW/ImGui loop until window closes.
- `AppManager.render_offline(app, output_path, num_frames, width=None, height=None, fps=None, samples=4, start_frame=0, frame_step=1, transparent_bg=False, include_text=False, include_xray=True, crf=16, preset="fast", progress=True, on_frame=None, cleanup=True) -> str`
  - `.mp4` / `.mov` / `.mkv` / `.avi` → streams H.264 video (`RGB`).
  - `num_frames == 1` + `.png` (no `{`) → saves single `RGB` or `RGBA` PNG.
  - Pattern with `{}` (e.g. `"out/f_{:04d}.png"`) or folder path → saves per-frame PNG sequence (`frame_{k:04d}.png`).
  - `on_frame(app, frame_idx)` runs after `app.update()` before rendering each frame.
  - Set `cleanup=False` when chaining multiple `render_offline` calls on one `App`, and `cleanup=True` on the last one.

---

## 2. `agl.Render`, `RenderOptions` & `RenderOptionsVec`

### Static Factories (`agl.Render.*`)
- **Primitives & Assets** (`render_mode` is `"pbr"` or `"phong"`):
  - `cube(render_mode="pbr")`, `sphere(radius=0.5, stacks=16, sectors=16, render_mode="pbr")`, `cone(radius=0.5, height=1, sectors=16, render_mode="pbr")`, `plane(width=1.0, height=1.0, render_mode="pbr")`, `cylinder(radius=0.5, height=1, sectors=16, render_mode="pbr")`, `arrow(render_mode="pbr")`, `pyramid(radius=0.5, height=1.0, sectors=4, render_mode="pbr")`
  - `heightmap(heightmap, render_mode="pbr")`, `obj(filename, render_mode="pbr", scale=0.01)` (VAO cached), `mesh(mesh, render_mode="pbr")`
  - `model(model, render_mode="pbr") -> RenderOptionsVec`, `skeleton(pose, render_mode="pbr") -> RenderOptions`, `axis(render_mode="pbr") -> RenderOptionsVec`
  - `text(t="", color=glm.vec3(0), line_space=1.0)`, `text_on_screen(t="", color=glm.vec3(0), line_space=1.0)`, `cubemap(dirname)`
- **Batched Debug Primitives** (`SceneUBO`-bound dynamic VBO, works in both queued `render()` and immediate `render_xray()`):
  - `lines(points, colors=None, line_width=1.0, ends=None) -> RenderOptions` — `points` shape `(2M, 3)` or `points=(M, 3)` + `ends=(M, 3)`. `colors`: `None`, `(r,g,b)`, `(r,g,b,a)`, `(2M, 3|4)` per-vertex, or `(M, 3|4)` per-segment.
  - `line_strip(points, colors=None, line_width=1.0, closed=False) -> RenderOptions` — `points` shape `(N, 3)`.
  - `points(points, colors=None, point_size=5.0, round_points=True) -> RenderOptions` — Circular antialiased splats when `round_points=True`.
- **Global Render Helpers**: `set_polygon_mode(mode)`, `set_target_fbo(fbo_id)`, `sky_color()`, `clear()`.

### Chaining Methods (`RenderOptions` / `RenderOptionsVec`)
All setters return `self` for chaining, ending with `.draw()`:
- **Transforms & Instancing**: `.position(p)`, `.orientation(R_mat3)`, `.transform(p, R)`, `.scale(s)`, `.instance_num(n)` (also accepts `(N, 3)`/`(N, 3, 3)` arrays).
- **Appearance & Shadows**: `.albedo(color, material_id=0)`, `.alpha(a, material_id=None)`, `.metallic(m)`, `.roughness(r)`, `.texture(path, texture_type=TextureType.eALBEDO)`, `.color_mode(bool)`, `.floor(is_floor, line_width=1.0, line_interval=1.0, line_color=glm.vec3(0.0))`, `.background(intensity)`, `.visible(bool)`, `.switch_visible()`, `.shadow()`, `.no_shadow()`, `.cast_shadow(enabled=True)`.
- **Wireframe**:
  - `.wireframe(enabled=True, line_width=1.0)`, `.switch_wireframe()`
  - `.wireframe_overlay(enabled=True, color=None, alpha=1.0, line_width=1.0)`, `.switch_wireframe_overlay()`
- **Debug & Model Updates**:
  - `.line_width(w)`, `.point_size(s)`, `.round_points(enabled=True)`, `.update_debug(points, colors=None, ends=None)`
  - `.update_model(model: Model)` (`RenderOptionsVec` — syncs skinned bone transforms)
  - `.update_skeleton(model: Model)` (`RenderOptions` / `RenderOptionsVec` for `Render.skeleton`)
- **Text**: `.text(str_val, line_space=1.0)`, `.text_color(color)`.

---

## 3. `agl.Camera`, `agl.DirectionalLight`, `agl.PointLight` & `agl.OffscreenFBO`

### `agl.Camera(position=None, orientation=None, focus_position=None, fov_y=glm.radians(45), is_perspective=True, ortho_zoom=100.0, z_near=0.1, z_far=1000.0, zoom_factor=1.0)`
- Properties: `position`, `focus_position`
- Methods: `set_position(pos)`, `set_focus_position(pos)`, `set_up(up)`, `switch_projection()`, `set_ortho_zoom(val)`, `update()`, `get_view_matrix()`, `get_projection_matrix(w, h)`
- Reproducibility: `get_state() -> dict`, `set_state(state) -> self`, `save(filepath) -> str`, `load(filepath) -> dict`

### `agl.DirectionalLight(direction=None, focus_position=None, color=None, intensity=1.0, L=20.0, z_near=0.1, z_far=50.0, follow_camera=None, snap_to_texels=True)`
Default `app.lights[0]` has `follow_camera=True` (tracks `camera.focus_position`) and `snap_to_texels=True`.
- Properties: `position`, `focus_position`, `color`, `intensity`, `follow_camera`, `snap_to_texels`, `L`, `z_near`, `z_far`
- Methods: `set_follow_camera(bool)`, `set_snap_to_texels(bool)`, `set_focus_position(pos)` (also sets `follow_camera=False`), `update_focus(pos)`, `set_shadow_extent(L, z_near=None, z_far=None)`

### `agl.PointLight(position=None, focus_position=None, color=None, intensity=1.0, attenuation=None, L=5.0, z_near=1.0, z_far=40.0)`

### `agl.OffscreenFBO(width, height, samples=4)`
Context manager supported (`with agl.OffscreenFBO(w, h, samples=4) as fbo: ...`).
- Methods: `resize(w, h, samples=None)`, `bind()`, `unbind()`, `read_pixels(rgba=False, unpremultiply=True) -> np.ndarray`, `clear()`.

---

## 4. Motion, Model, Heightmap & Transforms

- **`agl.FBX(filename, scale=0.01, save=True, use_cache=True)`**:
  - `.model() -> Model`, `.motions() -> list[Motion]`, `.skeleton() -> Skeleton`, `.fps()`.
  - When cached `.pkl` files exist in `aPyOpenGL-pkl/`, `use_cache=True` bypasses FBX SDK initialization.
- **`agl.BVH(filename, target_fps=None, scale=0.01)`**:
  - `.motion() -> Motion` (`target_fps=None` uses native `Frame Time` FPS `self.source_fps`; specifying `target_fps` resamples), `.model() -> Model`.
- **`agl.Model(meshes=None, skeleton=None, joint_map=None)`**: `.set_pose(pose)`, `.set_identity_joint_map()`, `.set_joint_map(dict)`, `.skeleton`, `.meshes`.
- **`agl.Motion(poses, fps=30.0, name="default")`**: `.poses`, `.num_frames`, `.fps`, `.skeleton`, `.name`.
- **`agl.Pose(skeleton, local_quats=None, root_pos=None)`**: `.local_quats`, `.root_pos`, `.global_xforms` `(J, 4, 4)`, `.skeleton_xforms`, `.skeleton`.
- **`agl.Heightmap(data, h_scale=INCH_TO_METER, v_scale=INCH_TO_METER, offset=None)`** / `Heightmap.load_from_file(path)`: `.sample(x, z)`, `Heightmap.sample_height(...)`.
- **`transforms`** (`from aPyOpenGL import transforms as trf`):
  - `n_quat` / `t_quat`, `n_euler` / `t_euler`, `n_rotmat` / `t_rotmat`, `n_aaxis` / `t_aaxis`, `n_ortho6d` / `t_ortho6d`, `n_xform` / `t_xform`.

---

## 5. Minimal Recipes (Copy-Paste Ready)

### Recipe 1: Interactive FBX Motion Viewer with Timeline
```python
import os
from aPyOpenGL import agl

class ViewerApp(agl.App):
    def start(self):
        super().start()
        data = os.path.join(agl.AGL_PATH, "data")
        self.model = agl.FBX(os.path.join(data, "fbx/model/ybot.fbx"), scale=0.01, save=False).model()
        self.motion = agl.FBX(os.path.join(data, "fbx/motion/ybot_walking.fbx"), scale=0.01, save=False).motions()[0]
        self.fps = self.motion.fps
        self.set_total_frames(self.motion.num_frames)
        self.show_timeline = True  # T to toggle
        self.model_opt = agl.Render.model(self.model)

    def update(self):
        super().update()
        self.model.set_pose(self.motion.poses[self.frame % self.motion.num_frames])

    def render(self):
        super().render()
        self.model_opt.update_model(self.model).draw()

agl.AppManager.start(ViewerApp())
```

### Recipe 2: Multi-Character / Translucent Ghost Comparison
```python
# Inside start():
self.gt_opt = agl.Render.model(self.gt_model).albedo([0.2, 0.7, 0.9])
self.pred_opt = agl.Render.model(self.pred_model).albedo([0.95, 0.45, 0.2]).alpha(0.45).no_shadow()

# Inside render(): Render Queue draws opaque gt_opt first, then back-to-front sorted pred_opt
self.gt_opt.update_model(self.gt_model).draw()
self.pred_opt.update_model(self.pred_model).draw()
```

### Recipe 3: Batched Trajectories, Vectors, Point Cloud & Wireframe Overlay
```python
# Inside start():
self.traj_opt = agl.Render.line_strip(pts_Nx3, colors=rgba_Nx4, line_width=2.0)
self.vel_opt = agl.Render.lines(starts_Mx3, colors=rgb_Mx3, line_width=1.5, ends=ends_Mx3)
self.cloud_opt = agl.Render.points(pts_Kx3, colors=rgba_Kx4, point_size=4.5, round_points=True)
self.terrain_opt = agl.Render.heightmap(hmap).albedo([0.35, 0.65, 0.45]).wireframe_overlay(True, alpha=0.7)

# Inside update(): update dynamic line buffers without recreating RenderOptions
self.vel_opt.update_debug(starts_Mx3, colors=rgb_Mx3, ends=ends_Mx3)

# Inside render():
self.terrain_opt.draw()
self.traj_opt.draw()
self.vel_opt.draw()
self.cloud_opt.draw()
```

### Recipe 4: Headless Offline 1080p MP4 & 4K Transparent RGBA Figure
```python
app = MyMotionApp(show_window=False)
agl.AppManager.render_offline(
    app, "out/demo.mp4", num_frames=120, width=1920, height=1080, fps=30, samples=4, cleanup=False
)

# Cutout 4K RGBA figure (hide floor & axis)
app.grid.visible(False)
app.axis.visible(False)
agl.AppManager.render_offline(
    app, "out/fig_4k.png", num_frames=1, width=3840, height=2160, samples=4,
    start_frame=30, transparent_bg=True, cleanup=True
)
```

### Recipe 5: Reproducible Camera State & Moving Shadow Setup
```python
# Save/load viewpoint JSON for matching Baseline vs Ours figures
app.camera.save("views/hero_cam.json")
app.camera.load("views/hero_cam.json")

# Adjust moving shadow frustum tightness (defaults: follow_camera=True, snap_to_texels=True, L=20.0)
app.lights[0].set_shadow_extent(8.0)
```
