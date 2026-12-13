import os
import glfw
import glm
import numpy as np

from aPyOpenGL import agl


TRAJ_JOINTS = [
    (5, np.array([1.0, 0.85, 0.2], dtype=np.float32)),   # Head
    (10, np.array([0.2, 0.9, 1.0], dtype=np.float32)),   # LeftHand
    (34, np.array([1.0, 0.35, 0.6], dtype=np.float32)),  # RightHand
    (57, np.array([0.35, 1.0, 0.45], dtype=np.float32)), # LeftFoot
    (62, np.array([0.95, 0.55, 0.15], dtype=np.float32)),# RightFoot
]


class DebugAndWireframeApp(agl.App):
    def __init__(self, show_window=True):
        self.show_debug_lines = True
        self.show_point_cloud = True
        self.terrain_mode = 2  # 0: Solid, 1: Wireframe, 2: Wireframe Overlay
        self.char_overlay = False
        super().__init__(show_window=show_window)
        self.camera.set_position(glm.vec3(0.4, 2.5, 5.2))
        self.camera.set_focus_position(glm.vec3(0.2, 0.85, -0.3))
        self.camera.update()

    def start(self):
        super().start()
        data_dir = os.path.join(agl.AGL_PATH, "data")
        model_path = os.path.join(data_dir, "fbx", "model", "ybot.fbx")
        motion_path = os.path.join(data_dir, "fbx", "motion", "ybot_capoeira.fbx")
        hmap_path = os.path.join(data_dir, "txt", "heightmap.txt")

        self.model = agl.FBX(model_path, scale=0.01, save=False).model()
        self.ghost_model = agl.FBX(model_path, scale=0.01, save=False).model()
        self.motion = agl.FBX(motion_path, scale=0.01, save=False).motions()[0]
        self.fps = self.motion.fps
        self.total_frames = self.motion.num_frames
        self.set_total_frames(self.total_frames)

        # Precompute joint world positions across the clip
        self.joint_positions = np.stack(
            [p.global_xforms[:, :3, 3] for p in self.motion.poses], axis=0
        ).astype(np.float32)

        self.model_opt = agl.Render.model(self.model)
        self.ghost_opt = (
            agl.Render.model(self.ghost_model)
            .albedo([0.95, 0.5, 0.25])
            .alpha(0.45)
            .no_shadow()
        )

        # Per-object wireframe & wireframe overlay examples
        h_raw = np.loadtxt(hmap_path, dtype=np.float32)
        hmap = agl.Heightmap(np.ascontiguousarray(h_raw[::6, ::6]))
        self.terrain_opt = (
            agl.Render.heightmap(hmap)
            .position([-2.2, 0.0, -1.2])
            .scale([1.1, 0.25, 1.1])
            .albedo([0.32, 0.62, 0.45])
            .wireframe_overlay(True, color=[0.04, 0.08, 0.12], alpha=0.75)
        )
        self.bbox_opt = (
            agl.Render.cube()
            .scale([0.9, 1.8, 0.9])
            .albedo([0.1, 0.95, 1.0])
            .color_mode(True)
            .wireframe(True, line_width=1.8)
            .no_shadow()
        )

        # Batched point cloud & SSBO instanced floor markers (>100 instances)
        rng = np.random.RandomState(7)
        theta = rng.uniform(0.0, 2.0 * np.pi, size=4000).astype(np.float32)
        rad = (1.35 + 0.75 * rng.rand(4000)).astype(np.float32)
        height = (0.15 + 1.45 * rng.rand(4000)).astype(np.float32)
        cloud_pts = np.column_stack((1.3 + rad * np.cos(theta), height, -0.3 + rad * np.sin(theta)))
        t_norm = np.clip((height - 0.15) / 1.45, 0.0, 1.0)
        cloud_cols = np.column_stack((0.25 + 0.75 * t_norm, 0.65 - 0.25 * t_norm, 0.95 - 0.65 * t_norm, np.full_like(t_norm, 0.85)))
        self.cloud_opt = agl.Render.points(cloud_pts, colors=cloud_cols, point_size=4.5, round_points=True)

        marker_pos = np.column_stack((np.cos(np.linspace(0, 2 * np.pi, 300)) * 2.4, np.full(300, 0.03), np.sin(np.linspace(0, 2 * np.pi, 300)) * 2.4)).astype(np.float32)
        self.markers_opt = agl.Render.sphere(0.025, stacks=6, sectors=8).instance_num(300).position(marker_pos).albedo([0.9, 0.8, 0.2]).no_shadow()

        # Reusable batched trajectory strips & velocity lines
        self.traj_opts = [agl.Render.line_strip(np.zeros((2, 3), dtype=np.float32), line_width=2.0) for _ in TRAJ_JOINTS]
        self.vel_opt = agl.Render.lines(np.zeros((0, 3), dtype=np.float32), line_width=2.0)

        self.ui.add_menu("Demo")
        self.ui.add_menu_item("Demo", "Lines / Trajectories", lambda: setattr(self, "show_debug_lines", not self.show_debug_lines), key=glfw.KEY_1)
        self.ui.add_menu_item("Demo", "Point Cloud", lambda: setattr(self, "show_point_cloud", not self.show_point_cloud), key=glfw.KEY_2)
        self.ui.add_menu_item("Demo", "Cycle Terrain Wireframe", self._cycle_terrain_mode, key=glfw.KEY_3)
        self.ui.add_menu_item("Demo", "Character Wireframe Overlay", self._toggle_char_overlay, key=glfw.KEY_4)

    def _cycle_terrain_mode(self):
        self.terrain_mode = (self.terrain_mode + 1) % 3
        if self.terrain_mode == 0:
            self.terrain_opt.wireframe(False).wireframe_overlay(False)
        elif self.terrain_mode == 1:
            self.terrain_opt.wireframe(True).wireframe_overlay(False)
        else:
            self.terrain_opt.wireframe(False).wireframe_overlay(True, color=[0.04, 0.08, 0.12], alpha=0.75)

    def _toggle_char_overlay(self):
        self.char_overlay = not self.char_overlay
        self.model_opt.wireframe_overlay(self.char_overlay, color=[0.95, 0.95, 1.0], alpha=0.28)

    def update(self):
        super().update()
        idx = self.frame % self.total_frames
        pose = self.motion.poses[idx]
        self.model.set_pose(pose)

        # Translucent ghost pose offset by 15 frames ahead
        ghost_idx = (idx + 15) % self.total_frames
        gp = self.motion.poses[ghost_idx]
        shifted_ghost = agl.Pose(gp._skeleton, local_quats=gp.local_quats, root_pos=gp.root_pos + np.array([0.9, 0.0, -0.3], dtype=np.float32))
        self.ghost_model.set_pose(shifted_ghost)

        curr_pts = self.joint_positions[idx]
        prev_pts = self.joint_positions[(idx - 1) % self.total_frames]
        root = curr_pts[0]
        self.bbox_opt.position([float(root[0]), float(root[1]), float(root[2])])

        vel = (curr_pts - prev_pts) * float(self.fps)
        speed = np.linalg.norm(vel, axis=1)
        s_norm = np.clip(speed / max(float(speed.max()), 1e-3), 0.0, 1.0)
        v_cols = np.column_stack((s_norm, 1.0 - 0.65 * s_norm, 0.2 * (1.0 - s_norm), np.full_like(s_norm, 0.9))).astype(np.float32)
        self.vel_opt.update_debug(curr_pts, colors=v_cols, ends=curr_pts + vel * 0.22)

        hist_len = min(60, self.total_frames)
        indices = [(idx - (hist_len - 1 - k)) % self.total_frames for k in range(hist_len)]
        alphas = np.linspace(0.15, 0.95, hist_len, dtype=np.float32)
        for strip_opt, (jidx, base_rgb) in zip(self.traj_opts, TRAJ_JOINTS):
            pts = self.joint_positions[indices, jidx, :]
            cols = np.empty((hist_len, 4), dtype=np.float32)
            cols[:, :3] = base_rgb[None, :] * (0.45 + 0.55 * alphas[:, None])
            cols[:, 3] = alphas
            strip_opt.update_debug(pts, colors=cols)

    def render(self):
        super().render()
        self.model_opt.update_model(self.model).draw()
        self.ghost_opt.update_model(self.ghost_model).draw()
        self.terrain_opt.draw()
        self.bbox_opt.draw()
        self.markers_opt.draw()
        if self.show_debug_lines:
            self.vel_opt.draw()
            for opt in self.traj_opts:
                opt.draw()
        if self.show_point_cloud:
            self.cloud_opt.draw()


if __name__ == "__main__":
    agl.AppManager.start(DebugAndWireframeApp())
