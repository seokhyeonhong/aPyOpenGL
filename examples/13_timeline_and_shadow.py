import os
import glfw
import glm
import numpy as np

from aPyOpenGL import agl


class TimelineAndShadowApp(agl.App):
    def __init__(self, show_window=True):
        self.follow_cam_shadow = True
        self.snap_shadow_texels = True
        self.tight_shadow = False
        super().__init__(show_window=show_window)

    def start(self):
        super().start()
        data_dir = os.path.join(agl.AGL_PATH, "data")
        model_path = os.path.join(data_dir, "fbx", "model", "ybot.fbx")
        motion_path = os.path.join(data_dir, "fbx", "motion", "ybot_walking.fbx")

        self.model = agl.FBX(model_path, scale=0.01, save=False).model()
        self.motion = agl.FBX(motion_path, scale=0.01, save=False).motions()[0]
        self.fps = self.motion.fps
        self.set_total_frames(self.motion.num_frames)
        self.set_loop_range(0, self.motion.num_frames - 1, enabled=True)
        self.show_timeline = True

        self.model_opt = agl.Render.model(self.model)

        self.ui.add_menu("Shadow / Camera")
        self.ui.add_menu_item("Shadow / Camera", "Follow Camera Shadow", self._toggle_follow, key=glfw.KEY_1)
        self.ui.add_menu_item("Shadow / Camera", "Texel Snapping", self._toggle_snap, key=glfw.KEY_2)
        self.ui.add_menu_item("Shadow / Camera", "Tight Frustum (L=6 vs 20)", self._toggle_extent, key=glfw.KEY_3)
        self.ui.add_menu_item("Shadow / Camera", "Print Camera State", self._print_cam, key=glfw.KEY_4)

    def _toggle_follow(self):
        self.follow_cam_shadow = not self.follow_cam_shadow
        self.lights[0].set_follow_camera(self.follow_cam_shadow)
        if not self.follow_cam_shadow:
            self.lights[0].set_focus_position(glm.vec3(0.0, 0.0, 0.0))

    def _toggle_snap(self):
        self.snap_shadow_texels = not self.snap_shadow_texels
        self.lights[0].set_snap_to_texels(self.snap_shadow_texels)

    def _toggle_extent(self):
        self.tight_shadow = not self.tight_shadow
        self.lights[0].set_shadow_extent(6.0 if self.tight_shadow else 20.0)

    def _print_cam(self):
        print("Camera state:", self.camera.get_state())

    def update(self):
        super().update()
        idx = self.frame % self.motion.num_frames
        base = self.motion.poses[idx]
        # Walk along +X across 0..30m so shadow frustum tracking beyond default 20m is visible
        x_offset = (idx / max(float(self.motion.num_frames - 1), 1.0)) * 30.0
        pose = agl.Pose(
            base._skeleton,
            local_quats=base.local_quats,
            root_pos=base.root_pos + np.array([x_offset, 0.0, 0.0], dtype=np.float32),
        )
        self.model.set_pose(pose)

        root_pos = pose.root_pos
        self.camera.set_position(glm.vec3(float(root_pos[0]), 2.1, float(root_pos[2]) + 4.2))
        self.camera.set_focus_position(glm.vec3(float(root_pos[0]), 0.9, float(root_pos[2])))

    def render(self):
        super().render()
        self.model_opt.update_model(self.model).draw()


if __name__ == "__main__":
    agl.AppManager.start(TimelineAndShadowApp())
