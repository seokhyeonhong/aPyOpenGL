import argparse
import math
import os

import glm

from aPyOpenGL import agl


class OfflineRenderApp(agl.App):
    def __init__(self):
        super().__init__(show_window=False)
        self.camera.set_position(glm.vec3(0.0, 1.8, 3.5))
        self.camera.set_focus_position(glm.vec3(0.0, 0.9, 0.0))
        self.camera.update()

    def start(self):
        super().start()
        data_dir = os.path.join(agl.AGL_PATH, "data")
        model_path = os.path.join(data_dir, "fbx", "model", "ybot.fbx")
        motion_path = os.path.join(data_dir, "fbx", "motion", "ybot_capoeira.fbx")

        self.model = agl.FBX(model_path, scale=0.01, save=False).model()
        self.motion = agl.FBX(motion_path, scale=0.01, save=False).motions()[0]
        self.fps = self.motion.fps
        self.model_opt = agl.Render.model(self.model)

    def update(self):
        super().update()
        pose = self.motion.poses[self.frame % self.motion.num_frames]
        self.model.set_pose(pose)

    def render(self):
        super().render()
        self.model_opt.update_model(self.model).draw()


def main():
    parser = argparse.ArgumentParser(description="Headless MSAA MP4, 4K RGBA figure, and camera state example")
    parser.add_argument("--out-dir", default=os.path.join("capture", "offline_demo"), help="Output directory")
    parser.add_argument("--frames", type=int, default=60, help="Number of frames for MP4 video")
    parser.add_argument("--width", type=int, default=1920, help="Video width")
    parser.add_argument("--height", type=int, default=1080, help="Video height")
    parser.add_argument("--samples", type=int, default=4, help="MSAA sample count")
    args = parser.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    cam_path = os.path.join(out_dir, "camera_state.json")
    mp4_path = os.path.join(out_dir, "capoeira.mp4")
    fig_path = os.path.join(out_dir, "figure_4k_rgba.png")
    seq_pattern = os.path.join(out_dir, "orbit_seq", "frame_{:04d}.png")

    app = OfflineRenderApp()

    # 1) Persist and restore camera state for reproducible renders
    app.camera.save(cam_path)
    app.camera.load(cam_path)

    # 2) Headless MSAA MP4 video (keep GL context alive via cleanup=False)
    agl.AppManager.render_offline(
        app,
        output_path=mp4_path,
        num_frames=args.frames,
        width=args.width,
        height=args.height,
        fps=30,
        samples=args.samples,
        start_frame=0,
        cleanup=False,
        crf=10,
    )

    # 3) 4K transparent-background (RGBA) figure without floor/axis
    app.grid.visible(False)
    app.axis.visible(False)
    agl.AppManager.render_offline(
        app,
        output_path=fig_path,
        num_frames=1,
        width=3840,
        height=2160,
        samples=args.samples,
        start_frame=20,
        transparent_bg=True,
        cleanup=False,
    )

    # 4) Orbiting camera RGBA sequence, then clean up GPU/GLFW resources
    def orbit_camera(cur_app, frame_idx):
        ang = frame_idx * (2.0 * math.pi / 8.0)
        cur_app.camera.set_position(glm.vec3(3.5 * math.sin(ang), 1.8, 3.5 * math.cos(ang)))
        cur_app.camera.update()

    agl.AppManager.render_offline(
        app,
        output_path=seq_pattern,
        num_frames=8,
        width=640,
        height=360,
        samples=args.samples,
        transparent_bg=True,
        on_frame=orbit_camera,
        cleanup=True,
    )

    print("Saved offline outputs to:", out_dir)


if __name__ == "__main__":
    main()
