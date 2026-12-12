import os
import glfw
from OpenGL.GL import *

from .app       import App, _VideoRecorder
from .offscreen import OffscreenFBO
from .render    import Render, RenderMode
from .const     import SHADOW_MAP_SIZE

class AppManager:
    _app = None

    @staticmethod
    def start(app: App):
        AppManager._app = app
        AppManager._render_loop()

    @staticmethod
    def _render_loop():
        if AppManager._app is None:
            raise Exception("AppManager.app is empty")
        
        app = AppManager._app

        # start
        app.start()
        app.initialize_ui()

        # main loop
        glfw.set_time(0)
        while not glfw.window_should_close(app.window):
            # update window size
            width, height = glfw.get_framebuffer_size(app.window)
            if width <= 0 or height <= 0:
                glfw.poll_events()
                continue
            app.width, app.height = width, height

            # process inputs for ui
            app.process_inputs()
            
            # sky color
            sky_color = Render.sky_color()
            glClearColor(sky_color.x, sky_color.y, sky_color.z, sky_color.a)

            # update
            app.update()

            # update camera & light
            Render.update_render_view(app, width, height)

            # collect scene once, then run shadow + opaque + sorted transparent passes
            Render.begin_frame()
            app.render()
            Render.flush_shadow()
            Render.flush_scene(width, height)

            # render text
            Render.set_render_mode(RenderMode.eTEXT)
            app.render_text()
            
            # render xray
            Render.set_render_mode(RenderMode.eDRAW)
            glClear(GL_DEPTH_BUFFER_BIT)
            app.render_xray()

            # render ui
            app._render_ui()

            # late update
            app.late_update()

            # event
            glfw.poll_events()
            glfw.swap_buffers(app.window)

        app.terminate_ui()
        if getattr(app, "_offscreen_fbo", None) is not None:
            app._offscreen_fbo.clear()
            app._offscreen_fbo = None
        Render.clear()
        glfw.destroy_window(app.window)
        glfw.terminate()
        app.terminate()
        Render.vao_cache = {}

    @staticmethod
    def render_offline(
        app: App,
        output_path: str,
        num_frames: int,
        width: int = None,
        height: int = None,
        fps: int = None,
        samples: int = 4,
        start_frame: int = 0,
        frame_step: int = 1,
        transparent_bg: bool = False,
        include_text: bool = False,
        include_xray: bool = True,
        crf: int = 16,
        preset: str = "fast",
        progress: bool = True,
        on_frame=None,
        cleanup: bool = True,
    ):
        """Render a deterministic frame range headlessly into an MSAA FBO to MP4 or PNG(s)."""
        if app is None:
            raise Exception("AppManager.render_offline requires a valid App instance")
        if not getattr(app, "_started", False):
            app.start()
            app._started = True

        w = int(app.width if width is None else width)
        h = int(app.height if height is None else height)
        out_fps = app.fps if fps is None else fps
        n_frames = max(int(num_frames), 0)

        ext = os.path.splitext(output_path)[1].lower()
        is_video = ext in (".mp4", ".mov", ".mkv", ".avi")

        fbo = OffscreenFBO(w, h, samples=samples)
        recorder = None
        orig_frame = app.frame
        orig_prev = app.prev_frame
        orig_playing = app.playing
        orig_w, orig_h = app.width, app.height
        step_log = max(1, n_frames // 10) if n_frames > 0 else 1

        try:
            for k in range(n_frames):
                app.playing = False
                app.frame = int(start_frame) + k * int(frame_step)
                glfw.set_time(app.frame / max(float(app.fps), 1e-6))
                app.update()
                if on_frame is not None:
                    on_frame(app, app.frame)

                img = app._render_offscreen_frame(
                    fbo,
                    transparent_bg=transparent_bg,
                    include_text=include_text,
                    include_xray=include_xray,
                )
                app.prev_frame = app.frame

                if is_video:
                    if recorder is None:
                        recorder = _VideoRecorder(output_path, out_fps, w, h, crf=crf, preset=preset)
                    recorder.write(img[:, :, :3] if img.shape[2] == 4 else img)
                elif n_frames == 1 and ext == ".png" and "{" not in output_path:
                    app.save_image(img, image_path=output_path)
                elif "{" in output_path:
                    app.save_image(img, image_path=output_path.format(app.frame))
                else:
                    os.makedirs(output_path, exist_ok=True)
                    app.save_image(img, image_path=os.path.join(output_path, f"frame_{k:04d}.png"))

                if progress and ((k + 1) % step_log == 0 or k + 1 == n_frames):
                    print(f"[render_offline] {k + 1}/{n_frames} ({w}x{h}, {fbo.samples}x MSAA)")
        finally:
            if recorder is not None:
                recorder.close()
            fbo.clear()
            app.width, app.height = orig_w, orig_h
            app.frame = orig_frame
            app.prev_frame = orig_prev
            app.playing = orig_playing
            Render.set_target_fbo(0)
            if cleanup:
                if getattr(app, "_offscreen_fbo", None) is not None:
                    app._offscreen_fbo.clear()
                    app._offscreen_fbo = None
                Render.clear()
                glfw.destroy_window(app.window)
                glfw.terminate()
                app.terminate()
                Render.vao_cache = {}

        return output_path