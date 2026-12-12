from enum import Enum
from OpenGL.GL import *

import glfw
import imgui
import os
import datetime
import queue
import shutil
import subprocess
import threading
import cv2
import numpy as np
import time

from .camera import Camera
from .light  import DirectionalLight
from .offscreen import OffscreenFBO
from .render import Render, RenderMode
from .ui     import UI
from .const  import MAX_LIGHT_NUM


def _find_ffmpeg():
    ffmpeg_exe = shutil.which("ffmpeg")
    if ffmpeg_exe:
        return ffmpeg_exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


class _VideoRecorder:
    def __init__(self, path, fps, width, height, crf=16, preset="fast", max_queue=12):
        self.path = path
        self.fps = fps
        self.width = int(width)
        self.height = int(height)
        self.frame_count = 0
        self._error = None
        self._queue = queue.Queue(maxsize=max_queue)
        self._proc = None
        self._writer = None

        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)

        ffmpeg_exe = _find_ffmpeg()
        if ffmpeg_exe is not None:
            cmd = [
                ffmpeg_exe, "-y",
                "-f", "rawvideo",
                "-vcodec", "rawvideo",
                "-pix_fmt", "rgb24",
                "-s", f"{self.width}x{self.height}",
                "-r", str(fps),
                "-i", "-",
                "-an",
                "-c:v", "libx264",
                "-preset", preset,
                "-crf", str(crf),
                "-pix_fmt", "yuv420p",
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-movflags", "+faststart",
                path,
            ]
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            self._writer = cv2.VideoWriter(
                path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (self.width, self.height)
            )

        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self):
        try:
            while True:
                frame = self._queue.get()
                if frame is None:
                    break
                if frame.shape[1] != self.width or frame.shape[0] != self.height:
                    frame = cv2.resize(frame, (self.width, self.height))
                if not frame.flags["C_CONTIGUOUS"]:
                    frame = np.ascontiguousarray(frame)
                if self._proc is not None:
                    self._proc.stdin.write(memoryview(frame.view(np.uint8).ravel()))
                else:
                    self._writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        except Exception as exc:
            self._error = exc

    def write(self, frame_rgb):
        if self._error is not None:
            raise self._error
        self._queue.put(frame_rgb)
        self.frame_count += 1

    def close(self):
        self._queue.put(None)
        self._thread.join()
        if self._proc is not None:
            if self._proc.stdin and not self._proc.stdin.closed:
                self._proc.stdin.close()
            ret = self._proc.wait()
            if ret != 0 and self._error is None:
                raise RuntimeError(f"ffmpeg failed with exit code {ret}")
        elif self._writer is not None:
            self._writer.release()
        if self._error is not None:
            raise self._error
        return self.path, self.frame_count

""" Base class for all applications """
class App:
    def __init__(
        self,
        camera = None,
        lights = None,
        fps = 30,
        show_window = True
    ):
        # render settings
        self.camera = Camera() if camera is None else camera
        self.lights = [DirectionalLight() for _ in range(4)] if lights is None else lights
        if len(self.lights) > MAX_LIGHT_NUM:
            self.lights = self.lights[:MAX_LIGHT_NUM]
            print(f"Warning: Maximum number of lights is {MAX_LIGHT_NUM}.")
        
        # display options
        self.width, self.height = 1920, 1080
        self.io = self.IO()
        self.ui = UI()
        self.capture_path = os.path.join("capture", str(datetime.date.today()))
        self.window = self.init_glfw(show_window)

        self.render_ui = True

        # play options
        self.fps = fps
        self.frame = 0
        self.prev_frame = -1
        self.playing = True
        self.total_frames = None
        self.playback_speed = 1.0
        self.loop_enabled = False
        self.loop_start = 0
        self.loop_end = 0
        self.show_timeline = False
        self._play_accum = 0.0
        self._last_glfw_time = None
        self._record_end_frame = None

        # capture
        self.captures = []
        self.record_mode = App.RecordMode.eNONE
        self._video_recorder = None
        self._record_first_frame = False
        self.last_video_path = None
        self._started = False
        self._offscreen_fbo = None

        # render fps
        self.start_time = 0
        self.end_time = 0
        self.frame_count = 0
        self.render_fps = fps

    class IO:
        def __init__(self):
            self.last_mouse_x = 0
            self.last_mouse_y = 0
            self.mouse_middle_down = False
            self.mouse_left_down = False
    
    class RecordMode(Enum):
        eNONE           = 0
        eSECTION_TO_VID = 1
        # eSECTION_TO_IMG = 3

    def init_glfw(self, show_window=True):
        glfw.init()
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 4)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.SAMPLES, 4)

        # create window
        if not show_window:
            glfw.window_hint(glfw.VISIBLE, False)
        window = glfw.create_window(self.width, self.height, "aPyOpenGL", None, None)

        if not window:
            glfw.terminate()
            raise Exception("Failed to create GLFW window")
        
        glfw.make_context_current(window)
        glfw.swap_interval(1) # vsync

        # callbacks
        glfw.set_framebuffer_size_callback(window, self.on_resize)
        glfw.set_key_callback(window, self.key_callback)
        glfw.set_char_callback(window, self.char_callback)
        glfw.set_cursor_pos_callback(window, self.mouse_callback)
        glfw.set_mouse_button_callback(window, self.mouse_button_callback)
        glfw.set_scroll_callback(window, self.scroll_callback)
        glfw.set_error_callback(self.on_error)
        
        # global OpenGL state
        glEnable(GL_BLEND)
        glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA)

        glEnable(GL_DEPTH_TEST)
        glDepthFunc(GL_LEQUAL)

        glEnable(GL_MULTISAMPLE)
        
        glEnable(GL_CULL_FACE)
        glCullFace(GL_BACK)

        glHint(GL_LINE_SMOOTH_HINT, GL_NICEST)

        # intialize shaders
        Render.initialize_shaders()
        fb_width, fb_height = glfw.get_framebuffer_size(window)
        if fb_width > 0 and fb_height > 0:
            self.width, self.height = fb_width, fb_height
        glViewport(0, 0, self.width, self.height)

        return window

    """ Cotinue on these methods to add custom rendering scripts """
    def start(self):
        self._started = True
        # render options
        self.grid = Render.plane(200, 200).albedo(0.2).floor(True)
        self.axis = Render.axis()
        self.render_fps_text = Render.text_on_screen().position([0, 0.95, 0]).scale(0.3)

        # ui
        self.ui.add_menu("App")
        self.ui.add_menu_item("App", "Play / Pause", self.toggle_play, key=glfw.KEY_SPACE)
        self.ui.add_menu_item("App", "Axis", self.axis.switch_visible, key=glfw.KEY_A)
        self.ui.add_menu_item("App", "Grid", self.grid.switch_visible, key=glfw.KEY_G)
        self.ui.add_menu_item("App", "FPS", self.render_fps_text.switch_visible, key=glfw.KEY_F)
        self.ui.add_menu_item("App", "Timeline", self.toggle_timeline, key=glfw.KEY_T)
        self.ui.add_panel(self._draw_timeline_panel)

    def update(self):
        # time setting
        if self.record_mode == App.RecordMode.eNONE:
            if self.playing:
                now = glfw.get_time()
                if self.playback_speed == 1.0 and not self.loop_enabled and self.total_frames is None:
                    self.frame = int(now * self.fps)
                    self._last_glfw_time = now
                    self._play_accum = 0.0
                else:
                    if self._last_glfw_time is None:
                        self._last_glfw_time = now
                    dt = max(0.0, now - self._last_glfw_time)
                    self._last_glfw_time = now
                    self._play_accum += dt * float(self.fps) * float(self.playback_speed)
                    steps = int(self._play_accum)
                    if steps > 0:
                        self._play_accum -= steps
                        self.frame += steps
                    if self.loop_enabled and self.loop_end >= self.loop_start:
                        span = self.loop_end - self.loop_start + 1
                        if self.frame < self.loop_start or self.frame > self.loop_end:
                            self.frame = self.loop_start + ((self.frame - self.loop_start) % span)
                    elif self.total_frames is not None and self.total_frames > 0:
                        self.frame = self.frame % self.total_frames
            else:
                glfw.set_time(self.frame / max(float(self.fps), 1e-6))
                self._last_glfw_time = glfw.get_time()
                self._play_accum = 0.0
        else:
            if self._record_first_frame:
                self._record_first_frame = False
            else:
                self.frame = self.prev_frame + 1
            glfw.set_time(self.frame / max(float(self.fps), 1e-6))

    def late_update(self):
        # capture video
        if self.record_mode != App.RecordMode.eNONE:
            if self._video_recorder is None:
                self.start_video()
            self._video_recorder.write(self.capture_screen())
            if self._record_end_frame is not None and self.frame >= self._record_end_frame:
                self.save_video()

        # update previous frame
        self.prev_frame = self.frame

        # render fps
        self.frame_count += 1
        now = time.perf_counter()
        if now - self.start_time > 1.0:
            self.render_fps = self.frame_count / (now - self.start_time)
            self.start_time = now
            self.frame_count = 0

    def render(self):
        self.axis.draw()
        self.grid.draw()

    def render_text(self):
        self.render_fps_text.text(f"Render FPS: {self.render_fps:.2f}").draw()

    def render_xray(self):
        pass

    def _render_ui(self):
        self.ui.render(self.render_ui)
    
    def terminate(self):
        if self._video_recorder is not None:
            self.save_video()
        if self._offscreen_fbo is not None:
            self._offscreen_fbo.clear()
            self._offscreen_fbo = None

    """ Callback functions for glfw and camera control """
    def char_callback(self, window, char):
        self.ui.forward_char(window, char)

    def key_callback(self, window, key, scancode, action, mods):
        self.ui.forward_key(window, key, scancode, action, mods)
        if action != glfw.PRESS:
            return
        if self.ui.wants_keyboard() and key != glfw.KEY_ESCAPE:
            return

        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)
        elif key == glfw.KEY_F1:
            Render.set_polygon_mode(GL_FILL)
        elif key == glfw.KEY_F2:
            Render.set_polygon_mode(GL_LINE)

        # camera control
        elif key == glfw.KEY_V:
            self.camera.switch_projection()

        # capture
        elif key == glfw.KEY_F5:
            self.save_image(self.capture_screen())
        elif key == glfw.KEY_F6:
            if self.record_mode == App.RecordMode.eSECTION_TO_VID:
                self.save_video()
            elif self.record_mode == App.RecordMode.eNONE:
                self.start_video()

        # ui
        elif key == glfw.KEY_F12:
            self.render_ui = not self.render_ui

        # frame control
        elif self.record_mode == App.RecordMode.eNONE:
            if key == glfw.KEY_LEFT_BRACKET:
                self.move_frame(-1)
            elif key == glfw.KEY_RIGHT_BRACKET:
                self.move_frame(+1)
            elif key == glfw.KEY_LEFT:
                self.move_frame(-10)
            elif key == glfw.KEY_RIGHT:
                self.move_frame(+10)
        
        self.ui.key_callback(window, key, scancode, action, mods)
        
    def mouse_callback(self, window, xpos, ypos):
        offset_x = xpos - self.io.last_mouse_x
        offset_y = self.io.last_mouse_y - ypos

        self.io.last_mouse_x = xpos
        self.io.last_mouse_y = ypos

        left_alt_pressed    = (glfw.get_key(window, glfw.KEY_LEFT_ALT) == glfw.PRESS)
        if left_alt_pressed and self.io.mouse_middle_down:
            self.camera.track(offset_x, offset_y)
        elif left_alt_pressed and self.io.mouse_left_down:
            self.camera.tumble(offset_x, offset_y)

    def mouse_button_callback(self, window, button, action, mods):
        if action == glfw.PRESS and self.ui.wants_mouse():
            return
        if button == glfw.MOUSE_BUTTON_LEFT and action == glfw.PRESS:
            self.io.mouse_left_down = True
        if button == glfw.MOUSE_BUTTON_LEFT and action == glfw.RELEASE:
            self.io.mouse_left_down = False
        if button == glfw.MOUSE_BUTTON_MIDDLE and action == glfw.PRESS:
            self.io.mouse_middle_down = True
        if button == glfw.MOUSE_BUTTON_MIDDLE and action == glfw.RELEASE:
            self.io.mouse_middle_down = False

    def scroll_callback(self, window, x_offset, y_offset):
        if self.ui.wants_mouse():
            self.ui.forward_scroll(window, x_offset, y_offset)
            return
        left_alt_pressed = (glfw.get_key(window, glfw.KEY_LEFT_ALT) == glfw.PRESS)
        if left_alt_pressed:
            self.camera.dolly(y_offset)
        else:
            self.camera.zoom(y_offset)

    def on_error(self, error, desc):
        pass

    def on_resize(self, window, width, height):
        if width <= 0 or height <= 0:
            return
        glViewport(0, 0, width, height)
        self.width, self.height = width, height
        self.ui.resize_font(width, height)
    
    """ Capture functions """
    def capture_screen(self):
        viewport = glGetIntegerv(GL_VIEWPORT)
        x, y, w, h = int(viewport[0]), int(viewport[1]), int(viewport[2]), int(viewport[3])
        if w <= 0 or h <= 0:
            w, h = self.width, self.height

        glPixelStorei(GL_PACK_ALIGNMENT, 1)
        glReadBuffer(GL_BACK)
        data = glReadPixels(x, y, w, h, GL_RGB, GL_UNSIGNED_BYTE)
        glPixelStorei(GL_PACK_ALIGNMENT, 4)
        pixels = np.frombuffer(data, dtype=np.uint8).reshape(h, w, 3)
        return np.flip(pixels, axis=0).copy()
    
    @staticmethod
    def _unique_timestamp_path(directory, ext):
        os.makedirs(directory, exist_ok=True)
        now = datetime.datetime.now()
        stem = now.strftime("%H-%M-%S-") + f"{now.microsecond // 1000:03d}"
        candidate = os.path.join(directory, stem + ext)
        idx = 1
        while os.path.exists(candidate):
            candidate = os.path.join(directory, f"{stem}_{idx}{ext}")
            idx += 1
        return candidate

    def save_image(self, image, image_path=None):
        if image_path is None:
            image_dir = os.path.join(self.capture_path, "images")
            image_path = App._unique_timestamp_path(image_dir, ".png")
        else:
            parent = os.path.dirname(os.path.abspath(image_path))
            if parent:
                os.makedirs(parent, exist_ok=True)

        if image.ndim == 3 and image.shape[2] == 4:
            out_img = cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA)
        else:
            out_img = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(image_path, out_img)
        return image_path

    def _render_offscreen_frame(
        self,
        fbo,
        transparent_bg=False,
        include_text=False,
        include_xray=True,
    ):
        orig_w, orig_h = self.width, self.height
        prev_target = Render._target_fbo
        w, h = fbo.width, fbo.height
        self.width, self.height = w, h
        fbo.bind()
        try:
            Render.update_render_view(self, w, h)
            Render.begin_frame()
            self.render()
            Render.flush_shadow()

            if transparent_bg:
                glClearColor(0.0, 0.0, 0.0, 0.0)
            else:
                sky = Render.sky_color()
                glClearColor(sky.x, sky.y, sky.z, sky.a)
            Render.flush_scene(w, h)

            if include_text:
                Render.set_render_mode(RenderMode.eTEXT)
                self.render_text()

            if include_xray:
                Render.set_render_mode(RenderMode.eDRAW)
                glClear(GL_DEPTH_BUFFER_BIT)
                self.render_xray()

            return fbo.read_pixels(rgba=transparent_bg)
        finally:
            self.width, self.height = orig_w, orig_h
            Render.set_target_fbo(prev_target)
            if orig_w > 0 and orig_h > 0:
                glViewport(0, 0, orig_w, orig_h)

    def render_to_image(
        self,
        width=None,
        height=None,
        samples=4,
        transparent_bg=False,
        include_text=False,
        include_xray=True,
    ):
        """Render the current scene into an offscreen MSAA FBO and return RGB/RGBA uint8 array."""
        w = int(self.width if width is None else width)
        h = int(self.height if height is None else height)
        if self._offscreen_fbo is None:
            self._offscreen_fbo = OffscreenFBO(w, h, samples=samples)
        else:
            self._offscreen_fbo.resize(w, h, samples=samples)
        return self._render_offscreen_frame(
            self._offscreen_fbo,
            transparent_bg=transparent_bg,
            include_text=include_text,
            include_xray=include_xray,
        )

    def save_highres_image(
        self,
        path=None,
        width=None,
        height=None,
        samples=4,
        transparent_bg=False,
        include_text=False,
        include_xray=True,
    ):
        """Render the current scene at arbitrary resolution (e.g. 4K / RGBA) and save to PNG."""
        img = self.render_to_image(
            width=width,
            height=height,
            samples=samples,
            transparent_bg=transparent_bg,
            include_text=include_text,
            include_xray=include_xray,
        )
        return self.save_image(img, image_path=path)
    
    def start_video(self, video_path=None):
        if self._video_recorder is not None:
            return self._video_recorder.path

        if video_path is None:
            video_dir = os.path.join(self.capture_path, "videos")
            video_path = App._unique_timestamp_path(video_dir, ".mp4")

        self._video_recorder = _VideoRecorder(video_path, self.fps, self.width, self.height)
        self._record_first_frame = True
        self.record_mode = App.RecordMode.eSECTION_TO_VID
        return video_path

    def save_video(self):
        self._record_end_frame = None
        if self._video_recorder is not None:
            path, count = self._video_recorder.close()
            self._video_recorder = None
            self.record_mode = App.RecordMode.eNONE
            self.last_video_path = path
            glfw.set_time(self.frame / max(float(self.fps), 1e-6))
            print(f"Saved video ({count} frames): {path}")
            return path

        if not self.captures:
            self.record_mode = App.RecordMode.eNONE
            return None

        video_dir = os.path.join(self.capture_path, "videos")
        video_path = App._unique_timestamp_path(video_dir, ".mp4")

        rec = _VideoRecorder(video_path, self.fps, self.width, self.height)
        for capture in self.captures:
            rec.write(capture)
        path, count = rec.close()
        self.captures = []
        self.record_mode = App.RecordMode.eNONE
        self.last_video_path = path
        glfw.set_time(self.frame / self.fps)
        print(f"Saved video ({count} frames): {path}")
        return path

    def stop_video(self):
        return self.save_video()
    
    """ UI functions """
    def process_inputs(self):
        self.ui.process_inputs()

    def initialize_ui(self):
        self.ui.initialize(self.window)
    
    def terminate_ui(self):
        self.ui.terminate()

    """ Auxiliary functions """
    def set_total_frames(self, total_frames):
        """Inform the Timeline UI of total frame count and initialize loop Out bound."""
        if total_frames is None:
            self.total_frames = None
            return
        self.total_frames = max(1, int(total_frames))
        if self.loop_end <= self.loop_start:
            self.loop_start = 0
            self.loop_end = self.total_frames - 1

    def set_frame(self, frame_idx):
        """Jump to a specific frame index and sync playback clocks."""
        idx = max(0, int(frame_idx))
        if self.total_frames is not None and self.total_frames > 0:
            idx = min(idx, self.total_frames - 1)
        self.frame = idx
        self._play_accum = 0.0
        glfw.set_time(self.frame / max(float(self.fps), 1e-6))
        self._last_glfw_time = glfw.get_time()

    def set_playback_speed(self, speed):
        """Set timeline playback speed multiplier clamped to [0.05, 8.0]."""
        self.playback_speed = min(max(float(speed), 0.05), 8.0)
        self._play_accum = 0.0
        self._last_glfw_time = glfw.get_time()

    def set_loop_range(self, start, end, enabled=True):
        """Configure [start, end] loop boundaries and optionally enable looping."""
        s = max(0, int(start))
        e = max(s, int(end))
        self.loop_start = s
        self.loop_end = e
        self.loop_enabled = bool(enabled)

    def toggle_timeline(self):
        """Toggle visibility of the floating ImGui Timeline window."""
        self.show_timeline = not self.show_timeline

    def record_range(self, start_frame, end_frame, video_path=None):
        """Deterministically record [start_frame, end_frame] (inclusive) to MP4 and auto-stop."""
        if self.record_mode != App.RecordMode.eNONE:
            return self._video_recorder.path if self._video_recorder is not None else None
        s = max(0, int(start_frame))
        e = max(s, int(end_frame))
        self.set_frame(s)
        self._record_end_frame = e
        return self.start_video(video_path=video_path)

    def _draw_timeline_panel(self):
        if not self.show_timeline or not self.render_ui:
            return

        imgui.set_next_window_size(560, 175, imgui.FIRST_USE_EVER)
        imgui.set_next_window_position(24, max(40, int(self.height) - 210), imgui.FIRST_USE_EVER)
        expanded, opened = imgui.begin("Timeline", closable=True)
        try:
            if not opened:
                self.show_timeline = False
                return
            if not expanded:
                return

            has_total = self.total_frames is not None and self.total_frames > 0
            slider_max = (self.total_frames - 1) if has_total else max(300, int(self.frame) + 100)
            cur_frame = max(0, min(int(self.frame), slider_max))
            cur_sec = float(cur_frame) / max(float(self.fps), 1e-6)

            # Row 1: Play/Pause, step buttons, and frame/time readout
            if imgui.button("Pause" if self.playing else "Play", width=62):
                self.toggle_play()
            for delta, label in ((-10, "-10"), (-1, "-1"), (1, "+1"), (10, "+10")):
                imgui.same_line()
                if imgui.button(label, width=36) and self.record_mode == App.RecordMode.eNONE:
                    self.move_frame(delta)
            imgui.same_line()
            max_label = str(slider_max) if has_total else "?"
            imgui.text(f"Frame: {cur_frame} / {max_label}  ({cur_sec:.2f}s @ {self.fps:.0f}fps)")

            # Row 2: Full-width frame scrubber slider
            imgui.push_item_width(-1)
            changed, new_frame = imgui.slider_int("##frame_slider", cur_frame, 0, slider_max)
            imgui.pop_item_width()
            if changed and self.record_mode == App.RecordMode.eNONE:
                self.set_frame(new_frame)

            # Row 3: Playback speed presets & fine slider
            for spd in (0.25, 0.5, 1.0, 2.0):
                if imgui.button(f"{spd:g}x", width=46):
                    self.set_playback_speed(spd)
                imgui.same_line()
            imgui.push_item_width(180)
            changed_spd, new_spd = imgui.slider_float("Speed", float(self.playback_speed), 0.1, 4.0, format="%.2fx")
            imgui.pop_item_width()
            if changed_spd:
                self.set_playback_speed(new_spd)

            # Row 4: Loop In/Out controls and range recording
            changed_loop, new_loop = imgui.checkbox("Loop", bool(self.loop_enabled))
            if changed_loop:
                self.loop_enabled = bool(new_loop)
                if self.loop_enabled and self.loop_end <= self.loop_start:
                    self.loop_end = slider_max

            imgui.same_line()
            if imgui.button("Set In"):
                self.loop_start = cur_frame
                if self.loop_end < self.loop_start:
                    self.loop_end = self.loop_start

            imgui.same_line()
            imgui.push_item_width(82)
            changed_in, new_in = imgui.input_int("In", int(self.loop_start), step=1, step_fast=10)
            imgui.pop_item_width()
            if changed_in:
                self.loop_start = max(0, min(int(new_in), slider_max)) if has_total else max(0, int(new_in))
                if self.loop_end < self.loop_start:
                    self.loop_end = self.loop_start

            imgui.same_line()
            if imgui.button("Set Out"):
                self.loop_end = max(self.loop_start, cur_frame)

            imgui.same_line()
            imgui.push_item_width(82)
            changed_out, new_out = imgui.input_int("Out", int(self.loop_end), step=1, step_fast=10)
            imgui.pop_item_width()
            if changed_out:
                out_clamped = max(self.loop_start, int(new_out))
                self.loop_end = min(out_clamped, slider_max) if has_total else out_clamped

            imgui.same_line()
            is_recording = self.record_mode != App.RecordMode.eNONE
            if imgui.button("Stop Rec" if is_recording else "Record Range"):
                if is_recording:
                    self.save_video()
                else:
                    rec_end = self.loop_end if self.loop_end >= self.loop_start and self.loop_end > 0 else slider_max
                    self.record_range(self.loop_start, rec_end)
        finally:
            imgui.end()

    def toggle_play(self):
        self.playing = not self.playing
        self._play_accum = 0.0
        glfw.set_time(self.frame / max(float(self.fps), 1e-6))
        self._last_glfw_time = glfw.get_time()
    
    def move_frame(self, offset):
        self.set_frame(self.frame + offset)