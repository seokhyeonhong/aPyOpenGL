import glfw
from OpenGL.GL import (
    GL_COLOR_ATTACHMENT0,
    GL_COLOR_BUFFER_BIT,
    GL_DEPTH24_STENCIL8,
    GL_DEPTH_STENCIL_ATTACHMENT,
    GL_DRAW_FRAMEBUFFER,
    GL_FRAMEBUFFER,
    GL_FRAMEBUFFER_COMPLETE,
    GL_MAX_SAMPLES,
    GL_NEAREST,
    GL_PACK_ALIGNMENT,
    GL_READ_FRAMEBUFFER,
    GL_RENDERBUFFER,
    GL_RGB,
    GL_RGBA,
    GL_RGBA8,
    GL_UNSIGNED_BYTE,
    glBindFramebuffer,
    glBindRenderbuffer,
    glBlitFramebuffer,
    glCheckFramebufferStatus,
    glDeleteFramebuffers,
    glDeleteRenderbuffers,
    glFinish,
    glFramebufferRenderbuffer,
    glGenFramebuffers,
    glGenRenderbuffers,
    glGetIntegerv,
    glPixelStorei,
    glReadBuffer,
    glReadPixels,
    glRenderbufferStorage,
    glRenderbufferStorageMultisample,
)
import numpy as np

from .render import Render


class OffscreenFBO:
    """Offscreen multisampled FBO with resolve buffer for high-res & RGBA captures."""

    def __init__(self, width, height, samples=4):
        self.width = max(int(width), 1)
        self.height = max(int(height), 1)
        max_samples = int(glGetIntegerv(GL_MAX_SAMPLES))
        self.samples = min(max(int(samples), 0), max_samples)

        self._msaa_fbo = None
        self._msaa_color_rbo = None
        self._msaa_depth_rbo = None
        self._resolve_fbo = None
        self._resolve_color_rbo = None
        self._resolve_depth_rbo = None

        self._allocate()

    def _allocate(self):
        w, h = self.width, self.height
        try:
            if self.samples > 1:
                self._msaa_fbo = int(glGenFramebuffers(1))
                self._msaa_color_rbo = int(glGenRenderbuffers(1))
                self._msaa_depth_rbo = int(glGenRenderbuffers(1))

                glBindFramebuffer(GL_FRAMEBUFFER, self._msaa_fbo)
                glBindRenderbuffer(GL_RENDERBUFFER, self._msaa_color_rbo)
                glRenderbufferStorageMultisample(GL_RENDERBUFFER, self.samples, GL_RGBA8, w, h)
                glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, self._msaa_color_rbo)

                glBindRenderbuffer(GL_RENDERBUFFER, self._msaa_depth_rbo)
                glRenderbufferStorageMultisample(GL_RENDERBUFFER, self.samples, GL_DEPTH24_STENCIL8, w, h)
                glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, self._msaa_depth_rbo)

                status = glCheckFramebufferStatus(GL_FRAMEBUFFER)
                if status != GL_FRAMEBUFFER_COMPLETE:
                    raise RuntimeError(f"MSAA OffscreenFBO incomplete (status=0x{status:X})")

                self._resolve_fbo = int(glGenFramebuffers(1))
                self._resolve_color_rbo = int(glGenRenderbuffers(1))

                glBindFramebuffer(GL_FRAMEBUFFER, self._resolve_fbo)
                glBindRenderbuffer(GL_RENDERBUFFER, self._resolve_color_rbo)
                glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, w, h)
                glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, self._resolve_color_rbo)

                status = glCheckFramebufferStatus(GL_FRAMEBUFFER)
                if status != GL_FRAMEBUFFER_COMPLETE:
                    raise RuntimeError(f"Resolve OffscreenFBO incomplete (status=0x{status:X})")
            else:
                self._resolve_fbo = int(glGenFramebuffers(1))
                self._resolve_color_rbo = int(glGenRenderbuffers(1))
                self._resolve_depth_rbo = int(glGenRenderbuffers(1))

                glBindFramebuffer(GL_FRAMEBUFFER, self._resolve_fbo)
                glBindRenderbuffer(GL_RENDERBUFFER, self._resolve_color_rbo)
                glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, w, h)
                glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, self._resolve_color_rbo)

                glBindRenderbuffer(GL_RENDERBUFFER, self._resolve_depth_rbo)
                glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, w, h)
                glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, self._resolve_depth_rbo)

                status = glCheckFramebufferStatus(GL_FRAMEBUFFER)
                if status != GL_FRAMEBUFFER_COMPLETE:
                    raise RuntimeError(f"OffscreenFBO incomplete (status=0x{status:X})")
        finally:
            glBindRenderbuffer(GL_RENDERBUFFER, 0)
            glBindFramebuffer(GL_FRAMEBUFFER, Render._target_fbo)

    @property
    def render_fbo(self) -> int:
        return self._msaa_fbo if self.samples > 1 else self._resolve_fbo

    def resize(self, width, height, samples=None):
        w = max(int(width), 1)
        h = max(int(height), 1)
        if samples is None:
            s = self.samples
        else:
            max_samples = int(glGetIntegerv(GL_MAX_SAMPLES))
            s = min(max(int(samples), 0), max_samples)
        if w == self.width and h == self.height and s == self.samples and self._resolve_fbo is not None:
            return
        self.clear()
        self.width = w
        self.height = h
        self.samples = s
        self._allocate()

    def bind(self):
        Render.set_target_fbo(self.render_fbo)

    def unbind(self):
        Render.set_target_fbo(0)

    def read_pixels(self, rgba=False, unpremultiply=True) -> np.ndarray:
        w, h = self.width, self.height
        glFinish()
        prev_target = Render._target_fbo
        try:
            if self.samples > 1:
                glBindFramebuffer(GL_READ_FRAMEBUFFER, self._msaa_fbo)
                glBindFramebuffer(GL_DRAW_FRAMEBUFFER, self._resolve_fbo)
                glBlitFramebuffer(0, 0, w, h, 0, 0, w, h, GL_COLOR_BUFFER_BIT, GL_NEAREST)

            glBindFramebuffer(GL_READ_FRAMEBUFFER, self._resolve_fbo)
            glReadBuffer(GL_COLOR_ATTACHMENT0)
            glPixelStorei(GL_PACK_ALIGNMENT, 1)
            fmt = GL_RGBA if rgba else GL_RGB
            channels = 4 if rgba else 3
            raw = glReadPixels(0, 0, w, h, fmt, GL_UNSIGNED_BYTE)
        finally:
            glPixelStorei(GL_PACK_ALIGNMENT, 4)
            glBindFramebuffer(GL_FRAMEBUFFER, prev_target)

        img = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, channels)
        img = np.flip(img, axis=0).copy()

        if rgba and unpremultiply:
            alpha = img[:, :, 3]
            partial = (alpha > 0) & (alpha < 255)
            if np.any(partial):
                a_f = alpha[partial][:, None].astype(np.float32)
                rgb = img[partial, :3].astype(np.float32)
                img[partial, :3] = np.clip(np.round(rgb * (255.0 / a_f)), 0, 255).astype(np.uint8)
        return img

    def clear(self):
        if Render._target_fbo in (self._msaa_fbo, self._resolve_fbo) and Render._target_fbo != 0:
            Render.set_target_fbo(0)

        fbos = [f for f in (self._msaa_fbo, self._resolve_fbo) if f is not None]
        rbos = [
            r
            for r in (
                self._msaa_color_rbo,
                self._msaa_depth_rbo,
                self._resolve_color_rbo,
                self._resolve_depth_rbo,
            )
            if r is not None
        ]
        if glfw.get_current_context():
            if fbos:
                glDeleteFramebuffers(len(fbos), fbos)
            if rbos:
                glDeleteRenderbuffers(len(rbos), rbos)

        self._msaa_fbo = None
        self._msaa_color_rbo = None
        self._msaa_depth_rbo = None
        self._resolve_fbo = None
        self._resolve_color_rbo = None
        self._resolve_depth_rbo = None

    def __enter__(self):
        self.bind()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.clear()
        return False
