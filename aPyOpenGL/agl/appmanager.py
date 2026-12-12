import glfw
from OpenGL.GL import *

from .app    import App
from .render import Render, RenderMode
from .const  import SHADOW_MAP_SIZE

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
        Render.clear()
        glfw.destroy_window(app.window)
        glfw.terminate()
        app.terminate()
        Render.vao_cache = {}