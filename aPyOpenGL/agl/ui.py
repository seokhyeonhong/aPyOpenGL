import imgui
from imgui.integrations.glfw import GlfwRenderer
import glfw
from OpenGL.GL import *

from .const import CONSOLAS_FONT_PATH

_SPECIAL_KEYS = {
    glfw.KEY_SPACE: "Space",
    glfw.KEY_LEFT:  "Left",
    glfw.KEY_RIGHT: "Right",
}

class UI:
    def __init__(self):
        self.window = None
        self.impl = None
        self.io = None
        self.font = None
        self.menu_to_items = {} # {menu_name: list[(item_name, func, key=None)]}
        self.key_to_func = {} # {key: list[func]}
        self._panels = []

    def initialize(self, window):
        self.window = window

        # imgui setup
        imgui.create_context()
        self.impl = GlfwRenderer(window, attach_callbacks=False)

        # IO - prevent creating a default window
        self.io = imgui.get_io()

        width, height = glfw.get_framebuffer_size(window)
        if width <= 0 or height <= 0:
            width, height = glfw.get_window_size(window)
        self.resize_font(width, height)
        self.font = self.io.fonts.add_font_from_file_ttf(CONSOLAS_FONT_PATH, 16)
        self.impl.refresh_font_texture()
    
    def resize_font(self, width, height):
        if self.io is None or width <= 0 or height <= 0:
            return
        self.io.font_global_scale = min(width, height) / 750
        
    def process_inputs(self):
        self.impl.process_inputs()
        imgui.new_frame()
        imgui.push_font(self.font)

        if imgui.begin_main_menu_bar():
            # default menu
            if imgui.begin_menu("Menu", True):
                exit_clicked, exit_activated = imgui.menu_item("Exit", "ESC", False, True)
                if exit_clicked:
                    glfw.set_window_should_close(self.window, True)

                imgui.end_menu()

            # custom menus
            for menu_name, items in self.menu_to_items.items():
                imgui.separator()
                if imgui.begin_menu(menu_name, True):
                    max_len = 0
                    spacing = imgui.get_style().item_spacing.x
                    for item_name, _, _ in items:
                        tw, th = imgui.calc_text_size(item_name)
                        max_len = max(max_len, tw + th * 2 + spacing)
                    
                    for item_name, func, key in items:
                        clicked, activated = imgui.menu_item(item_name, "")
                        if key is not None:
                            text_key = glfw.get_key_name(key, 0)
                            text_key = text_key.upper() if text_key is not None else _SPECIAL_KEYS.get(key, "")

                            imgui.same_line(max_len)
                            imgui.text_disabled(text_key)

                        if clicked:
                            func()
                        
                    imgui.end_menu()
            imgui.end_main_menu_bar()

        for draw_fn in self._panels:
            draw_fn()


    def render(self, show_ui=True):
        imgui.pop_font()
        imgui.render()
        if show_ui:
            self.impl.render(imgui.get_draw_data())
        imgui.end_frame()
    
    def terminate(self):
        if self.impl is not None:
            self.impl.shutdown()
            self.impl = None
            self.io = None
    
    def add_menu(self, menu_name):
        self.menu_to_items[menu_name] = []
    
    def add_menu_item(self, menu_name, item_name, func, key=None):
        self.menu_to_items.setdefault(menu_name, []).append([item_name, func, key])
        if key is not None:
            self.key_to_func.setdefault(key, []).append(func)

    def add_panel(self, draw_fn):
        if draw_fn not in self._panels:
            self._panels.append(draw_fn)

    def wants_mouse(self):
        return bool(self.io is not None and self.io.want_capture_mouse)

    def wants_keyboard(self):
        return bool(self.io is not None and self.io.want_capture_keyboard)

    def forward_key(self, window, key, scancode, action, mods):
        if self.impl is not None:
            self.impl.keyboard_callback(window, key, scancode, action, mods)

    def forward_char(self, window, char):
        if self.impl is not None:
            self.impl.char_callback(window, char)

    def forward_scroll(self, window, x_offset, y_offset):
        if self.impl is not None:
            self.impl.scroll_callback(window, x_offset, y_offset)
    
    def key_callback(self, window, key, scancode, action, mods):
        if action != glfw.PRESS:
            return
        
        funcs = self.key_to_func.get(key, None)
        if funcs is not None:
            for func in funcs:
                func()