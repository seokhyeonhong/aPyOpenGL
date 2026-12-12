import os
import glm
import numpy as np
from OpenGL.GL import *

from ..const import AGL_PATH

class Shader:
    def __init__(self, vertex_path, fragment_path, geometry_path=None):
        self.vertex_shader    = _load_shader(vertex_path, GL_VERTEX_SHADER)
        self.fragment_shader  = _load_shader(fragment_path, GL_FRAGMENT_SHADER)
        self.geometry_shader  = _load_shader(geometry_path, GL_GEOMETRY_SHADER) if geometry_path is not None else None
        self.build()

        self.name = os.path.splitext(os.path.basename(vertex_path))[0]
        self.is_view_updated    = False
        self.is_texture_updated = False
        self._loc_cache         = {}
        
    def build(self):
        self.program = glCreateProgram()
        glAttachShader(self.program, self.vertex_shader)
        glAttachShader(self.program, self.fragment_shader)
        if self.geometry_shader is not None:
            glAttachShader(self.program, self.geometry_shader)
        
        glLinkProgram(self.program)
        _check_program_link_error(self.program)

        glDeleteShader(self.vertex_shader)
        glDeleteShader(self.fragment_shader)
        if self.geometry_shader is not None:
            glDeleteShader(self.geometry_shader)
        
    def use(self):
        glUseProgram(self.program)

    def clear(self):
        if getattr(self, "program", None):
            glDeleteProgram(int(self.program))
            self.program = None
        self._loc_cache.clear()
    
    def _loc(self, name):
        loc = self._loc_cache.get(name)
        if loc is None:
            loc = self._loc_cache[name] = glGetUniformLocation(self.program, name)
        return loc

    """ Set uniform variables in shader """
    def set_int(self, name, value):   glUniform1i(self._loc(name), value)
    def set_float(self, name, value): glUniform1f(self._loc(name), value)
    def set_bool(self, name, value):  glUniform1i(self._loc(name), value)
    def set_vec2(self, name, value):  glUniform2fv(self._loc(name), 1, glm.value_ptr(value))
    def set_vec3(self, name, value):  glUniform3fv(self._loc(name), 1, glm.value_ptr(value))
    def set_vec4(self, name, value):  glUniform4fv(self._loc(name), 1, glm.value_ptr(value))
    def set_ivec3(self, name, value): glUniform3iv(self._loc(name), 1, glm.value_ptr(value))
    def set_ivec4(self, name, value): glUniform4iv(self._loc(name), 1, glm.value_ptr(value))
    def set_mat3(self, name, value):  glUniformMatrix3fv(self._loc(name), 1, GL_FALSE, glm.value_ptr(value))
    def set_mat4(self, name, value):  glUniformMatrix4fv(self._loc(name), 1, GL_FALSE, glm.value_ptr(value))

    # TODO: Impelement these functions
    # def set_struct(self, name, value, struct_name): glUniform1fv(glGetUniformLocation(self.program, name), f"{struct_name}.Type", value)
    # def set_multiple_float(self, name, value): glUniform1fv(glGetUniformLocation(self.program, name), len(value), value)
    # def set_multiple_vec3(self, name, value):  glUniform3fv(glGetUniformLocation(self.program, name), len(value), glm.value_ptr(value))
    # def set_multiple_vec4(self, name, value):  glUniform4fv(glGetUniformLocation(self.program, name), len(value), glm.value_ptr(value))
    # def set_multiple_ivec3(self, name, value): glUniform3iv(glGetUniformLocation(self.program, name), len(value), glm.value_ptr(value))
    # def set_multiple_ivec4(self, name, value): glUniform4iv(glGetUniformLocation(self.program, name), len(value), glm.value_ptr(value))

    def set_multiple_int(self, name, values):   glUniform1iv(self._loc(name), len(values), values)
    def set_multiple_float(self, name, values): glUniform1fv(self._loc(name), len(values), values)
    def set_multiple_mat4(self, name, values):
        if values is None or len(values) == 0:
            return
        if isinstance(values, np.ndarray):
            arr = np.ascontiguousarray(values, dtype=np.float32)
            glUniformMatrix4fv(self._loc(name), len(arr), GL_TRUE, arr)
        else:
            arr = glm.array(values)
            glUniformMatrix4fv(self._loc(name), len(values), GL_FALSE, arr.ptr)

def _check_shader_compile_error(handle):
    success = glGetShaderiv(handle, GL_COMPILE_STATUS)
    if not success:
        info_log = glGetShaderInfoLog(handle)
        raise Exception("Shader compilation error: " + info_log.decode("utf-8"))

def _check_program_link_error(handle):
    success = glGetProgramiv(handle, GL_LINK_STATUS)
    if not success:
        info_log = glGetProgramInfoLog(handle)
        raise Exception("Shader program linking error: " + info_log.decode("utf-8"))

def _load_shader(filename, shader_type):
    shader_code = _load_code(filename)
    shader = glCreateShader(shader_type)
    
    glShaderSource(shader, shader_code)
    glCompileShader(shader)
    _check_shader_compile_error(shader)
    
    return shader

def _load_code(filename):
    shader_dir_path = os.path.join(AGL_PATH, "shader")
    shader_path = os.path.join(shader_dir_path, filename)
    with open(shader_path, "r") as f:
        code = f.read()
    return code