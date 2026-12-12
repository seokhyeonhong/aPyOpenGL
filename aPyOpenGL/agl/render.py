from __future__ import annotations
from typing import Callable
from enum import Enum

from OpenGL.GL import *
import copy
import glm
import functools
import numpy as np

from . import core
from .material   import Material
from .texture    import Texture, TextureLoader, TextureType
from .text       import FontTexture
from .motion     import Pose
from .mesh       import Mesh
from .model      import Model
from .obj        import Obj
from .const      import *
from .fbx        import FBX

def get_draw_func(render_func):
    if render_func == "phong":
        return functools.partial(Render.draw, pbr=False)
    elif render_func == "pbr":
        return functools.partial(Render.draw, pbr=True)
    else:
        raise Exception(f"Unknown render function: {render_func}")

class RenderMode(Enum):
    eDRAW   = 0
    eSHADOW = 1
    eTEXT   = 2
    eQUEUE  = 3


class _DrawItem:
    __slots__ = (
        "vao",
        "shader",
        "shadow_shader",
        "draw_func",
        "shadow_func",
        "pbr",
        "use_skinning",
        "instance_num",
        "draw_instance_count",
        "model_mat",
        "instance_mats",
        "buffer_xforms",
        "materials_snap",
        "is_transparent",
        "sort_pos",
        "is_floor",
        "grid_color",
        "grid_width",
        "grid_interval",
        "color_mode",
        "uv_repeat",
        "disp_scale",
        "background_intensity",
        "cubemap_tex_id",
        "option_ref",
    )

    def __init__(self, option: RenderOptions):
        self.vao = option._vao
        self.shader = option._shader
        self.shadow_shader = option._shadow_shader
        self.draw_func = option._draw_func
        self.shadow_func = option._shadow_func
        self.pbr = (
            option._draw_func.keywords.get("pbr", True)
            if isinstance(option._draw_func, functools.partial)
            else True
        )

        self.use_skinning = option._use_skinning
        self.instance_num = option._instance_num
        self.cubemap_tex_id = option._cubemap.texture_id if option._draw_func == Render.draw_cubemap else 0

        if self.use_skinning:
            bx = option._buffer_xforms
            self.buffer_xforms = bx.copy() if isinstance(bx, np.ndarray) else list(bx)
            self.model_mat = None
            self.instance_mats = None
            self.draw_instance_count = 1
            self.sort_pos = (
                np.asarray(option._sort_center, dtype=np.float32).copy()
                if option._sort_center is not None
                else np.zeros(3, dtype=np.float32)
            )
        elif self.instance_num == 1:
            T = glm.translate(glm.mat4(1.0), glm.vec3(option._position))
            R = glm.mat4(option._orientation)
            S = glm.scale(glm.mat4(1.0), glm.vec3(option._scale))
            self.model_mat = T * R * S
            self.instance_mats = None
            self.buffer_xforms = None
            self.draw_instance_count = 1
            p = option._position
            self.sort_pos = np.array((p.x, p.y, p.z), dtype=np.float32)
        else:
            mats = Render._build_instance_matrices(option)
            self.instance_mats = mats
            self.model_mat = None
            self.buffer_xforms = None
            self.draw_instance_count = len(mats)
            self.sort_pos = mats[:, 3, :3].mean(axis=0) if len(mats) > 0 else np.zeros(3, dtype=np.float32)

        materials_snap = []
        is_transparent = False
        if self.cubemap_tex_id == 0:
            num_materials = min(len(option._materials), MAX_MATERIAL_NUM)
            for i in range(num_materials):
                m = option._materials[i]
                if m.alpha < 0.999:
                    is_transparent = True
                materials_snap.append((
                    glm.vec4(m.albedo, m.alpha),
                    m.metallic,
                    m.roughness,
                    m.ao,
                    glm.vec3(m.diffuse),
                    glm.vec3(m.specular),
                    m.shininess,
                    (
                        m.albedo_map.texture_id,
                        m.normal_map.texture_id,
                        m.disp_map.texture_id,
                        m.metallic_map.texture_id,
                        m.roughness_map.texture_id,
                        m.ao_map.texture_id,
                    ),
                ))
        self.materials_snap = materials_snap
        self.is_transparent = is_transparent

        self.is_floor = option._is_floor
        self.grid_color = glm.vec3(option._grid_color) if option._is_floor else option._grid_color
        self.grid_width = option._grid_width
        self.grid_interval = option._grid_interval
        self.color_mode = option._color_mode
        self.uv_repeat = option._uv_repeat
        self.disp_scale = option._disp_scale
        self.background_intensity = option._background_intensity
        self.option_ref = option

class RenderInfo:
    sky_color          = glm.vec4(1.0)
    cam_position       = glm.vec3(0.0)
    cam_projection     = glm.mat4(1.0)
    cam_view           = glm.mat4(1.0)
    light_vectors      = [glm.vec4(0.0)]
    light_colors       = [glm.vec3(1.0)]
    light_attenuations = [glm.vec3(0.0)]
    light_matrix       = glm.mat4(1.0)
    width              = 1920
    height             = 1080

""" Global rendering state and functions """
class Render:
    # rendering state
    render_mode  = RenderMode.eDRAW
    render_info  = RenderInfo()
    font_texture = None

    # shaders
    primitive_shader: core.Shader = None
    lbs_shader: core.Shader       = None
    text_shader: core.Shader      = None
    cubemap_shader: core.Shader   = None
    shadow_shader: core.Shader    = None
    equirect_shader: core.Shader  = None
    shaders: list[core.Shader]    = []

    # shadow map
    shadowmap_fbo        = None
    shadowmap_texture_id = None

    # irradiance map
    irradiance_map = None

    # VAO cache & GPU buffers
    vao_cache = {}
    _axis_model = None
    _scene_ubo = None
    _scene_ubo_data = np.zeros(88, dtype=np.float32)
    _instance_ssbo = None
    _instance_ssbo_capacity = 0
    _queue = []

    @staticmethod
    def _ensure_scene_ubo():
        if Render._scene_ubo is None:
            ubo = int(glGenBuffers(1))
            glBindBuffer(GL_UNIFORM_BUFFER, ubo)
            glBufferData(GL_UNIFORM_BUFFER, Render._scene_ubo_data.nbytes, None, GL_DYNAMIC_DRAW)
            glBindBuffer(GL_UNIFORM_BUFFER, 0)
            Render._scene_ubo = ubo
        glBindBufferBase(GL_UNIFORM_BUFFER, 0, Render._scene_ubo)

    @staticmethod
    def _upload_instance_matrices(mats_col_major: np.ndarray):
        n = len(mats_col_major)
        if n == 0:
            return
        if Render._instance_ssbo is None:
            Render._instance_ssbo = int(glGenBuffers(1))
            Render._instance_ssbo_capacity = 0

        glBindBuffer(GL_SHADER_STORAGE_BUFFER, Render._instance_ssbo)
        if n > Render._instance_ssbo_capacity:
            new_cap = max(n, Render._instance_ssbo_capacity * 2, 256)
            glBufferData(GL_SHADER_STORAGE_BUFFER, new_cap * 64, None, GL_DYNAMIC_DRAW)
            Render._instance_ssbo_capacity = new_cap
        arr = np.ascontiguousarray(mats_col_major, dtype=np.float32)
        glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, arr.nbytes, arr)
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0)
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, Render._instance_ssbo)

    @staticmethod
    def _to_vec3_array(val, n):
        if isinstance(val, glm.vec3):
            return np.broadcast_to(np.array((val.x, val.y, val.z), dtype=np.float32), (n, 3)), None
        if isinstance(val, np.ndarray):
            arr = np.asarray(val, dtype=np.float32)
            if arr.ndim == 1:
                return np.broadcast_to(arr, (n, 3)), None
            m = min(n, len(arr))
            return arr[:m], m
        if isinstance(val, (list, tuple)):
            if len(val) == 3 and isinstance(val[0], (int, float, np.number)):
                return np.broadcast_to(np.asarray(val, dtype=np.float32), (n, 3)), None
            m = min(n, len(val))
            if m == 0:
                return np.empty((0, 3), dtype=np.float32), 0
            return np.asarray(val[:m], dtype=np.float32).reshape(m, 3), m
        arr = np.asarray(val, dtype=np.float32)
        if arr.ndim == 1:
            return np.broadcast_to(arr, (n, 3)), None
        m = min(n, len(arr))
        return arr[:m], m

    @staticmethod
    def _to_mat3_array(val, n):
        if isinstance(val, glm.mat3):
            return np.broadcast_to(np.array(val, dtype=np.float32), (n, 3, 3)), None
        if isinstance(val, np.ndarray):
            arr = np.asarray(val, dtype=np.float32)
            if arr.ndim == 2:
                return np.broadcast_to(arr, (n, 3, 3)), None
            m = min(n, len(arr))
            return arr[:m], m
        if isinstance(val, (list, tuple)):
            m = min(n, len(val))
            if m == 0:
                return np.empty((0, 3, 3), dtype=np.float32), 0
            return np.array([np.asarray(x, dtype=np.float32) for x in val[:m]], dtype=np.float32).reshape(m, 3, 3), m
        arr = np.asarray(val, dtype=np.float32)
        if arr.ndim == 2:
            return np.broadcast_to(arr, (n, 3, 3)), None
        m = min(n, len(arr))
        return arr[:m], m

    @staticmethod
    def _build_instance_matrices(option: RenderOptions) -> np.ndarray:
        n = option._instance_num
        pos, p_cnt = Render._to_vec3_array(option._position, n)
        rot, r_cnt = Render._to_mat3_array(option._orientation, n)
        scl, s_cnt = Render._to_vec3_array(option._scale, n)

        counts = [c for c in (p_cnt, r_cnt, s_cnt) if c is not None]
        count = min(counts) if counts else n
        if count <= 0:
            return np.empty((0, 4, 4), dtype=np.float32)

        pos = pos[:count]
        rot = rot[:count]
        scl = scl[:count]

        mats = np.zeros((count, 4, 4), dtype=np.float32)
        mats[:, :3, :3] = rot.swapaxes(-1, -2) * scl[:, :, None]
        mats[:, 3, :3] = pos
        mats[:, 3, 3] = 1.0
        return mats

    @staticmethod
    def initialize_shaders():
        Render.primitive_shader = core.Shader("vert.vs", "frag.fs")
        Render.lbs_shader       = Render.primitive_shader
        Render.text_shader      = core.Shader("text.vs", "text.fs")
        Render.cubemap_shader   = core.Shader("cubemap.vs", "cubemap.fs")
        Render.shadow_shader    = core.Shader("shadow.vs", "shadow.fs")
        Render.equirect_shader  = core.Shader("equirect.vs", "equirect.fs")

        # shadow map & UBO
        Render.shadowmap_fbo, Render.shadowmap_texture_id = TextureLoader.generate_shadow_buffer()
        Render._ensure_scene_ubo()

        # irradiance map
        Render.irradiance_map = TextureLoader.load_irradiance_map(BACKGROUND_TEXTURE_FILE, Render.equirect_shader)

        # list of all shaders
        Render.shaders = [
            Render.primitive_shader,
            Render.shadow_shader,
            Render.text_shader,
            Render.cubemap_shader,
            Render.equirect_shader
        ]
    
    @staticmethod
    def sky_color():
        return Render.render_info.sky_color
    
    @staticmethod
    def set_render_mode(mode):
        if mode == RenderMode.eSHADOW:
            glBindFramebuffer(GL_FRAMEBUFFER, Render.shadowmap_fbo)
        else:
            glBindFramebuffer(GL_FRAMEBUFFER, 0)
        Render.render_mode = mode

    @staticmethod
    def _primitive(key, factory, render_mode):
        vao = Render.vao_cache.get(key)
        if vao is None:
            vao = Render.vao_cache[key] = factory()
        return RenderOptions(vao, Render.primitive_shader, get_draw_func(render_mode), Render.shadow_shader, Render.draw_shadow)

    @staticmethod
    def cube(render_mode="pbr"):
        return Render._primitive("cube", core.Cube, render_mode)

    @staticmethod
    def sphere(radius=0.5, stacks=16, sectors=16, render_mode="pbr"):
        return Render._primitive(f"sphere-{radius}-{stacks}-{sectors}", lambda: core.Sphere(radius, stacks, sectors), render_mode)
    
    @staticmethod
    def cone(radius=0.5, height=1, sectors=16, render_mode="pbr"):
        return Render._primitive(f"cone-{radius}-{height}-{sectors}", lambda: core.Cone(radius, height, sectors), render_mode)

    @staticmethod
    def plane(width=1.0, height=1.0, render_mode="pbr"):
        return Render._primitive(f"plane-{width}-{height}", lambda: core.Plane(width, height), render_mode)
    
    @staticmethod
    def cylinder(radius=0.5, height=1, sectors=16, render_mode="pbr"):
        return Render._primitive(f"cylinder-{radius}-{height}-{sectors}", lambda: core.Cylinder(radius, height, sectors), render_mode)

    @staticmethod
    def arrow(render_mode="pbr"):
        return Render._primitive("arrow", core.Arrow, render_mode)
    
    @staticmethod
    def pyramid(radius=0.5, height=1.0, sectors=4, render_mode="pbr"):
        return Render._primitive(f"pyramid-{radius}-{height}-{sectors}", lambda: core.Pyramid(radius, height, sectors), render_mode)

    @staticmethod
    def heightmap(heightmap, render_mode="pbr"):
        return RenderOptions(heightmap.vao, Render.primitive_shader, get_draw_func(render_mode), Render.shadow_shader, Render.draw_shadow)
    
    @staticmethod
    def obj(filename, render_mode="pbr", scale=0.01):
        obj = Obj(filename, scale=scale)
        ro = RenderOptions(obj, Render.primitive_shader, get_draw_func(render_mode), Render.shadow_shader, Render.draw_shadow)
        ro.materials(obj.materials)
        return ro

    @staticmethod
    def mesh(mesh: Mesh, render_mode="pbr"):
        if mesh.use_skinning:
            ro = RenderOptions(mesh.mesh_gl.vao, Render.lbs_shader, get_draw_func(render_mode), Render.shadow_shader, Render.draw_shadow)
            ro.skinning(True).buffer_xforms(mesh.buffer)
            ro._sort_center = mesh.world_center
        else:
            ro = RenderOptions(mesh.mesh_gl.vao, Render.primitive_shader, get_draw_func(render_mode), Render.shadow_shader, Render.draw_shadow)

        ro.materials(mesh.materials)
        return ro

    @staticmethod
    def model(model: Model, render_mode="pbr"):
        meshes = model.meshes
        rov = []
        for mesh in meshes:
            rov.append(Render.mesh(mesh, render_mode))

        return RenderOptionsVec(rov)
    
    @staticmethod
    def skeleton(pose: Pose, render_mode="pbr"):
        skel = pose._skeleton
        skeleton_xforms = pose._skeleton_xforms
        n_bones = skel.num_joints - 1

        ro = Render.pyramid(radius=1, height=1, render_mode=render_mode).instance_num(n_bones)
        if n_bones > 0:
            local_lens = np.linalg.norm(skel._local_pos[1:], axis=-1)
            radii = np.clip(local_lens, 0.1, 1.0) * 0.1
            scales = np.column_stack((radii, local_lens, radii)).astype(np.float32)
            ro.position(skeleton_xforms[:, :3, 3]).orientation(skeleton_xforms[:, :3, :3]).scale(scales)
        ro.albedo([0, 1, 1]).color_mode(True)

        return ro

    @staticmethod
    def axis(render_mode="pbr"):
        if Render._axis_model is None:
            Render._axis_model = FBX(AXIS_MODEL_PATH, scale=0.01).model()
        rov = []
        for mesh in Render._axis_model.meshes:
            ro = RenderOptions(mesh.mesh_gl.vao, Render.primitive_shader, get_draw_func(render_mode), None, None)
            ro.materials([copy.deepcopy(m) for m in mesh.materials])
            rov.append(ro)
        return RenderOptionsVec(rov)

    @staticmethod
    def text(t="", color=glm.vec3(0), line_space=1.0):
        if Render.font_texture is None:
            Render.font_texture = FontTexture()

        res = RenderOptions(core.VAO(), Render.text_shader, functools.partial(Render.draw_text, on_screen=False))
        return res.text(str(t), line_space=line_space).albedo(color)

    @staticmethod
    def text_on_screen(t="", color=glm.vec3(0), line_space=1.0):
        if Render.font_texture is None:
            Render.font_texture = FontTexture()

        res = RenderOptions(core.VAO(), Render.text_shader, functools.partial(Render.draw_text, on_screen=True))
        return res.text(str(t), line_space=line_space).albedo(color)

    @staticmethod
    def cubemap(dirname):
        ro = RenderOptions(core.Cubemap(), Render.cubemap_shader, Render.draw_cubemap)
        ro.cubemap(dirname)
        return ro

    @staticmethod
    def _upload_transform(option: RenderOptions, shader: core.Shader):
        shader.set_bool("uIsSkinned", option._use_skinning)
        if option._use_skinning:
            shader.set_multiple_mat4("uLbsJoints", option._buffer_xforms)
            option._draw_instance_count = 1
        else:
            shader.set_int("uInstanceNum", option._instance_num)
            if option._instance_num == 1:
                T = glm.translate(glm.mat4(1.0), glm.vec3(option._position))
                R = glm.mat4(option._orientation)
                S = glm.scale(glm.mat4(1.0), glm.vec3(option._scale))
                shader.set_mat4("uModel", T * R * S)
                option._draw_instance_count = 1
            else:
                mats = Render._build_instance_matrices(option)
                Render._upload_instance_matrices(mats)
                option._draw_instance_count = len(mats)

    @staticmethod
    def begin_frame():
        Render._queue = []
        Render.render_mode = RenderMode.eQUEUE

    @staticmethod
    def enqueue(option: RenderOptions):
        if option is None or option._shader is None:
            return
        Render._queue.append(_DrawItem(option))

    @staticmethod
    def _upload_item_transform(item: _DrawItem, shader: core.Shader):
        shader.set_bool("uIsSkinned", item.use_skinning)
        if item.use_skinning:
            shader.set_multiple_mat4("uLbsJoints", item.buffer_xforms)
        else:
            shader.set_int("uInstanceNum", item.instance_num)
            if item.instance_num == 1:
                shader.set_mat4("uModel", item.model_mat)
            else:
                Render._upload_instance_matrices(item.instance_mats)

    @staticmethod
    def _draw_vao_raw(vao: core.VAO, instance_num: int, draw_count: int):
        if draw_count <= 0:
            return
        glBindVertexArray(vao.id)
        if instance_num == 1:
            glDrawElements(GL_TRIANGLES, len(vao.indices), GL_UNSIGNED_INT, None)
        else:
            glDrawElementsInstanced(GL_TRIANGLES, len(vao.indices), GL_UNSIGNED_INT, None, draw_count)
        glBindVertexArray(0)

    @staticmethod
    def _draw_vao(option: RenderOptions):
        count = getattr(option, "_draw_instance_count", option._instance_num)
        Render._draw_vao_raw(option._vao, option._instance_num, count)

    @staticmethod
    def _bind_materials_and_draw(
        shader: core.Shader,
        vao: core.VAO,
        instance_num: int,
        draw_count: int,
        pbr: bool,
        bg_intensity: float,
        materials_snap,
        is_floor: bool,
        grid_color,
        grid_width: float,
        grid_interval: float,
        color_mode: bool,
        uv_repeat,
        disp_scale: float,
        bind_global_textures: bool = True,
    ):
        if shader.is_texture_updated is False:
            shader.set_int("uIrradianceMap", 0)
            shader.set_int("uShadowMap", 1)
            shader.set_multiple_int("uTextures", [i + 2 for i in range(MAX_MATERIAL_TEXTURES)])
            shader.is_texture_updated = True

        if bind_global_textures:
            if Render.irradiance_map is None:
                Render.irradiance_map = TextureLoader.load_irradiance_map(BACKGROUND_TEXTURE_FILE, Render.equirect_shader)
            glActiveTexture(GL_TEXTURE0)
            glBindTexture(GL_TEXTURE_CUBE_MAP, Render.irradiance_map.texture_id)
            glActiveTexture(GL_TEXTURE1)
            glBindTexture(GL_TEXTURE_2D, Render.shadowmap_texture_id)

        shader.set_float("uIrradianceMapIntensity", bg_intensity)

        texture_count = 0

        def gl_set_texture(tex_id):
            nonlocal texture_count
            if tex_id == 0 or texture_count >= MAX_MATERIAL_TEXTURES:
                return -1
            idx_on_shader = texture_count
            glActiveTexture(GL_TEXTURE2 + idx_on_shader)
            glBindTexture(GL_TEXTURE_2D, tex_id)
            texture_count += 1
            return idx_on_shader

        for i, mat in enumerate(materials_snap):
            albedo_v4, metallic, roughness, ao, diffuse, specular, shininess, tids = mat
            tex_id = glm.ivec3(
                gl_set_texture(tids[0]),
                gl_set_texture(tids[1]),
                gl_set_texture(tids[2]),
            )
            if pbr:
                pbr_tex_id = glm.ivec3(
                    gl_set_texture(tids[3]),
                    gl_set_texture(tids[4]),
                    gl_set_texture(tids[5]),
                )
            else:
                pbr_tex_id = glm.ivec3(-1)

            shader.set_vec4(f"uMaterial[{i}].albedo", albedo_v4)
            shader.set_ivec3(f"uMaterial[{i}].textureID", tex_id)
            shader.set_ivec3(f"uMaterial[{i}].pbrTextureID", pbr_tex_id)

            if pbr:
                shader.set_float(f"uMaterial[{i}].metallic", metallic)
                shader.set_float(f"uMaterial[{i}].roughness", roughness)
                shader.set_float(f"uMaterial[{i}].ao", ao)
            else:
                shader.set_vec3(f"uMaterial[{i}].diffuse", diffuse)
                shader.set_vec3(f"uMaterial[{i}].specular", specular)
                shader.set_float(f"uMaterial[{i}].shininess", shininess)

        shader.set_bool("uIsFloor", is_floor)
        shader.set_vec3("uGridColor", grid_color)
        shader.set_float("uGridWidth", grid_width)
        shader.set_float("uGridInterval", grid_interval)

        shader.set_bool("uColorMode", color_mode)
        shader.set_vec2("uvScale", uv_repeat)
        shader.set_float("uDispScale", disp_scale)

        Render._draw_vao_raw(vao, instance_num, draw_count)

    @staticmethod
    def _draw_item_shadow(item: _DrawItem, active_shader):
        if item.shadow_func is None or item.shadow_shader is None:
            return active_shader
        if item.shadow_func != Render.draw_shadow:
            item.shadow_func(item.option_ref, item.shadow_shader)
            return None
        if item.shadow_shader is not active_shader:
            item.shadow_shader.use()
            active_shader = item.shadow_shader
        Render._upload_item_transform(item, item.shadow_shader)
        Render._draw_vao_raw(item.vao, item.instance_num, item.draw_instance_count)
        return active_shader

    @staticmethod
    def _draw_item_color(item: _DrawItem, active_shader):
        if item.cubemap_tex_id != 0:
            if item.shader is not active_shader:
                item.shader.use()
                active_shader = item.shader
            P = Render.render_info.cam_projection
            V = glm.mat4(glm.mat3(Render.render_info.cam_view))
            item.shader.set_mat4("PV", P * V)
            item.shader.set_int("uSkybox", 0)
            glActiveTexture(GL_TEXTURE0)
            glBindTexture(GL_TEXTURE_CUBE_MAP, item.cubemap_tex_id)
            glBindVertexArray(item.vao.id)
            glDrawArrays(GL_TRIANGLES, 0, 36)
            glBindVertexArray(0)
            glBindTexture(GL_TEXTURE_CUBE_MAP, Render.irradiance_map.texture_id)
            return active_shader

        if item.draw_func != Render.draw and not (
            isinstance(item.draw_func, functools.partial) and item.draw_func.func == Render.draw
        ):
            item.draw_func(item.option_ref, item.shader)
            return None

        shader = item.shader
        if shader is not active_shader:
            shader.use()
            active_shader = shader
        shader.set_bool("uPBR", item.pbr)
        Render._upload_item_transform(item, shader)
        Render._bind_materials_and_draw(
            shader,
            item.vao,
            item.instance_num,
            item.draw_instance_count,
            item.pbr,
            item.background_intensity,
            item.materials_snap,
            item.is_floor,
            item.grid_color,
            item.grid_width,
            item.grid_interval,
            item.color_mode,
            item.uv_repeat,
            item.disp_scale,
            bind_global_textures=False,
        )
        return active_shader

    @staticmethod
    def flush_shadow():
        Render.set_render_mode(RenderMode.eSHADOW)
        glViewport(0, 0, SHADOW_MAP_SIZE, SHADOW_MAP_SIZE)
        glClear(GL_DEPTH_BUFFER_BIT)
        active_shader = None
        glCullFace(GL_FRONT)
        try:
            for item in Render._queue:
                active_shader = Render._draw_item_shadow(item, active_shader)
        finally:
            glCullFace(GL_BACK)

    @staticmethod
    def flush_scene(width, height):
        Render.set_render_mode(RenderMode.eDRAW)
        glViewport(0, 0, width, height)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        if Render.irradiance_map is None:
            Render.irradiance_map = TextureLoader.load_irradiance_map(BACKGROUND_TEXTURE_FILE, Render.equirect_shader)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_CUBE_MAP, Render.irradiance_map.texture_id)
        glActiveTexture(GL_TEXTURE1)
        glBindTexture(GL_TEXTURE_2D, Render.shadowmap_texture_id)

        cam_pos = Render.render_info.cam_position
        cx, cy, cz = cam_pos.x, cam_pos.y, cam_pos.z
        opaque = []
        transparent = []
        for item in Render._queue:
            if item.is_transparent:
                sp = item.sort_pos
                dx = float(sp[0]) - cx
                dy = float(sp[1]) - cy
                dz = float(sp[2]) - cz
                transparent.append((dx * dx + dy * dy + dz * dz, item))
            else:
                opaque.append(item)

        active_shader = None
        for item in opaque:
            active_shader = Render._draw_item_color(item, active_shader)

        if transparent:
            transparent.sort(key=lambda pair: pair[0], reverse=True)
            glDepthMask(GL_FALSE)
            try:
                for _, item in transparent:
                    active_shader = Render._draw_item_color(item, active_shader)
            finally:
                glDepthMask(GL_TRUE)

        Render._queue = []

    @staticmethod
    def draw(option: RenderOptions, shader: core.Shader, pbr=True):
        if option is None or shader is None:
            return
        if Render.render_mode != RenderMode.eDRAW:
            return

        shader.use()
        shader.set_bool("uPBR", pbr)
        Render._upload_transform(option, shader)

        num_materials = min(len(option._materials), MAX_MATERIAL_NUM)
        materials_snap = [
            (
                glm.vec4(m.albedo, m.alpha),
                m.metallic,
                m.roughness,
                m.ao,
                m.diffuse,
                m.specular,
                m.shininess,
                (
                    m.albedo_map.texture_id,
                    m.normal_map.texture_id,
                    m.disp_map.texture_id,
                    m.metallic_map.texture_id,
                    m.roughness_map.texture_id,
                    m.ao_map.texture_id,
                ),
            )
            for m in option._materials[:num_materials]
        ]

        Render._bind_materials_and_draw(
            shader,
            option._vao,
            option._instance_num,
            getattr(option, "_draw_instance_count", option._instance_num),
            pbr,
            option._background_intensity,
            materials_snap,
            option._is_floor,
            option._grid_color,
            option._grid_width,
            option._grid_interval,
            option._color_mode,
            option._uv_repeat,
            option._disp_scale,
        )

    @staticmethod
    def draw_shadow(option: RenderOptions, shader: core.Shader):
        if option is None or shader is None:
            return
        if Render.render_mode != RenderMode.eSHADOW:
            return

        shader.use()
        Render._upload_transform(option, shader)

        # final rendering
        glCullFace(GL_FRONT)
        Render._draw_vao(option)
        glCullFace(GL_BACK)

    @staticmethod
    def draw_text(option: RenderOptions, shader: core.Shader, on_screen=False):
        if option is None or shader is None:
            return
        if Render.render_mode != RenderMode.eTEXT:
            return
        
        if on_screen:
            glDisable(GL_DEPTH_TEST)
            x = option._position.x * Render.render_info.width
            y = option._position.y * Render.render_info.height
            scale = option._scale.x * (Render.render_info.width / 3840)
        else:
            x = 0
            y = 0
            scale = option._scale.x / TEXT_RESOLUTION

        # shader settings
        shader.use()
        
        if on_screen:
            PVM = glm.ortho(0, Render.render_info.width, 0, Render.render_info.height)
        else:
            PV = Render.render_info.cam_projection * Render.render_info.cam_view
            M = glm.translate(glm.mat4(1.0), glm.vec3(option._position))\
                * glm.mat4(option._orientation)\
                * glm.scale(glm.mat4(1.0), glm.vec3(option._scale)) # translation * rotation * scale
            PVM = PV * M

        shader.set_mat4("uPVM", PVM)
        shader.set_int("uFontTexture", 0)
        shader.set_vec3("uTextColor", option._materials[0].albedo.xyz)

        glActiveTexture(GL_TEXTURE0)
        glBindVertexArray(Render.font_texture.vao)
        glBindBuffer(GL_ARRAY_BUFFER, Render.font_texture.vbo)
        vertices = np.empty(24, dtype=np.float32)

        for c in option._text:
            if c == "\n":
                y -= TEXT_RESOLUTION * scale * option._line_space
                x = option._position.x * Render.render_info.width if on_screen else 0
                continue
            
            ch = Render.font_texture.character(c)

            xpos = x + ch.bearing.x * scale
            ypos = y - (ch.size.y - ch.bearing.y) * scale

            w = ch.size.x * scale
            h = ch.size.y * scale

            vertices[:] = (
                xpos,     ypos + h,   0.0, 0.0,
                xpos,     ypos,       0.0, 1.0,
                xpos + w, ypos,       1.0, 1.0,

                xpos,     ypos + h,   0.0, 0.0,
                xpos + w, ypos,       1.0, 1.0,
                xpos + w, ypos + h,   1.0, 0.0,
            )

            # render glyph texture
            glBindTexture(GL_TEXTURE_2D, ch.texture_id)

            # update content of VBO memory
            glBufferSubData(GL_ARRAY_BUFFER, 0, vertices.nbytes, vertices)

            # render quad
            glDrawArrays(GL_TRIANGLES, 0, 6)

            x += (ch.advance >> 6) * scale
        
        glBindBuffer(GL_ARRAY_BUFFER, 0)
        glBindTexture(GL_TEXTURE_2D, 0)
        glBindVertexArray(0)

        if on_screen:
            glEnable(GL_DEPTH_TEST)

    @staticmethod
    def draw_cubemap(option: RenderOptions, shader: core.Shader):
        if option is None or shader is None:
            return
        if Render.render_mode != RenderMode.eDRAW:
            return
        if option._cubemap.texture_id == 0:
            return
        
        shader.use()

        # update view
        P = Render.render_info.cam_projection
        V = glm.mat4(glm.mat3(Render.render_info.cam_view))
        shader.set_mat4("PV", P * V)

        # set textures
        shader.set_int("uSkybox", 0)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_CUBE_MAP, option._cubemap.texture_id)

        # final rendering
        glBindVertexArray(option._vao.id)
        glDrawArrays(GL_TRIANGLES, 0, 36)

        # unbind vao
        glBindVertexArray(0)

    @staticmethod
    def update_render_view(app, width, height):
        cam = app.camera
        lights = app.lights

        Render.render_info.cam_position       = cam.position
        Render.render_info.cam_projection     = cam.get_projection_matrix(width, height)
        Render.render_info.cam_view           = cam.get_view_matrix()
        Render.render_info.light_vectors      = [light.vector for light in lights]
        Render.render_info.light_colors       = [light.color * light.intensity for light in lights]
        Render.render_info.light_attenuations = [light.attenuation for light in lights]
        if len(lights) > 0:
            if getattr(lights[0], "follow_camera", False):
                lights[0].update_focus(cam.focus_position)
            Render.render_info.light_matrix   = lights[0].get_view_projection_matrix(SHADOW_MAP_SIZE)
        else:
            Render.render_info.light_matrix   = glm.mat4(1.0)
        Render.render_info.width              = width
        Render.render_info.height             = height

        for s in Render.shaders:
            s.is_view_updated = False

        Render._ensure_scene_ubo()
        ubo_data = Render._scene_ubo_data
        ubo_data.fill(0.0)
        pv = Render.render_info.cam_projection * Render.render_info.cam_view
        ubo_data[0:16] = np.array(pv, dtype=np.float32).T.ravel()
        ubo_data[16:32] = np.array(Render.render_info.light_matrix, dtype=np.float32).T.ravel()
        cp = Render.render_info.cam_position
        ubo_data[32], ubo_data[33], ubo_data[34] = cp.x, cp.y, cp.z
        sc = Render.render_info.sky_color
        light_num = min(len(Render.render_info.light_vectors), MAX_LIGHT_NUM)
        ubo_data[36], ubo_data[37], ubo_data[38], ubo_data[39] = sc.x, sc.y, sc.z, float(light_num)
        for i in range(light_num):
            lv = Render.render_info.light_vectors[i]
            lc = Render.render_info.light_colors[i]
            la = Render.render_info.light_attenuations[i]
            v_off = 40 + 4 * i
            c_off = 56 + 4 * i
            a_off = 72 + 4 * i
            ubo_data[v_off], ubo_data[v_off + 1], ubo_data[v_off + 2], ubo_data[v_off + 3] = lv.x, lv.y, lv.z, lv.w
            ubo_data[c_off], ubo_data[c_off + 1], ubo_data[c_off + 2] = lc.x, lc.y, lc.z
            ubo_data[a_off], ubo_data[a_off + 1], ubo_data[a_off + 2] = la.x, la.y, la.z

        glBindBuffer(GL_UNIFORM_BUFFER, Render._scene_ubo)
        glBufferSubData(GL_UNIFORM_BUFFER, 0, ubo_data.nbytes, ubo_data)
        glBindBuffer(GL_UNIFORM_BUFFER, 0)
    
    @staticmethod
    def clear():
        Render._queue = []
        glBindVertexArray(0)
        glBindFramebuffer(GL_FRAMEBUFFER, 0)
        glBindBuffer(GL_UNIFORM_BUFFER, 0)
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0)
        glUseProgram(0)

        for vao in Render.vao_cache.values():
            if vao is not None:
                vao.clear()
        Render.vao_cache = {}

        if Render._axis_model is not None:
            for mesh in Render._axis_model.meshes:
                if mesh.mesh_gl is not None and mesh.mesh_gl.vao is not None:
                    mesh.mesh_gl.vao.clear()
            Render._axis_model = None

        if Render.font_texture is not None:
            Render.font_texture.clear()
            Render.font_texture = None

        if Render.shadowmap_fbo:
            glDeleteFramebuffers(1, [int(Render.shadowmap_fbo)])
            Render.shadowmap_fbo = None
        if Render.shadowmap_texture_id:
            glDeleteTextures([int(Render.shadowmap_texture_id)])
            Render.shadowmap_texture_id = None

        bufs = []
        if Render._scene_ubo:
            bufs.append(int(Render._scene_ubo))
            Render._scene_ubo = None
        if Render._instance_ssbo:
            bufs.append(int(Render._instance_ssbo))
            Render._instance_ssbo = None
            Render._instance_ssbo_capacity = 0
        if bufs:
            glDeleteBuffers(len(bufs), bufs)

        for shader in Render.shaders:
            if shader is not None:
                shader.clear()
        Render.shaders = []
        Render.primitive_shader = None
        Render.lbs_shader = None
        Render.text_shader = None
        Render.cubemap_shader = None
        Render.shadow_shader = None
        Render.equirect_shader = None

        Render.irradiance_map = None
        TextureLoader.clear()

""" Rendering options for a primitive (e.g. position, orientation, material, etc.) """
class RenderOptions:
    def __init__(
        self,
        vao: core.VAO,
        shader: core.Shader,
        draw_func: Callable[[RenderOptions, core.Shader], None],
        shadow_shader: core.Shader = None,
        shadow_func: Callable[[RenderOptions, core.Shader], None] = None,
    ):
        self._vao           = vao
        self._shader        = shader
        self._shadow_shader = shadow_shader

        # transformation
        self._position      = glm.vec3(0.0)
        self._orientation   = glm.mat3(1.0)
        self._scale         = glm.vec3(1.0)

        # joint
        self._use_skinning  = False
        self._buffer_xforms = []

        # material
        self._materials     = [Material()]
        self._cubemap       = Texture()
        self._uv_repeat     = glm.vec2(1.0)
        self._disp_scale    = 0.0001
        self._color_mode    = False

        # grid and environment
        self._is_floor      = False
        self._grid_color    = glm.vec3(0.0)
        self._grid_width    = 1.0
        self._grid_interval = 1.0
        self._background_intensity = 1.0

        # text
        self._text          = ""
        self._line_space    = 1.0

        # visibility
        self._visible       = True
        self._draw_func     = draw_func
        self._shadow_func   = shadow_func

        # instancing & sorting
        self._instance_num  = 1
        self._sort_center   = None

    def draw(self):
        if not self._visible:
            return

        if Render.render_mode == RenderMode.eQUEUE:
            Render.enqueue(self)
        elif Render.render_mode == RenderMode.eSHADOW:
            if self._shadow_func is not None:
                self._shadow_func(self, self._shadow_shader)
        else:
            self._draw_func(self, self._shader)

    def position(self, position):
        if self._instance_num == 1:
            self._position = glm.vec3(position)
        else:
            self._position = position
        return self

    def orientation(self, orientation):
        if self._instance_num == 1:
            self._orientation = glm.mat3(orientation)
        else:
            self._orientation = orientation
        return self
    
    def transform(self, position, orientation):
        if self._instance_num == 1:
            self._position = glm.vec3(position)
            self._orientation = glm.mat3(orientation)
        else:
            self._position = position
            self._orientation = orientation
        return self
    
    def scale(self, scale):
        if self._instance_num == 1:
            self._scale = glm.vec3(scale)
        else:
            self._scale = scale
        return self
    
    def _get_material(self, material_id):
        if len(self._materials) == 0:
            self._materials.append(Material())
            material_id = 0
        return self._materials[material_id] if material_id < len(self._materials) else None

    def albedo(self, color, material_id=0):
        mat = self._get_material(material_id)
        if mat is not None:
            mat.albedo = glm.vec3(color)
            mat.albedo_map.texture_id = 0
        return self
    
    def metallic(self, metallic, material_id=0):
        mat = self._get_material(material_id)
        if mat is not None:
            mat.metallic = metallic
        return self
    
    def roughness(self, roughness, material_id=0):
        mat = self._get_material(material_id)
        if mat is not None:
            mat.roughness = roughness
        return self

    def material(self, material, material_id=0):
        if len(self._materials) == 0:
            self._materials.append(Material())
            material_id = 0
        
        if material_id < len(self._materials):
            self._materials[material_id] = material

        return self
    
    def materials(self, materials):
        self._materials = materials
        return self
    
    def text_color(self, color):
        return self.albedo(color)

    def texture(self, filename, texture_type=TextureType.eALBEDO, material_id=0):
        mat = self._get_material(material_id)
        if mat is not None:
            mat.set_texture(TextureLoader.load(filename), texture_type)
        return self
    
    def cubemap(self, dirname):
        self._cubemap = TextureLoader.load_cubemap(dirname)
        return self

    def floor(self, is_floor, line_width=1.0, line_interval=1.0, line_color=glm.vec3(0.0)):
        self._is_floor = is_floor
        self._grid_color = line_color
        self._grid_width = line_width
        self._grid_interval = line_interval
        return self
    
    def background(self, background_intensity):
        self._background_intensity = min(max(background_intensity, 0.0), 1.0)
        return self
    
    def skinning(self, use_skinning):
        self._use_skinning = use_skinning
        return self
    
    def buffer_xforms(self, buffer_xforms):
        if len(buffer_xforms) > MAX_JOINT_NUM:
            print(f"Joint number exceeds the limit: {len(buffer_xforms)} > {MAX_JOINT_NUM}")
            buffer_xforms = buffer_xforms[:MAX_JOINT_NUM]
            
        self._buffer_xforms = buffer_xforms
        return self
    
    def uv_repeat(self, u, v=None):
        if v is None:
            self._uv_repeat = glm.vec2(u)
        else:
            self._uv_repeat = glm.vec2(u, v)
        return self

    def disp_scale(self, scale):
        self._disp_scale = scale
        return self
    
    def text(self, text, line_space=1.0):
        self._text = str(text)
        self._line_space = line_space
        return self
    
    def alpha(self, alpha, material_id=None):
        if material_id is None:
            if len(self._materials) == 0:
                self._materials.append(Material())
            for mat in self._materials:
                mat.set_alpha(alpha)
        else:
            mat = self._get_material(material_id)
            if mat is not None:
                mat.set_alpha(alpha)
        return self
    
    def color_mode(self, color_mode):
        self._color_mode = color_mode
        return self
    
    def switch_visible(self):
        self._visible = not self._visible
        return self
    
    def no_shadow(self):
        self._shadow_shader = None
        self._shadow_func = None
        return self
    
    def shadow(self):
        self._shadow_shader = Render.shadow_shader
        self._shadow_func = Render.draw_shadow
        return self

    def cast_shadow(self, enabled=True):
        return self.shadow() if enabled else self.no_shadow()
    
    def visible(self, visible):
        self._visible = visible
        return self
    
    def instance_num(self, num):
        self._instance_num = max(int(num), 1)
        return self

""" Multiple rendering options for a primitive """
class RenderOptionsVec:
    def __init__(self, options: list[RenderOptions]):
        self.options = options

    def draw(self):
        for option in self.options:
            option.draw()

    def switch_visible(self):
        for option in self.options:
            option.switch_visible()
        return self

    def visible(self, visible):
        for option in self.options:
            option.visible(visible)
        return self
    
    def background(self, background_intensity):
        for option in self.options:
            option.background(background_intensity)
        return self
    
    def position(self, position):
        for option in self.options:
            option.position(position)
        return self
    
    def position_of(self, index, position):
        self.options[index].position(position)
        return self

    def orientation(self, orientation):
        for option in self.options:
            option.orientation(orientation)
        return self
    
    def orientation_of(self, index, orientation):
        self.options[index].orientation(orientation)
        return self
    
    def transform(self, position, orientation):
        for option in self.options:
            option.transform(position, orientation)
        return self
    
    def transform_of(self, index, position, orientation):
        self.options[index].transform(position, orientation)
        return self
    
    def alpha(self, alpha, material_id=None):
        for option in self.options:
            option.alpha(alpha, material_id)
        return self

    def albedo(self, color, material_id=None):
        for option in self.options:
            if material_id is None:
                if len(option._materials) == 0:
                    option.albedo(color, 0)
                else:
                    for mid in range(len(option._materials)):
                        option.albedo(color, mid)
            else:
                option.albedo(color, material_id)
        return self

    def no_shadow(self):
        for option in self.options:
            option.no_shadow()
        return self

    def shadow(self):
        for option in self.options:
            option.shadow()
        return self

    def cast_shadow(self, enabled=True):
        return self.shadow() if enabled else self.no_shadow()

    def update_skeleton(self, model: Model):
        """ Only used for Render.skeleton """
        xforms = model.pose.skeleton_xforms
        for idx, option in enumerate(self.options):
            position = glm.vec3(*xforms[idx, :3, 3].ravel())
            orientation = glm.mat3(*xforms[idx, :3, :3].T.ravel())
            option.transform(position, orientation)
        return self
    
    def update_model(self, model: Model):
        """ Only used for Render.model with skinning """
        for i in range(len(self.options)):
            self.options[i].buffer_xforms(model.meshes[i].buffer)
            self.options[i]._sort_center = model.meshes[i].world_center
        return self