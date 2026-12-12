import glm

from .const import SHADOW_MAP_SIZE

class Light:
    def __init__(
        self,
        focus_position = None,
        color          = None,
        intensity      = 1.0,
        L              = 5.0,
        z_near         = 0.1,
        z_far          = 100.0
    ):
        self.__focus_position = glm.vec3(0) if focus_position is None else glm.vec3(focus_position)
        self.__color = glm.vec3(1.0) if color is None else glm.vec3(color)
        self.__intensity = intensity
        self.__L = L
        self.__z_near = z_near
        self.__z_far = z_far
    
    @property
    def vector(self):
        raise NotImplementedError
    
    @property
    def position(self):
        raise NotImplementedError
    
    @property
    def focus_position(self):
        return self.__focus_position

    def set_focus_position(self, pos):
        """Set the world-space target point the light frustum centers on."""
        self.__focus_position = glm.vec3(pos)

    @property
    def L(self):
        return self.__L

    @property
    def z_near(self):
        return self.__z_near

    @property
    def z_far(self):
        return self.__z_far

    def set_shadow_extent(self, L, z_near=None, z_far=None):
        """Update orthographic half-extent L (and optional near/far clip planes)."""
        self.__L = float(L)
        if z_near is not None:
            self.__z_near = float(z_near)
        if z_far is not None:
            self.__z_far = float(z_far)
    
    @property
    def color(self):
        return self.__color

    @property
    def intensity(self):
        return self.__intensity

    def get_view_matrix(self):
        delta = self.__focus_position - self.position
        up = glm.vec3(0, 1, 0)
        if glm.length(delta) > 1e-6:
            forward = glm.normalize(delta)
            if abs(glm.dot(forward, up)) > 0.999:
                up = glm.vec3(0, 0, 1)
        return glm.lookAt(self.position, self.__focus_position, up)
    
    def get_projection_matrix(self):
        return glm.ortho(-self.__L, self.__L, -self.__L, self.__L, self.__z_near, self.__z_far)
    
    def get_view_projection_matrix(self, shadow_map_size=SHADOW_MAP_SIZE):
        return self.get_projection_matrix() * self.get_view_matrix()

class DirectionalLight(Light):
    def __init__(
        self,
        direction      = None,
        focus_position = None,
        color          = None,
        intensity      = 1.0,
        L              = 20.0,
        z_near         = 0.1,
        z_far          = 50.0,
        follow_camera  = None,
        snap_to_texels = True
    ):
        self.__direction      = glm.vec3(-1, -2, -1) if direction is None else glm.vec3(direction)
        self.__follow_camera  = (focus_position is None) if follow_camera is None else bool(follow_camera)
        self.__snap_to_texels = bool(snap_to_texels)
        super().__init__(focus_position, color, intensity, L, z_near, z_far)

    @property
    def follow_camera(self):
        return self.__follow_camera

    def set_follow_camera(self, enabled):
        """Enable or disable automatic tracking of the camera focus position."""
        self.__follow_camera = bool(enabled)

    @property
    def snap_to_texels(self):
        return self.__snap_to_texels

    def set_snap_to_texels(self, enabled):
        """Enable or disable world-space shadow-map texel snapping."""
        self.__snap_to_texels = bool(enabled)

    def update_focus(self, pos):
        """Update focus position without disabling follow_camera tracking."""
        Light.set_focus_position(self, pos)

    def set_focus_position(self, pos):
        """Pin light focus to a fixed world position and disable camera following."""
        self.__follow_camera = False
        Light.set_focus_position(self, pos)

    def get_view_projection_matrix(self, shadow_map_size=SHADOW_MAP_SIZE):
        """Return light view-projection matrix, optionally snapped to shadow texel boundaries."""
        proj = self.get_projection_matrix()
        view = self.get_view_matrix()
        if not self.__snap_to_texels or not shadow_map_size:
            return proj * view

        vp = proj * view
        shadow_origin = vp * glm.vec4(0.0, 0.0, 0.0, 1.0)
        if abs(shadow_origin.w) > 1e-6:
            shadow_origin = shadow_origin / shadow_origin.w

        half_res = 0.5 * float(shadow_map_size)
        texel_coord = glm.vec2(shadow_origin.x, shadow_origin.y) * half_res
        rounded_coord = glm.round(texel_coord)
        round_offset = (rounded_coord - texel_coord) / half_res

        proj[3][0] += round_offset.x
        proj[3][1] += round_offset.y
        return proj * view

    @property
    def position(self):
        return self.focus_position - glm.normalize(self.__direction) * 10

    @property
    def attenuation(self):
        # Not used actually, but for completeness with other lights
        return glm.vec3(1.0, 0.0, 0.0)

    @property
    def vector(self):
        return glm.vec4(self.__direction, 0)
    

class PointLight(Light):
    def __init__(
        self,
        position       = None,
        focus_position = None,
        color          = None,
        intensity      = 1.0,
        attenuation    = None,
        L              = 5.0,
        z_near         = 1.0,
        z_far          = 40.0
    ):
        self.__position    = glm.vec3(5) if position is None else glm.vec3(position)
        self.__attenuation = glm.vec3(0.1, 0.01, 0.0) if attenuation is None else glm.vec3(attenuation)
        super().__init__(focus_position, color, intensity, L, z_near, z_far)
    
    @property
    def position(self):
        return self.__position

    @property
    def attenuation(self):
        return self.__attenuation

    @property
    def vector(self):
        return glm.vec4(self.position, 1)