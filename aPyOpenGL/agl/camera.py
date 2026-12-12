import json
import os

import glm

from .const import CAM_DOLLY_SENSITIVITY, CAM_TRACK_SENSITIVITY, CAM_TUMBLE_SENSITIVITY, CAM_ZOOM_SENSITIVITY

class Camera:
    def __init__(
        self,
        position       = None,
        orientation    = None,
        focus_position = None,
        fov_y          = glm.radians(45),
        is_perspective = True,
        ortho_zoom     = 100.0,
        z_near         = 0.1,
        z_far          = 1000.0,
        zoom_factor    = 1.0,
    ):
        self.__position       = glm.vec3(0, 3, 5) if position is None else glm.vec3(position)
        self.__orientation    = glm.mat3(1.0)     if orientation is None else glm.mat3(orientation)
        self.__focus_position = glm.vec3(0, 0, 0) if focus_position is None else glm.vec3(focus_position)
        self.__up             = glm.vec3(0, 1, 0)
        self.__fov_y          = fov_y
        self.__is_perspective = is_perspective
        self.__ortho_zoom     = ortho_zoom
        self.__z_near         = z_near
        self.__z_far          = z_far
        self.__zoom_factor    = zoom_factor

        self.update()
    
    @property
    def position(self):
        return self.__position

    @property
    def focus_position(self):
        return self.__focus_position
        
    def update(self):
        diff = self.__focus_position - self.__position
        z = glm.vec3(0.0, 0.0, -1.0) if glm.length(diff) < 1e-6 else glm.normalize(diff)

        up_ref = glm.normalize(self.__up) if glm.length(self.__up) > 1e-6 else glm.vec3(0.0, 1.0, 0.0)
        if abs(glm.dot(up_ref, z)) > 0.999:
            up_ref = glm.vec3(0.0, 0.0, -1.0) if abs(z.y) > 0.999 else glm.vec3(0.0, 1.0, 0.0)

        x = glm.normalize(glm.cross(up_ref, z))
        self.__up = glm.normalize(glm.cross(z, x))
        self.__orientation = glm.mat3(x, self.__up, z)

    def get_view_matrix(self):
        diff = self.__focus_position - self.__position
        target = (self.__position + glm.vec3(0.0, 0.0, -1.0)) if glm.length(diff) < 1e-6 else self.__focus_position
        return glm.lookAt(self.__position, target, self.__up)

    def get_projection_matrix(self, width, height):
        aspect = width / (height + 1e-8)
        if self.__is_perspective:
            return glm.perspective(self.__zoom_factor * self.__fov_y, aspect, self.__z_near, self.__z_far)
        else:
            scale = self.__ortho_zoom * 0.00001
            return glm.ortho(-width * scale, width * scale, -height * scale, height * scale, self.__z_near, self.__z_far)
    
    def dolly(self, yoffset):
        yoffset *= CAM_DOLLY_SENSITIVITY

        disp = self.__orientation[2] * yoffset
        self.__position       += disp
        self.__focus_position += disp
        
        self.update()
    
    def zoom(self, yoffset):
        yoffset *= CAM_ZOOM_SENSITIVITY

        if self.__is_perspective:
            self.__zoom_factor -= yoffset
            self.__zoom_factor = max(0.1, min(self.__zoom_factor, 2))
        else:
            self.__ortho_zoom -= yoffset * 100
            self.__ortho_zoom  = max(0.1, min(self.__ortho_zoom, 1000))

    def tumble(self, dx, dy):
        dx *= CAM_TUMBLE_SENSITIVITY
        dy *= CAM_TUMBLE_SENSITIVITY

        disp = glm.vec4(self.__position - self.__focus_position, 1)
        alpha = 2.0
        Rx = glm.rotate(glm.mat4(1.0),  alpha * dy, glm.vec3(glm.transpose(self.get_view_matrix())[0]))
        Ry = glm.rotate(glm.mat4(1.0), -alpha * dx, glm.vec3(0, 1, 0))
        R = Ry * Rx
        self.__position = self.__focus_position + glm.vec3(R * disp)
        self.__up = glm.mat3(R) * self.__up

        self.update()
    
    def track(self, dx, dy):
        dx *= CAM_TRACK_SENSITIVITY
        dy *= CAM_TRACK_SENSITIVITY
        VT = glm.transpose(self.get_view_matrix())
        delta = glm.vec3(-dx * VT[0] - dy * VT[1])
        self.__position       += delta
        self.__focus_position += delta
        self.update()
    
    """ Camera manipulation functions """
    def set_position(self, position):
        self.__position = glm.vec3(position)
        self.update()
        
    def set_focus_position(self, focus_position):
        self.__focus_position = glm.vec3(focus_position)
        self.update()
    
    def set_up(self, up):
        self.__up = glm.vec3(up)
        self.update()
    
    def switch_projection(self):
        self.__is_perspective = not self.__is_perspective
    
    def set_ortho_zoom(self, ortho_zoom):
        self.__ortho_zoom = ortho_zoom

    def get_state(self):
        """Return a JSON-serializable snapshot of all camera parameters."""
        return {
            "position": [float(self.__position.x), float(self.__position.y), float(self.__position.z)],
            "focus_position": [float(self.__focus_position.x), float(self.__focus_position.y), float(self.__focus_position.z)],
            "up": [float(self.__up.x), float(self.__up.y), float(self.__up.z)],
            "fov_y": float(self.__fov_y),
            "is_perspective": bool(self.__is_perspective),
            "ortho_zoom": float(self.__ortho_zoom),
            "z_near": float(self.__z_near),
            "z_far": float(self.__z_far),
            "zoom_factor": float(self.__zoom_factor),
        }

    def set_state(self, state):
        """Restore camera parameters from a dict produced by get_state()."""
        if "position" in state:
            self.__position = glm.vec3(state["position"])
        if "focus_position" in state:
            self.__focus_position = glm.vec3(state["focus_position"])
        if "up" in state:
            self.__up = glm.vec3(state["up"])
        if "fov_y" in state:
            self.__fov_y = float(state["fov_y"])
        if "is_perspective" in state:
            self.__is_perspective = bool(state["is_perspective"])
        if "ortho_zoom" in state:
            self.__ortho_zoom = float(state["ortho_zoom"])
        if "z_near" in state:
            self.__z_near = float(state["z_near"])
        if "z_far" in state:
            self.__z_far = float(state["z_far"])
        if "zoom_factor" in state:
            self.__zoom_factor = float(state["zoom_factor"])
        self.update()
        return self

    def save(self, filepath):
        """Save the current camera state to a JSON file."""
        parent = os.path.dirname(os.path.abspath(filepath))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.get_state(), f, indent=2)
        return filepath

    def load(self, filepath):
        """Load and apply camera state from a JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            state = json.load(f)
        self.set_state(state)
        return state