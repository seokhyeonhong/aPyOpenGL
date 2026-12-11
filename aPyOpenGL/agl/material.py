import glm
import copy

from .texture import Texture, TextureType

class Material:
    type_dict = {
        "albedo":    TextureType.eALBEDO,
        "diffuse":   TextureType.eDIFFUSE,
        "normal":    TextureType.eNORMAL,
        "disp":      TextureType.eDISPLACEMENT,
        "metallic":  TextureType.eMETALIC,
        "roughness": TextureType.eROUGHNESS,
        "ao":        TextureType.eAO,
    }
    _TEX_ATTR = {
        TextureType.eALBEDO:       "albedo_map",
        TextureType.eDIFFUSE:      "albedo_map",
        TextureType.eNORMAL:       "normal_map",
        TextureType.eDISPLACEMENT: "disp_map",
        TextureType.eMETALIC:      "metallic_map",
        TextureType.eROUGHNESS:    "roughness_map",
        TextureType.eAO:           "ao_map",
    }

    def __init__(self,
        albedo    = None,
        diffuse   = None,
        specular  = None,
        shininess = 10.0
    ):
        self.albedo     = glm.vec3(0.5) if albedo is None else glm.vec3(albedo)
        self.alpha      = 1.0

        # phong model
        self.diffuse    = glm.vec3(1.0) if diffuse is None else glm.vec3(diffuse)
        self.specular   = glm.vec3(0.1) if specular is None else glm.vec3(specular)
        self.shininess  = shininess

        # pbr model
        self.metallic   = 0.0
        self.roughness  = 1.0
        self.ao         = 1.0

        # textures
        self.albedo_map    = Texture()
        self.normal_map    = Texture()
        self.disp_map      = Texture()
        self.metallic_map  = Texture()
        self.roughness_map = Texture()
        self.ao_map        = Texture()

    def __deepcopy__(self, memo):
        res = Material()
        memo[id(self)] = res

        res.albedo        = copy.deepcopy(self.albedo, memo)
        res.alpha         = self.alpha

        res.diffuse       = copy.deepcopy(self.diffuse, memo)
        res.specular      = copy.deepcopy(self.specular, memo)
        res.shininess     = self.shininess

        res.metallic      = self.metallic
        res.roughness     = self.roughness
        res.ao            = self.ao

        res.albedo_map    = copy.deepcopy(self.albedo_map, memo)
        res.normal_map    = copy.deepcopy(self.normal_map, memo)
        res.disp_map      = copy.deepcopy(self.disp_map, memo)
        res.metallic_map  = copy.deepcopy(self.metallic_map, memo)
        res.roughness_map = copy.deepcopy(self.roughness_map, memo)
        res.ao_map        = copy.deepcopy(self.ao_map, memo)

        return res
    
    def set_texture(self, texture, texture_type):
        if not isinstance(texture_type, TextureType):
            texture_type = Material.type_dict.get(texture_type, TextureType.eDIFFUSE)

        # TextureType: Unknown
        if texture_type == TextureType.eUNKNOWN:
            raise Exception("Texture type not supported")

        attr = Material._TEX_ATTR.get(texture_type)
        if attr is not None:
            setattr(self, attr, texture)

    def set_albedo(self, albedo):
        self.albedo = glm.vec3(albedo)
    
    def set_diffuse(self, diffuse):
        self.diffuse = glm.vec3(diffuse)
    
    def set_specular(self, specular):
        self.specular = glm.vec3(specular)
    
    def set_shininess(self, shininess):
        self.shininess = shininess
    
    def set_alpha(self, alpha):
        self.alpha = alpha