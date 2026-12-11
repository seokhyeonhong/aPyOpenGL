from __future__ import annotations

import fbx
from .parser import TextureInfo

FbxCriteria = fbx.FbxCriteria

_ALPHA_SOURCES = ("None", "RGB Intensity", "Black")
_MAPPING_TYPES = ("Null", "Planar", "Spherical", "Cylindrical", "Box", "Face", "UV", "Environment")
_PLANAR_NORMALS = ("X", "Y", "Z")
_BLEND_MODES = (
    "Translucent", "Additive", "Modulate", "Modulate2", "Over", "Normal", "Dissolve", "Darken", "ColorBurn", "LinearBurn",
    "DarkerColor", "Lighten", "Screen", "ColorDodge", "LinearDodge", "LighterColor", "SoftLight", "HardLight", "VividLight",
    "LinearLight", "PinLight", "HardMix", "Difference", "Exclusion", "Substract", "Divide", "Hue", "Saturation", "Color",
    "Luminosity", "Overlay",
)
_MATERIAL_USES = ("Model Material", "Default Material")
_TEXTURE_USES = ("Standard", "Shadow Map", "Light Map", "Spherical Reflexion Map", "Sphere Reflexion Map", "Bump Normal Map")

def get_textures(geometry) -> list[TextureInfo]:
    textures = []
    node = geometry.GetNode()
    if node is None:
        return textures
    
    criteria = FbxCriteria.ObjectType(fbx.FbxSurfaceMaterial.ClassId)
    num_materials = node.GetSrcObjectCount(criteria)
    for material_idx in range(num_materials):
        material = node.GetSrcObject(criteria, material_idx)
        
        if material is None:
            continue

        # go through all the possible textures
        for texture_idx in range(fbx.FbxLayerElement.sTypeTextureCount()):
            property = material.FindProperty(fbx.FbxLayerElement.sTextureChannelNames(texture_idx))
            textures.extend(find_and_display_texture_info_by_property(property, material_idx))
    
    return textures

def find_and_display_texture_info_by_property(property, material_idx):
    if not property.IsValid():
        return []
    
    textures = []
    prop_name = str(property.GetName())
    criteria = FbxCriteria.ObjectType(fbx.FbxTexture.ClassId)
    texture_count = property.GetSrcObjectCount(criteria)
    for j in range(texture_count):
        obj = property.GetSrcObject(criteria, j)
        if obj is None:
            continue
        if isinstance(obj, fbx.FbxLayeredTexture):
            layered_texture = obj
            for k in range(layered_texture.GetSrcObjectCount(criteria)):
                texture = layered_texture.GetSrcObject(criteria, k)
                if texture is None:
                    continue
                blend_mode = layered_texture.GetTextureBlendMode(k)

                texture_info = get_file_texture(texture, blend_mode)
                texture_info.property = prop_name
                texture_info.connected_material = material_idx
                textures.append(texture_info)
        else:
            texture_info = get_file_texture(obj, -1)
            texture_info.property = prop_name
            texture_info.connected_material = material_idx
            textures.append(texture_info)
            
    return textures

def get_file_texture(texture, blend_mode):
    info = TextureInfo()
    info.name = texture.GetName()

    # get texture type
    if isinstance(texture, fbx.FbxFileTexture):
        info.filename = texture.GetFileName()
    elif isinstance(texture, fbx.FbxProceduralTexture):
        return info
    else:
        raise Exception("Unknown texture type")
    
    # get texture properties
    info.scale_u = texture.GetScaleU()
    info.scale_v = texture.GetScaleV()
    info.translation_u = texture.GetTranslationU()
    info.translation_v = texture.GetTranslationV()
    info.swap_uv = texture.GetSwapUV()
    info.rotation_u = texture.GetRotationU()
    info.rotation_v = texture.GetRotationV()
    info.rotation_w = texture.GetRotationW()

    # get texture alpha properties
    info.alpha_source = _ALPHA_SOURCES[texture.GetAlphaSource()]
    info.crop_left = texture.GetCroppingLeft()
    info.crop_top = texture.GetCroppingTop()
    info.crop_right = texture.GetCroppingRight()
    info.crop_bottom = texture.GetCroppingBottom()

    # get texture mapping types
    info.mapping_type = _MAPPING_TYPES[texture.GetMappingType()]
    
    if texture.GetMappingType() == fbx.FbxTexture.ePlanar:
        info.planar_mapping_normal = _PLANAR_NORMALS[texture.GetPlanarMappingNormal()]

    # get blend modes
    if blend_mode >= 0:
        info.blend_mode = _BLEND_MODES[blend_mode]
    
    info.alpha = texture.GetDefaultAlpha()

    # get texture uses
    info.material_use = _MATERIAL_USES[texture.GetMaterialUse()]
    info.texture_use = _TEXTURE_USES[texture.GetTextureUse()]

    return info