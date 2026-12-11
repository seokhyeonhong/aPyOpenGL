from __future__ import annotations

import fbx
import FbxCommon
import glm

from .parser import MaterialInfo

_VEC3_PROPS = (
    (fbx.FbxSurfaceMaterial.sAmbient, "ambient"),
    (fbx.FbxSurfaceMaterial.sDiffuse, "diffuse"),
    (fbx.FbxSurfaceMaterial.sSpecular, "specular"),
    (fbx.FbxSurfaceMaterial.sEmissive, "emissive"),
)

def get_materials(geometry) -> list[MaterialInfo]:
    materials = []

    node = None
    material_count = 0
    if geometry:
        node = geometry.GetNode()
        if node:
            material_count = node.GetMaterialCount()
    
    if material_count > 0:
        for count in range(material_count):
            info = MaterialInfo()
            info.material_id = count

            material = node.GetMaterial(count)
            info.name = material.GetName()

            implementation = fbx.GetImplementation(material, "ImplementationHLSL")
            implementation_type = "HLSL"
            if not implementation:
                implementation = fbx.GetImplementation(material, "ImplementationCGFX")
                implementation_type = "CGFX"

            if not implementation:
                if material.GetClassId().Is(fbx.FbxSurfaceMaterial.ClassId):
                    info.type = "default"

                    for prop_name, attr_name in _VEC3_PROPS:
                        prop = material.FindProperty(prop_name)
                        if prop.IsValid():
                            val = FbxCommon.FbxPropertyDouble3(prop).Get()
                            setattr(info, attr_name, glm.vec3(val[0], val[1], val[2]))

                    # opacity
                    opacity_prop = material.FindProperty(fbx.FbxSurfaceMaterial.sTransparencyFactor)
                    if opacity_prop.IsValid():
                        info.opacity = 1.0 - FbxCommon.FbxPropertyDouble1(opacity_prop).Get()

                    # shininess
                    shininess_prop = material.FindProperty(fbx.FbxSurfaceMaterial.sShininess)
                    if shininess_prop.IsValid():
                        info.shininess = FbxCommon.FbxPropertyDouble1(shininess_prop).Get()

                    # reflectivity
                    reflectivity_prop = material.FindProperty(fbx.FbxSurfaceMaterial.sReflectionFactor)
                    if reflectivity_prop.IsValid():
                        info.reflectivity = FbxCommon.FbxPropertyDouble1(reflectivity_prop).Get()

                    materials.append(info)
                else:
                    print("Unknown material type: ", material.GetClassId().GetName())

    return materials

def get_polygon_material_connection(mesh):
    polygon_count = mesh.GetPolygonCount()
    material_count = mesh.GetElementMaterialCount()
    is_all_same = True
    for l in range(material_count):
        material_element = mesh.GetElementMaterial(l)
        if material_element.GetMappingMode() == fbx.FbxLayerElement.eByPolygon:
            is_all_same = False
            break

    if is_all_same:
        if material_count == 0:
            return [-1] * polygon_count
        material_element = mesh.GetElementMaterial(0)
        if material_element.GetMappingMode() == fbx.FbxLayerElement.eAllSame:
            material_id = material_element.GetIndexArray().GetAt(0)
            return [material_id] * polygon_count
        return []

    if material_count >= 1:
        material_element = mesh.GetElementMaterial(0)
        index_array = material_element.GetIndexArray()
        return [index_array.GetAt(i) for i in range(polygon_count)]
    return [0] * polygon_count