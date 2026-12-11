from __future__ import annotations

import os
import glm

from .core import VAO, VertexGL, bind_mesh
from .material import Material

def parse_obj(path, scale, verbose=False):
    if not path.endswith(".obj"):
        raise Exception(f"File must be .obj format, but got {path}")
    
    positions, uvs, normals, faces = [], [], [], []
    mtl_files = []
    current_mtl = "default"

    with open(path, "r") as f:
        lines = f.readlines()

        for line_idx, line in enumerate(lines):
            tokens = line.strip().split()
            if not tokens:
                continue
            
            prefix = tokens[0]

            # material
            if prefix == "mtllib":
                file_path = os.path.join(os.path.dirname(path), tokens[1])
                mtl_files.append(file_path)

            # group
            elif prefix == "g":
                continue

            # vertex
            elif prefix == "v":
                vertex = glm.vec3(list(map(float, tokens[1:4]))) * scale
                positions.append(vertex)
            
            # uv
            elif prefix == "vt":
                tex_coord = glm.vec2(list(map(float, tokens[1:3])))
                uvs.append(tex_coord)
            
            # normal
            elif prefix == "vn":
                normal = glm.vec3(list(map(float, tokens[1:4])))
                normals.append(normal)
            
            # face
            elif prefix == "f":
                vertices = [token.split("/") for token in tokens[1:]]
                
                if len(vertices) < 3:
                    raise Exception(f"Faces with less than 3 vertices are not supported: {line}")
                
                # general fan triangulation, taking the first vertex as the anchor
                for i in range(1, len(vertices) - 1):
                    for vtn in (vertices[0], vertices[i], vertices[i + 1]):
                        position_index = int(vtn[0]) - 1
                        uv_index = int(vtn[1]) - 1 if len(vtn) > 1 and vtn[1] != "" else -1
                        normal_index = int(vtn[2]) - 1 if len(vtn) > 2 and vtn[2] != "" else -1
                        faces.append((position_index, uv_index, normal_index, current_mtl))
            # material
            elif prefix == "usemtl":
                current_mtl = tokens[1]
            
            # unknown
            else:
                if verbose:
                    print("Line {}: Unknown line {}".format(line_idx, line.replace("\n", "")))
                continue
                
    return positions, uvs, normals, faces, mtl_files

def parse_mtl(path, verbose=False):
    if path is None:
        return {}
    
    if not path.endswith(".mtl"):
        raise Exception(f"File must be .mtl format, but got {path}")
    
    materials = {}
    material_name = None

    with open(path, "r") as f:
        lines = f.readlines()

        for line_idx, line in enumerate(lines):
            tokens = line.strip().split()
            if not tokens or tokens[0].startswith("#"):
                continue

            prefix = tokens[0]

            # newmtl
            if prefix == "newmtl":
                material_name = tokens[1]
                materials[material_name] = Material()
            
            # ambient - not used in our renderer
            elif prefix == "Ka":
                # ambient = glm.vec3(list(map(float, tokens[1:])))
                pass
            
            # diffuse - albedo in our renderer
            # This is because "diffuse" in our renderer is the color of diffuse light
            elif prefix == "Kd":
                if material_name is not None:
                    materials[material_name].albedo = glm.vec3(list(map(float, tokens[1:])))
            
            # specular
            elif prefix == "Ks":
                if material_name is not None:
                    materials[material_name].specular = glm.vec3(list(map(float, tokens[1:])))
            
            # shininess
            elif prefix == "Ns":
                if material_name is not None:
                    materials[material_name].shininess = float(tokens[1])
            
            # # texture - not supported yet
            # elif prefix == "map_Kd":
            #     materials[material_name]["texture"] = tokens[1]

            else:
                if verbose:
                    print("Line {}: Unknown line {}".format(line_idx, line.replace("\n", "")))
                continue
    
    return materials

class Obj(VAO):
    def __init__(self, path, scale=1.0):
        v_array, v_index, materials = Obj.generate_vertices(path, scale)
        vao = bind_mesh(v_array, v_index)
        super().__init__(vao.id, vao.vbos, vao.ebo, vao.indices)

        self.materials = materials
    
    
    @staticmethod
    def generate_vertices(path, scale=1.0):
        positions, uvs, normals, faces, mtl_files = parse_obj(path, scale)

        # parse materials
        mtl_dict = { "default": Material() }
        for file in mtl_files:
            if file is not None:
                mtl_dict.update(parse_mtl(file))
        materials = list(mtl_dict.values())
        name_to_mtl_idx = {name: idx for idx, name in enumerate(mtl_dict.keys())}

        # generate vertices
        vertex_array = [VertexGL(
            position    = positions[p_idx],
            normal      = normals[n_idx] if n_idx != -1 else glm.vec3(0),
            uv          = uvs[uv_idx] if uv_idx != -1 else glm.vec2(0),
            material_id = name_to_mtl_idx.get(mtl_name, 0)
        ) for p_idx, uv_idx, n_idx, mtl_name in faces]

        vertex_index = list(range(len(vertex_array)))

        return vertex_array, vertex_index, materials