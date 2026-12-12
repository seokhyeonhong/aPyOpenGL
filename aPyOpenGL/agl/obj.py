from __future__ import annotations

import os
import glm
import numpy as np

from .core import VAO, VertexGL, bind_mesh_arrays, to_vertex_array
from .material import Material

def _parse_obj_raw(path, scale, verbose=False):
    if not path.endswith(".obj"):
        raise Exception(f"File must be .obj format, but got {path}")

    positions, uvs, normals = [], [], []
    face_pos_idx, face_uv_idx, face_norm_idx, face_mtls = [], [], [], []
    mtl_files = []
    current_mtl = "default"

    with open(path, "r") as f:
        for line_idx, line in enumerate(f):
            tokens = line.strip().split()
            if not tokens:
                continue

            prefix = tokens[0]

            if prefix == "mtllib":
                mtl_files.append(os.path.join(os.path.dirname(path), tokens[1]))
            elif prefix == "g":
                continue
            elif prefix == "v":
                positions.append((float(tokens[1]) * scale, float(tokens[2]) * scale, float(tokens[3]) * scale))
            elif prefix == "vt":
                uvs.append((float(tokens[1]), float(tokens[2])))
            elif prefix == "vn":
                normals.append((float(tokens[1]), float(tokens[2]), float(tokens[3])))
            elif prefix == "f":
                vertices = [token.split("/") for token in tokens[1:]]
                if len(vertices) < 3:
                    raise Exception(f"Faces with less than 3 vertices are not supported: {line}")

                # general fan triangulation, taking the first vertex as the anchor
                for i in range(1, len(vertices) - 1):
                    for vtn in (vertices[0], vertices[i], vertices[i + 1]):
                        face_pos_idx.append(int(vtn[0]) - 1)
                        face_uv_idx.append(int(vtn[1]) - 1 if len(vtn) > 1 and vtn[1] != "" else -1)
                        face_norm_idx.append(int(vtn[2]) - 1 if len(vtn) > 2 and vtn[2] != "" else -1)
                        face_mtls.append(current_mtl)
            elif prefix == "usemtl":
                current_mtl = tokens[1]
            else:
                if verbose:
                    print("Line {}: Unknown line {}".format(line_idx, line.replace("\n", "")))
                continue

    return positions, uvs, normals, face_pos_idx, face_uv_idx, face_norm_idx, face_mtls, mtl_files


def parse_obj(path, scale, verbose=False):
    raw_pos, raw_uv, raw_nrm, f_pos, f_uv, f_nrm, f_mtl, mtl_files = _parse_obj_raw(path, scale, verbose=verbose)
    positions = [glm.vec3(*p) for p in raw_pos]
    uvs = [glm.vec2(*u) for u in raw_uv]
    normals = [glm.vec3(*n) for n in raw_nrm]
    faces = list(zip(f_pos, f_uv, f_nrm, f_mtl))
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
        positions, normals, uvs, material_ids, indices, materials = Obj.generate_vertex_arrays(path, scale)
        vao = bind_mesh_arrays(positions, normals, uvs, indices, material_ids=material_ids, compute_tangent=True)
        super().__init__(vao.id, vao.vbos, vao.ebo, vao.indices)

        self.materials = materials

    @staticmethod
    def generate_vertex_arrays(path, scale=1.0):
        raw_pos, raw_uv, raw_nrm, f_pos, f_uv, f_nrm, f_mtl, mtl_files = _parse_obj_raw(path, scale)

        # parse materials
        mtl_dict = {"default": Material()}
        for file in mtl_files:
            if file is not None:
                mtl_dict.update(parse_mtl(file))
        materials = list(mtl_dict.values())
        name_to_mtl_idx = {name: idx for idx, name in enumerate(mtl_dict.keys())}

        n_verts = len(f_pos)
        pos_arr = np.asarray(raw_pos, dtype=np.float32) if raw_pos else np.zeros((0, 3), dtype=np.float32)
        uv_arr = np.asarray(raw_uv, dtype=np.float32) if raw_uv else np.zeros((0, 2), dtype=np.float32)
        nrm_arr = np.asarray(raw_nrm, dtype=np.float32) if raw_nrm else np.zeros((0, 3), dtype=np.float32)

        p_idx = np.asarray(f_pos, dtype=np.intp)
        u_idx = np.asarray(f_uv, dtype=np.intp)
        n_idx = np.asarray(f_nrm, dtype=np.intp)

        v_positions = pos_arr[p_idx] if n_verts > 0 else np.zeros((0, 3), dtype=np.float32)
        if n_verts > 0 and len(uv_arr) > 0:
            v_uvs = np.where((u_idx != -1)[:, None], uv_arr[np.maximum(u_idx, 0)], 0.0).astype(np.float32)
        else:
            v_uvs = np.zeros((n_verts, 2), dtype=np.float32)
        if n_verts > 0 and len(nrm_arr) > 0:
            v_normals = np.where((n_idx != -1)[:, None], nrm_arr[np.maximum(n_idx, 0)], 0.0).astype(np.float32)
        else:
            v_normals = np.zeros((n_verts, 3), dtype=np.float32)

        material_ids = np.array([name_to_mtl_idx.get(name, 0) for name in f_mtl], dtype=np.int32)
        indices = np.arange(n_verts, dtype=np.uint32)
        return v_positions, v_normals, v_uvs, material_ids, indices, materials

    @staticmethod
    def generate_vertices(path, scale=1.0):
        positions, normals, uvs, material_ids, indices, materials = Obj.generate_vertex_arrays(path, scale)
        vertex_array = to_vertex_array(positions, normals, uvs)
        for v, mid in zip(vertex_array, material_ids.tolist()):
            v.material_id = mid
        return vertex_array, indices.tolist(), materials