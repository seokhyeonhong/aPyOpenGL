import fbx
import numpy as np

from .parser import MeshData

def _read_layer_element(le, vertex_count, poly_verts_arr, dims, is_tangent=False):
    direct_arr = le.GetDirectArray()
    n_direct = direct_arr.GetCount()
    if n_direct == 0:
        raw = np.empty((0, dims), dtype=np.float32)
    elif dims == 2:
        raw = np.array([[v[0], v[1]] for v in (direct_arr.GetAt(k) for k in range(n_direct))], dtype=np.float32)
    elif dims == 3:
        raw = np.array([[v[0], v[1], v[2]] for v in (direct_arr.GetAt(k) for k in range(n_direct))], dtype=np.float32)
    elif dims == 4:
        raw = np.array([[v[0], v[1], v[2], v[3]] for v in (direct_arr.GetAt(k) for k in range(n_direct))], dtype=np.float32)
    else:
        raise ValueError(f"Unsupported layer element dims: {dims}")

    if is_tangent:
        raw[raw[:, 3] <= 0, 0] *= -1.0
        direct = raw[:, :3]
    else:
        direct = raw

    if vertex_count == 0:
        return np.empty((0, 3 if is_tangent else dims), dtype=np.float32)

    mapping_mode = le.GetMappingMode()
    ref_mode = le.GetReferenceMode()

    if mapping_mode == fbx.FbxLayerElement.eByPolygonVertex:
        if ref_mode == fbx.FbxLayerElement.eDirect:
            return direct[:vertex_count]
        elif ref_mode == fbx.FbxLayerElement.eIndexToDirect:
            ia = le.GetIndexArray()
            idx = np.array([ia.GetAt(k) for k in range(vertex_count)], dtype=np.intp)
            return direct[idx]
        else:
            raise Exception("Unknown reference mode")
    elif mapping_mode == fbx.FbxLayerElement.eByControlPoint:
        if ref_mode == fbx.FbxLayerElement.eDirect:
            return direct[poly_verts_arr]
        elif ref_mode == fbx.FbxLayerElement.eIndexToDirect:
            ia = le.GetIndexArray()
            cp_map = np.array([ia.GetAt(k) for k in range(ia.GetCount())], dtype=np.intp)
            return direct[cp_map[poly_verts_arr]]
        else:
            raise Exception("Unknown reference mode")
    else:
        raise Exception("Unknown mapping mode")


def get_mesh_data(fbx_mesh_, scale) -> MeshData:
    if fbx_mesh_.GetElementNormalCount() == 0:
        if not fbx_mesh_.GenerateNormals():
            raise Exception("FBX normal import error")

    if fbx_mesh_.GetElementTangentCount() == 0:
        if not fbx_mesh_.GenerateTangentsDataForAllUVSets():
            raise Exception("FBX tangent import error")

    polygon_count = fbx_mesh_.GetPolygonCount()
    for i in range(polygon_count):
        if fbx_mesh_.GetPolygonSize(i) != 3:
            raise Exception("Only triangles are supported")

    poly_verts = fbx_mesh_.GetPolygonVertices()
    vertex_count = 3 * polygon_count
    if len(poly_verts) != vertex_count:
        raise Exception("Vertex count is not correct")

    data = MeshData()
    data.indices = list(range(vertex_count))
    for vertex_id, cp_idx in enumerate(poly_verts):
        data.control_point_idx_to_vertex_idx.setdefault(cp_idx, []).append(vertex_id)
        data.vertex_idx_to_control_point_idx[vertex_id] = cp_idx

    poly_verts_arr = np.asarray(poly_verts, dtype=np.intp)
    if vertex_count > 0:
        control_points = fbx_mesh_.GetControlPoints()
        cp_arr = np.array([[p[0], p[1], p[2]] for p in control_points], dtype=np.float32) * scale
        data.positions = cp_arr[poly_verts_arr]
    else:
        data.positions = np.empty((0, 3), dtype=np.float32)

    le_normal = fbx_mesh_.GetElementNormal(fbx_mesh_.GetElementNormalCount() - 1)
    normals = _read_layer_element(le_normal, vertex_count, poly_verts_arr, 3)
    normals /= (np.linalg.norm(normals, axis=-1, keepdims=True) + 1e-8)
    data.normals = normals

    le_tangent = fbx_mesh_.GetElementTangent(fbx_mesh_.GetElementTangentCount() - 1)
    tangents = _read_layer_element(le_tangent, vertex_count, poly_verts_arr, 4, is_tangent=True)
    tangents /= (np.linalg.norm(tangents, axis=-1, keepdims=True) + 1e-8)
    data.tangents = tangents

    bitangents = np.cross(normals, tangents)
    bitangents /= (np.linalg.norm(bitangents, axis=-1, keepdims=True) + 1e-8)
    data.bitangents = bitangents

    le_uv = fbx_mesh_.GetElementUV()
    if le_uv is None:
        data.uvs = np.zeros((vertex_count, 2), dtype=np.float32)
    else:
        uv_mapping = le_uv.GetMappingMode()
        if uv_mapping == fbx.FbxLayerElement.eByControlPoint:
            data.uvs = _read_layer_element(le_uv, vertex_count, poly_verts_arr, 2)
        elif uv_mapping == fbx.FbxLayerElement.eByPolygonVertex:
            uv_ref = le_uv.GetReferenceMode()
            if uv_ref not in (fbx.FbxLayerElement.eDirect, fbx.FbxLayerElement.eIndexToDirect):
                raise Exception("Unknown reference mode")
            direct_arr = le_uv.GetDirectArray()
            n_direct = direct_arr.GetCount()
            direct = (
                np.array([[v[0], v[1]] for v in (direct_arr.GetAt(k) for k in range(n_direct))], dtype=np.float32)
                if n_direct > 0 else np.empty((0, 2), dtype=np.float32)
            )
            if vertex_count > 0:
                uv_idx = np.array(
                    [fbx_mesh_.GetTextureUVIndex(i, j) for i in range(polygon_count) for j in range(3)],
                    dtype=np.intp,
                )
                data.uvs = direct[uv_idx]
            else:
                data.uvs = np.empty((0, 2), dtype=np.float32)
        elif uv_mapping in (fbx.FbxLayerElement.eByPolygon, fbx.FbxLayerElement.eAllSame, fbx.FbxLayerElement.eNone):
            raise Exception("Not implemented mapping mode")
        else:
            raise Exception("Unknown mapping mode")

    return data