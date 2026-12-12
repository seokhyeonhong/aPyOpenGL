from __future__ import annotations

from OpenGL.GL import *
import glm
import numpy as np

class VAO:
    def __init__(self, id=None, vbos=None, ebo=None, indices=None) -> None:
        self.id      = id
        self.vbos    = vbos
        self.ebo     = ebo
        self.indices = indices

    def clear(self):
        bufs = []
        if self.vbos is not None:
            if isinstance(self.vbos, (list, tuple, np.ndarray)):
                bufs.extend(int(b) for b in self.vbos if b)
            elif self.vbos:
                bufs.append(int(self.vbos))
        if self.ebo:
            bufs.append(int(self.ebo))
        if bufs:
            glDeleteBuffers(len(bufs), bufs)
        if self.id:
            glDeleteVertexArrays(1, [int(self.id)])
        self.id = None
        self.vbos = None
        self.ebo = None

class VertexGL:
    def __init__(
        self,
        position         : glm.vec3 = None,
        normal           : glm.vec3 = None,
        uv               : glm.vec2 = None,
        tangent          : glm.vec3 = None,
        bitangent        : glm.vec3 = None,
        material_id      : int      = 0,
        skinning_indices1: glm.vec4 = None,
        skinning_weights1: glm.vec4 = None,
        skinning_indices2: glm.vec4 = None,
        skinning_weights2: glm.vec4 = None
    ):
        self.position          = glm.vec3(0) if position is None else position
        self.normal            = glm.vec3(0) if normal is None else normal
        self.uv                = glm.vec2(0) if uv is None else uv
        self.tangent           = glm.vec3(0) if tangent is None else tangent
        self.bitangent         = glm.vec3(0) if bitangent is None else bitangent
        self.material_id       = material_id
        self.skinning_indices1 = glm.vec4(0) if skinning_indices1 is None else skinning_indices1
        self.skinning_weights1 = glm.vec4(0) if skinning_weights1 is None else skinning_weights1
        self.skinning_indices2 = glm.vec4(0) if skinning_indices2 is None else skinning_indices2
        self.skinning_weights2 = glm.vec4(0) if skinning_weights2 is None else skinning_weights2

class MeshGL:
    def __init__(self, vao=None, vertices=None, indices=None):
        self.vao                             = vao
        self._vertices                       = vertices
        self._vertex_arrays                  = None
        self.indices                         = indices
        self.is_skinned                      = False
        self.joint_names                     = []
        self.name_to_idx                     = {}
        self.bind_xform_inv                  = []
        self.control_point_idx_to_vertex_idx = {}
        self.vertex_idx_to_control_point_idx = {}

    @property
    def vertices(self):
        if self._vertices is None and self._vertex_arrays is not None:
            pos, nrm, uv, tan, bitan, mat_ids, lbs_i1, lbs_w1, lbs_i2, lbs_w2 = self._vertex_arrays
            verts = to_vertex_array(
                pos,
                nrm,
                uv,
                tangents=tan,
                bitangents=bitan,
                lbs_indices1=lbs_i1,
                lbs_weights1=lbs_w1,
                lbs_indices2=lbs_i2,
                lbs_weights2=lbs_w2,
            )
            if mat_ids is not None:
                for v, mid in zip(verts, mat_ids.tolist()):
                    v.material_id = mid
            self._vertices = verts
        return self._vertices

    @vertices.setter
    def vertices(self, value):
        self._vertices = value

    def generate_vertices(self):
        pass

_STATIC_VERTEX_DTYPE = np.dtype([
    ("position", np.float32, 3),
    ("normal", np.float32, 3),
    ("uv", np.float32, 2),
    ("tangent", np.float32, 3),
    ("bitangent", np.float32, 3),
    ("material_id", np.int32),
])

_SKINNED_VERTEX_DTYPE = np.dtype([
    ("position", np.float32, 3),
    ("normal", np.float32, 3),
    ("uv", np.float32, 2),
    ("tangent", np.float32, 3),
    ("bitangent", np.float32, 3),
    ("material_id", np.int32),
    ("skinning_indices1", np.int32, 4),
    ("skinning_weights1", np.float32, 4),
    ("skinning_indices2", np.int32, 4),
    ("skinning_weights2", np.float32, 4),
])

_STATIC_ATTR_SPECS = (
    (0, 3, False, _STATIC_VERTEX_DTYPE.fields["position"][1]),
    (1, 3, False, _STATIC_VERTEX_DTYPE.fields["normal"][1]),
    (2, 2, False, _STATIC_VERTEX_DTYPE.fields["uv"][1]),
    (3, 3, False, _STATIC_VERTEX_DTYPE.fields["tangent"][1]),
    (4, 3, False, _STATIC_VERTEX_DTYPE.fields["bitangent"][1]),
    (5, 1, True, _STATIC_VERTEX_DTYPE.fields["material_id"][1]),
)

_SKINNED_ATTR_SPECS = _STATIC_ATTR_SPECS + (
    (6, 4, True, _SKINNED_VERTEX_DTYPE.fields["skinning_indices1"][1]),
    (7, 4, False, _SKINNED_VERTEX_DTYPE.fields["skinning_weights1"][1]),
    (8, 4, True, _SKINNED_VERTEX_DTYPE.fields["skinning_indices2"][1]),
    (9, 4, False, _SKINNED_VERTEX_DTYPE.fields["skinning_weights2"][1]),
)


def _as_array(arr, tail_shape, dtype):
    if isinstance(arr, np.ndarray):
        out = np.asarray(arr, dtype=dtype)
    elif isinstance(arr, list) and len(arr) > 0 and not isinstance(arr[0], (np.ndarray, list, tuple)):
        out = np.asarray([tuple(x) for x in arr], dtype=dtype)
    else:
        out = np.asarray(arr, dtype=dtype)
    return out.reshape((-1,) + tail_shape)


def compute_tangent_space_arrays(positions: np.ndarray, uvs: np.ndarray, indices: np.ndarray):
    if len(positions) == 0 or len(indices) == 0:
        raise Exception("Empty vertex array or index array")

    if len(indices) % 3 != 0:
        raise Exception("Index array length must be a multiple of 3")

    tri = np.asarray(indices, dtype=np.intp).reshape(-1, 3)
    p0 = positions[tri[:, 0]]
    p1 = positions[tri[:, 1]]
    p2 = positions[tri[:, 2]]
    dp1 = p1 - p0
    dp2 = p2 - p0

    uv0 = uvs[tri[:, 0]]
    uv1 = uvs[tri[:, 1]]
    uv2 = uvs[tri[:, 2]]
    duv1 = uv1 - uv0
    duv2 = uv2 - uv0

    det = 1.0 / ((duv1[:, 0:1] * duv2[:, 1:2] - duv2[:, 0:1] * duv1[:, 1:2]) + 1e-8)
    t = det * (duv2[:, 1:2] * dp1 - duv1[:, 1:2] * dp2)
    b = det * (-duv2[:, 0:1] * dp1 + duv1[:, 0:1] * dp2)

    t_norm = np.linalg.norm(t, axis=-1, keepdims=True)
    b_norm = np.linalg.norm(b, axis=-1, keepdims=True)
    t = np.where(t_norm > 0.0, t / np.where(t_norm > 0.0, t_norm, 1.0), 0.0).astype(np.float32)
    b = np.where(b_norm > 0.0, b / np.where(b_norm > 0.0, b_norm, 1.0), 0.0).astype(np.float32)

    tangents = np.zeros_like(positions, dtype=np.float32)
    bitangents = np.zeros_like(positions, dtype=np.float32)
    flat_idx = tri.ravel()
    tangents[flat_idx] = np.repeat(t, 3, axis=0)
    bitangents[flat_idx] = np.repeat(b, 3, axis=0)
    return tangents, bitangents


def bind_mesh_arrays(
    positions,
    normals,
    uvs,
    indices,
    tangents=None,
    bitangents=None,
    material_ids=None,
    lbs_indices1=None,
    lbs_weights1=None,
    lbs_indices2=None,
    lbs_weights2=None,
    compute_tangent=True,
) -> VAO:
    pos_arr = _as_array(positions, (3,), np.float32)
    nrm_arr = _as_array(normals, (3,), np.float32)
    uv_arr = _as_array(uvs, (2,), np.float32)
    idx_arr = np.ascontiguousarray(indices, dtype=np.uint32).ravel()

    if compute_tangent and (tangents is None or bitangents is None):
        tan_arr, bitan_arr = compute_tangent_space_arrays(pos_arr, uv_arr, idx_arr)
    else:
        tan_arr = np.zeros_like(pos_arr) if tangents is None else _as_array(tangents, (3,), np.float32)
        bitan_arr = np.zeros_like(pos_arr) if bitangents is None else _as_array(bitangents, (3,), np.float32)

    n_verts = len(pos_arr)
    is_skinned = lbs_indices1 is not None and lbs_weights1 is not None
    vertex_dtype = _SKINNED_VERTEX_DTYPE if is_skinned else _STATIC_VERTEX_DTYPE
    attr_specs = _SKINNED_ATTR_SPECS if is_skinned else _STATIC_ATTR_SPECS

    buf = np.empty(n_verts, dtype=vertex_dtype)
    buf["position"] = pos_arr
    buf["normal"] = nrm_arr
    buf["uv"] = uv_arr
    buf["tangent"] = tan_arr
    buf["bitangent"] = bitan_arr
    buf["material_id"] = 0 if material_ids is None else _as_array(material_ids, (), np.int32)

    if is_skinned:
        buf["skinning_indices1"] = _as_array(lbs_indices1, (4,), np.int32)
        buf["skinning_weights1"] = _as_array(lbs_weights1, (4,), np.float32)
        if lbs_indices2 is not None and lbs_weights2 is not None:
            buf["skinning_indices2"] = _as_array(lbs_indices2, (4,), np.int32)
            buf["skinning_weights2"] = _as_array(lbs_weights2, (4,), np.float32)
        else:
            buf["skinning_indices2"] = -1
            buf["skinning_weights2"] = 0.0

    id = glGenVertexArrays(1)
    vbo = glGenBuffers(1)
    ebo = glGenBuffers(1)
    stride = buf.dtype.itemsize

    glBindVertexArray(id)
    glBindBuffer(GL_ARRAY_BUFFER, vbo)
    glBufferData(GL_ARRAY_BUFFER, buf.nbytes, buf.view(np.uint8), GL_STATIC_DRAW)
    for loc, size, is_int, offset in attr_specs:
        glEnableVertexAttribArray(loc)
        ptr = ctypes.c_void_p(offset)
        if is_int:
            glVertexAttribIPointer(loc, size, GL_INT, stride, ptr)
        else:
            glVertexAttribPointer(loc, size, GL_FLOAT, GL_FALSE, stride, ptr)

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, idx_arr.nbytes, idx_arr, GL_STATIC_DRAW)

    glBindBuffer(GL_ARRAY_BUFFER, 0)
    glBindVertexArray(0)

    return VAO(id, [vbo], ebo, idx_arr)


def bind_mesh(vertex_array: list[VertexGL], indices, compute_tangent=True) -> VAO:
    positions = _as_array([v.position for v in vertex_array], (3,), np.float32)
    normals = _as_array([v.normal for v in vertex_array], (3,), np.float32)
    uvs = _as_array([v.uv for v in vertex_array], (2,), np.float32)
    material_ids = np.array([v.material_id for v in vertex_array], dtype=np.int32)
    tangents = None if compute_tangent else _as_array([v.tangent for v in vertex_array], (3,), np.float32)
    bitangents = None if compute_tangent else _as_array([v.bitangent for v in vertex_array], (3,), np.float32)

    has_skinning = any(any(v.skinning_weights1) or any(v.skinning_weights2) for v in vertex_array)
    if has_skinning:
        lbs_i1 = _as_array([v.skinning_indices1 for v in vertex_array], (4,), np.int32)
        lbs_w1 = _as_array([v.skinning_weights1 for v in vertex_array], (4,), np.float32)
        lbs_i2 = _as_array([v.skinning_indices2 for v in vertex_array], (4,), np.int32)
        lbs_w2 = _as_array([v.skinning_weights2 for v in vertex_array], (4,), np.float32)
    else:
        lbs_i1 = lbs_w1 = lbs_i2 = lbs_w2 = None

    return bind_mesh_arrays(
        positions,
        normals,
        uvs,
        indices,
        tangents=tangents,
        bitangents=bitangents,
        material_ids=material_ids,
        lbs_indices1=lbs_i1,
        lbs_weights1=lbs_w1,
        lbs_indices2=lbs_i2,
        lbs_weights2=lbs_w2,
        compute_tangent=compute_tangent,
    )


def to_vertex_array(positions, normals, tex_coords, tangents=None, bitangents=None, lbs_indices1=None, lbs_weights1=None, lbs_indices2=None, lbs_weights2=None) -> list[VertexGL]:
    vertex_array = []
    for i in range(len(positions)):
        tangent = glm.vec3(0) if tangents is None else tangents[i]
        bitangent = glm.vec3(0) if bitangents is None else bitangents[i]

        if lbs_indices2 is not None and lbs_weights2 is not None:
            v = VertexGL(positions[i], normals[i], tex_coords[i], tangent, bitangent, 0, lbs_indices1[i], lbs_weights1[i], lbs_indices2[i], lbs_weights2[i])
        elif lbs_indices1 is not None and lbs_weights1 is not None:
            v = VertexGL(positions[i], normals[i], tex_coords[i], tangent, bitangent, 0, lbs_indices1[i], lbs_weights1[i])
        else:
            v = VertexGL(positions[i], normals[i], tex_coords[i], tangent, bitangent, 0)
        vertex_array.append(v)
    
    return vertex_array

def positions_to_vao(positions) -> VAO:
    id      = glGenVertexArrays(1)
    vbos    = glGenBuffers(1)
    ebo     = None
    indices = None

    glBindVertexArray(id)
    data = np.array(positions).flatten()
    glBindBuffer(GL_ARRAY_BUFFER, vbos)
    glBufferData(GL_ARRAY_BUFFER, data.nbytes, data, GL_STATIC_DRAW)
    glEnableVertexAttribArray(0)
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, ctypes.c_void_p(0))
    glBindBuffer(GL_ARRAY_BUFFER, 0)
    glBindVertexArray(0)

    return VAO(id, vbos, ebo, indices)

def compute_tangent_space(vertices: list[VertexGL], indices: list[int]) -> list[VertexGL]:
    # https://learnopengl.com/Advanced-Lighting/Normal-Mapping

    if len(vertices) == 0 or len(indices) == 0:
        raise Exception("Empty vertex array or index array")
    
    if len(indices) % 3 != 0:
        raise Exception("Index array length must be a multiple of 3")

    tangents, bitangents = [], []
    for i in range(0, len(indices), 3):
        delta_pos1 = glm.vec3(vertices[indices[i+1]].position - vertices[indices[i]].position)
        delta_pos2 = glm.vec3(vertices[indices[i+2]].position - vertices[indices[i]].position)

        delta_uv1 = glm.vec2(vertices[indices[i+1]].uv - vertices[indices[i]].uv)
        delta_uv2 = glm.vec2(vertices[indices[i+2]].uv - vertices[indices[i]].uv)

        det = 1.0 / ((delta_uv1.x * delta_uv2.y - delta_uv2.x * delta_uv1.y) + 1e-8)

        tangent = glm.normalize(det * (delta_uv2.y * delta_pos1 - delta_uv1.y * delta_pos2))
        bitangent = glm.normalize(det * (-delta_uv2.x * delta_pos1 + delta_uv1.x * delta_pos2))

        tangents.append(tangent)
        bitangents.append(bitangent)
    
    for i in range(0, len(indices), 3):
        idx = i//3
        
        vertices[indices[i]].tangent = tangents[idx]
        vertices[indices[i]].bitangent = bitangents[idx]

        vertices[indices[i+1]].tangent = tangents[idx]
        vertices[indices[i+1]].bitangent = bitangents[idx]

        vertices[indices[i+2]].tangent = tangents[idx]
        vertices[indices[i+2]].bitangent = bitangents[idx]

    return vertices