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
        self.vertices                        = vertices
        self.indices                         = indices
        self.is_skinned                      = False
        self.joint_names                     = []
        self.name_to_idx                     = {}
        self.bind_xform_inv                  = []
        self.control_point_idx_to_vertex_idx = {}
        self.vertex_idx_to_control_point_idx = {}
    
    def generate_vertices(self):
        pass

_VERTEX_ATTRS = (
    ("position", 3, np.float32, False),
    ("normal", 3, np.float32, False),
    ("uv", 2, np.float32, False),
    ("tangent", 3, np.float32, False),
    ("bitangent", 3, np.float32, False),
    ("material_id", 1, np.int32, True),
    ("skinning_indices1", 4, np.int32, True),
    ("skinning_weights1", 4, np.float32, False),
    ("skinning_indices2", 4, np.int32, True),
    ("skinning_weights2", 4, np.float32, False),
)

def bind_mesh(vertex_array: list[VertexGL], indices, compute_tangent=True) -> VAO:
    # compute tangent and bitangent
    if compute_tangent:
        vertex_array = compute_tangent_space(vertex_array, indices)

    id   = glGenVertexArrays(1)
    vbos = glGenBuffers(len(_VERTEX_ATTRS))
    ebo  = glGenBuffers(1)

    glBindVertexArray(id)

    for idx, (attr, size, dtype, is_int) in enumerate(_VERTEX_ATTRS):
        data = np.asarray([getattr(v, attr) for v in vertex_array], dtype=dtype).ravel()
        glBindBuffer(GL_ARRAY_BUFFER, vbos[idx])
        glBufferData(GL_ARRAY_BUFFER, data.nbytes, data, GL_STATIC_DRAW)
        glEnableVertexAttribArray(idx)
        if is_int:
            glVertexAttribIPointer(idx, size, GL_INT, 0, ctypes.c_void_p(0))
        else:
            glVertexAttribPointer(idx, size, GL_FLOAT, GL_FALSE, 0, ctypes.c_void_p(0))

    # indices
    data = np.array(indices, dtype=np.uint32).flatten()
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, data.nbytes, data, GL_STATIC_DRAW)

    # unbind
    glBindBuffer(GL_ARRAY_BUFFER, 0)
    glBindVertexArray(0)

    return VAO(id, vbos, ebo, indices)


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