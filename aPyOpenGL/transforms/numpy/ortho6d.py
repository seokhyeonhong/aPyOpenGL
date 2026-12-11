import numpy as np

from . import rotmat, quat, aaxis, xform

"""
Operations
"""
def fk(local_ortho6d, root_pos, skeleton):
    global_rotmats, global_pos = rotmat.fk(to_rotmat(local_ortho6d), root_pos, skeleton)
    return rotmat.to_ortho6d(global_rotmats), global_pos

def mul(r0, r1):
    res = np.matmul(to_rotmat(r0), to_rotmat(r1))
    return rotmat.to_ortho6d(res)

def inv(r):
    res = np.swapaxes(to_rotmat(r), -2, -1)
    return rotmat.to_ortho6d(res)

"""
Orthonormal 6D rotation to other representation
"""
def to_rotmat(ortho6d):
    x_, y_ = ortho6d[..., :3], ortho6d[..., 3:]

    # normalize x
    x = x_ / (np.linalg.norm(x_, axis=-1, keepdims=True) + 1e-8)

    # normalize y
    y = y_ - np.sum(x * y_, axis=-1, keepdims=True) * x
    y = y / (np.linalg.norm(y, axis=-1, keepdims=True) + 1e-8)

    # normalize z
    z = np.cross(x, y, axis=-1)

    return np.stack([x, y, z], axis=-2) # (..., 3, 3)

def to_aaxis(ortho6d):
    return rotmat.to_aaxis(to_rotmat(ortho6d))

def to_quat(ortho6d):
    return rotmat.to_quat(to_rotmat(ortho6d))

def to_xform(ortho6d, translation=None):
    return rotmat.to_xform(to_rotmat(ortho6d), translation=translation)

"""
Other representation to 6D rotation
"""
def from_aaxis(a):
    return aaxis.to_ortho6d(a)

def from_quat(q):
    return quat.to_ortho6d(q)

def from_rotmat(r):
    return rotmat.to_ortho6d(r)

def from_xform(x):
    return xform.to_ortho6d(x)