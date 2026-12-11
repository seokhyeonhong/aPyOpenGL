import numpy as np

from . import rotmat, quat, aaxis, ortho6d

"""
Operations
"""
def interpolate(x0, x1, t):
    r0, p0 = x0[..., :3, :3], x0[..., :3, 3]
    r1, p1 = x1[..., :3, :3], x1[..., :3, 3]

    r = rotmat.interpolate(r0, r1, t)
    t_arr = np.array([t], dtype=p0.dtype) if isinstance(t, (int, float)) else np.asarray(t, dtype=p0.dtype)
    if t_arr.ndim == 0:
        t_arr = t_arr.reshape(1)
    p = p0[..., None, :] + (p1 - p0)[..., None, :] * t_arr[..., None]

    return rotmat.to_xform(r, translation=p)

def fk(local_xforms, root_pos, skeleton):
    """
    Attributes:
        local_xforms: (..., J, 4, 4)
        root_pos: (..., 3), global root position
        skeleton: aPyOpenGL.agl.Skeleton
    """
    pre_xforms = skeleton._pre_xforms
    parents    = skeleton._parent_idx

    root_pre = np.broadcast_to(pre_xforms[0], local_xforms.shape[:-3] + (4, 4)).copy()
    root_pre[..., :3, 3] = root_pos

    global_xforms = [root_pre @ local_xforms[..., 0, :, :]]
    for i in range(1, skeleton.num_joints):
        global_xforms.append(global_xforms[parents[i]] @ pre_xforms[i] @ local_xforms[..., i, :, :])

    return np.stack(global_xforms, axis=-3)

"""
Transformation matrix to other representation
"""
def to_rotmat(xform):
    return xform[..., :3, :3].copy()

def to_quat(xform):
    return rotmat.to_quat(to_rotmat(xform))

def to_aaxis(xform):
    return quat.to_aaxis(to_quat(xform))

def to_ortho6d(xform):
    return rotmat.to_ortho6d(to_rotmat(xform))

def to_translation(xform):
    return np.ascontiguousarray(xform[..., :3, 3])

"""
Other representation to transformation matrix
"""
def from_rotmat(r, translation=None):
    return rotmat.to_xform(r, translation=translation)

def from_quat(q, translation=None):
    return quat.to_xform(q, translation=translation)

def from_aaxis(a, translation=None):
    return aaxis.to_xform(a, translation=translation)

def from_ortho6d(r, translation=None):
    return ortho6d.to_xform(r, translation=translation)