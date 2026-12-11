import torch

from . import rotmat, quat, aaxis, ortho6d

"""
Operations
"""
def interpolate(x_from, x_to, t):
    r_from, p_from = x_from[..., :3, :3], x_from[..., :3, 3]
    r_to,   p_to   = x_to[..., :3, :3], x_to[..., :3, 3]

    r = rotmat.interpolate(r_from, r_to, t)
    t_arr = torch.tensor([t], dtype=p_from.dtype, device=p_from.device) if isinstance(t, (int, float)) else torch.as_tensor(t, dtype=p_from.dtype, device=p_from.device)
    if t_arr.ndim == 0:
        t_arr = t_arr.reshape(1)
    p = p_from[..., None, :] + (p_to - p_from)[..., None, :] * t_arr[..., None]

    return rotmat.to_xform(r, translation=p)

def fk(local_xforms, root_pos, skeleton):
    """
    Attributes:
        local_xforms: (..., J, 4, 4)
        root_pos: (..., 3), global root position
        skeleton: aPyOpenGL.agl.Skeleton
    """
    pre_xforms = torch.from_numpy(skeleton._pre_xforms).to(device=local_xforms.device, dtype=local_xforms.dtype)
    parents    = skeleton._parent_idx

    root_pre = pre_xforms[0].expand(local_xforms.shape[:-3] + (4, 4)).clone()
    root_pre[..., :3, 3] = torch.as_tensor(root_pos, device=local_xforms.device, dtype=local_xforms.dtype)

    global_xforms = [root_pre @ local_xforms[..., 0, :, :]]
    for i in range(1, skeleton.num_joints):
        global_xforms.append(global_xforms[parents[i]] @ pre_xforms[i] @ local_xforms[..., i, :, :])

    return torch.stack(global_xforms, dim=-3)

"""
Transformation matrix to other representation
"""
def to_rotmat(xform):
    return xform[..., :3, :3].clone()

def to_quat(xform):
    return rotmat.to_quat(to_rotmat(xform))

def to_aaxis(xform):
    return quat.to_aaxis(to_quat(xform))

def to_ortho6d(xform):
    return rotmat.to_ortho6d(to_rotmat(xform))

def to_translation(xform):
    return xform[..., :3, 3].clone()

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