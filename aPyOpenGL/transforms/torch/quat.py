import torch
import torch.nn.functional as F
from . import rotmat, aaxis, euler, ortho6d, xform

def _cross(a, b):
    ax, ay, az = torch.split(a, 1, dim=-1)
    bx, by, bz = torch.split(b, 1, dim=-1)
    return torch.cat([ay*bz - az*by, az*bx - ax*bz, ax*by - ay*bx], dim=-1)

"""
Quaternion operations
"""
def mul(q0, q1):
    r0, i0, j0, k0 = torch.split(q0, 1, dim=-1)
    r1, i1, j1, k1 = torch.split(q1, 1, dim=-1)
    
    res = torch.cat([
        r0*r1 - i0*i1 - j0*j1 - k0*k1,
        r0*i1 + i0*r1 + j0*k1 - k0*j1,
        r0*j1 - i0*k1 + j0*r1 + k0*i1,
        r0*k1 + i0*j1 - j0*i1 + k0*r1
    ], dim=-1)

    return res

def mul_vec(q, v):
    t = 2.0 * _cross(q[..., 1:], v)
    res = v + q[..., 0:1] * t + _cross(q[..., 1:], t)
    return res

def inv(q):
    return torch.cat([q[..., 0:1], -q[..., 1:]], dim=-1)

def identity(device="cpu"):
    return torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)

def interpolate(q_from, q_to, t):
    """
    Args:
        q_from: (..., 4)
        q_to: (..., 4)
        t: (..., t) or (t,), or just a float
    Returns:
        interpolated quaternion (..., 4, t)
    """
    device = q_from.device
    is_1d = q_from.ndim == 1
    if is_1d:
        q_from = q_from[None]
        q_to = q_to[None]
    
    # ensure t is a torch tensor
    if isinstance(t, (int, float)):
        t = torch.tensor([t], dtype=torch.float32, device=device)
    t = torch.zeros_like(q_from[..., 0:1]) + t # (..., t)
    
    # ensure unit quaternions
    q_from_ = F.normalize(q_from, dim=-1, eps=1e-8) # (..., 4)
    q_to_   = F.normalize(q_to,   dim=-1, eps=1e-8) # (..., 4)

    # ensure positive dot product
    dot = torch.sum(q_from_ * q_to_, dim=-1) # (...,)
    neg = dot < 0.0
    dot[neg] = -dot[neg]
    q_to_[neg] = -q_to_[neg]

    # omega = arccos(dot)
    linear = dot > 0.9999
    omegas = torch.acos(torch.clamp(dot[~linear], -1.0, 1.0)) # (...,)
    omegas = omegas[..., None] # (..., 1)
    sin_omegas = torch.sin(omegas) # (..., 1)

    # interpolation amounts
    t0 = torch.empty_like(t)
    t0[linear] = 1.0 - t[linear]
    t0[~linear] = torch.sin((1.0 - t[~linear]) * omegas) / sin_omegas # (..., t)

    t1 = torch.empty_like(t)
    t1[linear] = t[linear]
    t1[~linear] = torch.sin(t[~linear] * omegas) / sin_omegas # (..., t)
    
    # interpolate
    q_interp = t0[..., None, :] * q_from_[..., :, None] + t1[..., None, :] * q_to_[..., :, None] # (..., 4, t)
    q_interp = F.normalize(q_interp, dim=-2, eps=1e-8) # (..., 4, t)
    
    return q_interp[0] if is_1d else q_interp

def between_vecs(v_from, v_to):
    v_from_ = F.normalize(v_from, dim=-1, eps=1e-8) # (..., 3)
    v_to_   = F.normalize(v_to,   dim=-1, eps=1e-8) # (..., 3)

    dot = torch.clamp(torch.sum(v_from_ * v_to_, dim=-1, keepdim=True), -1.0, 1.0) # (..., 1)
    cross = _cross(v_from_, v_to_)
    cross = F.normalize(cross, dim=-1, eps=1e-8) # (..., 3)

    antiparallel = dot < -1.0 + 1e-6
    ref_x = torch.tensor([1.0, 0.0, 0.0], dtype=v_from_.dtype, device=v_from_.device)
    ref_y = torch.tensor([0.0, 1.0, 0.0], dtype=v_from_.dtype, device=v_from_.device)
    ref = torch.where(torch.abs(v_from_[..., 0:1]) < 0.9, ref_x, ref_y)
    ortho = F.normalize(_cross(v_from_, ref), dim=-1, eps=1e-8)

    real = torch.where(antiparallel, torch.zeros_like(dot), torch.sqrt(0.5 * (1.0 + dot)))
    imag = torch.where(antiparallel, ortho, torch.sqrt(0.5 * (1.0 - dot)) * cross)

    return torch.cat([real, imag], dim=-1)

def fk(local_quats, root_pos, skeleton):
    """
    Attributes:
        local_quats: (..., J, 4)
        root_pos: (..., 3), global root position
        skeleton: aPyOpenGL.agl.Skeleton
    """
    pre_quats = torch.from_numpy(skeleton._pre_quats).to(device=local_quats.device, dtype=local_quats.dtype)
    pre_pos   = torch.from_numpy(skeleton._local_pos).to(device=local_quats.device, dtype=local_quats.dtype)
    parents   = skeleton._parent_idx

    root_pos = torch.as_tensor(root_pos, device=local_quats.device, dtype=local_quats.dtype).expand(local_quats.shape[:-2] + (3,))
    global_quats = [mul(pre_quats[0], local_quats[..., 0, :])]
    global_pos   = [root_pos]

    for i in range(1, skeleton.num_joints):
        p = parents[i]
        global_quats.append(mul(mul(global_quats[p], pre_quats[i]), local_quats[..., i, :]))
        global_pos.append(mul_vec(global_quats[p], pre_pos[i]) + global_pos[p])

    return torch.stack(global_quats, dim=-2), torch.stack(global_pos, dim=-2)

""" Quaternion to other representations """
def to_aaxis(quat):
    axis, angle = torch.empty_like(quat[..., 1:]), torch.empty_like(quat[..., 0])

    # small angles
    length = torch.sqrt(torch.sum(quat[..., 1:] * quat[..., 1:], dim=-1)) # (...,)
    small_angles = length < 1e-8

    # avoid division by zero
    angle[small_angles] = 0.0
    axis[small_angles]  = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32, device=quat.device) # (..., 3)

    # normal case
    angle[~small_angles] = 2.0 * torch.atan2(length[~small_angles], quat[..., 0][~small_angles]) # (...,)
    axis[~small_angles]  = quat[..., 1:][~small_angles] / length[~small_angles][..., None] # (..., 3)

    # make sure angle is in [-pi, pi)
    large_angles = angle >= torch.pi
    angle[large_angles] = angle[large_angles] - 2 * torch.pi

    return axis * angle[..., None]

def to_rotmat(quat):
    two_s = 2.0 / torch.sum(quat * quat, dim=-1) # (...,)
    r, i, j, k = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]

    rotmat = torch.stack([
        1.0 - two_s * (j*j + k*k),
        two_s * (i*j - k*r),
        two_s * (i*k + j*r),
        two_s * (i*j + k*r),
        1.0 - two_s * (i*i + k*k),
        two_s * (j*k - i*r),
        two_s * (i*k - j*r),
        two_s * (j*k + i*r),
        1.0 - two_s * (i*i + j*j)
    ], dim=-1)
    return rotmat.reshape(quat.shape[:-1] + (3, 3)) # (..., 3, 3)

def to_ortho6d(quat):
    return rotmat.to_ortho6d(to_rotmat(quat))

def to_xform(quat, translation=None):
    return rotmat.to_xform(to_rotmat(quat), translation=translation)

def to_euler(quat, order, radians=True):
    return rotmat.to_euler(to_rotmat(quat), order, radians=radians)

"""
Other representations to quaternion
"""
def from_aaxis(a):
    return aaxis.to_quat(a)

def from_euler(angles, order, radians=True):
    return euler.to_quat(angles, order, radians=radians)

def from_rotmat(r):
    return rotmat.to_quat(r)

def from_ortho6d(r6d):
    return ortho6d.to_quat(r6d)

def from_xform(x):
    return xform.to_quat(x)