from __future__ import annotations
from enum import Enum

import glm
import numpy as np

from aPyOpenGL.transforms import n_quat

class KeyInterpType(Enum):
    eUNKNOWN = 0
    eCONSTANT = 1
    eLINEAR = 2
    eCUBIC = 3

class Keyframe:
    def __init__(self, value=0.0, frame=0.0, type=KeyInterpType.eUNKNOWN):
        self.value = value
        self.frame = frame
        self.type  = type

class NodeKeyframes:
    def __init__(self, name, euler_order=None, euler=None, pos=None, scale=None):
        self.name        = name
        self.euler_order = glm.ivec3(0) if euler_order is None else euler_order
        self.euler       = [[], [], []] if euler is None else euler # in degrees
        self.pos         = [[], [], []] if pos is None else pos
        self.scale       = [[], [], []] if scale is None else scale

class SceneKeyframes:
    def __init__(self, name, node_keyframes=None, start_frame=0, end_frame=0, fps=30.0):
        self.name           = name
        self.node_keyframes = [] if node_keyframes is None else node_keyframes
        self.start_frame    = start_frame
        self.end_frame      = end_frame
        self.fps            = fps

def _interp_channel(keys, frame_idx_arr):
    if isinstance(keys, tuple):
        xp, fp = keys
    elif keys:
        xp = np.array([k.frame for k in keys], dtype=np.float64)
        fp = np.array([k.value for k in keys], dtype=np.float64)
    else:
        return None

    if len(xp) == 0:
        return None

    vals = np.interp(frame_idx_arr, xp, fp)
    left = np.searchsorted(xp, frame_idx_arr, side="left")
    exact = (left < len(xp)) & (xp[np.minimum(left, len(xp) - 1)] == frame_idx_arr)
    vals[exact] = fp[left[exact]]
    return vals

def _resample_by_keyframes(keyframes: list[Keyframe], frame_idx: list[int]):
    if not keyframes:
        return []

    xp = np.array([k.frame for k in keyframes], dtype=np.float64)
    fp = np.array([k.value for k in keyframes], dtype=np.float64)
    frame_idx_arr = np.asarray(frame_idx, dtype=np.float64)
    vals = _interp_channel((xp, fp), frame_idx_arr)
    lower_indices = np.clip(np.searchsorted(xp, frame_idx_arr, side="right") - 1, 0, len(xp) - 1)

    return [
        Keyframe(value=float(vals[i]), frame=frame_idx[i], type=keyframes[int(lower_indices[i])].type)
        for i in range(len(frame_idx))
    ]

def _resample_by_node_keyframes(original: NodeKeyframes, frame_idx: list[int]):
    resampled = NodeKeyframes(original.name, euler_order=original.euler_order)
    for i in range(3):
        resampled.euler[i] = _resample_by_keyframes(original.euler[i], frame_idx)
        resampled.pos[i]   = _resample_by_keyframes(original.pos[i], frame_idx)
        resampled.scale[i] = _resample_by_keyframes(original.scale[i], frame_idx)

    return resampled

def _resample_by_scene_keyframes(scene: SceneKeyframes, frame_idx: list[int]):
    resampled = SceneKeyframes(name=scene.name, start_frame=scene.start_frame, end_frame=scene.end_frame, fps=scene.fps)
    for i in range(len(scene.node_keyframes)):
        keys = _resample_by_node_keyframes(scene.node_keyframes[i], frame_idx)
        resampled.node_keyframes.append(keys)
    
    return resampled

def resample(value, frame_idx) -> SceneKeyframes:
    if isinstance(value, SceneKeyframes):
        return _resample_by_scene_keyframes(value, frame_idx)
    elif isinstance(value, NodeKeyframes):
        return _resample_by_node_keyframes(value, frame_idx)
    elif isinstance(value, list):
        return _resample_by_keyframes(value, frame_idx)
    else:
        raise ValueError(f"Unsupported type {type(value)}")

def get_values(keys: list[Keyframe], nof, scale=1.0):
    values = np.zeros(nof, dtype=np.float32)

    if len(keys) == 0:
        return values
    
    if len(keys) != nof:
        raise ValueError(f"Number of keyframes ({len(keys)}) must be equal to the number of frames ({nof}).")

    for i in range(len(keys)):
        values[i] = keys[i].value * scale

    return values

def get_rotations_from_resampled(names: list[str], scene: SceneKeyframes, nof):
    resampled_rotations = []

    # name to node index
    name_to_idx = {}
    for i in range(len(scene.node_keyframes)):
        name_to_idx[scene.node_keyframes[i].name] = i
    
    # iterate
    for i in range(len(names)):
        idx = name_to_idx.get(names[i], None)
        if idx is None:
            rotations = np.stack([n_quat.identity()] * nof, axis=0)
            print(f"Warning: node {names[i]} not found in the scene.")
        else:
            node = scene.node_keyframes[idx]
            order = node.euler_order

            to_rad = np.pi / 180.0
            e0 = get_values(node.euler[order.x], nof, scale=to_rad)
            e1 = get_values(node.euler[order.y], nof, scale=to_rad)
            e2 = get_values(node.euler[order.z], nof, scale=to_rad)
            E = np.stack([e2, e1, e0], axis=1)

            # E2 * E1 * E0
            xyz = ["x", "y", "z"]
            order = xyz[order.z] + xyz[order.y] + xyz[order.x]
            rotations = n_quat.from_euler(E, order, radians=True)
        
        resampled_rotations.append(rotations)

    resampled_rotations = np.stack(resampled_rotations, axis=1)
    return resampled_rotations

def get_positions_from_resampled(name: str, scene: SceneKeyframes, nof):
    idx = -1
    for i in range(len(scene.node_keyframes)):
        if scene.node_keyframes[i].name == name:
            idx = i
            break
    
    if idx == -1:
        print(f"Warning: node {name} not found in the scene.")
        return []
    
    node = scene.node_keyframes[idx]
    nof = scene.end_frame - scene.start_frame + 1
    return np.stack([get_values(node.pos[i], nof) for i in range(3)], axis=-1)

def resample_motion_from_scene(names: list[str], scene: SceneKeyframes, frame_idx):
    name_to_node = {nk.name: nk for nk in scene.node_keyframes}
    frame_idx_arr = np.asarray(frame_idx, dtype=np.float64)
    nof = len(frame_idx_arr)
    to_rad = np.pi / 180.0
    xyz = ("x", "y", "z")

    resampled_rotations = []
    for name in names:
        node = name_to_node.get(name)
        if node is None:
            print(f"Warning: node {name} not found in the scene.")
            rotations = np.tile(n_quat.identity(), (nof, 1))
        else:
            order = node.euler_order
            channels = []
            for c in (order.z, order.y, order.x):
                vals = _interp_channel(node.euler[c], frame_idx_arr)
                channels.append(np.zeros(nof, dtype=np.float32) if vals is None else (vals * to_rad).astype(np.float32))
            E = np.stack(channels, axis=1)
            order_str = xyz[order.z] + xyz[order.y] + xyz[order.x]
            rotations = n_quat.from_euler(E, order_str, radians=True)
        resampled_rotations.append(rotations)

    if not names:
        return np.zeros((nof, 0, 4), dtype=np.float32), np.zeros((nof, 3), dtype=np.float32)

    rotations_all = np.stack(resampled_rotations, axis=1)

    root_node = name_to_node.get(names[0])
    if root_node is None:
        print(f"Warning: node {names[0]} not found in the scene.")
        positions = np.zeros((nof, 3), dtype=np.float32)
    else:
        pos_channels = []
        for c in range(3):
            vals = _interp_channel(root_node.pos[c], frame_idx_arr)
            pos_channels.append(np.zeros(nof, dtype=np.float32) if vals is None else vals.astype(np.float32))
        positions = np.stack(pos_channels, axis=-1)

    return rotations_all, positions