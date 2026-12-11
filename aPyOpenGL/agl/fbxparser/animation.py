from __future__ import annotations

import fbx
import glm
import numpy as np

from .keyframe import KeyInterpType, Keyframe, NodeKeyframes, SceneKeyframes

FbxAnimLayer = fbx.FbxAnimLayer
FbxCriteria  = fbx.FbxCriteria
FbxEuler     = fbx.FbxEuler
FbxNode      = fbx.FbxNode

def get_scene_animation(
    anim_stack,
    node,
    scale,
    target_names=None,
    root_name=None,
    read_scale=True,
    raw=False,
):
    criteria = FbxCriteria.ObjectType(FbxAnimLayer.ClassId)
    num_anim_layers = anim_stack.GetMemberCount(criteria)

    if num_anim_layers > 1:
        print(f"Warning: {num_anim_layers} animation layers found, only the first one will be used")

    time_mode = anim_stack.GetScene().GetGlobalSettings().GetTimeMode()
    scene_keyframes = SceneKeyframes(anim_stack.GetName())
    scene_keyframes.start_frame = anim_stack.LocalStart.Get().GetFrameCount(time_mode)
    scene_keyframes.end_frame = anim_stack.LocalStop.Get().GetFrameCount(time_mode)
    scene_keyframes.fps = fbx.FbxTime.GetFrameRate(time_mode)

    if num_anim_layers == 0:
        return scene_keyframes

    anim_layer = anim_stack.GetMember(criteria, 0)
    get_animations(
        scene_keyframes,
        anim_layer,
        node,
        scale,
        time_mode=time_mode,
        target_names=target_names,
        root_name=root_name,
        read_scale=read_scale,
        raw=raw,
    )
    return scene_keyframes

def get_animations(
    scene_kfs: SceneKeyframes,
    anim_layer,
    node,
    scale,
    time_mode=None,
    target_names=None,
    root_name=None,
    read_scale=True,
    raw=False,
):
    if target_names is None or node.GetName() in target_names:
        animation = get_keyframe_animation(
            node,
            anim_layer,
            scale,
            time_mode=time_mode,
            read_pos=(root_name is None or node.GetName() == root_name),
            read_scale=read_scale,
            raw=raw,
        )
        scene_kfs.node_keyframes.append(animation)
    for i in range(node.GetChildCount()):
        get_animations(
            scene_kfs,
            anim_layer,
            node.GetChild(i),
            scale,
            time_mode=time_mode,
            target_names=target_names,
            root_name=root_name,
            read_scale=read_scale,
            raw=raw,
        )

def get_keyframe_animation(
    node,
    anim_layer,
    scale,
    time_mode=None,
    read_pos=True,
    read_scale=True,
    raw=False,
) -> NodeKeyframes:
    node_kfs = NodeKeyframes(node.GetName())

    # rotation order
    order = node.GetRotationOrder(FbxNode.eSourcePivot)
    if order == FbxEuler.eOrderXYZ:
        node_kfs.euler_order = glm.ivec3(0, 1, 2)
    elif order == FbxEuler.eOrderXZY:
        node_kfs.euler_order = glm.ivec3(0, 2, 1)
    elif order == FbxEuler.eOrderYXZ:
        node_kfs.euler_order = glm.ivec3(1, 0, 2)
    elif order == FbxEuler.eOrderYZX:
        node_kfs.euler_order = glm.ivec3(1, 2, 0)
    elif order == FbxEuler.eOrderZXY:
        node_kfs.euler_order = glm.ivec3(2, 0, 1)
    elif order == FbxEuler.eOrderZYX:
        node_kfs.euler_order = glm.ivec3(2, 1, 0)
    else:
        print(f"Warning: unsupported rotation order {order}")
    
    # get keyframes
    for i, channel in enumerate(["X", "Y", "Z"]):
        if read_pos:
            anim_curve = node.LclTranslation.GetCurve(anim_layer, channel)
            if anim_curve:
                node_kfs.pos[i] = get_keyframes(anim_curve, scale, time_mode=time_mode, raw=raw)
        
        anim_curve = node.LclRotation.GetCurve(anim_layer, channel)
        if anim_curve:
            node_kfs.euler[i] = get_keyframes(anim_curve, 1.0, time_mode=time_mode, raw=raw)
        
        if read_scale:
            anim_curve = node.LclScaling.GetCurve(anim_layer, channel)
            if anim_curve:
                node_kfs.scale[i] = get_keyframes(anim_curve, 1.0, time_mode=time_mode, raw=raw)

    return node_kfs

def get_keyframes(anim_curve, scale, time_mode=None, raw=False) -> list[Keyframe]:
    count = anim_curve.KeyGetCount()
    if raw:
        frames = np.empty(count, dtype=np.float64)
        values = np.empty(count, dtype=np.float64)
        if time_mode is not None:
            for i in range(count):
                frames[i] = anim_curve.KeyGetTime(i).GetFrameCount(time_mode)
                values[i] = scale * anim_curve.KeyGetValue(i)
        else:
            for i in range(count):
                frames[i] = anim_curve.KeyGetTime(i).GetFrameCount()
                values[i] = scale * anim_curve.KeyGetValue(i)
        return (frames, values)

    keys = []
    for i in range(count):
        value = scale * anim_curve.KeyGetValue(i)
        t = anim_curve.KeyGetTime(i)
        frame = t.GetFrameCount(time_mode) if time_mode is not None else t.GetFrameCount()
        interp_type = get_interpolation_type(anim_curve.KeyGetInterpolation(i))
        keys.append(Keyframe(value, frame, interp_type))

    return keys

def get_interpolation_type(flag):
    FbxAnimCurveDef = fbx.FbxAnimCurveDef
    if (flag & FbxAnimCurveDef.eInterpolationConstant) == FbxAnimCurveDef.eInterpolationConstant:
        return KeyInterpType.eCONSTANT
    if (flag & FbxAnimCurveDef.eInterpolationLinear) == FbxAnimCurveDef.eInterpolationLinear:
        return KeyInterpType.eLINEAR
    if (flag & FbxAnimCurveDef.eInterpolationCubic) == FbxAnimCurveDef.eInterpolationCubic:
        return KeyInterpType.eCUBIC
    return KeyInterpType.eUNKNOWN