import fbx
import glm
import numpy as np

FbxEuler = fbx.FbxEuler
FbxNode  = fbx.FbxNode

FBX_EULER_ORDER_MAP = {
    FbxEuler.eOrderXYZ: (0, 1, 2),
    FbxEuler.eOrderXZY: (0, 2, 1),
    FbxEuler.eOrderYXZ: (1, 0, 2),
    FbxEuler.eOrderYZX: (1, 2, 0),
    FbxEuler.eOrderZXY: (2, 0, 1),
    FbxEuler.eOrderZYX: (2, 1, 0),
}

def to_quat(x, order):
    o = FBX_EULER_ORDER_MAP.get(order)
    if o is None:
        raise ValueError(f"Unknown Euler order: {order}")

    rx = glm.angleAxis(np.deg2rad(x[0], dtype=np.float32), glm.vec3(1, 0, 0))
    ry = glm.angleAxis(np.deg2rad(x[1], dtype=np.float32), glm.vec3(0, 1, 0))
    rz = glm.angleAxis(np.deg2rad(x[2], dtype=np.float32), glm.vec3(0, 0, 1))
    axes = (rx, ry, rz)
    return axes[o[2]] * axes[o[1]] * axes[o[0]]

def to_vec3(x):
    return glm.vec3(x[0], x[1], x[2])

def parse_nodes_by_type(node, joints, parent_idx, node_type, scale):
    if node.GetTypeName() == "Null":
        for i in range(node.GetChildCount()):
            parse_nodes_by_type(node.GetChild(i), joints, parent_idx, node_type, scale)
        return
    
    is_type = False
    for i in range(node.GetNodeAttributeCount()):
        attr = node.GetNodeAttributeByIndex(i)
        if attr.GetAttributeType() == node_type:
            is_type = True
            break
    
    if is_type:
        from .parser import JointData

        name = node.GetName()
        order = node.GetRotationOrder(FbxNode.eDestinationPivot)
        local_T = to_vec3(node.LclTranslation.Get())
        local_R = to_quat(node.LclRotation.Get(), order)
        local_S = to_vec3(node.LclScaling.Get())

        dest_pre_R = node.GetPreRotation(FbxNode.eDestinationPivot)
        pre_quat = to_quat(dest_pre_R, order)

        joint = JointData()
        joint.name       = name
        joint.local_S    = local_S
        joint.local_T    = scale * local_T
        joint.local_R    = local_R
        joint.pre_quat   = pre_quat
        joint.parent_idx = parent_idx
        joints.append(joint)
        parent_idx = len(joints) - 1
    else:
        return
    
    for i in range(node.GetChildCount()):
        parse_nodes_by_type(node.GetChild(i), joints, parent_idx, node_type, scale)