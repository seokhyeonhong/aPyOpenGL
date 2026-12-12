import fbx
import glm
import numpy as np

from .parser import SkinningData

def _fbx_amatrix_to_glm(matrix, scale):
    Q = matrix.GetQ()
    T = matrix.GetT()
    S = matrix.GetS()
    q = glm.quat(Q[3], Q[0], Q[1], Q[2])
    t = glm.vec3(T[0], T[1], T[2]) * scale
    s = glm.vec3(S[0], S[1], S[2])
    return glm.translate(glm.mat4(1.0), t) * glm.mat4_cast(q) * glm.scale(glm.mat4(1.0), s)


def get_skinning(skinning_data: SkinningData, geometry, control_idx_to_vertex_idx, vertex_num, scale):
    skin_count = geometry.GetDeformerCount(fbx.FbxDeformer.eSkin)

    if skin_count > 1:
        print("Warning: More than one skin deformer found")
        skin_count = 1

    if skin_count == 0:
        return False
    
    joint_indices = np.full((vertex_num, 8), -1, dtype=np.int32)
    joint_weights = np.zeros((vertex_num, 8), dtype=np.float32)
    vertex_skinning_count = np.zeros(vertex_num, dtype=np.int32)
    overflow_count = 0

    for i in range(skin_count):
        skin = geometry.GetDeformer(i, fbx.FbxDeformer.eSkin)
        cluster_count = skin.GetClusterCount()

        for j in range(cluster_count):
            cluster = skin.GetCluster(j)
            if cluster.GetLinkMode() != fbx.FbxCluster.eNormalize:
                print("Warning: Skinning mode unknown")
                cluster.SetLinkMode(fbx.FbxCluster.eNormalize)

            link = cluster.GetLink()
            if link is None:
                print("Warning: Link error")
                continue

            joint_name = link.GetName()
            is_new_joint = joint_name not in skinning_data.name_to_idx
            if is_new_joint:
                skinning_data.joint_names.append(joint_name)
                joint_idx = len(skinning_data.joint_names) - 1
                skinning_data.name_to_idx[joint_name] = joint_idx
            else:
                joint_idx = skinning_data.name_to_idx[joint_name]

            idx_count = cluster.GetControlPointIndicesCount()
            indices = cluster.GetControlPointIndices()
            weights = cluster.GetControlPointWeights()

            v_ids = []
            v_ws = []
            for k in range(idx_count):
                control_point_idx = indices[k]
                vertex_weight = float(weights[k])
                vertex_indices = control_idx_to_vertex_idx.get(control_point_idx, None)
                if vertex_indices is None:
                    print(f"Warning: Vertex not found at control point {control_point_idx}")
                    continue
                for vertex_idx in vertex_indices:
                    v_ids.append(vertex_idx)
                    v_ws.append(vertex_weight)

            if v_ids:
                if len(v_ids) == len(set(v_ids)):
                    vv = np.asarray(v_ids, dtype=np.intp)
                    ww = np.asarray(v_ws, dtype=np.float32)
                    cc = vertex_skinning_count[vv]
                    valid = cc < 8
                    overflow_count += len(vv) - int(np.count_nonzero(valid))
                    if np.any(valid):
                        vv_v = vv[valid]
                        cc_v = cc[valid]
                        joint_indices[vv_v, cc_v] = joint_idx
                        joint_weights[vv_v, cc_v] = ww[valid]
                        vertex_skinning_count[vv_v] = cc_v + 1
                else:
                    for vertex_idx, vertex_weight in zip(v_ids, v_ws):
                        cnt = int(vertex_skinning_count[vertex_idx])
                        if cnt < 8:
                            joint_indices[vertex_idx, cnt] = joint_idx
                            joint_weights[vertex_idx, cnt] = vertex_weight
                            vertex_skinning_count[vertex_idx] = cnt + 1
                        else:
                            overflow_count += 1

            if is_new_joint:
                # global initial transform of the geometry node that contains the link node
                matrix = fbx.FbxAMatrix()
                global_xform = _fbx_amatrix_to_glm(cluster.GetTransformMatrix(matrix), scale)
                # joint transformations at binding pose
                xform = _fbx_amatrix_to_glm(cluster.GetTransformLinkMatrix(matrix), scale)
                skinning_data.offset_xform.append(glm.inverse(xform) * global_xform)

            if cluster.GetAssociateModel() is not None:
                print("Warning: Associate model is not None")

    if overflow_count > 0:
        print(f"Warning: Too many skinning weights ({overflow_count} skipped)")

    w_sum = joint_weights.sum(axis=1, keepdims=True, dtype=np.float64)
    nonzero = w_sum[:, 0] > 0.0
    if np.any(nonzero):
        joint_weights[nonzero] = (joint_weights[nonzero].astype(np.float64) / w_sum[nonzero]).astype(np.float32)

    skinning_data.joint_indices1 = np.ascontiguousarray(joint_indices[:, :4])
    skinning_data.joint_weights1 = np.ascontiguousarray(joint_weights[:, :4])
    skinning_data.joint_indices2 = np.ascontiguousarray(joint_indices[:, 4:])
    skinning_data.joint_weights2 = np.ascontiguousarray(joint_weights[:, 4:])

    return True