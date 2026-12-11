import fbx
import glm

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
    
    skinning_data.joint_indices1 = [glm.ivec4(-1) for _ in range(vertex_num)]
    skinning_data.joint_weights1 = [glm.vec4(0.0) for _ in range(vertex_num)]
    skinning_data.joint_indices2 = [glm.ivec4(-1) for _ in range(vertex_num)]
    skinning_data.joint_weights2 = [glm.vec4(0.0) for _ in range(vertex_num)]

    vertex_skinning_count = [0 for _ in range(vertex_num)]
    vertex_skinning_weight_sum = [0.0 for _ in range(vertex_num)]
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

            for k in range(idx_count):
                control_point_idx = indices[k]
                vertex_weight = float(weights[k])
                vertex_indices = control_idx_to_vertex_idx.get(control_point_idx, None)
                if vertex_indices is None:
                    print(f"Warning: Vertex not found at control point {control_point_idx}")
                    continue
                for vertex_idx in vertex_indices:
                    cnt = vertex_skinning_count[vertex_idx]
                    if cnt < 4:
                        skinning_data.joint_indices1[vertex_idx][cnt] = joint_idx
                        skinning_data.joint_weights1[vertex_idx][cnt] = vertex_weight
                    elif cnt < 8:
                        skinning_data.joint_indices2[vertex_idx][cnt - 4] = joint_idx
                        skinning_data.joint_weights2[vertex_idx][cnt - 4] = vertex_weight
                    else:
                        overflow_count += 1
                        continue

                    vertex_skinning_weight_sum[vertex_idx] += vertex_weight
                    vertex_skinning_count[vertex_idx] += 1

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

    for i in range(vertex_num):
        w_sum = vertex_skinning_weight_sum[i]
        if w_sum > 0.0:
            skinning_data.joint_weights1[i] /= w_sum
            skinning_data.joint_weights2[i] /= w_sum

    return True