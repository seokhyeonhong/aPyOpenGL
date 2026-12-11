from __future__ import annotations
import copy
import glm

from .motion import Skeleton, Pose
from .core   import MeshGL

class Mesh:
    def __init__(
        self,
        mesh_gl: MeshGL,
        materials    = None,
        skeleton: Skeleton = None,
        joint_map: dict[str, str] = None,
    ):
        self.mesh_gl      = mesh_gl
        self.materials    = materials

        # skinning
        self.skeleton     = skeleton
        self.joint_map    = joint_map
        self.use_skinning = (skeleton is not None)
        self.buffer       = [glm.mat4(1.0) for _ in range(len(self.mesh_gl.joint_names))]
        self.invalidate_skinning_cache()

        if self.skeleton is None and self.joint_map is not None:
            raise ValueError("Joint map requires a skeleton")

    def __deepcopy__(self, memo):
        res = Mesh(
            self.mesh_gl,
            copy.deepcopy(self.materials, memo),
            self.skeleton,
            copy.deepcopy(self.joint_map, memo),
        )
        memo[id(self)] = res
        res.buffer = copy.deepcopy(self.buffer, memo)
        return res

    def set_materials(self, materials):
        self.materials = materials

    def invalidate_skinning_cache(self):
        self._skinning_cache_key = None
        self._mapped_pairs = None
        self._fallback_pairs = None

    def _build_skinning_cache(self, pose_skel: Skeleton, cache_key):
        mesh_joint_names = self.mesh_gl.joint_names
        if self.joint_map is None:
            pose_idx_by_name = pose_skel.idx_by_name
            skel_idx_by_name = None
            mapped_pairs = []
            for tgt_idx, jname in enumerate(mesh_joint_names):
                src_idx = pose_idx_by_name.get(jname)
                if src_idx is None:
                    if skel_idx_by_name is None:
                        skel_idx_by_name = self.skeleton.idx_by_name
                    src_idx = skel_idx_by_name[jname]
                mapped_pairs.append((src_idx, tgt_idx))
            fallback_pairs = []
        else:
            pose_joints = pose_skel.joints
            mesh_name_to_idx = self.mesh_gl.name_to_idx
            mapped_pairs = []
            mapped_mask = [False] * len(mesh_joint_names)
            for src_idx, joint in enumerate(pose_joints):
                tgt_jname = self.joint_map.get(joint.name)
                if tgt_jname is None:
                    continue
                tgt_idx = mesh_name_to_idx.get(tgt_jname)
                if tgt_idx is not None:
                    mapped_pairs.append((src_idx, tgt_idx))
                    mapped_mask[tgt_idx] = True

            fallback_pairs = []
            if not all(mapped_mask):
                skel_parents = self.skeleton.parent_idx
                skel_joints = self.skeleton.joints
                skel_idx_by_name = self.skeleton.idx_by_name
                for tgt_idx, is_mapped in enumerate(mapped_mask):
                    if is_mapped:
                        continue
                    jname = mesh_joint_names[tgt_idx]
                    parent_idx = skel_parents[skel_idx_by_name[jname]]
                    while True:
                        if parent_idx == -1:
                            raise ValueError(f"Parent not found for joint {jname}")
                        p_mesh_idx = mesh_name_to_idx.get(skel_joints[parent_idx].name)
                        if p_mesh_idx is not None and mapped_mask[p_mesh_idx]:
                            fallback_pairs.append((tgt_idx, p_mesh_idx))
                            break
                        parent_idx = skel_parents[parent_idx]

        self._mapped_pairs = mapped_pairs
        self._fallback_pairs = fallback_pairs
        self._skinning_cache_key = cache_key

    def update_mesh(self, pose: Pose, global_xforms=None):
        if self.skeleton is None:
            return

        pose_skel = pose._skeleton
        cache_key = (id(pose_skel), pose_skel.num_joints, id(self.joint_map))
        if self._skinning_cache_key != cache_key:
            self._build_skinning_cache(pose_skel, cache_key)

        if global_xforms is None:
            global_xforms = pose._global_xforms

        buf = self.buffer
        bind_xform_inv = self.mesh_gl.bind_xform_inv
        for src_idx, tgt_idx in self._mapped_pairs:
            buf[tgt_idx] = glm.mat4(*global_xforms[src_idx].T.ravel()) * bind_xform_inv[tgt_idx]
        for child_idx, anc_idx in self._fallback_pairs:
            buf[child_idx] = buf[anc_idx]
