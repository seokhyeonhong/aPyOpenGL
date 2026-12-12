from __future__ import annotations
import copy
import glm
import numpy as np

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
        n_joints = len(self.mesh_gl.joint_names)
        self.buffer = np.broadcast_to(np.eye(4, dtype=np.float32), (n_joints, 4, 4)).copy()
        self.world_center = np.zeros(3, dtype=np.float32)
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
        res.buffer = self.buffer.copy()
        res.world_center = self.world_center.copy()
        return res

    def set_materials(self, materials):
        self.materials = materials

    def invalidate_skinning_cache(self):
        self._skinning_cache_key = None
        self._mapped_pairs = None
        self._fallback_pairs = None
        self._src_indices = None
        self._tgt_indices = None
        self._bind_inv_mapped = None
        self._fb_child = None
        self._fb_anc = None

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

        bind_arr = getattr(self.mesh_gl, "_bind_xform_inv_arr", None)
        if bind_arr is None:
            raw = self.mesh_gl.bind_xform_inv
            if len(raw) == 0:
                bind_arr = np.empty((0, 4, 4), dtype=np.float32)
            else:
                bind_arr = np.ascontiguousarray(
                    np.array([np.asarray(m, dtype=np.float32) for m in raw], dtype=np.float32)
                )
            self.mesh_gl._bind_xform_inv_arr = bind_arr

        if mapped_pairs:
            self._src_indices = np.array([s for s, _ in mapped_pairs], dtype=np.intp)
            self._tgt_indices = np.array([t for _, t in mapped_pairs], dtype=np.intp)
            self._bind_inv_mapped = np.ascontiguousarray(bind_arr[self._tgt_indices])
        else:
            self._src_indices = np.empty(0, dtype=np.intp)
            self._tgt_indices = np.empty(0, dtype=np.intp)
            self._bind_inv_mapped = np.empty((0, 4, 4), dtype=np.float32)

        if fallback_pairs:
            self._fb_child = np.array([c for c, _ in fallback_pairs], dtype=np.intp)
            self._fb_anc = np.array([a for _, a in fallback_pairs], dtype=np.intp)
        else:
            self._fb_child = np.empty(0, dtype=np.intp)
            self._fb_anc = np.empty(0, dtype=np.intp)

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

        if self._src_indices.size > 0:
            gx = np.asarray(global_xforms, dtype=np.float32)
            self.buffer[self._tgt_indices] = np.matmul(gx[self._src_indices], self._bind_inv_mapped)
            if len(gx) > 0:
                self.world_center = np.asarray(gx[0, :3, 3], dtype=np.float32).copy()
        elif len(global_xforms) > 0:
            self.world_center = np.asarray(global_xforms[0, :3, 3], dtype=np.float32).copy()
        if self._fb_child.size > 0:
            self.buffer[self._fb_child] = self.buffer[self._fb_anc]
