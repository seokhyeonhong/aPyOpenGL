from __future__ import annotations
try:
    import fbx
    from . import fbxparser
except ImportError:
    print("Warning: Failed to import fbx. Please install fbx sdk and rebuild aPyOpenGL.")

import os
import pickle
import numpy as np
from tqdm import tqdm

from . import core
from .motion   import Skeleton, Pose, Motion
from .material import Material
from .model    import Model
from .texture  import TextureType, TextureLoader

FBX_PROPERTY_NAMES = {
    "DiffuseColor":      TextureType.eDIFFUSE,
    "EmissiveColor":     TextureType.eEMISSIVE,
    "SpecularColor":     TextureType.eSPECULAR,
    "ShininessExponent": TextureType.eGLOSSINESS,
    "NormalMap":         TextureType.eNORMAL,
    "TransparentColor":  TextureType.eDIFFUSE,
}

def _build_skeleton(joints) -> Skeleton:
    skeleton = Skeleton()
    for joint in joints:
        skeleton.add_joint(joint.name, pre_quat=joint.pre_quat, local_pos=joint.local_T, parent_idx=joint.parent_idx)
    return skeleton

_CACHE_MISS = object()


class Parser:
    def __init__(self, path, scale, save, use_cache=True):
        self.path = path
        self.scale = scale
        self.save = save
        self.use_cache = use_cache
        self._parser = None
        self._char_data = None
        self._mesh_data = None

    @property
    def parser(self):
        if self._parser is None:
            self._parser = fbxparser.FBXParser(self.path)
        return self._parser

    def pkl_path(self, pkl_type):
        dir_path = os.path.dirname(self.path)
        filename = os.path.splitext(os.path.basename(self.path))[0]
        return os.path.join(dir_path, "aPyOpenGL-pkl", f"{filename}_{pkl_type}.pkl")

    def _load_pkl(self, path):
        if not self.use_cache:
            return _CACHE_MISS
        if os.path.exists(path) and os.path.getmtime(path) > os.path.getmtime(self.path):
            try:
                with open(path, "rb") as f:
                    return pickle.load(f)
            except (EOFError, pickle.UnpicklingError, AttributeError, ValueError, OSError):
                return _CACHE_MISS
        return _CACHE_MISS

    def _save_pkl(self, path, data, allow_empty=False):
        if self.save and (allow_empty or len(data) > 0):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                pickle.dump(data, f, pickle.HIGHEST_PROTOCOL)

    @property
    def char_data(self):
        if self._char_data is not None:
            return self._char_data

        skel_pkl_path = self.pkl_path(f"skeleton-{self.scale}")
        cached = self._load_pkl(skel_pkl_path)
        if cached is not _CACHE_MISS:
            self._char_data = cached
            return self._char_data

        char_data = fbxparser.CharacterData()
        root = self.parser.scene.GetRootNode()
        char_data.name = root.GetName()
        for i in range(root.GetChildCount()):
            fbxparser.parse_nodes_by_type(
                root.GetChild(i),
                char_data.joint_data,
                -1,
                fbx.FbxNodeAttribute.eSkeleton,
                self.scale,
            )

        self._save_pkl(skel_pkl_path, char_data, allow_empty=True)
        self._char_data = char_data
        return self._char_data

    @property
    def mesh_data(self):
        if self._mesh_data is not None:
            return self._mesh_data

        # return pickled mesh data if exists and is newer than fbx file
        mesh_pkl_path = self.pkl_path(f"mesh-{self.scale}")
        cached = self._load_pkl(mesh_pkl_path)
        if cached is not _CACHE_MISS:
            self._mesh_data = cached
            return self._mesh_data

        mesh_nodes = []
        root = self.parser.scene.GetRootNode()
        self._load_mesh_recursive(root, mesh_nodes)

        mesh_data_list = []
        for node in mesh_nodes:
            fbx_mesh_ = node.GetMesh()

            # read materials and textures
            textures = fbxparser.get_textures(fbx_mesh_)
            materials = fbxparser.get_materials(fbx_mesh_)
            material_connection = fbxparser.get_polygon_material_connection(fbx_mesh_)

            for tex_idx, tex in enumerate(textures):
                texture_set = False
                for mat in materials:
                    if tex.connected_material == mat.material_id:
                        mat.texture_ids.append(tex_idx)
                        texture_set = True
                        break

                if not texture_set:
                    print(f"Texture is NOT used {tex.filename}")
                tex.is_used = texture_set

            mesh_data = fbxparser.get_mesh_data(fbx_mesh_, self.scale)
            mesh_data.textures = textures
            mesh_data.materials = materials
            mesh_data.polygon_material_connection = material_connection

            mesh_data.is_skinned = fbxparser.get_skinning(
                mesh_data.skinning_data,
                fbx_mesh_,
                mesh_data.control_point_idx_to_vertex_idx,
                len(mesh_data.positions),
                self.scale,
            )

            mesh_data_list.append(mesh_data)

        # save mesh data only when mesh_data exists
        self._save_pkl(mesh_pkl_path, mesh_data_list)
        self._mesh_data = mesh_data_list
        return self._mesh_data

    def _load_mesh_recursive(self, node, mesh_nodes):
        for i in range(node.GetNodeAttributeCount()):
            attrib = node.GetNodeAttributeByIndex(i)
            if attrib.GetAttributeType() == fbx.FbxNodeAttribute.eMesh:
                mesh_nodes.append(node)

        for i in range(node.GetChildCount()):
            self._load_mesh_recursive(node.GetChild(i), mesh_nodes)

    def motions(self, joints: list[fbxparser.JointData] = None):
        # return pickled motion if exists and is newer than fbx file
        motion_pkl_path = self.pkl_path(f"motion-{self.scale}")
        cached = self._load_pkl(motion_pkl_path)
        if cached is not _CACHE_MISS:
            return cached

        if joints is None:
            joints = self.char_data.joint_data

        skeleton = _build_skeleton(joints)
        names = [joint.name for joint in joints]

        # get raw keyframes for only skeleton joints (and translation only for root)
        scenes = self.parser.get_scene_keyframes(
            self.scale,
            target_names=set(names),
            root_name=names[0] if names else None,
            read_scale=False,
            raw=True,
        )

        fps = self.parser.get_scene_fps()
        motion_set = []
        for scene in tqdm(scenes, desc="Parsing motions"):
            frame_idx = np.arange(scene.start_frame, scene.end_frame + 1, dtype=np.float64)
            rot, pos = fbxparser.keyframe.resample_motion_from_scene(names, scene, frame_idx)
            poses = [Pose(skeleton, local_quats=rot[i], root_pos=pos[i]) for i in range(len(rot))]
            motion_set.append(Motion(poses, fps=fps, name=self.parser.filepath))

        self._save_pkl(motion_pkl_path, motion_set)
        return motion_set

class FBX:
    def __init__(self, filename, scale=0.01, save=True, use_cache=True):
        self.filename = os.path.splitext(os.path.basename(filename))[0]
        self.parser = Parser(filename, scale, save, use_cache=use_cache)
        self.scale = scale

    def meshes_and_materials(self) -> list[tuple[core.MeshGL, Material]]:
        mesh_data = self.parser.mesh_data

        results = []
        for data in mesh_data:
            mesh = core.MeshGL()

            # set materials and texture
            id_to_material_idx = {}
            materials = []
            for i in range(len(data.materials)):
                material_info = data.materials[i]
                id_to_material_idx[material_info.material_id] = i

                material = Material()
                material.albedo = material_info.diffuse

                for j in range(len(material_info.texture_ids)):
                    texture_id = material_info.texture_ids[j]
                    texture_info = data.textures[texture_id]

                    gl_texture = TextureLoader.load(texture_info.filename)
                    gl_texture_type = FBX_PROPERTY_NAMES.get(str(texture_info.property), "unknown")
                    material.set_texture(gl_texture, gl_texture_type)

                materials.append(material)

            # set vertex material connection
            num_verts = len(data.positions)
            material_ids = np.zeros(num_verts, dtype=np.int32)
            if len(data.polygon_material_connection) > 0:
                mapped_poly_mats = np.array(
                    [id_to_material_idx.get(mid, 0) for mid in data.polygon_material_connection],
                    dtype=np.int32,
                )
                tri_idx = np.asarray(data.indices, dtype=np.intp)[: len(mapped_poly_mats) * 3].reshape(-1, 3)
                material_ids[tri_idx.ravel()] = np.repeat(mapped_poly_mats, 3)

            if data.is_skinned:
                mesh.is_skinned = True
                sd = data.skinning_data
                mesh.joint_names = sd.joint_names
                mesh.name_to_idx = sd.name_to_idx
                mesh.bind_xform_inv = sd.offset_xform
                mesh.control_point_idx_to_vertex_idx = data.control_point_idx_to_vertex_idx
                mesh.vertex_idx_to_control_point_idx = data.vertex_idx_to_control_point_idx
                lbs_i1, lbs_w1, lbs_i2, lbs_w2 = (
                    sd.joint_indices1,
                    sd.joint_weights1,
                    sd.joint_indices2,
                    sd.joint_weights2,
                )
            else:
                mesh.is_skinned = False
                lbs_i1 = lbs_w1 = lbs_i2 = lbs_w2 = None

            mesh._vertex_arrays = (
                data.positions,
                data.normals,
                data.uvs,
                data.tangents,
                data.bitangents,
                material_ids,
                lbs_i1,
                lbs_w1,
                lbs_i2,
                lbs_w2,
            )
            mesh.indices = data.indices
            mesh.vao = core.bind_mesh_arrays(
                data.positions,
                data.normals,
                data.uvs,
                data.indices,
                tangents=data.tangents,
                bitangents=data.bitangents,
                material_ids=material_ids,
                lbs_indices1=lbs_i1,
                lbs_weights1=lbs_w1,
                lbs_indices2=lbs_i2,
                lbs_weights2=lbs_w2,
                compute_tangent=False,
            )

            results.append((mesh, materials))

        return results
    
    def skeleton(self) -> Skeleton:
        return _build_skeleton(self.parser.char_data.joint_data)

    def model(self) -> Model:
        meshes   = self.meshes_and_materials()
        skeleton = self.skeleton()

        meshes   = meshes if len(meshes) > 0 else None
        skeleton = skeleton if skeleton.num_joints > 0 else None

        return Model(meshes=meshes, skeleton=skeleton)
    
    def motions(self) -> list[Motion]:
        return self.parser.motions()
    
    def fps(self):
        return self.parser.parser.get_scene_fps()