from __future__ import annotations
import numpy as np

from .pose import Pose, _global_xforms_to_skeleton_xforms

from aPyOpenGL.transforms import n_quat


class Motion:
    """
    Motion class that contains the skeleton and its sequence of poses.

    Attributes:
        poses     (list[Pose]): A sequence of poses.
        fps       (float)     : The number of frames per second.
        name      (str)       : The name of the motion.
    """
    def __init__(
        self,
        poses : list[Pose],
        fps   : float = 30.0,
        name  : str   = "default",
    ):
        self.__poses : list[Pose] = poses
        self.__name  : str        = name
        self.fps   : float      = fps

        self.update_global_xform(verbose=True)

    def __len__(self):
        return len(self.__poses)
    
    @property
    def num_frames(self):
        return len(self.__poses)
    
    
    @property
    def skeleton(self):
        return self.__poses[0].skeleton
    

    @property
    def poses(self):
        return self.__poses.copy()
    

    @property
    def name(self):
        return str(self.__name)
    

    @poses.setter
    def poses(self, value: list[Pose]):
        self.__poses = value.copy()
    
    
    def remove_joint_by_name(self, joint_name):
        seen_skels = {}
        for pose in self.__poses:
            skel = pose._skeleton
            skel_id = id(skel)
            if skel_id not in seen_skels:
                seen_skels[skel_id] = skel.remove_joint_by_name(joint_name)
            pose.local_quats = np.delete(pose.local_quats, seen_skels[skel_id], axis=0)
        if self.__poses:
            self.update_global_xform()


    def export_as_bvh(self, filename, rot_order="XYZ"):
        self.__save(filename, rot_order=rot_order)

    
    def update_global_xform(self, verbose=False):
        local_quats = np.stack([pose.local_quats for pose in self.__poses], axis=0) # (T, J, 4)
        root_pos = np.stack([pose.root_pos for pose in self.__poses], axis=0) # (T, 3)

        skel = self.__poses[0]._skeleton
        parents = skel.parent_idx

        # fk
        gq, gp = n_quat.fk(local_quats, root_pos, skel)
        gx = n_quat.to_xform(gq, translation=gp)

        # skeleton xforms
        sx = _global_xforms_to_skeleton_xforms(gx, parents)

        for i in range(len(self.__poses)):
            self.__poses[i].set_global_xform(gx[i], sx[i])

        if verbose:
            print(f" > Global transformations of {self.name} updated.")


    def __save(self, filename, scale=100.0, rot_order="ZXY", verbose=False):
        if verbose:
            print(" >  >  Save BVH file: %s" % filename)
        with open(filename, "w") as f:
            """ Write hierarchy """
            if verbose:
                print(" >  >  >  >  Write BVH hierarchy")
            f.write("HIERARCHY\n")
            joint_order = self._write_hierarchy(
                f, self.skeleton, 0, scale, rot_order
            )
            """ Write data """
            if verbose:
                print(" >  >  >  >  Write BVH data")
            t_start = 0
            dt = 1.0 / self.fps
            num_frames = self.num_frames
            f.write("MOTION\n")
            f.write("Frames: %d\n" % num_frames)
            f.write("Frame Time: %f\n" % dt)
            t = t_start

            for i in range(num_frames):
                if verbose and i % self.fps == 0:
                    print(
                        "\r >  >  >  >  %d/%d processed (%d FPS)"
                        % (i + 1, num_frames, self.fps),
                        end=" ",
                    )
                pose = self.__poses[i]

                p = self.__poses[i].root_pos
                p *= scale
                f.write("%f %f %f " % (p[0], p[1], p[2]))
                for quat in self.__poses[i].local_quats:
                    # R = self._Q2E(quat, rot_order)
                    R = n_quat.to_euler(quat, rot_order, radians=False)
                    f.write("%f %f %f " % (R[0], R[1], R[2]))
                f.write("\n")
                t += dt
                if verbose and i == num_frames - 1:
                    print(
                        "\r >  >  >  >  %d/%d processed (%d FPS)"
                        % (i + 1, num_frames, self.fps)
                    )

    def _write_hierarchy(self, file, skeleton, joint_idx, scale=1.0, rot_order="XYZ", tab=""):
        def rot_order_to_str(order):
            if order == "xyz" or order == "XYZ":
                return "Xrotation Yrotation Zrotation"
            elif order == "zyx" or order == "ZYX":
                return "Zrotation Yrotation Xrotation"
            elif order == "zxy" or order == "ZXY":
                return "Zrotation Xrotation Yrotation"
            else:
                raise NotImplementedError

        joint = skeleton.joints[joint_idx]
        child_joints = skeleton.children_idx[joint_idx]
        joint_order = [joint.name]
        is_root_joint = (skeleton.parent_idx[joint_idx] == -1)
        if is_root_joint:
            file.write(tab + "ROOT %s\n" % joint.name)
        else:
            file.write(tab + "JOINT %s\n" % joint.name)
        file.write(tab + "{\n")
        p = joint.local_pos
        p *= scale
        file.write(tab + "\tOFFSET %f %f %f\n" % (p[0], p[1], p[2]))
        if is_root_joint:
            file.write(
                tab
                + "\tCHANNELS 6 Xposition Yposition Zposition %s\n"
                % rot_order_to_str(rot_order)
            )
        else:
            file.write(tab + "\tCHANNELS 3 %s\n" % rot_order_to_str(rot_order))
        for child_joint_idx in child_joints:
            child_joint_order = self._write_hierarchy(
                file, skeleton, child_joint_idx, scale, rot_order, tab + "\t"
            )
            joint_order.extend(child_joint_order)
        if len(child_joints) == 0:
            file.write(tab + "\tEnd Site\n")
            file.write(tab + "\t{\n")
            file.write(tab + "\t\tOFFSET %f %f %f\n" % (0.0, 0.0, 0.0))
            file.write(tab + "\t}\n")
        file.write(tab + "}\n")
        return joint_order

    # def _Q2E(self, Q, order="yxz", degrees=True):
    #     w = Q[0]
    #     x = Q[1]
    #     y = Q[2]
    #     z = Q[3]
    #     modifiedQ = [x,y,z,w]

    #     return Rotation.from_quat(modifiedQ).as_euler(order, degrees=degrees)
    
    def mirror(self, pair_indices, sym_axis=None):
        local_quats = np.stack([pose.local_quats for pose in self.__poses], axis=0)
        root_pos = np.stack([pose.root_pos for pose in self.__poses], axis=0)

        # swap joint indices
        local_quats = local_quats[:, pair_indices]

        mirrored_skel = self.skeleton

        # mirror by symmetry axis
        if sym_axis is None:
            sym_axis = mirrored_skel.find_symmetry_axis(pair_indices)
        else:
            assert sym_axis in ["x", "y", "z"], f"Invalid axis {sym_axis} for symmetry axis, must be one of ['x', 'y', 'z']"

        idx = {"x": 0, "y": 1, "z": 2}[sym_axis]
        local_quats[:, :, (0, idx+1)] *= -1
        root_pos[:, idx] *= -1

        mirrored_poses = [
            Pose(mirrored_skel, local_quats[i], root_pos[i])
            for i in range(len(self.__poses))
        ]
        return Motion(mirrored_poses, self.fps, str(self.__name) + "_mirrored")
