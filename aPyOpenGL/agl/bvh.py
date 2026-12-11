import os
import re
import numpy as np

from .motion import Skeleton, Pose, Motion
from .model  import Model

from aPyOpenGL.transforms import n_euler

channelmap = {
    'Xrotation': 'x',
    'Yrotation': 'y',
    'Zrotation': 'z'
}

class BVH:
    """
    !!!
    Disclaimer:
        This implementation is only for character poses with 3D root positions and 3D joint rotations.
        Therefore, joint positions and scales within the BVH file are not considered.
    !!!
    """
    def __init__(self, filename: str, target_fps=30, scale=0.01):
        self.filename = filename
        self.target_fps = target_fps
        self.scale = scale

        self._cumsum_channels = 0
        self._valid_channel_idx = []

        self.poses = []
        self._load()
    
    def _load(self):
        if not self.filename.endswith(".bvh"):
            print(f"{self.filename} is not a bvh file.")
            return
        
        active = -1
        end_site = False
        orders = []
        motion_lines = []
        in_motion_data = False

        skeleton = Skeleton(joints=[])

        with open(self.filename, "r") as f:
            for line in f:
                if in_motion_data:
                    stripped = line.strip()
                    if stripped:
                        motion_lines.append(stripped)
                    continue

                if "HIERARCHY" in line: continue
                if "MOTION" in line:
                    skeleton.recompute_pre_xform()
                    continue
                if "{" in line: continue

                rmatch = re.match(r"ROOT (\w+)", line)
                if rmatch:
                    skeleton.add_joint(rmatch.group(1), parent_idx=None)
                    active = skeleton.num_joints - 1
                    continue

                if "}" in line:
                    if end_site:
                        end_site = False
                    else:
                        active = skeleton._parent_idx[active]
                    continue

                offmatch = re.match(r"\s*OFFSET\s+([+\-\d\.eE]+)\s+([+\-\d\.eE]+)\s+([+\-\d\.eE]+)", line)
                if offmatch:
                    if not end_site:
                        skeleton.joints[active].local_pos = np.array(list(map(float, offmatch.groups())), dtype=np.float32) * self.scale
                    continue

                chanmatch = re.match(r"\s*CHANNELS\s+(\d+)", line)
                if chanmatch:
                    channels = int(chanmatch.group(1))
                    channelis = 0 if channels == 3 else 3
                    channelie = 3 if channels == 3 else 6
                    parts = line.split()[2 + channelis:2 + channelie]
                    if any([p not in channelmap for p in parts]):
                        continue
                    order = "".join([channelmap[p] for p in parts])
                    orders.append(order)

                    if active == 0:
                        assert channels == 6, f"Root joint must have 6 channels, but got {channels}"
                        self._valid_channel_idx += [i for i in range(channels)]
                    else:
                        self._valid_channel_idx += [i + self._cumsum_channels for i in range(channelis, channelie)]
                    self._cumsum_channels += channels
                    continue

                jmatch = re.match(r"\s*JOINT\s+(.+)", line)
                if jmatch:
                    skeleton.add_joint(jmatch.group(1), parent_idx=active)
                    active = skeleton.num_joints - 1
                    continue

                if "End Site" in line:
                    end_site = True
                    continue

                fmatch = re.match(r"\s*Frames:\s+(\d+)", line)
                if fmatch:
                    continue

                fmatch = re.match(r"\s*Frame Time:\s+([+\-\d\.eE]+)", line)
                if fmatch:
                    in_motion_data = True
                    continue

        if motion_lines:
            data = np.fromstring(" ".join(motion_lines), sep=" ", dtype=np.float32)
            if data.size != len(motion_lines) * self._cumsum_channels:
                raise ValueError(f"Unexpected BVH motion data size in {self.filename}: {data.size}")
            data = data.reshape(len(motion_lines), self._cumsum_channels)[:, self._valid_channel_idx]
            root_positions = data[:, :3] * self.scale
            joint_rots = data[:, 3:].reshape(len(motion_lines), skeleton.num_joints, 3)
            if len(set(orders)) == 1:
                local_quats = n_euler.to_quat(joint_rots, orders[0], radians=False)
            else:
                local_quats = np.stack(
                    [n_euler.to_quat(joint_rots[:, j], orders[j], radians=False) for j in range(skeleton.num_joints)],
                    axis=1,
                )
            self.poses = [Pose(skeleton, local_quats[t], root_positions[t]) for t in range(len(motion_lines))]

        # self.poses = self.poses[1::sampling_step]
    
    def motion(self):
        name = os.path.splitext(os.path.basename(self.filename))[0]
        res = Motion(self.poses, fps=self.target_fps, name=name)
        return res
    
    def model(self):
        return Model(meshes=None, skeleton=self.poses[0].skeleton)