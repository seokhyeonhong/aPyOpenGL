import numpy as np
import torch

from . import core
from .const import INCH_TO_METER


def _sample_bilinear(heightmap, x, z, h_scale, v_scale, paired=False):
    is_torch = torch.is_tensor(heightmap)
    if not is_torch and not isinstance(heightmap, np.ndarray):
        raise ValueError(f"Unsupported heightmap type: {type(heightmap)}")

    H, W = heightmap.shape[-2:]
    x_ = (x / h_scale) + (W / 2)
    z_ = (z / h_scale) + (H / 2)

    if is_torch:
        x_fl, z_fl = torch.floor(x_), torch.floor(z_)
        a0, a1 = x_ - x_fl, z_ - z_fl
        x0 = torch.clamp(x_fl.long(), 0, W - 1)
        x1 = torch.clamp(torch.ceil(x_).long(), 0, W - 1)
        z0 = torch.clamp(z_fl.long(), 0, H - 1)
        z1 = torch.clamp(torch.ceil(z_).long(), 0, H - 1)
    else:
        x_fl, z_fl = np.floor(x_), np.floor(z_)
        a0, a1 = x_ - x_fl, z_ - z_fl
        x0 = np.clip(x_fl.astype(np.int32), 0, W - 1)
        x1 = np.clip(np.ceil(x_).astype(np.int32), 0, W - 1)
        z0 = np.clip(z_fl.astype(np.int32), 0, H - 1)
        z1 = np.clip(np.ceil(z_).astype(np.int32), 0, H - 1)

    if paired:
        batch_idx = (
            torch.arange(heightmap.shape[0], device=heightmap.device)
            if is_torch else np.arange(heightmap.shape[0])
        )[:, None]
        s0 = heightmap[batch_idx, z0, x0]
        s1 = heightmap[batch_idx, z0, x1]
        s2 = heightmap[batch_idx, z1, x0]
        s3 = heightmap[batch_idx, z1, x1]
    else:
        s0 = heightmap[..., z0, x0]
        s1 = heightmap[..., z0, x1]
        s2 = heightmap[..., z1, x0]
        s3 = heightmap[..., z1, x1]

    return v_scale * ((s0 * (1 - a0) + s1 * a0) * (1 - a1) + (s2 * (1 - a0) + s3 * a0) * a1)


def sample_height_numpy(heightmap, x, z, h_scale, v_scale):
    return _sample_bilinear(heightmap, x, z, h_scale, v_scale, paired=False)


def sample_height_torch(heightmap, x, z, h_scale, v_scale):
    return _sample_bilinear(heightmap, x, z, h_scale, v_scale, paired=False)


def sample_paired_height_numpy(heightmap, x, z, h_scale, v_scale):
    return _sample_bilinear(heightmap, x, z, h_scale, v_scale, paired=True)


def sample_paired_height_torch(heightmap, x, z, h_scale, v_scale):
    return _sample_bilinear(heightmap, x, z, h_scale, v_scale, paired=True)


class Heightmap:
    def __init__(self, data, h_scale=INCH_TO_METER, v_scale=INCH_TO_METER, offset=None):
        self.offset = float(np.mean(data)) if offset is None else offset
        self.data = np.asarray(data, dtype=np.float32) - self.offset
        self.h_scale = h_scale
        self.v_scale = v_scale
        self.init_vao()
    
    def init_vao(self):
        positions, normals, uvs, indices = self.get_vertex_data(self.data, self.h_scale, self.v_scale, 0.0)
        self.vao = self.get_vao(positions, normals, uvs, indices)
    
    def sample(self, x, z):
        return Heightmap.sample_height(self.data, x, z, self.h_scale, self.v_scale)

    @classmethod
    def load_from_file(cls, filename, h_scale=INCH_TO_METER, v_scale=INCH_TO_METER, offset=None):
        data = np.loadtxt(filename, dtype=np.float32)
        return cls(data, h_scale, v_scale, offset)

    @staticmethod
    def get_vertex_data(data, h_scale=INCH_TO_METER, v_scale=INCH_TO_METER, offset=None):
        # create vertices from the heightmap data
        h, w = data.shape

        offset = float(np.mean(data)) if offset is None else offset
        data = np.asarray(data, dtype=np.float32) - offset
        print(f"Loaded Heightmap: {h}x{w} points ({h_scale * h:.4f}m x {h_scale * w:.4f}m)")

        # vertex positions
        px = h_scale * (np.arange(w, dtype=np.float32) - w / 2)
        pz = h_scale * (np.arange(h, dtype=np.float32) - h / 2)
        px, pz = np.meshgrid(px, pz)

        py = data * v_scale
        positions = np.stack([px, py, pz], axis=-1)

        # vertex normals
        normals = np.empty((h, w, 3), dtype=np.float32)

        cross1 = np.cross(positions[2:, 1:-1] - positions[1:-1, 1:-1], positions[1:-1, 2:] - positions[1:-1, 1:-1])
        cross2 = np.cross(positions[:-2, 1:-1] - positions[1:-1, 1:-1], positions[1:-1, :-2] - positions[1:-1, 1:-1])
        cross = (cross1 + cross2) * 0.5
        cross = cross / (np.linalg.norm(cross, axis=-1, keepdims=True) + 1e-8)

        normals[1:-1, 1:-1] = cross
        normals[0, :] = normals[-1, :] = np.array([0, 1, 0], dtype=np.float32)
        normals[:, 0] = normals[:, -1] = np.array([0, 1, 0], dtype=np.float32)

        # vertex UV coordinates
        uvs = np.stack([px, pz], axis=-1)

        # vertex indices
        indices = np.empty((h - 1, w - 1, 6), dtype=np.int32)
        indices[..., 0] = np.arange(h * w).reshape(h, w)[:-1, :-1]
        indices[..., 1] = indices[..., 4] = indices[..., 0] + w
        indices[..., 2] = indices[..., 3] = indices[..., 0] + 1
        indices[..., 5] = indices[..., 0] + w + 1
        indices = indices.flatten()

        return positions, normals, uvs, indices

    @staticmethod
    def get_vao(positions, normals, uvs, indices):
        return core.bind_mesh_arrays(
            positions.reshape(-1, 3),
            normals.reshape(-1, 3),
            uvs.reshape(-1, 2),
            indices,
            compute_tangent=True,
        )
    
    @staticmethod
    def sample_height(heightmap, x, z, h_scale, v_scale):
        """
        Args:
            heightmap: (Nh, H, W) or (H, W)
            x: (Np, )
            z: (Np, )
            h_scale: float
            v_scale: float
        Returns:
            H: (Nh, Np) or (Np, )
        """
        return _sample_bilinear(heightmap, x, z, h_scale, v_scale, paired=False)
        
    @staticmethod
    def sample_paired_height(heightmap, x, z, h_scale, v_scale):
        """
        Args:
            heightmap: (Nh, H, W)
            x: (Nh, Np)
            z: (Nh, Np)
            h_scale: float
            v_scale: float
        Returns:
            H: (Nh, Np)
        """
        return _sample_bilinear(heightmap, x, z, h_scale, v_scale, paired=True)