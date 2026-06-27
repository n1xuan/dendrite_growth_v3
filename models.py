"""
models.py - 整合所有神经网络模块
使用 tinycudann 哈希网格作为密度场（优先），若未安装则回退到 MLP。
修复混合精度 + 稀疏矩阵冲突。
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Union, Literal, Dict, Any

# 尝试导入 tinycudann
try:
    import tinycudann as tcnn
    HAS_TCNN = True
except ImportError:
    HAS_TCNN = False
    print("Warning: tinycudann not installed. Falling back to MLP density field.")

# ----------------------------------------------------------------------
# 辅助函数：B-spline 基函数
# ----------------------------------------------------------------------
def bspline(u: torch.Tensor, i: int) -> torch.Tensor:
    if i == 0:
        return (1 - u) ** 3 / 6
    elif i == 1:
        return (3 * u**3 - 6 * u**2 + 4) / 6
    elif i == 2:
        return (-3 * u**3 + 3 * u**2 + 3 * u + 1) / 6
    elif i == 3:
        return u**3 / 6
    else:
        raise ValueError(f"Invalid B-spline index {i}")

def bspline_deriv(u: torch.Tensor, i: int) -> torch.Tensor:
    if i == 0:
        return -(1 - u)**2 / 2
    elif i == 1:
        return (3*u**2 - 4*u) / 2
    elif i == 2:
        return (-3*u**2 + 2*u + 1) / 2
    elif i == 3:
        return u**2 / 2
    else:
        raise ValueError(f"Invalid B-spline index {i}")

def trunc_exp(x: torch.Tensor) -> torch.Tensor:
    """Exponential with truncation for numerical stability."""
    return torch.exp(torch.clamp(x, -15.0, 15.0))

# ----------------------------------------------------------------------
# B-spline 场（1D 和 3D）
# ----------------------------------------------------------------------
class BSplineField1d(nn.Module):
    """1D cubic B-spline field."""
    def __init__(
        self,
        phi_x: Optional[torch.nn.Parameter] = None,
        support_outside: bool = False,
        support_range: Optional[Tuple[float, float]] = None,
        num_control_points: Optional[int] = None,
        A_sparse: bool = False,
        displacement_method: Literal['neighborhood', 'matrix'] = 'matrix'
    ):
        super().__init__()
        assert phi_x is not None or num_control_points is not None
        if phi_x is not None:
            assert phi_x.ndim == 1
            num_control_points = phi_x.shape[0]
        if support_range is None:
            dx = 2 / (num_control_points - 3)
            origin = -1 - dx
        else:
            support_min, support_max = support_range
            dx = (support_max - support_min) / (num_control_points - 3)
            origin = support_min - dx
        self.displacement_method = displacement_method
        self.phi_x = phi_x
        self.register_buffer('num_control_points', torch.tensor(num_control_points))
        self.register_buffer('origin', torch.tensor(origin))
        self.register_buffer('dx', torch.tensor(dx))
        self.register_buffer('support_outside', torch.tensor(support_outside))
        self.register_buffer('A_sparse', torch.tensor(A_sparse))

    def displacement(self, _t: torch.Tensor, phi_x: Optional[torch.Tensor] = None) -> torch.Tensor:
        if phi_x is None:
            phi_x = self.phi_x
        t = _t - self.origin - self.dx
        x = _t.new_zeros(t.shape)
        indices = torch.floor(t / self.dx).long()
        if not self.support_outside:
            invalid = (indices < 0) | (indices >= len(phi_x) - 3)
            valid = ~invalid
            x[invalid] = torch.nan
        else:
            valid = torch.ones_like(t, dtype=torch.bool)
        for i in range(4):
            inds_loc = indices[valid] + i
            if self.support_outside:
                inds_loc = torch.clamp(inds_loc, 0, len(phi_x) - 1)
            x[valid] += bspline(t[valid] / self.dx - indices[valid], i) * phi_x[inds_loc]
        return x

    def get_A_matrix(self, x: torch.Tensor) -> torch.Tensor:
        dx = self.dx
        nx = self.phi_x.shape[0]
        npoints = x.shape[0]
        u = (x - self.origin - dx) / dx
        ix = torch.floor(u).long()
        u = u - ix
        ind_x = ix[:, None] + torch.arange(4, device=ix.device)
        out_of_support = (ind_x < 0) | (ind_x >= nx)
        out_of_support = out_of_support.any(dim=1)
        ind_x = ind_x.clamp(0, nx - 1)
        weights_x = torch.stack([bspline(u, i) for i in range(4)], dim=1)
        if not self.support_outside:
            weights_x[out_of_support] = torch.nan
        if self.A_sparse:
            idx0 = torch.repeat_interleave(torch.arange(npoints, device=x.device), 4)
            flat_index = ind_x.view(-1)
            weights_x = weights_x.view(-1)
            A = torch.sparse_coo_tensor(
                torch.vstack([idx0, flat_index]), weights_x,
                size=(npoints, nx), device=x.device
            )
        else:
            A = x.new_zeros(npoints, nx)
            A = A.scatter_add_(dim=1, index=ind_x, src=weights_x)
        return A

    def matrix_vector_displacement(self, x: torch.Tensor, phi_x: Optional[torch.Tensor] = None) -> torch.Tensor:
        A = self.get_A_matrix(x)
        if phi_x is None:
            phi_x = self.phi_x
        return A @ phi_x

    def forward(self, x: torch.Tensor):
        if self.displacement_method == 'neighborhood':
            return self.displacement(x)
        elif self.displacement_method == 'matrix':
            return self.matrix_vector_displacement(x)
        else:
            raise ValueError(f'Unknown displacement method `{self.displacement_method}`')


class BSplineField3d(nn.Module):
    """3D cubic B-spline field."""
    def __init__(
        self,
        phi_x: Optional[torch.nn.Parameter] = None,
        support_outside: bool = False,
        support_range: Optional[List[Tuple[float, float]]] = None,
        num_control_points: Optional[Tuple[int, int, int]] = None,
        A_sparse: bool = False,
        num_components: int = 3
    ):
        super().__init__()
        assert phi_x is not None or num_control_points is not None
        if phi_x is not None:
            assert phi_x.ndim == 4
            num_control_points = phi_x.shape[:3]
            num_components = phi_x.shape[3]
        nx, ny, nz = num_control_points
        grid_size = np.array([nx, ny, nz])
        if support_range is None:
            spacing = 2 / (grid_size - 3)
            origin = -1 - spacing
        else:
            support_min = np.array([r[0] for r in support_range])
            support_max = np.array([r[1] for r in support_range])
            spacing = (support_max - support_min) / (grid_size - 3)
            origin = support_min - spacing
        self.phi_x = phi_x
        self.register_buffer('grid_size', torch.tensor(grid_size))
        self.register_buffer('origin', torch.tensor(origin))
        self.register_buffer('spacing', torch.tensor(spacing))
        self.register_buffer('support_outside', torch.tensor(support_outside))
        self.register_buffer('A_sparse', torch.tensor(A_sparse))
        self.register_buffer('num_components', torch.tensor(num_components))

    def vectorized_displacement(
        self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor,
        phi_x: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if phi_x is None:
            phi_x = self.phi_x
        dx, dy, dz = self.spacing
        u = (x - self.origin[0] - dx) / dx
        v = (y - self.origin[1] - dy) / dy
        w = (z - self.origin[2] - dz) / dz
        ix = torch.floor(u).long()
        iy = torch.floor(v).long()
        iz = torch.floor(w).long()
        if not self.support_outside:
            ix_nan = (ix < 0) | (ix >= self.grid_size[0] - 3)
            iy_nan = (iy < 0) | (iy >= self.grid_size[1] - 3)
            iz_nan = (iz < 0) | (iz >= self.grid_size[2] - 3)
        u = u - ix
        v = v - iy
        w = w - iz
        T = x.new_zeros(*x.shape, phi_x.shape[-1])
        u_shape = u.shape
        for l in range(4):
            ix_loc = torch.clamp(ix + l, 0, self.grid_size[0] - 1)
            s0 = bspline(u, l).view(*u_shape, 1)
            for m in range(4):
                iy_loc = torch.clamp(iy + m, 0, self.grid_size[1] - 1)
                s1 = bspline(v, m).view(*u_shape, 1)
                s0xs1 = s0 * s1
                for n in range(4):
                    iz_loc = torch.clamp(iz + n, 0, self.grid_size[2] - 1)
                    s2 = bspline(w, n).view(*u_shape, 1)
                    T[..., :] += s0xs1 * s2 * phi_x[ix_loc, iy_loc, iz_loc, :]
        if not self.support_outside:
            invalid = ix_nan | iy_nan | iz_nan
            T[invalid, :] = torch.nan
        return T

    def get_A_matrix(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        dx, dy, dz = self.spacing
        nx, ny, nz = self.grid_size
        npoints = x.shape[0]
        u = (x - self.origin[0] - dx) / dx
        v = (y - self.origin[1] - dy) / dy
        w = (z - self.origin[2] - dz) / dz
        ix = torch.floor(u).long()
        iy = torch.floor(v).long()
        iz = torch.floor(w).long()
        u = u - ix
        v = v - iy
        w = w - iz
        ind_x = (ix[:, None] + torch.arange(4, device=ix.device)).repeat_interleave(16, dim=1)
        ind_y = (iy[:, None] + torch.arange(4, device=iy.device)).repeat(1, 4).repeat_interleave(4, dim=1)
        ind_z = (iz[:, None] + torch.arange(4, device=iz.device)).repeat(1, 16)
        out_of_support = (ind_x < 0) | (ind_x >= nx) | (ind_y < 0) | (ind_y >= ny) | (ind_z < 0) | (ind_z >= nz)
        out_of_support = out_of_support.any(dim=1)
        ind_x = ind_x.clamp(0, nx - 1)
        ind_y = ind_y.clamp(0, ny - 1)
        ind_z = ind_z.clamp(0, nz - 1)
        flat_index = ind_z + nz * ind_y + nz * ny * ind_x
        weights_x = torch.stack([bspline(u, i) for i in range(4)], dim=-1)
        weights_y = torch.stack([bspline(v, i) for i in range(4)], dim=-1)
        weights_z = torch.stack([bspline(w, i) for i in range(4)], dim=-1)
        weights = (weights_x[..., :, :, None, None] *
                   weights_y[..., :, None, :, None] *
                   weights_z[..., :, None, None, :]).reshape(npoints, 64)
        if not self.support_outside:
            weights[out_of_support] = torch.nan
        if self.A_sparse:   # 使用稀疏矩阵
            idx0 = torch.arange(npoints, device=x.device).reshape(-1, 1).repeat(1, 64).reshape(1, -1)
            flat_index = flat_index.reshape(1, -1)
            weights = weights.flatten()
            A = torch.sparse_coo_tensor(
                torch.vstack([idx0, flat_index]), weights,
                size=(npoints, nx * ny * nz), device=x.device
            )
        else:
            A = x.new_zeros(npoints, nx * ny * nz)
            A = A.scatter_add_(dim=-1, index=flat_index, src=weights)
        return A

    def matrix_vector_displacement(
            self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor,
            phi_x: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        shape = x.shape
        # 若使用稀疏矩阵，CUDA 不支持 float16，转为 float32
        use_sparse = bool(self.A_sparse.item())
        if use_sparse and (x.dtype != torch.float32 or y.dtype != torch.float32 or z.dtype != torch.float32):
            # 转为 float32 计算，结果转回原类型
            x_f32 = x.to(torch.float32)
            y_f32 = y.to(torch.float32)
            z_f32 = z.to(torch.float32)
            A = self.get_A_matrix(x_f32.view(-1), y_f32.view(-1), z_f32.view(-1))
            if phi_x is None:
                phi_x = self.phi_x
            phi_x_f32 = phi_x.to(torch.float32)
            u = A @ phi_x_f32.view(-1, self.num_components)
            u = u.view(*shape, self.num_components)
            return u.to(x.dtype)
        else:
            # 普通计算
            A = self.get_A_matrix(x.view(-1), y.view(-1), z.view(-1))
            if phi_x is None:
                phi_x = self.phi_x
            u = A @ phi_x.view(-1, self.num_components)
            return u.view(*shape, self.num_components)

    def mean_disp(self, phi_x: Optional[torch.Tensor] = None) -> float:
        if phi_x is None:
            phi_x = self.phi_x
        return phi_x.abs().mean().item()

    def max_disp(self, phi_x: Optional[torch.Tensor] = None) -> float:
        if phi_x is None:
            phi_x = self.phi_x
        return phi_x.abs().max().item()


# ----------------------------------------------------------------------
# 时间编码网络（MLP from time）
# ----------------------------------------------------------------------
class NeuralPhiX(nn.Module):
    def __init__(
        self,
        num_control_points: int = 4,
        depth: int = 3,
        width: int = 10,
        init_gain: float = 1e-3,
        bias: bool = False
    ):
        super().__init__()
        layers = []
        layers.append(nn.Linear(1, width))
        layers.append(nn.SELU())
        for _ in range(depth - 1):
            layers.append(nn.Linear(width, width))
            layers.append(nn.SELU())
        lin = nn.Linear(width, num_control_points, bias=bias)
        nn.init.xavier_uniform_(lin.weight, gain=init_gain)
        layers.append(lin)
        self.W = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.W(x)


# ----------------------------------------------------------------------
# 密度场：哈希网格（优先）或 MLP（回退）
# ----------------------------------------------------------------------
class HashDensityField(nn.Module):
    """
    多分辨率哈希网格密度场（与 NerfactoField 等价）。
    如果 tinycudann 不可用，自动回退到 MLP。
    """
    def __init__(
        self,
        aabb: torch.Tensor,
        base_res: int = 16,
        max_res: int = 2048,
        n_levels: int = 16,
        n_features_per_level: int = 2,
        log2_hashmap_size: int = 19,
        hidden_dim: int = 64,
        num_layers: int = 4,
        use_positional_encoding: bool = True,
        num_freqs: int = 6,
        average_init_density: float = 1.0,
    ):
        super().__init__()
        self.register_buffer('aabb', aabb)
        self.average_init_density = average_init_density
        self.use_hash = HAS_TCNN

        if HAS_TCNN:
            self.encoder = tcnn.Encoding(
                n_input_dims=3,
                encoding_config={
                    "otype": "HashGrid",
                    "n_levels": n_levels,
                    "n_features_per_level": n_features_per_level,
                    "log2_hashmap_size": log2_hashmap_size,
                    "base_resolution": base_res,
                    "per_level_scale": (max_res / base_res) ** (1.0 / (n_levels - 1)),
                }
            )
            self.density_net = tcnn.Network(
                n_input_dims=self.encoder.n_output_dims,
                n_output_dims=1,
                network_config={
                    "otype": "FullyFusedMLP",
                    "n_neurons": 64,
                    "n_hidden_layers": 1,
                    "activation": "ReLU",
                    "output_activation": "None",
                }
            )
        else:
            self.fallback_mlp = DensityFieldMLP(
                input_dim=3,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                output_dim=1,
                use_positional_encoding=use_positional_encoding,
                num_freqs=num_freqs
            )

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        normalized = (positions - self.aabb[0]) / (self.aabb[1] - self.aabb[0])
        normalized = torch.clamp(normalized, 0.0, 1.0)
        if self.use_hash:
            h = self.encoder(normalized)
            density_before = self.density_net(h)
        else:
            density_before = self.fallback_mlp(normalized)
        density = self.average_init_density * trunc_exp(density_before - 2.0)
        return density


class DensityFieldMLP(nn.Module):
    """简单的 MLP 密度场（回退选项），带位置编码。"""
    def __init__(self, input_dim=3, hidden_dim=64, num_layers=4, output_dim=1,
                 use_positional_encoding=True, num_freqs=6):
        super().__init__()
        self.use_pe = use_positional_encoding
        if use_positional_encoding:
            in_dim = input_dim * (2 * num_freqs + 1)
        else:
            in_dim = input_dim
        layers = []
        layers.append(nn.Linear(in_dim, hidden_dim))
        layers.append(nn.ReLU())
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.net = nn.Sequential(*layers)
        self.num_freqs = num_freqs

    def positional_encoding(self, x: torch.Tensor) -> torch.Tensor:
        pe_list = [x]
        for i in range(self.num_freqs):
            freq = 2.0 ** i * math.pi
            pe_list.append(torch.sin(freq * x))
            pe_list.append(torch.cos(freq * x))
        return torch.cat(pe_list, dim=-1)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        if self.use_pe:
            positions = self.positional_encoding(positions)
        return self.net(positions)


# ----------------------------------------------------------------------
# CanonicalNerfField
# ----------------------------------------------------------------------
class CanonicalNerfField(nn.Module):
    def __init__(
        self,
        aabb: torch.Tensor,
        hash_config: Optional[dict] = None,
        average_init_density: float = 1.0,
    ):
        super().__init__()
        self.register_buffer('aabb', aabb)
        self.average_init_density = average_init_density
        if hash_config is None:
            hash_config = {}
        self.hash_config = {
            'base_res': hash_config.get('base_res', 16),
            'max_res': hash_config.get('max_res', 2048),
            'n_levels': hash_config.get('n_levels', 16),
            'n_features_per_level': hash_config.get('n_features_per_level', 2),
            'log2_hashmap_size': hash_config.get('log2_hashmap_size', 19),
        }
        self.density_field = HashDensityField(
            aabb=aabb,
            **self.hash_config,
            average_init_density=average_init_density,
        )

    def get_config(self) -> Dict[str, Any]:
        return {
            'aabb_min': self.aabb[0].tolist(),
            'aabb_max': self.aabb[1].tolist(),
            'hash_config': self.hash_config.copy(),
            'average_init_density': self.average_init_density,
        }

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> 'CanonicalNerfField':
        aabb = torch.tensor([config['aabb_min'], config['aabb_max']], dtype=torch.float32)
        return cls(
            aabb=aabb,
            hash_config=config.get('hash_config', {}),
            average_init_density=config.get('average_init_density', 1.0),
        )

    def get_density(self, positions, deformation_field=None, times=None):
        if deformation_field is not None:
            positions = deformation_field(positions, times)
        return self.density_field(positions)

    def get_density_from_pos(self, positions, deformation_field=None, time=0.0):
        if not isinstance(time, torch.Tensor):
            time = torch.tensor([time], device=positions.device).expand(positions.shape[0], 1)
        return self.get_density(positions, deformation_field, time)


# ----------------------------------------------------------------------
# GrowthAwareVelocityField3d
# ----------------------------------------------------------------------
class GrowthAwareVelocityField3d(nn.Module):
    def __init__(
        self,
        num_control_points: Tuple[int, int, int] = (6, 6, 6),
        weight_nn_width: int = 16,
        weight_nn_gain: float = 1e-3,
        weight_nn_bias: bool = False,
        support_range: List[Tuple[float, float]] = [(-1, 1), (-1, 1), (-1, 1)],
        support_outside: bool = True,
        displacement_method: Literal['neighborhood', 'matrix'] = 'matrix',
        A_sparse: bool = False,
        num_components: int = 3,
        timedelta: float = 0.05,
        enable_growth: bool = True,
        growth_num_control_points: Optional[Tuple[int, int, int]] = None,
        growth_nn_width: int = 16,
        growth_nn_gain: float = 1e-4,
        growth_nn_bias: bool = False,
        growth_support_range: Optional[List[Tuple[float, float]]] = None,
        use_gradient_checkpointing: bool = True,
        use_shared_encoder: bool = True,
    ):
        super().__init__()
        self._config = {
            'num_control_points': tuple(num_control_points),
            'weight_nn_width': weight_nn_width,
            'weight_nn_gain': weight_nn_gain,
            'weight_nn_bias': weight_nn_bias,
            'support_range': support_range,
            'support_outside': support_outside,
            'displacement_method': displacement_method,
            'A_sparse': A_sparse,
            'num_components': num_components,
            'timedelta': timedelta,
            'enable_growth': enable_growth,
            'growth_num_control_points': tuple(growth_num_control_points) if growth_num_control_points else None,
            'growth_nn_width': growth_nn_width,
            'growth_nn_gain': growth_nn_gain,
            'growth_nn_bias': growth_nn_bias,
            'growth_support_range': growth_support_range,
            'use_gradient_checkpointing': use_gradient_checkpointing,
            'use_shared_encoder': use_shared_encoder,
        }
        self.enable_growth = enable_growth
        self.timedelta = timedelta
        self.use_gradient_checkpointing = use_gradient_checkpointing

        self.bspline_field = BSplineField3d(
            support_outside=support_outside,
            support_range=support_range,
            num_control_points=num_control_points,
            num_components=num_components,
            A_sparse=A_sparse,
        )
        if displacement_method == 'matrix':
            self.disp_func = self.bspline_field.matrix_vector_displacement
        else:
            self.disp_func = self.bspline_field.vectorized_displacement

        if enable_growth:
            gcp = growth_num_control_points if growth_num_control_points is not None else num_control_points
            g_support = growth_support_range if growth_support_range is not None else support_range
            self.growth_bspline = BSplineField3d(
                support_outside=support_outside,
                support_range=g_support,
                num_control_points=gcp,
                num_components=1,
                A_sparse=A_sparse,
            )
            if displacement_method == 'matrix':
                self.growth_disp_func = self.growth_bspline.matrix_vector_displacement
            else:
                self.growth_disp_func = self.growth_bspline.vectorized_displacement
        else:
            self.growth_bspline = None
            self.growth_disp_func = None

        if use_shared_encoder:
            vel_output_dim = num_components * int(np.prod(num_control_points))
            growth_output_dim = int(np.prod(gcp)) if enable_growth else 0
            width = weight_nn_width
            self.shared_backbone = nn.Sequential(
                nn.Linear(1, width), nn.SELU(),
                nn.Linear(width, width), nn.SELU()
            )
            self.vel_head = nn.Linear(width, vel_output_dim, bias=weight_nn_bias)
            nn.init.xavier_uniform_(self.vel_head.weight, gain=weight_nn_gain)
            if self.vel_head.bias is not None:
                self.vel_head.bias.data.zero_()
            if enable_growth:
                self.growth_head = nn.Linear(width, growth_output_dim, bias=growth_nn_bias)
                self.growth_head.weight.data.zero_()
                if self.growth_head.bias is not None:
                    self.growth_head.bias.data.zero_()
            else:
                self.growth_head = None
            self.weight_nn = None
            self.growth_nn = None
            self._use_shared_encoder = True
        else:
            self.weight_nn = NeuralPhiX(
                num_control_points=num_components * int(np.prod(num_control_points)),
                depth=3, width=weight_nn_width, init_gain=weight_nn_gain, bias=weight_nn_bias
            )
            self.shared_backbone = None
            self.vel_head = None
            if enable_growth:
                self.growth_nn = NeuralPhiX(
                    num_control_points=int(np.prod(gcp)),
                    depth=3, width=growth_nn_width, init_gain=growth_nn_gain, bias=growth_nn_bias
                )
                self.growth_nn.W[-1].weight.data.zero_()
                if self.growth_nn.W[-1].bias is not None:
                    self.growth_nn.W[-1].bias.data.zero_()
            else:
                self.growth_nn = None
            self._use_shared_encoder = False

    def get_config(self) -> Dict[str, Any]:
        return self._config.copy()

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> 'GrowthAwareVelocityField3d':
        return cls(**config)

    def velocity(self, x0, x1, x2, time):
        if self._use_shared_encoder:
            features = self.shared_backbone(time.view(-1, 1))
            gs = tuple(self.bspline_field.grid_size.tolist())
            phi = self.vel_head(features).view(*gs, 3)
        else:
            gs = tuple(self.bspline_field.grid_size.tolist())
            phi = self.weight_nn(time.view(-1, 1)).view(*gs, 3)
        return self.disp_func(x0, x1, x2, phi_x=phi)

    def growth_rate(self, x0, x1, x2, time):
        if not self.enable_growth:
            return torch.zeros_like(x0)
        if self._use_shared_encoder:
            features = self.shared_backbone(time.view(-1, 1))
            gs = tuple(self.growth_bspline.grid_size.tolist())
            phi_g = self.growth_head(features).view(*gs, 1)
        else:
            gs = tuple(self.growth_bspline.grid_size.tolist())
            phi_g = self.growth_nn(time.view(-1, 1)).view(*gs, 1)
        g = self.growth_disp_func(x0, x1, x2, phi_x=phi_g)
        return g.squeeze(-1)

    def _eval_derivs(self, x0, x1, x2, t, enable_growth):
        u = self.velocity(x0, x1, x2, t)
        dx0, dx1, dx2 = u[:, 0], u[:, 1], u[:, 2]
        if enable_growth:
            dg = self.growth_rate(x0, x1, x2, t)
        else:
            dg = torch.zeros_like(x0)
        return dx0, dx1, dx2, dg

    def _ode_step(self, x0, x1, x2, g_acc, t, dt, enable_growth, iterations=3):
        dx0, dx1, dx2, dg = self._eval_derivs(x0, x1, x2, t, enable_growth)
        x0_n = x0 + dt * dx0
        x1_n = x1 + dt * dx1
        x2_n = x2 + dt * dx2
        g_acc_n = g_acc + dt * dg
        for _ in range(iterations):
            dx0_n, dx1_n, dx2_n, dg_n = self._eval_derivs(x0_n, x1_n, x2_n, t + dt, enable_growth)
            x0_n = x0 + dt * dx0_n
            x1_n = x1 + dt * dx1_n
            x2_n = x2 + dt * dx2_n
            g_acc_n = g_acc + dt * dg_n
        return x0_n, x1_n, x2_n, g_acc_n

    def forward(self, positions, times, final_time=1.0):
        enable_growth = self.enable_growth
        use_ckpt = self.use_gradient_checkpointing
        new_pos = positions.new_zeros(positions.shape)
        if enable_growth:
            growth_accum = positions.new_zeros(positions.shape[:-1])
        else:
            growth_accum = None
        unique_times = torch.unique(times)
        for t in unique_times:
            mask = (times == t).squeeze(-1)
            if mask.dim() == 0:
                mask = mask.unsqueeze(0)
            x = positions[mask].clone()
            x0, x1, x2 = x[..., 0], x[..., 1], x[..., 2]
            g_acc = x0.new_zeros(x0.shape) if enable_growth else None
            if t.item() != final_time:
                num_steps = int(math.ceil(abs(t - final_time).item() / self.timedelta))
                _times = torch.linspace(t, final_time, num_steps + 1, device=x.device)
                if _times.shape[0] > 2 and self.training:
                    r = 2 * (torch.rand(_times.shape[0] - 2, device=x.device) - 0.5)
                    _times[1:-1] += 0.1 * self.timedelta * r
                for it in range(len(_times) - 1):
                    _t = _times[it]
                    dt = _times[it + 1] - _t
                    if self.training and use_ckpt and num_steps > 2:
                        x0, x1, x2, g_acc = torch.utils.checkpoint.checkpoint(
                            self._ode_step, x0, x1, x2, g_acc, _t, dt, enable_growth,
                            use_reentrant=False
                        )
                    else:
                        x0, x1, x2, g_acc = self._ode_step(
                            x0, x1, x2, g_acc, _t, dt, enable_growth
                        )
            new_pos[mask] = torch.stack([x0, x1, x2], dim=-1)
            if enable_growth:
                growth_accum[mask] = g_acc
        if enable_growth:
            return new_pos, growth_accum
        else:
            return new_pos

    def mean_disp(self):
        device = next(self.parameters()).device
        t = torch.linspace(0, 1, 101, device=device).view(-1, 1)
        if self._use_shared_encoder:
            features = self.shared_backbone(t)
            phi = self.vel_head(features)
        else:
            phi = self.weight_nn(t)
        return phi.abs().mean().item()

    def max_disp(self):
        device = next(self.parameters()).device
        t = torch.linspace(0, 1, 101, device=device).view(-1, 1)
        if self._use_shared_encoder:
            features = self.shared_backbone(t)
            phi = self.vel_head(features)
        else:
            phi = self.weight_nn(t)
        return phi.abs().max().item()

    def mean_growth(self):
        if not self.enable_growth:
            return 0.0
        device = next(self.parameters()).device
        t = torch.linspace(0, 1, 11, device=device).view(-1, 1)
        if self._use_shared_encoder:
            features = self.shared_backbone(t)
            phi = self.growth_head(features)
        else:
            phi = self.growth_nn(t)
        return phi.abs().mean().item()

    def max_growth(self):
        if not self.enable_growth:
            return 0.0
        device = next(self.parameters()).device
        t = torch.linspace(0, 1, 11, device=device).view(-1, 1)
        if self._use_shared_encoder:
            features = self.shared_backbone(t)
            phi = self.growth_head(features)
        else:
            phi = self.growth_nn(t)
        return phi.abs().max().item()