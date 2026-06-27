"""
losses.py - 生长感知重建的损失函数
包含生长正则化、速度DC惩罚、体积自洽、质量守恒、速度场时间平滑等损失。
所有函数独立于 nerfstudio，仅需模型组件和 torch。
新增：velocity_temporal_smoothness_loss，用于强制速度场随时间平滑变化，
      将欠定的速度场问题收束为确定解。
"""

import torch
from typing import Tuple
import torch.nn.functional as F
from typing import Optional, Union


def normed_correlation(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    计算两个向量之间的归一化互相关系数 (NCC)。
    NCC = sum((x - mean(x)) * (y - mean(y))) / sqrt(sum((x-mean(x))^2) * sum((y-mean(y))^2))
    """
    mux = x.mean()
    muy = y.mean()
    dx = x - mux
    dy = y - muy
    return torch.sum(dx * dy) / (torch.sqrt(dx.pow(2).sum() * dy.pow(2).sum()) + 1e-8)


def growth_sparsity_loss(
    deformation_field: torch.nn.Module,
    npts: int = 2048,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    生长稀疏性损失：鼓励生长率 G(x,t) 的空间稀疏性 (L1)。
    """
    if device is None:
        device = next(deformation_field.parameters()).device
    # 采样随机点
    pos = (torch.rand(npts, 3, device=device) - 0.5) * 1.4  # 覆盖 [-0.7, 0.7]
    t = torch.rand(1, device=device)
    x0, x1, x2 = pos[:, 0], pos[:, 1], pos[:, 2]
    g = deformation_field.growth_rate(x0, x1, x2, t)
    return g.abs().mean()


def growth_negativity_loss(
    deformation_field: torch.nn.Module,
    npts: int = 2048,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    生长非负性惩罚：强制生长率 G >= 0。
    损失 = mean( relu(-G) )
    """
    if device is None:
        device = next(deformation_field.parameters()).device
    pos = (torch.rand(npts, 3, device=device) - 0.5) * 1.4
    t = torch.rand(1, device=device)
    x0, x1, x2 = pos[:, 0], pos[:, 1], pos[:, 2]
    g = deformation_field.growth_rate(x0, x1, x2, t)
    return F.relu(-g).mean()


def growth_directional_loss(
    deformation_field: torch.nn.Module,
    npts: int = 2048,
    device: Optional[torch.device] = None,
    z_scale: float = 5.0,
) -> torch.Tensor:
    """
    方向性生长损失：惩罚在 z<0 区域的生长，鼓励 z>0 区域的生长。
    使用 sigmoid 加权。
    """
    if device is None:
        device = next(deformation_field.parameters()).device
    pos = (torch.rand(npts, 3, device=device) - 0.5) * 1.4
    t = torch.rand(1, device=device)
    x0, x1, x2 = pos[:, 0], pos[:, 1], pos[:, 2]
    g = deformation_field.growth_rate(x0, x1, x2, t)
    z_weight = torch.sigmoid(-z_scale * x2)  # 在 z<0 时权重接近1，z>0 时接近0
    return (g * z_weight).abs().mean()


def temporal_monotonicity_loss(
    canonical_field: torch.nn.Module,
    deformation_field: torch.nn.Module,
    npts: int = 512,
    device: Optional[torch.device] = None,
    dt: float = 0.1,
) -> torch.Tensor:
    """
    时间单调性损失：密度随时间的非递减性。
    在随机点 (x, t) 处，要求 rho(x, t+dt) >= rho(x, t)。
    损失 = mean( relu( rho(t) - rho(t+dt) ) )
    """
    if device is None:
        device = next(deformation_field.parameters()).device
    pos = (torch.rand(npts, 3, device=device) - 0.5) * 1.4
    t1 = torch.rand(1, device=device) * 0.9  # 在 [0, 0.9] 内
    t2 = t1 + dt

    # 获取密度 at t1 和 t2
    def get_density(positions, t):
        # 修复：将 t 扩展为与 positions 相同的批大小
        if t.numel() == 1:
            t_expanded = t.view(1, 1).expand(positions.shape[0], 1)
        else:
            t_expanded = t.view(-1, 1)  # 假设已经匹配
        warped, growth_accum = deformation_field(positions, t_expanded, final_time=1.0)
        density = canonical_field.get_density(warped, deformation_field=None, times=None)
        if growth_accum is not None:
            # 应用生长激活
            growth_factor = torch.exp(-F.softplus(growth_accum, beta=20.0))
            density = density * growth_factor.unsqueeze(-1)
        return density.squeeze(-1)

    rho_t1 = get_density(pos, t1)
    rho_t2 = get_density(pos, t2)
    violation = F.relu(rho_t1 - rho_t2)
    return violation.mean()


def volumetric_self_consistency_loss(
    canonical_field: torch.nn.Module,
    deformation_field: torch.nn.Module,
    npts: int = 8192,
    device: Optional[torch.device] = None,
    time: float = 1.0,
) -> torch.Tensor:
    """
    体积自洽损失：在参考时间 t=time (通常=1.0) 时，模型预测密度应与规范密度一致。
    使用 NCC 损失 (1 - NCC)。
    """
    if device is None:
        device = next(deformation_field.parameters()).device
    pos = (torch.rand(npts, 3, device=device) - 0.5) * 1.4

    # 模型预测密度（经过变形和生长）
    # 扩展时间为 (npts,1)
    times = torch.full((npts, 1), time, device=device)
    warped, growth_accum = deformation_field(pos, times, final_time=1.0)
    pred_density = canonical_field.get_density(warped, deformation_field=None, times=None)
    if growth_accum is not None:
        growth_factor = torch.exp(-F.softplus(growth_accum, beta=20.0))
        pred_density = pred_density * growth_factor.unsqueeze(-1)
    pred_density = pred_density.squeeze(-1)

    # 规范密度（不变形）
    gt_density = canonical_field.get_density(pos, deformation_field=None, times=None).squeeze(-1)

    ncc = normed_correlation(pred_density, gt_density)
    return 1.0 - ncc


def velocity_dc_loss(
    deformation_field: torch.nn.Module,
    npts: int = 512,
    n_times: int = 5,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    速度场 DC 分量损失：强制速度场的空间平均为零（防止全局平移）。
    """
    if device is None:
        device = next(deformation_field.parameters()).device
    pos = (torch.rand(npts, 3, device=device) - 0.5) * 1.4
    x0, x1, x2 = pos[:, 0], pos[:, 1], pos[:, 2]
    times = torch.rand(n_times, device=device)

    penalty = torch.zeros(1, device=device)
    for t in times:
        u = deformation_field.velocity(x0, x1, x2, t.expand(npts))  # (npts, 3)
        mean_u = u.mean(dim=0)  # (3,)
        penalty = penalty + mean_u.pow(2).sum()
    return penalty / n_times


def mass_conservation_loss(
    canonical_field: torch.nn.Module,
    deformation_field: torch.nn.Module,
    npts: int = 2048,
    num_times: int = 4,
    device: Optional[torch.device] = None,
    time_range: Tuple[float, float] = (0.0, 1.0),
) -> torch.Tensor:
    """
    质量守恒损失：惩罚不同时刻下场景内总密度的变化。
    在随机空间点上采样，计算时刻 t 和 t+dt 下的平均密度差异。
    注意：实际总质量应正比于体积积分，这里使用随机点的平均值作为近似。
    损失 = mean( (rho_t - rho_t+dt)^2 )，其中 rho 为时间点上的模型预测密度。
    """
    if device is None:
        device = next(deformation_field.parameters()).device

    # 采样一组随机空间点（共享）
    pos = (torch.rand(npts, 3, device=device) - 0.5) * 1.4

    # 随机采样 num_times-1 对时间点
    t0 = torch.rand(num_times - 1, device=device) * (time_range[1] - time_range[0]) + time_range[0]
    # 避免 dt 过小
    dt_min = 0.05
    dt = torch.rand_like(t0) * (1.0 - t0 - dt_min) + dt_min
    t1 = t0 + dt

    loss = 0.0
    count = 0
    for i in range(num_times - 1):
        # 计算密度 at t0[i] 和 t1[i]
        def density_at_time(positions, t_scalar):
            t_expanded = t_scalar.view(1, 1).expand(positions.shape[0], 1)
            warped, growth_accum = deformation_field(positions, t_expanded, final_time=1.0)
            density = canonical_field.get_density(warped, deformation_field=None, times=None)
            if growth_accum is not None:
                growth_factor = torch.exp(-F.softplus(growth_accum, beta=20.0))
                density = density * growth_factor.unsqueeze(-1)
            return density.squeeze(-1)

        rho0 = density_at_time(pos, t0[i])
        rho1 = density_at_time(pos, t1[i])
        loss += F.mse_loss(rho0, rho1)
        count += 1

    return loss / max(count, 1)


# ================================================================
# 新增：速度场时间平滑损失
# ================================================================
def velocity_temporal_smoothness_loss(
    deformation_field: torch.nn.Module,
    npts: int = 1024,
    n_pairs: int = 5,
    device: Optional[torch.device] = None,
    time_range: Tuple[float, float] = (0.0, 1.0),
) -> torch.Tensor:
    """
    速度场时间平滑性损失：强制相邻时刻速度场的变化尽可能小，
    将欠定的速度场问题收束为确定解。

    损失 = mean( ||v(t+dt) - v(t)||^2 ) 在随机空间点、随机相邻时刻对上求平均。

    Args:
        deformation_field: 包含 velocity() 方法的变形场模块
        npts: 每次随机采样的空间点数
        n_pairs: 随机时间对的数量
        device: 设备
        time_range: 时间范围 (t_min, t_max)

    Returns:
        scalar loss
    """
    if device is None:
        device = next(deformation_field.parameters()).device

    # 采样固定空间点，变化时间
    pos = (torch.rand(npts, 3, device=device) - 0.5) * 1.4
    x0, x1, x2 = pos[:, 0], pos[:, 1], pos[:, 2]

    loss = torch.zeros(1, device=device)
    for _ in range(n_pairs):
        # 随机选择一个起始时间，确保 t+dt 不超出范围
        t0 = torch.rand(1, device=device) * (time_range[1] - time_range[0] - 0.02) + time_range[0]
        dt = 0.02 * torch.rand(1, device=device) + 0.01  # 小时间间隔
        t1 = t0 + dt
        v0 = deformation_field.velocity(x0, x1, x2, t0.expand(npts))
        v1 = deformation_field.velocity(x0, x1, x2, t1.expand(npts))
        loss += F.mse_loss(v1, v0)
    return loss / n_pairs