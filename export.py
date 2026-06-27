"""
export.py - 导出训练好的模型场（体积、变形、速度、生长）并渲染预测图像
独立于 nerfstudio，使用本项目的模型和工具。
重构要点：
- 从检查点自动恢复完整模型配置，无需任何硬编码
- 导出时支持批处理，避免大网格 OOM
- 渲染预测图像采用分块处理，防止整图光线导致显存溢出
- 自动计算 PSNR 与 SSIM 评估重建质量
- 修复 torch.load 兼容性（weights_only=False）
"""

import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from typing import Optional, Union, Tuple, List, Dict, Any
from tqdm import tqdm
import argparse
import json
from PIL import Image

# 导入模型和工具
from models import CanonicalNerfField, GrowthAwareVelocityField3d
from renderer import AttenuationRenderer
from ray_utils import (
    create_ray_bundle_from_camera,
    sample_points_uniform,
    RayBundle,
)
from data_loader import XRayDataset


# ---------- 简单的评估函数（纯 numpy 实现，无需额外依赖） ----------
def compute_psnr(gt: np.ndarray, pred: np.ndarray, data_range: float = 1.0) -> float:
    """计算峰值信噪比，值越高越好。"""
    mse = np.mean((gt.astype(np.float64) - pred.astype(np.float64)) ** 2)
    if mse == 0:
        return float('inf')
    return 20.0 * np.log10(data_range / np.sqrt(mse))


def compute_ssim(gt: np.ndarray, pred: np.ndarray, data_range: float = 1.0,
                 K1: float = 0.01, K2: float = 0.03) -> float:
    """计算结构相似性（SSIM），值在0-1之间，越大越相似。"""
    # 确保数据类型为 float64 以避免累积误差
    gt = gt.astype(np.float64)
    pred = pred.astype(np.float64)

    C1 = (K1 * data_range) ** 2
    C2 = (K2 * data_range) ** 2

    # 使用均匀加权窗口（3x3 高斯近似）
    window = np.ones((3, 3), dtype=np.float64) / 9.0
    # 对图像进行二维卷积（简化版，忽略边缘可能不精确，但对评估影响很小）
    from scipy.ndimage import convolve

    mu1 = convolve(gt, window, mode='reflect')
    mu2 = convolve(pred, window, mode='reflect')
    sigma1_sq = convolve(gt ** 2, window, mode='reflect') - mu1 ** 2
    sigma2_sq = convolve(pred ** 2, window, mode='reflect') - mu2 ** 2
    sigma12 = convolve(gt * pred, window, mode='reflect') - mu1 * mu2

    # 计算 SSIM 图
    numerator = (2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)
    denominator = (mu1 ** 2 + mu2 ** 2 + C1) * (sigma1_sq + sigma2_sq + C2)
    ssim_map = numerator / denominator

    return float(ssim_map.mean())


class Exporter:
    """
    导出器类，封装各种导出功能和渲染功能。
    模型配置由外部传入，本身不猜测任何超参数。
    """

    def __init__(
        self,
        canonical_field: CanonicalNerfField,
        deformation_field: Optional[GrowthAwareVelocityField3d] = None,
        device: Union[str, torch.device] = "cuda",
        near: float = 1.5,
        far: float = 4.5,
        num_samples: int = 128,
        render_chunk_size: int = 4096,   # 渲染时每批处理的最大光线数，防止 OOM
    ):
        self.canonical_field = canonical_field
        self.deformation_field = deformation_field
        self.device = device
        self.near = near
        self.far = far
        self.num_samples = num_samples
        self.render_chunk_size = render_chunk_size
        self.canonical_field.eval()
        if self.deformation_field is not None:
            self.deformation_field.eval()

        self.renderer = AttenuationRenderer(background_color='white')

    # -------------------- 场导出方法 --------------------
    @torch.no_grad()
    def export_volume_grid(
        self,
        resolution: int = 128,
        time: float = 0.0,
        output_path: Union[str, Path] = "volume.npz",
        include_growth: bool = True,
        normalize: bool = True,
        max_density: Optional[float] = None,
    ) -> np.ndarray:
        """导出指定时刻的体积密度网格，自动分批防止 OOM"""
        lin = torch.linspace(-1, 1, resolution, device=self.device)
        X, Y, Z = torch.meshgrid(lin, lin, lin, indexing='ij')
        positions = torch.stack([X.reshape(-1), Y.reshape(-1), Z.reshape(-1)], dim=1)

        batch_size = 16384
        density_list = []
        for i in range(0, positions.shape[0], batch_size):
            pos_batch = positions[i:i+batch_size]
            times_batch = torch.full((pos_batch.shape[0], 1), time, device=self.device)

            if self.deformation_field is not None and self.deformation_field.enable_growth:
                warped, growth_accum = self.deformation_field(pos_batch, times_batch, final_time=1.0)
            elif self.deformation_field is not None:
                warped = self.deformation_field(pos_batch, times_batch, final_time=1.0)
                growth_accum = None
            else:
                warped = pos_batch
                growth_accum = None

            density = self.canonical_field.get_density(warped, deformation_field=None, times=None)
            density = density.squeeze(-1)

            if include_growth and growth_accum is not None:
                growth_factor = torch.exp(-F.softplus(growth_accum, beta=20.0))
                density = density * growth_factor

            density_list.append(density.cpu().numpy())

        density_grid = np.concatenate(density_list).reshape(resolution, resolution, resolution)

        if normalize:
            if max_density is None:
                max_density = density_grid.max()
            if max_density > 0:
                density_grid = density_grid / max_density
            density_grid = np.clip(density_grid, 0, 1)

        output_path = Path(output_path)
        if output_path.suffix == '.npz':
            np.savez_compressed(output_path, volume=density_grid)
        elif output_path.suffix == '.npy':
            np.save(output_path, density_grid)
        else:
            np.savez_compressed(output_path.with_suffix('.npz'), volume=density_grid)
        print(f"体积网格已导出到 {output_path}")
        return density_grid

    @torch.no_grad()
    def export_deformation_field(
        self,
        resolution: int = 64,
        times: List[float] = [0.0, 0.5, 1.0],
        output_dir: Union[str, Path] = "deformation",
    ) -> None:
        if self.deformation_field is None:
            print("警告: 没有变形场，跳过导出。")
            return
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        lin = torch.linspace(-1, 1, resolution, device=self.device)
        X, Y, Z = torch.meshgrid(lin, lin, lin, indexing='ij')
        positions = torch.stack([X.reshape(-1), Y.reshape(-1), Z.reshape(-1)], dim=1)

        for t in times:
            times_t = torch.full((positions.shape[0], 1), t, device=self.device)
            all_displacements = []
            batch_size = 16384
            for i in range(0, positions.shape[0], batch_size):
                pos_batch = positions[i:i+batch_size]
                t_batch = times_t[i:i+batch_size]
                if self.deformation_field.enable_growth:
                    warped, _ = self.deformation_field(pos_batch, t_batch, final_time=1.0)
                else:
                    warped = self.deformation_field(pos_batch, t_batch, final_time=1.0)
                all_displacements.append((warped - pos_batch).cpu().numpy())
            displacement_grid = np.concatenate(all_displacements).reshape(resolution, resolution, resolution, 3)
            fname = output_dir / f"displacement_t_{t:.3f}.npy"
            np.save(fname, displacement_grid)
            print(f"变形场 t={t:.3f} 保存到 {fname}")

    @torch.no_grad()
    def export_velocity_field(
        self,
        resolution: int = 64,
        times: List[float] = [0.0, 0.5, 1.0],
        output_dir: Union[str, Path] = "velocity",
    ) -> None:
        if self.deformation_field is None:
            print("警告: 没有变形场，跳过速度场导出。")
            return
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        lin = torch.linspace(-1, 1, resolution, device=self.device)
        X, Y, Z = torch.meshgrid(lin, lin, lin, indexing='ij')
        positions = torch.stack([X.reshape(-1), Y.reshape(-1), Z.reshape(-1)], dim=1)
        x0, x1, x2 = positions[:, 0], positions[:, 1], positions[:, 2]

        for t in times:
            time_t = torch.tensor(t, device=self.device)
            vel_list = []
            batch_size = 16384
            for i in range(0, positions.shape[0], batch_size):
                v = self.deformation_field.velocity(
                    x0[i:i+batch_size], x1[i:i+batch_size], x2[i:i+batch_size], time_t
                )
                vel_list.append(v.cpu().numpy())
            vel_grid = np.concatenate(vel_list).reshape(resolution, resolution, resolution, 3)
            fname = output_dir / f"velocity_t_{t:.3f}.npy"
            np.save(fname, vel_grid)
            print(f"速度场 t={t:.3f} 保存到 {fname}")

    @torch.no_grad()
    def export_growth_field(
        self,
        resolution: int = 64,
        times: List[float] = [0.0, 0.5, 1.0],
        output_dir: Union[str, Path] = "growth",
    ) -> None:
        if self.deformation_field is None or not self.deformation_field.enable_growth:
            print("警告: 没有生长场，跳过导出。")
            return
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        lin = torch.linspace(-1, 1, resolution, device=self.device)
        X, Y, Z = torch.meshgrid(lin, lin, lin, indexing='ij')
        positions = torch.stack([X.reshape(-1), Y.reshape(-1), Z.reshape(-1)], dim=1)
        x0, x1, x2 = positions[:, 0], positions[:, 1], positions[:, 2]

        for t in times:
            time_t = torch.tensor(t, device=self.device)
            growth_list = []
            batch_size = 16384
            for i in range(0, positions.shape[0], batch_size):
                g = self.deformation_field.growth_rate(
                    x0[i:i+batch_size], x1[i:i+batch_size], x2[i:i+batch_size], time_t
                )
                growth_list.append(g.cpu().numpy())
            growth_grid = np.concatenate(growth_list).reshape(resolution, resolution, resolution)
            fname = output_dir / f"growth_t_{t:.3f}.npy"
            np.save(fname, growth_grid)
            print(f"生长场 t={t:.3f} 保存到 {fname}")

    # -------------------- 渲染预测图像（分块） --------------------
    @torch.no_grad()
    def render_image_from_ray_bundle(self, ray_bundle: RayBundle) -> torch.Tensor:
        """
        根据光线束渲染预测衰减图像（单批次）。
        """
        N = ray_bundle.origins.shape[0]
        positions, deltas = sample_points_uniform(
            ray_bundle.origins,
            ray_bundle.directions,
            near=self.near,
            far=self.far,
            num_samples=self.num_samples,
            perturb=False,
        )

        if ray_bundle.times is None:
            times = torch.zeros(N, 1, device=self.device)
        else:
            times = ray_bundle.times

        if self.deformation_field is not None:
            if self.deformation_field.enable_growth:
                warped, growth_accum = self.deformation_field(
                    positions.reshape(-1, 3),
                    times.expand(-1, self.num_samples).reshape(-1, 1),
                    final_time=1.0
                )
            else:
                warped = self.deformation_field(
                    positions.reshape(-1, 3),
                    times.expand(-1, self.num_samples).reshape(-1, 1),
                    final_time=1.0
                )
                growth_accum = None
            warped = warped.reshape(N, self.num_samples, 3)
        else:
            warped = positions
            growth_accum = None

        density = self.canonical_field.get_density(
            warped.reshape(-1, 3),
            deformation_field=None,
            times=None
        ).reshape(N, self.num_samples, 1)

        if growth_accum is not None:
            growth_accum = growth_accum.reshape(N, self.num_samples)
            growth_factor = torch.exp(-F.softplus(growth_accum, beta=20.0))
            density = density * growth_factor.unsqueeze(-1)

        attenuation = self.renderer(density, deltas)
        return attenuation

    def render_images_for_dataset(
        self,
        dataset: XRayDataset,
        output_dir: Union[str, Path],
        max_frames: Optional[int] = None,
        compute_metrics: bool = True,          # 是否自动计算 PSNR/SSIM
    ) -> None:
        """
        对整个数据集渲染预测图像（分块处理，避免 OOM），并可自动计算 PSNR/SSIM。
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        num_frames = len(dataset)
        if max_frames is not None:
            num_frames = min(num_frames, max_frames)

        psnr_values = []
        ssim_values = []

        for idx in range(num_frames):
            sample = dataset[idx]
            c2w = sample['c2w'].to(self.device)
            fx, fy = sample['fx'], sample['fy']
            cx, cy = sample['cx'], sample['cy']
            h, w = sample['height'], sample['width']
            time = sample['time']

            # 创建完整光线的 RayBundle
            ray_bundle = create_ray_bundle_from_camera(
                c2w, fx, fy, cx, cy, h, w,
                time=time,
                near=self.near,
                far=self.far,
                device=self.device
            )
            ray_bundle.flatten()  # (H*W, ...)
            total_rays = ray_bundle.origins.shape[0]

            # 分块渲染
            chunk_size = self.render_chunk_size
            pred_att_chunks = []
            for start in range(0, total_rays, chunk_size):
                end = min(start + chunk_size, total_rays)
                sub_origins = ray_bundle.origins[start:end]
                sub_directions = ray_bundle.directions[start:end]
                sub_times = ray_bundle.times[start:end] if ray_bundle.times is not None else None
                sub_near = ray_bundle.near[start:end] if ray_bundle.near is not None else None
                sub_far = ray_bundle.far[start:end] if ray_bundle.far is not None else None

                sub_bundle = RayBundle(
                    origins=sub_origins,
                    directions=sub_directions,
                    near=sub_near,
                    far=sub_far,
                    times=sub_times,
                    pixel_area=None,
                )
                att_chunk = self.render_image_from_ray_bundle(sub_bundle)
                pred_att_chunks.append(att_chunk.cpu())

            pred_att = torch.cat(pred_att_chunks, dim=0)  # (H*W, 1)
            pred_img = pred_att.reshape(h, w).numpy()

            # 真实图像
            if sample['image'] is not None:
                gt_img = sample['image'].cpu().numpy().reshape(h, w)
            else:
                gt_img = None

            # 保存图像
            pred_path = output_dir / f"pred_{idx:04d}.png"
            pred_uint8 = (np.clip(pred_img, 0, 1) * 255).astype(np.uint8)
            Image.fromarray(pred_uint8, mode='L').save(pred_path)

            if gt_img is not None:
                gt_path = output_dir / f"gt_{idx:04d}.png"
                gt_uint8 = (np.clip(gt_img, 0, 1) * 255).astype(np.uint8)
                Image.fromarray(gt_uint8, mode='L').save(gt_path)

                # 计算评估指标
                if compute_metrics:
                    psnr_val = compute_psnr(gt_img, pred_img, data_range=1.0)
                    ssim_val = compute_ssim(gt_img, pred_img, data_range=1.0)
                    psnr_values.append(psnr_val)
                    ssim_values.append(ssim_val)
                    print(f"  帧 {idx:04d} (t={time:.3f}) | PSNR={psnr_val:.2f} dB | SSIM={ssim_val:.4f}")
            else:
                print(f"  帧 {idx:04d} (t={time:.3f}) -> {pred_path} (无真值，无法计算指标)")

        # 汇总指标
        if psnr_values:
            avg_psnr = np.mean(psnr_values)
            std_psnr = np.std(psnr_values)
            avg_ssim = np.mean(ssim_values)
            std_ssim = np.std(ssim_values)
            print(f"\n========== 重建质量评估汇总 ==========")
            print(f"  PSNR 均值: {avg_psnr:.2f} dB ± {std_psnr:.2f} dB")
            print(f"  SSIM 均值: {avg_ssim:.4f} ± {std_ssim:.4f}")
            print(f"========================================\n")

        print(f"所有渲染图像已保存到 {output_dir}")


# -------------------- 加载检查点（完全基于配置） --------------------
def load_checkpoint_with_config(
    checkpoint_path: Union[str, Path],
    device: Union[str, torch.device] = "cuda",
) -> Tuple[CanonicalNerfField, Optional[GrowthAwareVelocityField3d], Dict[str, Any]]:
    """从检查点加载模型并返回模型实例和完整配置字典。"""
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_state = state.get('model_state_dict', state)

    if 'config' not in state:
        raise ValueError("检查点缺少 'config' 字段，无法重建模型。请使用新版 train.py 重新训练。")
    config = state['config']

    # 重建规范密度场
    aabb = torch.tensor([config['aabb_min'], config['aabb_max']], dtype=torch.float32)
    canonical_field = CanonicalNerfField(
        aabb=aabb,
        hash_config={
            'base_res': config.get('hash_base_res', 16),
            'max_res': config.get('hash_max_res', 2048),
            'n_levels': config.get('hash_n_levels', 16),
            'n_features_per_level': config.get('hash_n_features', 2),
            'log2_hashmap_size': config.get('hash_log2_size', 19),
        },
        average_init_density=config.get('average_init_density', 1.0),
    ).to(device)

    # 重建变形场
    deformation_field = None
    if 'cp_grid' in config:
        deformation_field = GrowthAwareVelocityField3d(
            num_control_points=config.get('cp_grid'),
            weight_nn_width=config.get('nn_width', 16),
            timedelta=config.get('timedelta', 0.05),
            enable_growth=config.get('enable_growth', True),
            use_shared_encoder=config.get('use_shared_encoder', True),
            use_gradient_checkpointing=config.get('checkpointing', False),
            displacement_method=config.get('displacement_method', 'matrix'),
            A_sparse=False,   # 保持关闭
            growth_num_control_points=config.get('growth_cp_grid'),
            growth_nn_width=config.get('growth_nn_width', 16),
        ).to(device)

    # 加载参数
    canonical_state = {k.replace('canonical.', ''): v for k, v in model_state.items() if k.startswith('canonical.')}
    if canonical_state:
        canonical_field.load_state_dict(canonical_state, strict=True)
    else:
        canonical_field.load_state_dict(model_state, strict=False)

    if deformation_field is not None:
        deform_state = {k.replace('deformation.', ''): v for k, v in model_state.items() if k.startswith('deformation.')}
        if deform_state:
            deformation_field.load_state_dict(deform_state, strict=True)
        else:
            deformation_field.load_state_dict(model_state, strict=False)

    print(f"从 {checkpoint_path} 加载模型参数和配置")
    return canonical_field, deformation_field, config


# -------------------- 命令行入口 --------------------
def main():
    parser = argparse.ArgumentParser(description="导出训练好的场并渲染图像")
    parser.add_argument('--checkpoint', type=str, required=True, help='检查点文件路径')
    parser.add_argument('--output_dir', type=str, default='exports', help='导出根目录')
    parser.add_argument('--resolution', type=int, default=128, help='网格分辨率')
    parser.add_argument('--times', type=float, nargs='+', default=[0.0, 0.5, 1.0], help='要导出的时间步')
    parser.add_argument('--export_volume', action='store_true', help='导出体积密度')
    parser.add_argument('--export_deformation', action='store_true', help='导出变形位移')
    parser.add_argument('--export_velocity', action='store_true', help='导出速度场')
    parser.add_argument('--export_growth', action='store_true', help='导出生长率')
    parser.add_argument('--time_for_volume', type=float, default=0.0, help='体积导出的时间')
    parser.add_argument('--render', action='store_true', help='渲染预测图像')
    parser.add_argument('--render_data', type=str, default=None, help='用于渲染的数据 JSON 路径')
    parser.add_argument('--render_max_frames', type=int, default=None, help='最多渲染帧数')
    parser.add_argument('--device', type=str, default='cuda', help='设备')
    parser.add_argument('--downscale', type=float, default=1.0, help='图像下采样因子')
    parser.add_argument('--render_chunk_size', type=int, default=4096,
                        help='渲染时每批处理的最大光线数，避免 OOM')
    parser.add_argument('--no_metrics', action='store_true', help='不计算 PSNR/SSIM（加速）')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    # 加载检查点
    canonical_field, deformation_field, train_config = load_checkpoint_with_config(
        args.checkpoint, device
    )

    near = train_config.get('near_plane', 1.5)
    far = train_config.get('far_plane', 4.5)

    exporter = Exporter(
        canonical_field, deformation_field, device,
        near=near, far=far,
        render_chunk_size=args.render_chunk_size
    )

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.export_volume:
        vol_path = out_root / f"volume_t_{args.time_for_volume:.3f}.npz"
        exporter.export_volume_grid(
            resolution=args.resolution,
            time=args.time_for_volume,
            output_path=vol_path,
            include_growth=True,
            normalize=True,
        )

    if args.export_deformation:
        deform_dir = out_root / "deformation"
        exporter.export_deformation_field(
            resolution=args.resolution,
            times=args.times,
            output_dir=deform_dir,
        )

    if args.export_velocity:
        vel_dir = out_root / "velocity"
        exporter.export_velocity_field(
            resolution=args.resolution,
            times=args.times,
            output_dir=vel_dir,
        )

    if args.export_growth:
        growth_dir = out_root / "growth"
        exporter.export_growth_field(
            resolution=args.resolution,
            times=args.times,
            output_dir=growth_dir,
        )

    if args.render:
        if args.render_data is not None:
            data_json = args.render_data
        else:
            ckpt_dir = Path(args.checkpoint).parent
            possible = list(ckpt_dir.glob("transforms_*.json"))
            if possible:
                data_json = str(possible[0])
            else:
                raise FileNotFoundError("未指定 --render_data，且在检查点目录未找到 transforms*.json")
        print(f"使用数据: {data_json}")

        dataset = XRayDataset(
            data_json,
            downscale_factor=args.downscale,
            load_images=True,
            preload_images=False,
        )
        render_dir = out_root / "rendered"
        exporter.render_images_for_dataset(
            dataset,
            output_dir=render_dir,
            max_frames=args.render_max_frames,
            compute_metrics=not args.no_metrics,   # 默认计算指标，除非显式禁用
        )

    print("所有导出完成。")


if __name__ == "__main__":
    main()