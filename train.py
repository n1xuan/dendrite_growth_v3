"""
train.py - 完整的生长感知 4D 重建训练脚本（重构版）
使用独立的模块，不依赖 nerfstudio。
核心改动：稀疏组（少角度，t<1.0）与密集组（多角度，t=1.0）分开训练，
体现"时间演化（速度场连续+质量守恒）+空间锚点（最终时刻密度约束）"的不对称学习。
新增：速度场时间平滑损失，将欠定速度场收束为确定解。
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple, List
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm

# 导入自定义模块
from models import CanonicalNerfField, GrowthAwareVelocityField3d
from renderer import AttenuationRenderer
from data_loader import XRayDataset, TimestampSampler
from ray_utils import (
    create_ray_bundle_from_camera,
    sample_points_uniform,
    RayBundle,
)
from losses import (
    growth_sparsity_loss,
    growth_negativity_loss,
    growth_directional_loss,
    temporal_monotonicity_loss,
    volumetric_self_consistency_loss,
    velocity_dc_loss,
    mass_conservation_loss,
    velocity_temporal_smoothness_loss,   # 新增
)


# ----------------------------------------------------------------------
# 配置类（可序列化，支持 dict 互转）
# ----------------------------------------------------------------------
class TrainConfig:
    def __init__(self, **kwargs):
        # 数据
        self.data_json: str = kwargs.get('data_json', 'data/dendrite_v5/transforms_00_to_29.json')
        self.downscale_factor: float = kwargs.get('downscale_factor', 1.0)

        # 场景范围
        self.aabb_min: Tuple[float, float, float] = kwargs.get('aabb_min', (-1.0, -1.0, -1.0))
        self.aabb_max: Tuple[float, float, float] = kwargs.get('aabb_max', (1.0, 1.0, 1.0))

        # 规范密度场（哈希网格）
        self.hash_base_res: int = kwargs.get('hash_base_res', 16)
        self.hash_max_res: int = kwargs.get('hash_max_res', 2048)
        self.hash_n_levels: int = kwargs.get('hash_n_levels', 16)
        self.hash_n_features: int = kwargs.get('hash_n_features', 2)
        self.hash_log2_size: int = kwargs.get('hash_log2_size', 19)
        self.average_init_density: float = kwargs.get('average_init_density', 1.0)

        # 变形场（速度 + 生长）
        self.cp_grid: Tuple[int, int, int] = kwargs.get('cp_grid', (6, 6, 6))
        self.nn_width: int = kwargs.get('nn_width', 16)
        self.timedelta: float = kwargs.get('timedelta', 0.05)
        self.enable_growth: bool = kwargs.get('enable_growth', True)
        self.use_shared_encoder: bool = kwargs.get('use_shared_encoder', True)
        self.checkpointing: bool = kwargs.get('checkpointing', False)
        self.displacement_method: str = kwargs.get('displacement_method', 'matrix')
        self.A_sparse: bool = False   # 固定为 False

        # 生长场额外参数
        self.growth_cp_grid: Optional[Tuple[int, int, int]] = kwargs.get('growth_cp_grid', None)
        self.growth_nn_width: int = kwargs.get('growth_nn_width', 16)

        # 训练
        self.max_iterations: int = kwargs.get('max_iterations', 3000)
        self.batch_size: int = kwargs.get('batch_size', 512)           # 稀疏组每步的光线数
        self.dense_batch_size: int = kwargs.get('dense_batch_size', 1024)  # 密集组每步的光线数
        self.num_samples_per_ray: int = kwargs.get('num_samples_per_ray', 128)
        self.near_plane: float = kwargs.get('near_plane', 1.5)
        self.far_plane: float = kwargs.get('far_plane', 4.5)
        self.lr_density: float = kwargs.get('lr_density', 1e-3)
        self.lr_velocity: float = kwargs.get('lr_velocity', 1e-3)
        self.lr_growth: float = kwargs.get('lr_growth', 1e-3)
        self.lr_shared: float = kwargs.get('lr_shared', 1e-3)
        self.weight_decay: float = kwargs.get('weight_decay', 1e-8)
        self.grad_clip: float = kwargs.get('grad_clip', 1.0)
        self.mixed_precision: bool = kwargs.get('mixed_precision', True)

        # 交替训练策略
        self.sparse_steps_per_dense: int = kwargs.get('sparse_steps_per_dense', 4)  # 每4步稀疏后1步密集

        # 时间采样（仅用于稀疏组）
        self.time_proposal_steps: int = kwargs.get('time_proposal_steps', 300)
        self.max_images_per_timestamp: int = kwargs.get('max_images_per_timestamp', 3)
        self.max_unique_timestamps: int = kwargs.get('max_unique_timestamps', 5)

        # 损失权重
        self.rgb_loss_weight: float = kwargs.get('rgb_loss_weight', 1.0)
        self.dense_rgb_loss_weight: float = kwargs.get('dense_rgb_loss_weight', 3.0)   # 密集帧RGB损失高权重
        self.growth_sparsity_weight: float = kwargs.get('growth_sparsity_weight', 5e-3)
        self.growth_negativity_weight: float = kwargs.get('growth_negativity_weight', 5e-2)
        self.temporal_monotonicity_weight: float = kwargs.get('temporal_monotonicity_weight', 1e-3)
        self.volumetric_consistency_weight: float = kwargs.get('volumetric_consistency_weight', 0.01)
        self.velocity_dc_weight: float = kwargs.get('velocity_dc_weight', 0.0)
        self.mass_conservation_weight: float = kwargs.get('mass_conservation_weight', 0.1)
        # 新增：速度场时间平滑损失
        self.velocity_smoothness_weight: float = kwargs.get('velocity_smoothness_weight', 0.05)
        self.velocity_smoothness_start_step: int = kwargs.get('velocity_smoothness_start_step', 300)

        # 损失启动步数
        self.sparsity_start_step: int = kwargs.get('sparsity_start_step', 200)
        self.negativity_start_step: int = kwargs.get('negativity_start_step', 200)
        self.monotonicity_start_step: int = kwargs.get('monotonicity_start_step', 200)
        self.volumetric_start_step: int = kwargs.get('volumetric_start_step', 100)
        self.dc_start_step: int = kwargs.get('dc_start_step', 0)
        self.mass_conservation_start_step: int = kwargs.get('mass_conservation_start_step', 200)

        # 日志和保存
        self.log_dir: str = kwargs.get('log_dir', 'logs')
        self.checkpoint_dir: str = kwargs.get('checkpoint_dir', 'checkpoints')
        self.save_every: int = kwargs.get('save_every', 500)
        self.print_every: int = kwargs.get('print_every', 100)

        # 恢复训练
        self.resume_checkpoint: Optional[str] = kwargs.get('resume_checkpoint', None)

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}

    @classmethod
    def from_dict(cls, d: dict) -> 'TrainConfig':
        return cls(**d)


# ----------------------------------------------------------------------
# 训练器（重构：稀疏演化 + 密集锚点 交替训练）
# ----------------------------------------------------------------------
class Trainer:
    def __init__(self, config: TrainConfig):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if config.resume_checkpoint is not None:
            print(f"从检查点恢复配置: {config.resume_checkpoint}")
            ckpt = torch.load(config.resume_checkpoint, map_location=self.device, weights_only=False)
            if 'config' in ckpt:
                config = TrainConfig.from_dict(ckpt['config'])
                config.resume_checkpoint = ckpt.get('resume_checkpoint', None)
            else:
                print("警告: 检查点中未找到 config，使用当前配置（可能不匹配）")

        self.config = config
        self.step = 0
        self.epoch = 0

        self.log_dir = Path(config.log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir = Path(config.checkpoint_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        self.writer = SummaryWriter(log_dir=str(self.log_dir))

        self._setup_data()
        self._setup_models()
        self.renderer = AttenuationRenderer(background_color='white')
        self._setup_optimizers()
        self._setup_schedulers()

        device_type = 'cuda' if self.device.type == 'cuda' else 'cpu'
        self.scaler = GradScaler(device_type, enabled=config.mixed_precision)

        if config.resume_checkpoint is not None:
            self._load_checkpoint_state(config.resume_checkpoint)

        print(f"设备: {self.device}")
        print(f"总参数: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"可训练参数: {sum(p.numel() for p in self.model.parameters() if p.requires_grad):,}")
        print(f"稀疏帧索引数: {len(self.sparse_indices)}, 密集帧索引数: {len(self.dense_indices)}")
        print(f"训练策略: 每 {self.config.sparse_steps_per_dense} 步稀疏 + 1 步密集")

    def _setup_data(self):
        """初始化数据集，按时间划分稀疏/密集组"""
        self.dataset = XRayDataset(
            self.config.data_json,
            downscale_factor=self.config.downscale_factor,
            load_images=True,
            preload_images=True,
        )
        self.num_images = len(self.dataset)
        self.image_times = self.dataset.times
        self.unique_times = self.dataset.unique_times

        # 按时间分组：t < 0.99 为稀疏组（演化过程），t >= 0.99 为密集组（空间锚点）
        self.sparse_indices = [i for i, t in enumerate(self.dataset.times) if t < 0.99]
        self.dense_indices  = [i for i, t in enumerate(self.dataset.times) if t >= 0.99]

        if not self.dense_indices:
            print("警告: 未检测到密集帧 (t>=0.99)，将使用最后 20% 的帧作为密集锚点。")
            n_dense = max(1, int(self.num_images * 0.2))
            self.dense_indices = list(range(self.num_images - n_dense, self.num_images))
            self.sparse_indices = list(range(self.num_images - n_dense))

        # 稀疏组的时间采样器
        sparse_unique_times = sorted(set(self.dataset.times[i] for i in self.sparse_indices))
        self.timestamp_sampler = TimestampSampler(
            unique_times=sparse_unique_times,
            time_proposal_steps=self.config.time_proposal_steps,
            max_images_per_timestamp=self.config.max_images_per_timestamp,
            max_unique_timestamps=self.config.max_unique_timestamps,
        )
        print(f"数据集: {self.num_images} 张图像, "
              f"稀疏组 {len(self.sparse_indices)} 张 (t<1.0), "
              f"密集组 {len(self.dense_indices)} 张 (t≈1.0)")

    def _setup_models(self):
        aabb = torch.tensor([
            [self.config.aabb_min[0], self.config.aabb_min[1], self.config.aabb_min[2]],
            [self.config.aabb_max[0], self.config.aabb_max[1], self.config.aabb_max[2]]
        ], dtype=torch.float32)

        self.canonical_field = CanonicalNerfField(
            aabb=aabb,
            hash_config={
                'base_res': self.config.hash_base_res,
                'max_res': self.config.hash_max_res,
                'n_levels': self.config.hash_n_levels,
                'n_features_per_level': self.config.hash_n_features,
                'log2_hashmap_size': self.config.hash_log2_size,
            },
            average_init_density=self.config.average_init_density
        ).to(self.device)

        self.deformation_field = GrowthAwareVelocityField3d(
            num_control_points=self.config.cp_grid,
            weight_nn_width=self.config.nn_width,
            timedelta=self.config.timedelta,
            enable_growth=self.config.enable_growth,
            use_shared_encoder=self.config.use_shared_encoder,
            use_gradient_checkpointing=self.config.checkpointing,
            displacement_method=self.config.displacement_method,
            A_sparse=False,
            growth_num_control_points=self.config.growth_cp_grid,
            growth_nn_width=self.config.growth_nn_width,
        ).to(self.device)

        self.model = nn.ModuleDict({
            'canonical': self.canonical_field,
            'deformation': self.deformation_field,
        })

    def _setup_optimizers(self):
        params = []
        params.append({
            'params': self.canonical_field.parameters(),
            'lr': self.config.lr_density,
            'name': 'canonical'
        })
        if self.config.use_shared_encoder:
            params.append({
                'params': self.deformation_field.shared_backbone.parameters(),
                'lr': self.config.lr_shared,
                'name': 'shared_backbone'
            })
            params.append({
                'params': self.deformation_field.vel_head.parameters(),
                'lr': self.config.lr_velocity,
                'name': 'vel_head'
            })
            if self.config.enable_growth:
                params.append({
                    'params': self.deformation_field.growth_head.parameters(),
                    'lr': self.config.lr_growth,
                    'name': 'growth_head'
                })
            params.append({
                'params': self.deformation_field.bspline_field.parameters(),
                'lr': self.config.lr_velocity,
                'name': 'vel_bspline'
            })
            if self.config.enable_growth:
                params.append({
                    'params': self.deformation_field.growth_bspline.parameters(),
                    'lr': self.config.lr_growth,
                    'name': 'growth_bspline'
                })
        else:
            params.append({
                'params': self.deformation_field.weight_nn.parameters(),
                'lr': self.config.lr_velocity,
                'name': 'vel_nn'
            })
            if self.config.enable_growth:
                params.append({
                    'params': self.deformation_field.growth_nn.parameters(),
                    'lr': self.config.lr_growth,
                    'name': 'growth_nn'
                })
        self.optimizer = optim.AdamW(params, weight_decay=self.config.weight_decay)

    def _setup_schedulers(self):
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.config.max_iterations,
            eta_min=1e-5
        )

    def _load_checkpoint_state(self, path: str):
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state['model_state_dict'])
        self.optimizer.load_state_dict(state['optimizer_state_dict'])
        self.scheduler.load_state_dict(state['scheduler_state_dict'])
        if 'scaler_state_dict' in state:
            self.scaler.load_state_dict(state['scaler_state_dict'])
        self.step = state.get('step', 0)
        self.epoch = state.get('epoch', 0)
        print(f"恢复训练状态: step {self.step}")

    def save_checkpoint(self, path: str):
        state = {
            'step': self.step,
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'scaler_state_dict': self.scaler.state_dict(),
            'config': self.config.to_dict(),
        }
        torch.save(state, path)
        print(f"检查点已保存: {path}")

    def _get_ray_bundle_from_image_idx(self, idx: int) -> RayBundle:
        sample = self.dataset[idx]
        c2w = sample['c2w'].to(self.device)
        fx, fy = sample['fx'], sample['fy']
        cx, cy = sample['cx'], sample['cy']
        h, w = sample['height'], sample['width']
        time = sample['time']
        ray_bundle = create_ray_bundle_from_camera(
            c2w, fx, fy, cx, cy, h, w,
            time=time,
            near=self.config.near_plane,
            far=self.config.far_plane,
            device=self.device
        )
        return ray_bundle

    # ==================================================================
    # 稀疏组采样：从少角度帧中随机选取光线
    # ==================================================================
    def _sample_sparse_rays(self) -> Tuple[RayBundle, torch.Tensor]:
        """从稀疏组（t < 1.0）中随机采样光线，用于学习时间演化。"""
        batch_size = self.config.batch_size
        idx = np.random.choice(self.sparse_indices)
        sample = self.dataset[idx]
        img = sample['image'].to(self.device)
        H, W = img.shape[:2]
        ray_bundle = self._get_ray_bundle_from_image_idx(idx)
        pix_idx = torch.randint(0, H * W, (batch_size,), device=self.device)

        origins = ray_bundle.origins[pix_idx]
        directions = ray_bundle.directions[pix_idx]
        near = ray_bundle.near[pix_idx] if ray_bundle.near is not None else torch.full((batch_size, 1), self.config.near_plane, device=self.device)
        far = ray_bundle.far[pix_idx] if ray_bundle.far is not None else torch.full((batch_size, 1), self.config.far_plane, device=self.device)
        times = ray_bundle.times[pix_idx] if ray_bundle.times is not None else torch.full((batch_size, 1), sample['time'], device=self.device)
        gt = img.reshape(-1, 1)[pix_idx]

        ray_bundle_out = RayBundle(
            origins=origins,
            directions=directions,
            near=near,
            far=far,
            times=times,
            pixel_area=None
        )
        return ray_bundle_out, gt

    # ==================================================================
    # 密集组采样：从多角度帧（t=1.0）中随机选取光线
    # ==================================================================
    def _sample_dense_rays(self) -> Tuple[RayBundle, torch.Tensor]:
        """从密集组（t ≈ 1.0）中随机采样光线，用于空间锚点约束。"""
        batch_size = self.config.dense_batch_size
        idx = np.random.choice(self.dense_indices)
        sample = self.dataset[idx]
        img = sample['image'].to(self.device)
        H, W = img.shape[:2]
        ray_bundle = self._get_ray_bundle_from_image_idx(idx)
        pix_idx = torch.randint(0, H * W, (batch_size,), device=self.device)

        origins = ray_bundle.origins[pix_idx]
        directions = ray_bundle.directions[pix_idx]
        near = ray_bundle.near[pix_idx] if ray_bundle.near is not None else torch.full((batch_size, 1), self.config.near_plane, device=self.device)
        far = ray_bundle.far[pix_idx] if ray_bundle.far is not None else torch.full((batch_size, 1), self.config.far_plane, device=self.device)
        times = ray_bundle.times[pix_idx] if ray_bundle.times is not None else torch.full((batch_size, 1), sample['time'], device=self.device)
        gt = img.reshape(-1, 1)[pix_idx]

        ray_bundle_out = RayBundle(
            origins=origins,
            directions=directions,
            near=near,
            far=far,
            times=times,
            pixel_area=None
        )
        return ray_bundle_out, gt

    # ==================================================================
    # 核心渲染 + 密度查询（共用）
    # ==================================================================
    def _render_rays(self, ray_bundle: RayBundle) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """给定光线束，返回 (attenuation, growth_accum, density)"""
        N = ray_bundle.origins.shape[0]
        positions, deltas = sample_points_uniform(
            ray_bundle.origins,
            ray_bundle.directions,
            near=ray_bundle.near[0, 0].item() if ray_bundle.near is not None else self.config.near_plane,
            far=ray_bundle.far[0, 0].item() if ray_bundle.far is not None else self.config.far_plane,
            num_samples=self.config.num_samples_per_ray,
            perturb=True
        )
        times = ray_bundle.times

        if self.config.enable_growth:
            warped, growth_accum = self.deformation_field(
                positions.reshape(-1, 3),
                times.expand(-1, self.config.num_samples_per_ray).reshape(-1, 1),
                final_time=1.0
            )
        else:
            warped = self.deformation_field(
                positions.reshape(-1, 3),
                times.expand(-1, self.config.num_samples_per_ray).reshape(-1, 1),
                final_time=1.0
            )
            growth_accum = None
        warped = warped.reshape(N, self.config.num_samples_per_ray, 3)

        density = self.canonical_field.get_density(
            warped.reshape(-1, 3),
            deformation_field=None,
            times=None
        ).reshape(N, self.config.num_samples_per_ray, 1)

        if growth_accum is not None:
            growth_accum = growth_accum.reshape(N, self.config.num_samples_per_ray)
            growth_factor = torch.exp(-F.softplus(growth_accum, beta=20.0))
            density = density * growth_factor.unsqueeze(-1)

        attenuation = self.renderer(density, deltas)
        return attenuation, growth_accum, density

    # ==================================================================
    # 稀疏步：学习时间演化（变形场 + 生长场 + 规范场的时序一致性）
    # ==================================================================
    def _sparse_step(self) -> Dict[str, float]:
        """执行一步稀疏训练，返回各损失值字典。"""
        ray_bundle, gt_pixels = self._sample_sparse_rays()

        self.optimizer.zero_grad()
        device_type = 'cuda' if self.device.type == 'cuda' else 'cpu'
        with autocast(device_type, enabled=self.config.mixed_precision):
            attenuation, growth_accum, density = self._render_rays(ray_bundle)
            loss_rgb = F.mse_loss(attenuation, gt_pixels)
            loss_total = self.config.rgb_loss_weight * loss_rgb

            # 正则损失
            loss_sparsity = torch.tensor(0.0, device=self.device)
            loss_neg = torch.tensor(0.0, device=self.device)
            loss_mono = torch.tensor(0.0, device=self.device)
            loss_vol = torch.tensor(0.0, device=self.device)
            loss_dc = torch.tensor(0.0, device=self.device)
            loss_mass = torch.tensor(0.0, device=self.device)
            loss_vel_smooth = torch.tensor(0.0, device=self.device)

            if self.config.growth_sparsity_weight > 0 and self.step >= self.config.sparsity_start_step:
                loss_sparsity = growth_sparsity_loss(self.deformation_field, device=self.device)
                loss_total += self.config.growth_sparsity_weight * loss_sparsity

            if self.config.growth_negativity_weight > 0 and self.step >= self.config.negativity_start_step:
                loss_neg = growth_negativity_loss(self.deformation_field, device=self.device)
                loss_total += self.config.growth_negativity_weight * loss_neg

            if self.config.temporal_monotonicity_weight > 0 and self.step >= self.config.monotonicity_start_step and self.step % 5 == 0:
                loss_mono = temporal_monotonicity_loss(
                    self.canonical_field, self.deformation_field, device=self.device
                )
                loss_total += self.config.temporal_monotonicity_weight * loss_mono

            if self.config.volumetric_consistency_weight > 0 and self.step >= self.config.volumetric_start_step:
                loss_vol = volumetric_self_consistency_loss(
                    self.canonical_field, self.deformation_field, device=self.device, time=1.0
                )
                loss_total += self.config.volumetric_consistency_weight * loss_vol

            if self.config.velocity_dc_weight > 0 and self.step >= self.config.dc_start_step:
                loss_dc = velocity_dc_loss(self.deformation_field, device=self.device)
                loss_total += self.config.velocity_dc_weight * loss_dc

            if self.config.mass_conservation_weight > 0 and self.step >= self.config.mass_conservation_start_step:
                loss_mass = mass_conservation_loss(
                    self.canonical_field, self.deformation_field, device=self.device, num_times=4
                )
                loss_total += self.config.mass_conservation_weight * loss_mass

            # 新增：速度场时间平滑损失
            if self.config.velocity_smoothness_weight > 0 and self.step >= self.config.velocity_smoothness_start_step:
                loss_vel_smooth = velocity_temporal_smoothness_loss(
                    self.deformation_field, device=self.device
                )
                loss_total += self.config.velocity_smoothness_weight * loss_vel_smooth

        self.scaler.scale(loss_total).backward()
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()

        return {
            'total': loss_total.item(),
            'rgb_sparse': loss_rgb.item(),
            'sparsity': loss_sparsity.item(),
            'negativity': loss_neg.item(),
            'monotonicity': loss_mono.item(),
            'volumetric': loss_vol.item(),
            'dc': loss_dc.item(),
            'mass': loss_mass.item(),
            'vel_smooth': loss_vel_smooth.item(),
        }

    # ==================================================================
    # 密集步：空间锚点约束（规范场在 t=1.0 时的精确结构）
    # ==================================================================
    def _dense_step(self) -> Dict[str, float]:
        """执行一步密集训练，返回各损失值字典。"""
        ray_bundle, gt_pixels = self._sample_dense_rays()

        self.optimizer.zero_grad()
        device_type = 'cuda' if self.device.type == 'cuda' else 'cpu'
        with autocast(device_type, enabled=self.config.mixed_precision):
            attenuation, growth_accum, density = self._render_rays(ray_bundle)
            loss_rgb = F.mse_loss(attenuation, gt_pixels)
            # 密集帧 RGB 损失权重更高，作为强空间约束
            loss_total = self.config.dense_rgb_loss_weight * loss_rgb

            # 密集步也加入体积自洽损失，确保规范场一致性
            loss_vol = torch.tensor(0.0, device=self.device)
            if self.config.volumetric_consistency_weight > 0 and self.step >= self.config.volumetric_start_step:
                loss_vol = volumetric_self_consistency_loss(
                    self.canonical_field, self.deformation_field, device=self.device, time=1.0
                )
                loss_total += self.config.volumetric_consistency_weight * loss_vol

        self.scaler.scale(loss_total).backward()
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        # 密集步不更新 scheduler（保持学习率与稀疏步一致）

        return {
            'total_dense': loss_total.item(),
            'rgb_dense': loss_rgb.item(),
            'vol_dense': loss_vol.item(),
        }

    # ==================================================================
    # 主训练循环
    # ==================================================================
    def train(self):
        print("开始训练（稀疏演化 + 密集锚点 交替）...")
        sparse_step_counter = 0

        while self.step < self.config.max_iterations:
            # 决定当前步是稀疏还是密集
            if sparse_step_counter < self.config.sparse_steps_per_dense:
                # 稀疏步：学习时间演化
                losses = self._sparse_step()
                sparse_step_counter += 1
                step_type = 'sparse'
            else:
                # 密集步：空间锚点约束
                dense_losses = self._dense_step()
                sparse_step_counter = 0
                step_type = 'dense'
                losses = dense_losses

            # 日志
            if self.step % self.config.print_every == 0:
                lr = self.optimizer.param_groups[0]['lr']
                if step_type == 'sparse':
                    log_str = (f"Step {self.step:06d} [SPARSE] | "
                               f"Loss: {losses['total']:.6f} | "
                               f"RGB: {losses['rgb_sparse']:.6f} | "
                               f"Sp: {losses['sparsity']:.6f} | "
                               f"Neg: {losses['negativity']:.6f} | "
                               f"Mono: {losses['monotonicity']:.6f} | "
                               f"Vol: {losses['volumetric']:.6f} | "
                               f"DC: {losses['dc']:.6f} | "
                               f"Mass: {losses['mass']:.6f} | "
                               f"VelS: {losses['vel_smooth']:.6f} | "
                               f"LR: {lr:.2e}")
                else:
                    log_str = (f"Step {self.step:06d} [DENSE]  | "
                               f"Loss: {losses['total_dense']:.6f} | "
                               f"RGB: {losses['rgb_dense']:.6f} | "
                               f"Vol: {losses['vol_dense']:.6f} | "
                               f"LR: {lr:.2e}")
                print(log_str)

                for k, v in losses.items():
                    self.writer.add_scalar(f'Loss/{k}', v, self.step)
                self.writer.add_scalar('LR', lr, self.step)
                self.writer.add_scalar('Stats/MeanDisp', self.deformation_field.mean_disp(), self.step)
                self.writer.add_scalar('Stats/MaxDisp', self.deformation_field.max_disp(), self.step)
                if self.config.enable_growth:
                    self.writer.add_scalar('Stats/MeanGrowth', self.deformation_field.mean_growth(), self.step)
                    self.writer.add_scalar('Stats/MaxGrowth', self.deformation_field.max_growth(), self.step)

            # 保存检查点
            if self.step > 0 and self.step % self.config.save_every == 0:
                ckpt_path = self.ckpt_dir / f"step_{self.step:06d}.ckpt"
                self.save_checkpoint(str(ckpt_path))

            self.step += 1

        print("训练完成！")
        final_ckpt = self.ckpt_dir / "final.ckpt"
        self.save_checkpoint(str(final_ckpt))
        self.writer.close()


# ----------------------------------------------------------------------
# 命令行接口
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="生长感知 4D X 射线重建训练（稀疏演化 + 密集锚点）")
    parser.add_argument('--config', type=str, help='JSON 配置文件路径（优先级最高）')
    parser.add_argument('--data_json', type=str, default='data/dendrite_v5/transforms_00_to_29.json')
    parser.add_argument('--max_iter', type=int, default=3000)
    parser.add_argument('--batch_size', type=int, default=512, help='稀疏组每步采样光线数')
    parser.add_argument('--dense_batch_size', type=int, default=1024, help='密集组每步采样光线数')
    parser.add_argument('--sparse_steps_per_dense', type=int, default=4, help='每 N 步稀疏后做 1 步密集')
    parser.add_argument('--cp_grid', type=int, nargs=3, default=[6, 6, 6])
    parser.add_argument('--enable_growth', action='store_true', default=True)
    parser.add_argument('--use_shared_encoder', action='store_true', default=True)
    parser.add_argument('--lr_density', type=float, default=1e-3)
    parser.add_argument('--lr_velocity', type=float, default=1e-3)
    parser.add_argument('--dense_rgb_weight', type=float, default=3.0, help='密集帧 RGB 损失权重')
    parser.add_argument('--vel_smooth_weight', type=float, default=0.05, help='速度场时间平滑损失权重')
    parser.add_argument('--vel_smooth_start', type=int, default=300, help='速度平滑损失启动步数')
    parser.add_argument('--mass_weight', type=float, default=0.1)
    parser.add_argument('--resume', type=str, default=None, help='恢复训练的检查点路径')
    parser.add_argument('--output_dir', type=str, default='.', help='日志和检查点的输出根目录')
    args = parser.parse_args()

    config = TrainConfig()
    if args.config:
        with open(args.config, 'r') as f:
            config_dict = json.load(f)
        config = TrainConfig.from_dict(config_dict)

    if args.data_json:
        config.data_json = args.data_json
    config.max_iterations = args.max_iter
    config.batch_size = args.batch_size
    config.dense_batch_size = args.dense_batch_size
    config.sparse_steps_per_dense = args.sparse_steps_per_dense
    config.cp_grid = tuple(args.cp_grid)
    config.enable_growth = args.enable_growth
    config.use_shared_encoder = args.use_shared_encoder
    config.lr_density = args.lr_density
    config.lr_velocity = args.lr_velocity
    config.dense_rgb_loss_weight = args.dense_rgb_weight
    config.velocity_smoothness_weight = args.vel_smooth_weight
    config.velocity_smoothness_start_step = args.vel_smooth_start
    config.mass_conservation_weight = args.mass_weight
    config.resume_checkpoint = args.resume
    config.log_dir = str(Path(args.output_dir) / 'logs')
    config.checkpoint_dir = str(Path(args.output_dir) / 'checkpoints')

    trainer = Trainer(config)
    trainer.train()


if __name__ == "__main__":
    main()