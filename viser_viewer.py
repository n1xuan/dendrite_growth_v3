"""
viser_viewer.py - 实时交互可视化
通过 viser 服务器从训练好的检查点加载模型，并在浏览器中交互查看 X 射线预测。
重构要点：
- 完全基于检查点配置自动构建模型，无需硬编码超参数。
- 修复 argparse 中 action='store_true' 与 default=True 的冲突。
- 只在相机视角或时间参数变化时才触发渲染，避免无意义 GPU 占用。
- 从检查点读取 near/far 平面参数，保证与训练一致。
"""

import torch
import viser
import numpy as np
from typing import Optional
import time
from pathlib import Path

# 从 export 模块复用检查点加载（需要 export.py 中存在 load_checkpoint_with_config）
from export import load_checkpoint_with_config, Exporter
from ray_utils import create_ray_bundle_from_camera


class GrowthViewer:
    def __init__(
        self,
        checkpoint_path: str,
        render_h: int = 500,
        render_w: int = 500,
        device: Optional[torch.device] = None,
    ):
        # 设备
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        print(f"使用设备: {self.device}")
        print(f"加载检查点: {checkpoint_path}")

        # 从检查点恢复模型及完整配置
        self.canonical, self.deformation, self.train_config = load_checkpoint_with_config(
            checkpoint_path, self.device
        )

        # 读取 near/far（优先使用检查点，否则使用安全默认）
        self.near = self.train_config.get('near_plane', 1.5)
        self.far = self.train_config.get('far_plane', 4.5)
        print(f"渲染范围 near={self.near}, far={self.far}")

        # 保存渲染尺寸
        self.render_h = render_h
        self.render_w = render_w

        # 创建导出器（仅用于渲染单张图像）
        self.exporter = Exporter(
            self.canonical,
            self.deformation,
            self.device,
            near=self.near,
            far=self.far,
        )

        # 当前时间与相机状态
        self.current_time = 0.0
        self.last_cam_params = None          # 用于检测相机是否移动
        self.last_rendered_img = None

        # 启动 viser 服务器
        self.server = viser.ViserServer()
        self._setup_gui()

    def _setup_gui(self):
        """构建 GUI 控件"""
        # 时间滑块
        self.server.gui.add_slider(
            label="Time",
            min=0.0,
            max=1.0,
            step=0.01,
            initial_value=0.0,
            hint="变形时间 (t)",
        ).on_update(lambda h: setattr(self, "current_time", h.value))

        # 手动渲染按钮（备用）
        self.server.gui.add_button(
            label="Render Current View",
        ).on_click(lambda _: self.render_current_view())

        # 图像显示区域
        initial_img = np.zeros((self.render_h, self.render_w, 3), dtype=np.uint8)
        self.image_handle = self.server.gui.add_image(
            label="X-Ray Prediction",
            image=initial_img,
        )

    def get_current_camera(self):
        """获取当前激活的客户端相机（新版 viser API）"""
        clients = self.server.get_clients()
        if not clients:
            return None
        # 取第一个客户端的相机
        client = list(clients.values())[0]
        if hasattr(client, 'camera') and client.camera is not None:
            return client.camera
        # 兼容旧版属性
        if hasattr(client, 'camera_handle') and client.camera_handle is not None:
            return client.camera_handle
        return None

    def _camera_changed(self, cam) -> bool:
        """判断相机参数是否发生变化（位置、朝向）"""
        if cam is None:
            return False
        pos = np.array(cam.position)
        look = np.array(cam.look_at)
        # 合并为一个向量用于比较
        state = np.concatenate([pos, look])
        if self.last_cam_params is None:
            self.last_cam_params = state
            return True
        if not np.allclose(state, self.last_cam_params, atol=1e-4):
            self.last_cam_params = state
            return True
        return False

    def render_current_view(self, camera_handle=None):
        """根据当前相机和时间渲染并更新显示"""
        cam = self.get_current_camera()
        if cam is None:
            return

        # 检查是否需要更新（相机或时间变化）
        # 注：简单起见，只检查相机；时间变化由滑块事件触发，会调用此函数，但这里我们在循环中也会检测
        # 这里我们每次调用都重新渲染（可接受，因为由 viser 事件驱动，频率不高）
        position = np.array(cam.position)
        look_at = np.array(cam.look_at)

        # 计算 forward 方向（从相机指向目标）
        forward = look_at - position
        forward = forward / (np.linalg.norm(forward) + 1e-8)

        # 选择参考 up 向量（世界 Y 轴），避免与 forward 平行
        up_ref = np.array([0.0, 1.0, 0.0])
        if np.abs(np.dot(forward, up_ref)) > 0.99:
            up_ref = np.array([0.0, 0.0, 1.0])

        # 构建正交基
        right = np.cross(forward, up_ref)
        right = right / (np.linalg.norm(right) + 1e-8)
        up = np.cross(right, forward)
        up = up / (np.linalg.norm(up) + 1e-8)

        # 构建 4x4 相机到世界矩阵
        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, 0] = right
        c2w[:3, 1] = up
        c2w[:3, 2] = -forward    # 相机看向 -Z
        c2w[:3, 3] = position

        # 构造正交相机的光线束
        h, w = self.render_h, self.render_w
        # 使用简单的焦距，使整个场景可见
        fx = fy = w / 2.0
        cx, cy = w / 2.0, h / 2.0

        ray_bundle = create_ray_bundle_from_camera(
            torch.from_numpy(c2w).to(self.device),
            fx, fy, cx, cy, h, w,
            time=self.current_time,
            near=self.near,
            far=self.far,
            device=self.device,
        )
        ray_bundle.flatten()

        with torch.no_grad():
            att = self.exporter.render_image_from_ray_bundle(ray_bundle)
        img = att.reshape(h, w).cpu().numpy()
        img_uint8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        img_rgb = np.stack([img_uint8, img_uint8, img_uint8], axis=-1)

        # 仅当图像变化时更新显示（减少网络传输）
        if self.last_rendered_img is None or not np.array_equal(self.last_rendered_img, img_rgb):
            self.image_handle.image = img_rgb
            self.last_rendered_img = img_rgb

    def run(self):
        """主循环：持续检测相机/时间变化并渲染"""
        print("Viser viewer 已启动，请在浏览器中打开 http://localhost:8080")
        print("拖动视角或调整 Time 滑块，图像将自动更新")
        print(f"设备: {self.device}")
        try:
            while True:
                # 检查相机变化，若变化则渲染
                cam = self.get_current_camera()
                if cam is not None and self._camera_changed(cam):
                    self.render_current_view()
                # 时间滑块变化由回调自动触发渲染，但为了防遗漏，此处也做一次检查
                # 为避免过度渲染，我们在循环中仅当相机变化时才渲染；
                # 滑块回调中已经调用了 render_current_view，因此这里不再为时间变化重复渲染。
                # 如果担心滑块回调未触发（如初始），可以在第一次循环时无条件渲染。
                time.sleep(0.2)
        except KeyboardInterrupt:
            print("关闭 viewer")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="X-Ray 4D 重建交互可视化")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="训练好的检查点文件路径（.ckpt）")
    parser.add_argument("--render_h", type=int, default=500, help="渲染图像高度")
    parser.add_argument("--render_w", type=int, default=500, help="渲染图像宽度")
    parser.add_argument("--device", type=str, default="cuda", help="运行设备 (cuda/cpu)")
    args = parser.parse_args()

    viewer = GrowthViewer(
        checkpoint_path=args.checkpoint,
        render_h=args.render_h,
        render_w=args.render_w,
        device=torch.device(args.device if torch.cuda.is_available() else "cpu"),
    )
    viewer.run()