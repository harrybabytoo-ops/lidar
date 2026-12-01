"""Apple iPhone Pro / iPad Pro LiDAR (ARKit dToF) 适配器。

支持两种工作模式：
1. ``mode="live"``：真机推流模式。接收 iPhone Pro 通过 Wi-Fi 推送的：
   - 3D 点云（XYZ + 可选 RGB + 可选置信度）
   - ARKit 原始深度图（256x192 float32 Depth Map + 相机内参 + 置信度图 + 可选 RGB/位姿），
     后端自动反投影为 3D 点云并转换到统一坐标系。
2. ``mode="sim"``：本地仿真模式。按 iPhone Pro dToF LiDAR 物理特性（0.3–5.0m 量程、
   ~60°×45° 视场角、带房间墙面与桌面物体的彩色深度点云）生成实时帧，便于无真机联调。
"""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np

from .base import FrameCallback, LidarAdapter
from .exceptions import NotConnectedError, UnsupportedConfigError
from .registry import register_adapter
from .types import DeviceInfo, LidarCapability, PointFrame

_DEFAULTS = {
    "mode": "live",           # "live" | "sim"
    "frame_rate": 15.0,
    "min_depth": 0.1,         # meters
    "max_depth": 5.0,         # iPhone Pro LiDAR effective range ~5m
    "min_confidence": 1,      # ARKit confidence: 0=low, 1=medium, 2=high
    "points_per_frame": 16000,
}

_IPHONE_MODELS = {
    "iPhone 18 Pro Max": 320,
    "iPhone 18 Pro": 320,
    "iPhone 17 Pro Max": 256,
    "iPhone 17 Pro": 256,
    "iPhone 16 Pro": 256,
    "iPhone 15 Pro": 256,
    "iPhone 14 Pro": 256,
    "iPhone 13 Pro": 256,
    "iPhone 12 Pro": 256,
    "iPad Pro": 256,
}


def _normalize_rgb(colors: np.ndarray) -> np.ndarray:
    arr = np.asarray(colors, dtype=np.float32)
    if arr.size == 0:
        return arr.reshape(0, 3)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    max_val = float(arr.max())
    if max_val > 255.0:
        arr = arr / 65535.0
    elif max_val > 1.0:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def unproject_arkit_depth(
    depth_map: np.ndarray,
    intrinsics: Any,
    *,
    confidence_map: np.ndarray | None = None,
    rgb_image: np.ndarray | None = None,
    pose: np.ndarray | None = None,
    min_depth: float = 0.1,
    max_depth: float = 5.0,
    min_confidence: int = 0,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """将 ARKit sceneDepth 深度图反投影为 3D 点云。

    Parameters
    ----------
    depth_map:
        (H, W) float32 深度图，单位为米。
    intrinsics:
        支持 ``[fx, fy, cx, cy]`` 四元组或 3x3 相机内参矩阵（兼容行主序与 ARKit simd_float3x3 列主序）。
    confidence_map:
        可选 (H, W) 置信度图（ARKit: 0=low, 1=medium, 2=high），映射为归一化强度 [0, 1]。
    rgb_image:
        可选 (H, W, 3) RGB 图像（0-255 或 0-1）。
    pose:
        可选 (4, 4) 相机到世界坐标的齐次变换矩阵。
    """
    depth = np.asarray(depth_map, dtype=np.float32)
    if depth.ndim != 2 or depth.size == 0:
        raise ValueError(f"depth_map must be 2D (H, W); got shape {depth.shape}")

    stride = max(1, int(stride))
    h, w = depth.shape

    fx, fy, cx, cy = _parse_intrinsics(intrinsics, width=w, height=h)
    if fx <= 0 or fy <= 0:
        raise ValueError("Camera focal lengths fx, fy must be positive.")

    ys = np.arange(0, h, stride, dtype=np.float32)
    xs = np.arange(0, w, stride, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys)

    z = depth[::stride, ::stride]
    valid = np.isfinite(z) & (z >= float(min_depth)) & (z <= float(max_depth))

    conf_sub = None
    if confidence_map is not None:
        conf = np.asarray(confidence_map)
        if conf.shape != (h, w):
            raise ValueError(f"confidence_map shape {conf.shape} does not match depth {(h, w)}")
        conf_sub = conf[::stride, ::stride]
        valid &= conf_sub >= int(min_confidence)

    if not np.any(valid):
        raise ValueError("No valid depth pixels remain after depth/confidence filtering.")

    z_valid = z[valid]
    u_valid = grid_x[valid]
    v_valid = grid_y[valid]

    # Pinhole camera model (ARKit camera space: +X right, +Y up, -Z forward -> map to right-handed +Z up)
    cam_x = (u_valid - cx) * z_valid / fx
    cam_y = -(v_valid - cy) * z_valid / fy
    cam_z = -z_valid

    pts_cam = np.column_stack([cam_x, cam_y, cam_z]).astype(np.float32)

    if pose is not None:
        pose_mat = np.asarray(pose, dtype=np.float32)
        if pose_mat.shape != (4, 4):
            raise ValueError(f"pose must be 4x4 matrix; got {pose_mat.shape}")
        ones = np.ones((pts_cam.shape[0], 1), dtype=np.float32)
        pts_world = (np.hstack([pts_cam, ones]) @ pose_mat.T)[:, :3]
        points = pts_world.astype(np.float32)
    else:
        # Map camera frame (+X right, +Y up, -Z forward) to standard LiDAR display frame
        # (X forward, Y left, Z up) so depth points appear upright in viewer
        points = np.column_stack([-cam_z, -cam_x, cam_y]).astype(np.float32)

    colors = None
    if rgb_image is not None:
        rgb = np.asarray(rgb_image, dtype=np.float32)
        if rgb.shape[:2] != (h, w) or rgb.ndim != 3 or rgb.shape[2] < 3:
            raise ValueError(f"rgb_image must have shape {(h, w, 3)}; got {rgb.shape}")
        colors = _normalize_rgb(rgb[::stride, ::stride, :3][valid])

    intensities = None
    if conf_sub is not None:
        raw_conf = conf_sub[valid].astype(np.float32)
        intensities = np.clip(raw_conf / 2.0, 0.0, 1.0).astype(np.float32)

    return points, colors, intensities


def _parse_intrinsics(intrinsics: Any, *, width: int, height: int) -> tuple[float, float, float, float]:
    if intrinsics is None:
        # Reasonable default for iPhone Pro wide camera (~63° HFOV)
        fx = fy = float(width) * 0.82
        return fx, fy, width / 2.0, height / 2.0

    arr = np.asarray(intrinsics, dtype=np.float32)
    if arr.shape == (4,):
        return float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3])
    if arr.shape == (9,):
        arr = arr.reshape(3, 3)
    if arr.shape == (3, 3):
        # Standard row-major: [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
        # ARKit column-major flattened as rows: [[fx, 0, 0], [0, fy, 0], [cx, cy, 1]]
        fx = float(arr[0, 0])
        fy = float(arr[1, 1])
        if abs(float(arr[0, 2])) > 1e-3 or abs(float(arr[1, 2])) > 1e-3:
            cx, cy = float(arr[0, 2]), float(arr[1, 2])
        else:
            cx, cy = float(arr[2, 0]), float(arr[2, 1])
        return fx, fy, cx, cy
    raise ValueError("intrinsics must be [fx, fy, cx, cy] or a 3x3 matrix.")


@register_adapter("apple_iphone")
class AppleIPhoneLidarAdapter(LidarAdapter):
    vendor = "apple_iphone"
    default_model = "iPhone 18 Pro"

    def __init__(self, *, model: str | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._model = model or self.default_model
        mode = str(kwargs.get("mode", _DEFAULTS["mode"])).strip().lower()
        if mode not in ("live", "sim"):
            raise ValueError(f"mode must be 'live' or 'sim'; got {mode!r}")
        self._mode: str = mode
        self._frame_rate: float = max(1.0, min(60.0, float(kwargs.get("frame_rate", _DEFAULTS["frame_rate"]))))
        self._min_depth: float = float(kwargs.get("min_depth", _DEFAULTS["min_depth"]))
        self._max_depth: float = float(kwargs.get("max_depth", _DEFAULTS["max_depth"]))
        self._min_confidence: int = int(kwargs.get("min_confidence", _DEFAULTS["min_confidence"]))
        self._points_per_frame: int = max(
            100, int(kwargs.get("points_per_frame", _DEFAULTS["points_per_frame"]))
        )

        self._lock = threading.Lock()
        self._frame_id = 0
        self._last_push_time: float | None = None
        self._sim_stop = threading.Event()
        self._sim_thread: threading.Thread | None = None
        self._rng = np.random.default_rng(2026)

    def get_device_info(self) -> DeviceInfo:
        return DeviceInfo(
            vendor="Apple",
            model=self._model,
            channels=_IPHONE_MODELS.get(self._model, 256),
            firmware=f"ARKit-LiDAR/dToF ({self._mode})",
            capabilities=(
                LidarCapability.RGB_COLOR,
                LidarCapability.CONFIDENCE,
                LidarCapability.DEPTH_MAP,
                LidarCapability.INTENSITY,
                LidarCapability.CONFIG_FRAME_RATE,
            ),
            extra={
                "mode": self._mode,
                "min_depth": self._min_depth,
                "max_depth": self._max_depth,
                "min_confidence": self._min_confidence,
                "last_push_time": self._last_push_time,
            },
        )

    # ---- 会话管理 ------------------------------------------------------

    def _open(self) -> None:
        with self._lock:
            self._frame_id = 0
            self._last_push_time = None

    def _close(self) -> None:
        self._stop_sim_thread()

    def _start_stream(self, callback: FrameCallback) -> None:
        if self._mode == "sim":
            self._start_sim_thread(callback)

    def _stop_stream(self) -> None:
        self._stop_sim_thread()

    # ---- 真机数据注入接口 -----------------------------------------------

    def push_points(
        self,
        points: np.ndarray,
        *,
        colors: np.ndarray | None = None,
        confidences: np.ndarray | None = None,
        timestamp: float | None = None,
        min_confidence: int | None = None,
        device_model: str | None = None,
    ) -> PointFrame:
        """从 iPhone Pro 真机直接注入一帧 3D 点云并推送给当前流回调。"""
        if not self.is_connected():
            raise NotConnectedError("apple_iphone: connect() first")

        pts = np.asarray(points, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
            raise ValueError("points must be non-empty (N, 3) array.")

        mask = np.all(np.isfinite(pts), axis=1)
        col_arr = None
        if colors is not None:
            col_arr = _normalize_rgb(np.asarray(colors, dtype=np.float32))
            if col_arr.shape != pts.shape:
                raise ValueError("colors shape must match points shape.")

        int_arr = None
        if confidences is not None:
            conf_raw = np.asarray(confidences, dtype=np.float32)
            if conf_raw.shape != (len(pts),):
                raise ValueError("confidences length must match point count.")
            conf_thr = self._min_confidence if min_confidence is None else int(min_confidence)
            mask &= np.isfinite(conf_raw) & (conf_raw >= conf_thr)
            max_c = float(conf_raw.max()) if conf_raw.size else 2.0
            scale = 2.0 if max_c <= 2.0 else max_c
            int_arr = np.clip(conf_raw / max(scale, 1e-6), 0.0, 1.0).astype(np.float32)

        pts = pts[mask]
        if len(pts) == 0:
            raise ValueError("No valid points remain after filtering.")
        if col_arr is not None:
            col_arr = col_arr[mask]
        if int_arr is not None:
            int_arr = int_arr[mask]

        if device_model:
            self._model = str(device_model).strip() or self._model

        return self._emit_frame(
            points=pts,
            colors=col_arr,
            intensities=int_arr,
            timestamp=timestamp,
        )

    def push_depth_frame(
        self,
        depth_map: np.ndarray,
        intrinsics: Any = None,
        *,
        confidence_map: np.ndarray | None = None,
        rgb_image: np.ndarray | None = None,
        pose: np.ndarray | None = None,
        timestamp: float | None = None,
        min_depth: float | None = None,
        max_depth: float | None = None,
        min_confidence: int | None = None,
        stride: int = 1,
        device_model: str | None = None,
    ) -> PointFrame:
        """从 iPhone Pro ARKit 注入原始深度图，自动反投影为 3D 点云帧。"""
        if not self.is_connected():
            raise NotConnectedError("apple_iphone: connect() first")

        pts, cols, ints = unproject_arkit_depth(
            depth_map,
            intrinsics,
            confidence_map=confidence_map,
            rgb_image=rgb_image,
            pose=pose,
            min_depth=self._min_depth if min_depth is None else float(min_depth),
            max_depth=self._max_depth if max_depth is None else float(max_depth),
            min_confidence=self._min_confidence if min_confidence is None else int(min_confidence),
            stride=stride,
        )
        if device_model:
            self._model = str(device_model).strip() or self._model
        return self._emit_frame(
            points=pts,
            colors=cols,
            intensities=ints,
            timestamp=timestamp,
        )

    def _emit_frame(
        self,
        *,
        points: np.ndarray,
        colors: np.ndarray | None,
        intensities: np.ndarray | None,
        timestamp: float | None,
    ) -> PointFrame:
        now = time.time()
        with self._lock:
            self._frame_id += 1
            fid = self._frame_id
            self._last_push_time = now
            cb = self._callback

        frame = PointFrame(
            frame_id=fid,
            timestamp=float(timestamp) if timestamp is not None else now,
            points=points,
            intensities=intensities,
            colors=colors,
            vendor="Apple",
            model=self._model,
        )
        if cb is not None and self.is_streaming():
            try:
                cb(frame)
            except Exception:
                pass
        return frame

    # ---- 配置 ----------------------------------------------------------

    _ALLOWED_KEYS = {"mode", "frame_rate", "min_depth", "max_depth", "min_confidence"}

    def set_config(self, **kwargs: Any) -> dict[str, Any]:
        unknown = set(kwargs) - self._ALLOWED_KEYS
        if unknown:
            raise UnsupportedConfigError(
                f"Apple iPhone LiDAR unsupported config: {sorted(unknown)}"
            )
        applied: dict[str, Any] = {}
        if "frame_rate" in kwargs:
            self._frame_rate = max(1.0, min(60.0, float(kwargs["frame_rate"])))
            applied["frame_rate"] = self._frame_rate
        if "min_depth" in kwargs:
            val = float(kwargs["min_depth"])
            if val < 0.0 or val >= self._max_depth:
                raise ValueError("min_depth must be >= 0 and < max_depth")
            self._min_depth = val
            applied["min_depth"] = self._min_depth
        if "max_depth" in kwargs:
            val = float(kwargs["max_depth"])
            if val <= self._min_depth or val > 20.0:
                raise ValueError("max_depth must be > min_depth and <= 20.0")
            self._max_depth = val
            applied["max_depth"] = self._max_depth
        if "min_confidence" in kwargs:
            val = int(kwargs["min_confidence"])
            if val not in (0, 1, 2):
                raise ValueError("min_confidence must be 0, 1, or 2")
            self._min_confidence = val
            applied["min_confidence"] = self._min_confidence
        if "mode" in kwargs:
            new_mode = str(kwargs["mode"]).strip().lower()
            if new_mode not in ("live", "sim"):
                raise ValueError("mode must be 'live' or 'sim'")
            if new_mode != self._mode:
                self._mode = new_mode
                if self.is_streaming() and self._callback is not None:
                    if new_mode == "sim":
                        self._start_sim_thread(self._callback)
                    else:
                        self._stop_sim_thread()
            applied["mode"] = self._mode
        return applied

    # ---- 本地仿真室内 RGB-D 扫描（无真机测试用） -------------------------

    def _start_sim_thread(self, callback: FrameCallback) -> None:
        if self._sim_thread is not None:
            return
        self._sim_stop.clear()
        self._sim_thread = threading.Thread(
            target=self._sim_loop, args=(callback,), daemon=True
        )
        self._sim_thread.start()

    def _stop_sim_thread(self) -> None:
        self._sim_stop.set()
        if self._sim_thread is not None:
            self._sim_thread.join(timeout=2)
            self._sim_thread = None

    def _generate_sim_frame(self) -> PointFrame:
        """Simulate an iPhone Pro dToF indoor frustum scan (floor + wall + desk object)."""
        n = self._points_per_frame
        t = time.time()
        # Slight handheld camera sway
        yaw = 0.25 * np.sin(t * 0.6)

        n_wall = n // 2
        n_floor = n // 3
        n_obj = n - n_wall - n_floor

        # Back wall at x ≈ 3.2m
        wy = self._rng.uniform(-1.8, 1.8, size=n_wall).astype(np.float32)
        wz = self._rng.uniform(-0.8, 1.4, size=n_wall).astype(np.float32)
        wx = (3.2 + self._rng.normal(0.0, 0.015, size=n_wall)).astype(np.float32)
        wc = np.tile(np.array([0.78, 0.82, 0.88], dtype=np.float32), (n_wall, 1))

        # Floor at z ≈ -0.8m
        fx = self._rng.uniform(0.6, 3.2, size=n_floor).astype(np.float32)
        fy = self._rng.uniform(-1.8, 1.8, size=n_floor).astype(np.float32)
        fz = (-0.8 + self._rng.normal(0.0, 0.012, size=n_floor)).astype(np.float32)
        fc = np.tile(np.array([0.46, 0.36, 0.28], dtype=np.float32), (n_floor, 1))

        # Tabletop / box object in foreground (x ~ 1.6..2.2)
        ox = self._rng.uniform(1.5, 2.2, size=n_obj).astype(np.float32)
        oy = self._rng.uniform(-0.5, 0.5, size=n_obj).astype(np.float32)
        oz = (-0.2 + 0.35 * np.sin(ox * 4.0) * np.cos(oy * 4.0) + self._rng.normal(0.0, 0.01, size=n_obj)).astype(np.float32)
        oc = np.tile(np.array([0.22, 0.68, 0.92], dtype=np.float32), (n_obj, 1))

        pts = np.vstack([
            np.column_stack([wx, wy, wz]),
            np.column_stack([fx, fy, fz]),
            np.column_stack([ox, oy, oz]),
        ]).astype(np.float32)
        cols = np.vstack([wc, fc, oc]).astype(np.float32)

        # Apply subtle handheld yaw rotation
        c_y, s_y = float(np.cos(yaw)), float(np.sin(yaw))
        rx = pts[:, 0] * c_y - pts[:, 1] * s_y
        ry = pts[:, 0] * s_y + pts[:, 1] * c_y
        pts[:, 0], pts[:, 1] = rx, ry

        # Confidence higher at closer range (<3.5m)
        dist = np.linalg.norm(pts, axis=1)
        conf = np.where(dist < 2.8, 1.0, np.where(dist < 4.0, 0.65, 0.35)).astype(np.float32)

        with self._lock:
            self._frame_id += 1
            fid = self._frame_id
            self._last_push_time = t

        return PointFrame(
            frame_id=fid,
            timestamp=t,
            points=pts,
            colors=cols,
            intensities=conf,
            vendor="Apple",
            model=self._model,
        )

    def _sim_loop(self, callback: FrameCallback) -> None:
        while not self._sim_stop.is_set():
            period = 1.0 / max(self._frame_rate, 0.5)
            frame = self._generate_sim_frame()
            try:
                callback(frame)
            except Exception:
                pass
            self._sim_stop.wait(period)
