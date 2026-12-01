"""速腾聚创 (RoboSense) 适配器 — 支持 RS-LiDAR-EMX 真机 UDP 实时解析与仿真。

支持两种工作模式：
1. ``mode="udp"``：真实硬件 UDP 接收模式（默认监听 MSOP 端口 6699 / DIFOP 端口 7788，
   自动兼容主机静态 IP ``192.168.1.102``、雷达默认 IP ``192.168.1.200``）。
   - 完整实现 **RS-LiDAR-EMX**（真 192 线数字化激光雷达）官方 812 字节 MSOP 数据包
     （魔数 ``0x55 0xAA 0x5A 0xA5``）及 DIFOP 标定俯仰角包解码，支持单/双回波与自动切帧。
   - 同时兼容传统 RS-16 / RS-32 MSOP 包（魔数 ``0x55 0xAA 0x05 0x0A``）。
2. ``mode="sim"``：本地仿真模式（无硬件或未上电时联调使用）。EMX 型号按真实 192 线、
   140°×20° 视场角前向扫描生成点云；机械式型号使用 360° 旋转扫描仿真。
"""

from __future__ import annotations

import math
import select
import socket
import struct
import threading
import time
from typing import Any

import numpy as np

from ._sim import FrameCallback, FrameSpinner
from .base import LidarAdapter
from .exceptions import UnsupportedConfigError
from .registry import register_adapter
from .types import DeviceInfo, LidarCapability, PointFrame

_DEFAULTS = {
    "host": "192.168.1.200",
    "bind_ip": "0.0.0.0",
    "msop_port": 6699,
    "difop_port": 7788,
    "difop2_port": 7766,
    "frame_rate": 10.0,
    "points_per_frame": 28000,
    "mode": "sim",  # "udp" | "sim"
}

_MODEL_CHANNELS = {
    "RS-LiDAR-EMX": 192,
    "RS-LiDAR-16": 16,
    "RS-Helios-16P": 16,
    "RS-Helios-32": 32,
    "RS-Ruby-128": 128,
    "RS-Bpearl": 32,
}

# ── RoboSense EMX binary protocol constants (aligned with official rs_driver) ─
EMX_MSOP_LEN = 812
EMX_MSOP_LEN_240 = 1004
EMX_MSOP_LENGTHS: dict[int, int] = {
    EMX_MSOP_LEN: 192,      # 32B header + 192 * 4B blocks + 12B tail
    EMX_MSOP_LEN_240: 240,  # 32B header + 240 * 4B blocks + 12B tail
}
EMX_MSOP_MAGIC = b"\x55\xAA\x5A\xA5"
EMX_DIFOP_MAGIC = b"\xA5\xFF\x00\x5A"
EMX_DIFOP2_MAGIC = b"\xA5\xFF\x00\xAE"
EMX_DIFOP_256_LEN = 256
EMX_DIFOP2_1060_LEN = 1060
EMX_DIFOP2_1060_PITCH_OFFSET = 78
EMX_DIFOP_256_TEMP_OFFSET = 168
EMX_PIXELS_PER_COLUMN = 192
EMX_PIXELS_240 = 240
EMX_DISTANCE_RES = 0.005       # meters per unit
EMX_MIN_DIST = 0.2
EMX_MAX_DIST = 300.0
EMX_YAW_SCALE_DEG = 1.0 / 512.0
EMX_PITCH_OFFSET_SCALE_DEG = 1.0 / 32768.0
EMX_TEMP_SCALE = 503.975 / 65536.0
EMX_TEMP_KELVIN_OFFSET = 273.15

# Default EMX vertical pitch angles (degrees) before DIFOP/DIFOP2 arrives:
# 192-channel: (-24160 + i * 210) / 2000.0  ->  -12.08° .. +7.975° (20° VFOV)
_EMX_DEFAULT_PITCH_DEG = np.array(
    [(-24160 + i * 210) / 2000.0 for i in range(EMX_PIXELS_PER_COLUMN)],
    dtype=np.float32,
)
# 240-channel (1004B MSOP): -12.035° .. +8.035° (20.07° VFOV)
_EMX_DEFAULT_PITCH_DEG_240 = np.linspace(
    -12.035, 8.035, EMX_PIXELS_240, dtype=np.float32
)

# Precomputed ring lookup tables & numpy structured dtype for fast real-time decoding
_EMX_BLOCK_DTYPE = np.dtype([("dist", ">u2"), ("intensity", "u1"), ("attr", "u1")])
_EMX_RINGS_SINGLE: dict[int, np.ndarray] = {
    192: np.arange(192, dtype=np.int16),
    240: np.arange(240, dtype=np.int16),
}
_EMX_RINGS_DUAL_EVEN: dict[int, np.ndarray] = {
    192: (np.arange(192, dtype=np.int32) // 2).astype(np.int16),
    240: (np.arange(240, dtype=np.int32) // 2).astype(np.int16),
}
_EMX_RINGS_DUAL_ODD: dict[int, np.ndarray] = {
    192: ((np.arange(192, dtype=np.int32) + 192) // 2).astype(np.int16),
    240: ((np.arange(240, dtype=np.int32) + 240) // 2).astype(np.int16),
}

# Known legacy DIFOP packet lengths -> byte offset of int16_t pitch_angle[192]
_EMX_DIFOP_PITCH_OFFSETS: dict[int, int] = {
    654: 140,  # RSEMXDifop2_1Pkt
    500: 94,   # RSEMXDifop2_2Pkt
    740: 334,  # RSEMXDifop2_3Pkt
    756: 350,  # RSEMXDifop2_4Pkt
}


class EMXPacketDecoder:
    """Vectorized decoder for RoboSense RS-LiDAR-EMX MSOP (812B/1004B) & DIFOP/DIFOP2 packets."""

    def __init__(self) -> None:
        self._pitch_tables: dict[int, np.ndarray] = {
            192: _EMX_DEFAULT_PITCH_DEG.copy(),
            240: _EMX_DEFAULT_PITCH_DEG_240.copy(),
        }
        self.active_channels: int = EMX_PIXELS_PER_COLUMN
        self.pitch_deg: np.ndarray = self._pitch_tables[192]
        self.angles_from_difop: bool = False
        self.temperature_c: float = 0.0
        self.last_pkt_seq: int = -1
        self.return_mode: int = 1
        self.frame_rate_hz: int = 10

        self._acc_pts: list[np.ndarray] = []
        self._acc_ints: list[np.ndarray] = []
        self._acc_rings: list[np.ndarray] = []
        self._frame_id: int = 0

    def decode_difop(self, packet: bytes) -> bool:
        """Decode DIFOP (7788) or DIFOP2 (7766) packet for pitch calibration & telemetry."""
        n = len(packet)

        # 1) EMX DIFOP2 (1060B on port 7766, magic A5 FF 00 AE): 240 calibrated pitch angles
        if (
            n == EMX_DIFOP2_1060_LEN
            and packet[:4] == EMX_DIFOP2_MAGIC
            and EMX_DIFOP2_1060_PITCH_OFFSET + EMX_PIXELS_240 * 2 <= n
        ):
            raw_angles = np.frombuffer(
                packet,
                dtype=">i2",
                count=EMX_PIXELS_240,
                offset=EMX_DIFOP2_1060_PITCH_OFFSET,
            )
            table = raw_angles.astype(np.float32) * 0.005
            self._pitch_tables[240] = table
            self.active_channels = 240
            self.pitch_deg = table
            self.angles_from_difop = True
            return True

        # 2) EMX DIFOP (256B on port 7788, magic A5 FF 00 5A): device telemetry & XADC temp
        if n == EMX_DIFOP_256_LEN and packet[:4] == EMX_DIFOP_MAGIC:
            temp_raw = struct.unpack_from(">H", packet, EMX_DIFOP_256_TEMP_OFFSET)[0]
            temp_c = float(temp_raw) * EMX_TEMP_SCALE - EMX_TEMP_KELVIN_OFFSET
            if -40.0 <= temp_c <= 125.0:
                self.temperature_c = temp_c
            return True

        # 3) Legacy RSEMXDifop2_1..4Pkt (500/654/740/756B): 192 calibrated pitch angles
        offset = _EMX_DIFOP_PITCH_OFFSETS.get(n)
        if offset is None or offset + EMX_PIXELS_PER_COLUMN * 2 > n:
            return False
        raw_angles = np.frombuffer(
            packet,
            dtype=">i2",
            count=EMX_PIXELS_PER_COLUMN,
            offset=offset,
        )
        # Official rs_driver: pitch_mdeg = swap_int16(pitch_angle) * 10 / 2 -> deg = raw * 0.005
        table = raw_angles.astype(np.float32) * 0.005
        self._pitch_tables[192] = table
        self.active_channels = 192
        self.pitch_deg = table
        self.angles_from_difop = True
        return True

    def decode_msop_points(
        self, packet: bytes
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int] | None:
        """Decode one 812-byte (192-ch) or 1004-byte (240-ch) EMX MSOP packet."""
        n_channels = EMX_MSOP_LENGTHS.get(len(packet))
        if n_channels is None or packet[:4] != EMX_MSOP_MAGIC:
            return None

        pkt_seq_raw, pitch_off_raw, return_mode = struct.unpack_from(">HhB", packet, 4)
        frame_rate = packet[21]
        yaw_raw, _pack_mode, surface_id, temp_raw = struct.unpack_from(">hBBH", packet, 24)

        if surface_id >= 2:
            return None

        self.active_channels = n_channels
        pitch_table = self._pitch_tables[n_channels]
        self.pitch_deg = pitch_table

        self.return_mode = int(return_mode)
        if frame_rate > 0:
            self.frame_rate_hz = int(frame_rate)
        if n_channels == 192:
            temp_c = float(temp_raw) * EMX_TEMP_SCALE - EMX_TEMP_KELVIN_OFFSET
            if -40.0 <= temp_c <= 125.0:
                self.temperature_c = temp_c

        pkt_seq0 = (pkt_seq_raw - 1) & 0xFFFF
        is_dual = return_mode == 0

        # Parse N blocks x 4 bytes starting at offset 32: >H distance, B intensity, B attr
        blk_view = np.frombuffer(
            packet,
            dtype=_EMX_BLOCK_DTYPE,
            count=n_channels,
            offset=32,
        )
        dist_raw = blk_view["dist"]
        # 0.2m / 0.005 = 40, 300.0m / 0.005 = 60000
        valid = (dist_raw >= 40) & (dist_raw <= 60000)
        if not np.any(valid):
            return (
                np.empty((0, 3), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.int16),
                pkt_seq0,
            )

        if is_dual:
            ring_all = (
                _EMX_RINGS_DUAL_ODD[n_channels]
                if (pkt_seq0 & 1)
                else _EMX_RINGS_DUAL_EVEN[n_channels]
            )
        else:
            ring_all = _EMX_RINGS_SINGLE[n_channels]

        rings = ring_all[valid]
        pitch_offset_deg = float(pitch_off_raw) * EMX_PITCH_OFFSET_SCALE_DEG
        pitch_rad = np.deg2rad(pitch_table[rings] - pitch_offset_deg)
        yaw_rad = math.radians(float(yaw_raw) * EMX_YAW_SCALE_DEG)

        d = dist_raw[valid].astype(np.float32) * EMX_DISTANCE_RES
        cos_p = np.cos(pitch_rad)
        sin_p = np.sin(pitch_rad)
        cos_y = math.cos(yaw_rad)
        sin_y = math.sin(yaw_rad)

        x = d * cos_p * cos_y
        y = d * cos_p * sin_y
        z = d * sin_p

        pts = np.column_stack((x, y, z)).astype(np.float32)
        ints = blk_view["intensity"][valid].astype(np.float32) * (1.0 / 255.0)
        return pts, ints, rings, pkt_seq0

    def feed_msop(self, packet: bytes, *, model: str = "RS-LiDAR-EMX") -> PointFrame | None:
        """Feed an MSOP packet; returns a completed `PointFrame` on frame boundary."""
        decoded = self.decode_msop_points(packet)
        if decoded is None:
            return None
        pts, ints, rings, pkt_seq0 = decoded

        completed_frame: PointFrame | None = None
        if self.last_pkt_seq >= 0 and pkt_seq0 < self.last_pkt_seq and self._acc_pts:
            completed_frame = self.flush_frame(model=model)

        self.last_pkt_seq = pkt_seq0
        if len(pts) > 0:
            self._acc_pts.append(pts)
            self._acc_ints.append(ints)
            self._acc_rings.append(rings)

        return completed_frame

    def flush_frame(self, *, model: str = "RS-LiDAR-EMX") -> PointFrame | None:
        if not self._acc_pts:
            return None
        pts = np.vstack(self._acc_pts).astype(np.float32)
        ints = np.concatenate(self._acc_ints).astype(np.float32)
        rings = np.concatenate(self._acc_rings).astype(np.int16)
        self._acc_pts.clear()
        self._acc_ints.clear()
        self._acc_rings.clear()
        self._frame_id += 1
        return PointFrame(
            frame_id=self._frame_id,
            timestamp=time.time(),
            points=pts,
            intensities=ints,
            ring_ids=rings,
            vendor="RoboSense",
            model=model,
        )


@register_adapter("robosense")
class RoboSenseAdapter(LidarAdapter):
    vendor = "robosense"
    default_model = "RS-LiDAR-EMX"

    def __init__(self, *, model: str | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._model = model or self.default_model
        mode = str(kwargs.get("mode", _DEFAULTS["mode"])).strip().lower()
        if mode not in ("udp", "sim"):
            raise ValueError(f"mode must be 'udp' or 'sim'; got {mode!r}")
        self._mode: str = mode
        self._host: str = str(kwargs.get("host", _DEFAULTS["host"]))
        self._bind_ip: str = str(kwargs.get("bind_ip", _DEFAULTS["bind_ip"]))
        self._msop_port: int = int(kwargs.get("msop_port", _DEFAULTS["msop_port"]))
        self._difop_port: int = int(kwargs.get("difop_port", _DEFAULTS["difop_port"]))
        self._difop2_port: int = int(kwargs.get("difop2_port", _DEFAULTS["difop2_port"]))
        self._frame_rate: float = float(kwargs.get("frame_rate", _DEFAULTS["frame_rate"]))
        self._points_per_frame: int = max(
            1, int(kwargs.get("points_per_frame", _DEFAULTS["points_per_frame"]))
        )

        self._spinner: FrameSpinner | None = None
        self._udp_stop = threading.Event()
        self._udp_thread: threading.Thread | None = None
        self._decoder = EMXPacketDecoder()
        self._udp_msop_packets: int = 0
        self._udp_difop_packets: int = 0
        self._udp_difop2_packets: int = 0
        self._last_peer_ip: str = ""
        self._last_error: str = ""
        self._rng = np.random.default_rng(hash(("rs", self._model)) & 0xFFFF)

    # ---- 设备描述 ------------------------------------------------------

    def get_device_info(self) -> DeviceInfo:
        is_emx = self._model == "RS-LiDAR-EMX"
        caps = [
            LidarCapability.INTENSITY,
            LidarCapability.RING_ID,
            LidarCapability.DUAL_RETURN,
            LidarCapability.CONFIG_FRAME_RATE,
            LidarCapability.PLAYBACK_PCAP,
        ]
        if is_emx:
            caps.append(LidarCapability.PTP_SYNC)
        return DeviceInfo(
            vendor="RoboSense",
            model=self._model,
            channels=_MODEL_CHANNELS.get(self._model, 192 if is_emx else 32),
            firmware=f"rs_driver/EMX ({self._mode})" if is_emx else f"rs_driver/1.5.x ({self._mode})",
            capabilities=tuple(caps),
            extra={
                "mode": self._mode,
                "host": self._host,
                "bind_ip": self._bind_ip,
                "msop_port": self._msop_port,
                "difop_port": self._difop_port,
                "difop2_port": self._difop2_port,
                "msop_packets": self._udp_msop_packets,
                "difop_packets": self._udp_difop_packets,
                "difop2_packets": self._udp_difop2_packets,
                "active_channels": self._decoder.active_channels,
                "angles_calibrated": self._decoder.angles_from_difop,
                "temperature_c": round(self._decoder.temperature_c, 1),
                "peer_ip": self._last_peer_ip,
                "last_error": self._last_error,
            },
        )

    # ---- 会话管理 ------------------------------------------------------

    def _open(self) -> None:
        info = self.get_device_info()
        self._decoder = EMXPacketDecoder()
        self._udp_msop_packets = 0
        self._udp_difop_packets = 0
        self._udp_difop2_packets = 0
        self._last_peer_ip = ""
        self._last_error = ""
        self._spinner = FrameSpinner(
            vendor=info.vendor,
            model=info.model,
            channels=info.channels,
            points_per_frame=self._points_per_frame,
            frame_rate=self._frame_rate,
            with_intensity=True,
            with_ring=True,
            seed=hash(("rs", self._model)) & 0xFFFF,
        )

    def _close(self) -> None:
        self._stop_udp_thread()
        if self._spinner is not None:
            self._spinner.stop()
            self._spinner = None

    def _start_stream(self, callback: FrameCallback) -> None:
        if self._mode == "udp":
            self._start_udp_thread(callback)
        else:
            assert self._spinner is not None
            if self._model == "RS-LiDAR-EMX":
                self._start_emx_sim_thread(callback)
            else:
                self._spinner.start(callback)

    def _stop_stream(self) -> None:
        self._stop_udp_thread()
        if self._spinner is not None:
            self._spinner.stop()

    # ---- 真机 UDP 实时收包解码 ------------------------------------------

    def _start_udp_thread(self, callback: FrameCallback) -> None:
        if self._udp_thread is not None:
            return
        self._udp_stop.clear()
        self._udp_thread = threading.Thread(
            target=self._udp_loop, args=(callback,), daemon=True
        )
        self._udp_thread.start()

    def _stop_udp_thread(self) -> None:
        self._udp_stop.set()
        if self._udp_thread is not None:
            self._udp_thread.join(timeout=2)
            self._udp_thread = None

    def _udp_loop(self, callback: FrameCallback) -> None:
        msop_sock = None
        difop_sock = None
        difop2_sock = None
        try:
            msop_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            msop_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                msop_sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 * 1024 * 1024)
            except OSError:
                pass
            msop_sock.bind((self._bind_ip, self._msop_port))
            msop_sock.setblocking(False)

            if self._difop_port != self._msop_port:
                difop_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                difop_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                difop_sock.bind((self._bind_ip, self._difop_port))
                difop_sock.setblocking(False)

            if self._difop2_port not in (0, self._msop_port, self._difop_port):
                try:
                    difop2_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                    difop2_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    difop2_sock.bind((self._bind_ip, self._difop2_port))
                    difop2_sock.setblocking(False)
                except OSError:
                    if difop2_sock:
                        difop2_sock.close()
                        difop2_sock = None
        except OSError as exc:
            self._last_error = f"UDP bind failed ({self._msop_port}/{self._difop_port}): {exc}"
            for sock in (msop_sock, difop_sock, difop2_sock):
                if sock:
                    sock.close()
            return

        watch = [s for s in (msop_sock, difop_sock, difop2_sock) if s is not None]
        last_flush = time.monotonic()

        try:
            while not self._udp_stop.is_set():
                readable, _, _ = select.select(watch, [], [], 0.1)
                for sock in readable:
                    # Drain up to 256 queued packets per wakeup to keep up with >11k pkt/s streams
                    for _ in range(256):
                        try:
                            data, addr = sock.recvfrom(65535)
                        except BlockingIOError:
                            break
                        except OSError:
                            break
                        self._last_peer_ip = addr[0]
                        if sock is difop2_sock:
                            if self._decoder.decode_difop(data):
                                self._udp_difop2_packets += 1
                        elif sock is difop_sock:
                            if self._decoder.decode_difop(data):
                                self._udp_difop_packets += 1
                        else:
                            self._udp_msop_packets += 1
                            frame = self._decoder.feed_msop(data, model=self._model)
                            if frame is not None:
                                last_flush = time.monotonic()
                                try:
                                    callback(frame)
                                except Exception:
                                    pass

                # Flush partial frame if packets stopped mid-frame (>0.35s idle)
                now = time.monotonic()
                if now - last_flush > 0.35:
                    partial = self._decoder.flush_frame(model=self._model)
                    if partial is not None:
                        last_flush = now
                        try:
                            callback(partial)
                        except Exception:
                            pass
        finally:
            for sock in (msop_sock, difop_sock, difop2_sock):
                if sock:
                    sock.close()

    # ---- EMX 192 线前向 140°×20° 扇形仿真 -------------------------------

    def _start_emx_sim_thread(self, callback: FrameCallback) -> None:
        if self._udp_thread is not None:
            return
        self._udp_stop.clear()
        self._udp_thread = threading.Thread(
            target=self._emx_sim_loop, args=(callback,), daemon=True
        )
        self._udp_thread.start()

    def _emx_sim_loop(self, callback: FrameCallback) -> None:
        frame_id = 0
        while not self._udp_stop.is_set():
            period = 1.0 / max(self._frame_rate, 0.5)
            n = self._points_per_frame
            # EMX: 140° horizontal FOV (-70°..+70°), 192 beams (-12.08°..+7.98°)
            rings = self._rng.integers(0, EMX_PIXELS_PER_COLUMN, size=n, dtype=np.int16)
            pitch_rad = np.deg2rad(_EMX_DEFAULT_PITCH_DEG[rings])
            yaw_rad = np.deg2rad(self._rng.uniform(-70.0, 70.0, size=n).astype(np.float32))
            # Simulate road plane + forward objects within 1..80m
            dist = self._rng.uniform(1.5, 65.0, size=n).astype(np.float32)
            # Snap lower beams closer to ground plane (z ≈ -1.6m) for realistic automotive view
            ground_mask = pitch_rad < -0.04
            if np.any(ground_mask):
                ground_d = np.clip(-1.6 / np.sin(pitch_rad[ground_mask]), 2.0, 80.0)
                dist[ground_mask] = ground_d + self._rng.normal(0.0, 0.03, size=int(ground_mask.sum())).astype(np.float32)

            cos_p = np.cos(pitch_rad)
            x = dist * cos_p * np.cos(yaw_rad)
            y = dist * cos_p * np.sin(yaw_rad)
            z = dist * np.sin(pitch_rad)
            pts = np.column_stack((x, y, z)).astype(np.float32)
            ints = np.clip(1.0 - dist / 85.0 + self._rng.normal(0.0, 0.08, size=n), 0.05, 1.0).astype(np.float32)

            frame_id += 1
            frame = PointFrame(
                frame_id=frame_id,
                timestamp=time.time(),
                points=pts,
                intensities=ints,
                ring_ids=rings,
                vendor="RoboSense",
                model=self._model,
            )
            try:
                callback(frame)
            except Exception:
                pass
            self._udp_stop.wait(period)

    # ---- 配置 ----------------------------------------------------------

    _ALLOWED_KEYS = {"frame_rate", "msop_port", "difop_port", "difop2_port", "mode", "bind_ip"}

    def set_config(self, **kwargs: Any) -> dict[str, Any]:
        unknown = set(kwargs) - self._ALLOWED_KEYS
        if unknown:
            raise UnsupportedConfigError(
                f"RoboSense unsupported config: {sorted(unknown)}"
            )
        applied: dict[str, Any] = {}
        if "frame_rate" in kwargs:
            self._frame_rate = max(1.0, min(20.0, float(kwargs["frame_rate"])))
            if self._spinner is not None:
                self._spinner.frame_rate = self._frame_rate
            applied["frame_rate"] = self._frame_rate
        if "msop_port" in kwargs:
            port = int(kwargs["msop_port"])
            if not (1 <= port <= 65535):
                raise ValueError(f"msop_port must be in 1..65535; got {port}")
            self._msop_port = port
            applied["msop_port"] = self._msop_port
        if "difop_port" in kwargs:
            port = int(kwargs["difop_port"])
            if not (1 <= port <= 65535):
                raise ValueError(f"difop_port must be in 1..65535; got {port}")
            self._difop_port = port
            applied["difop_port"] = self._difop_port
        if "difop2_port" in kwargs:
            port = int(kwargs["difop2_port"])
            if not (0 <= port <= 65535):
                raise ValueError(f"difop2_port must be in 0..65535; got {port}")
            self._difop2_port = port
            applied["difop2_port"] = self._difop2_port
        if "bind_ip" in kwargs:
            self._bind_ip = str(kwargs["bind_ip"]).strip() or "0.0.0.0"
            applied["bind_ip"] = self._bind_ip
        if "mode" in kwargs:
            new_mode = str(kwargs["mode"]).strip().lower()
            if new_mode not in ("udp", "sim"):
                raise ValueError("mode must be 'udp' or 'sim'")
            if new_mode != self._mode:
                was_streaming = self.is_streaming()
                cb = self._callback
                if was_streaming:
                    self._stop_stream()
                self._mode = new_mode
                if was_streaming and cb is not None:
                    self._start_stream(cb)
            applied["mode"] = self._mode
        return applied
