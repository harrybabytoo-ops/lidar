from __future__ import annotations

import argparse
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    import open3d as o3d
except ImportError:  # pragma: no cover - optional dependency during tests
    o3d = None

try:
    import laspy
except ImportError:  # pragma: no cover - optional dependency
    laspy = None

OPEN3D_EXTENSIONS = {
    ".pcd",
    ".ply",
}
TEXT_EXTENSIONS = {
    ".asc",
    ".csv",
    ".pts",
    ".txt",
    ".xyz",
    ".xyzn",
    ".xyzrgb",
}
LAS_EXTENSIONS = {".las", ".laz"}
PCAP_EXTENSIONS = {".pcap"}
SUPPORTED_EXTENSIONS = OPEN3D_EXTENSIONS | TEXT_EXTENSIONS | LAS_EXTENSIONS | PCAP_EXTENSIONS
DEFAULT_PREVIEW_POINTS = 50000

# ── PCAP / LiDAR manufacturer constants ──────────────────────────────────────

# Hesai UDP ports: 2368/2369 = Pandar series, 9870/9871 = AT128/OT128
_HESAI_PANDAR_PORTS = {2368, 2369}
_HESAI_AT_PORTS = {9870, 9871}
# Robosense MSOP ports: 6699 (RS-16/32/Ruby/Helios/EMX), 25100 (RS-M1)
_RS_MSOP_PORTS = {6699, 25100}
_RS_MSOP_MAGIC = bytes([0x55, 0xAA, 0x05, 0x0A])
_RS_EMX_MAGIC = bytes([0x55, 0xAA, 0x5A, 0xA5])

# Block start marker used by both Hesai Pandar and Robosense (bytes 0xFF 0xEE)
_BLOCK_FLAG = 0xEEFF  # struct.unpack("<H", b'\xff\xee') == (0xEEFF,)

# Hesai Pandar elevation angles (degrees) keyed by laser count
_HESAI_ELEV: dict[int, list[float]] = {
    40: [
        -15.0, -11.0, -8.0, -5.0, -3.0, -2.0, -1.67, -1.33,
        -1.0, -0.67, -0.33, 0.0, 0.33, 0.67, 1.0, 1.33,
        1.67, 2.0, 2.33, 2.67, 3.0, 3.33, 3.67, 4.0,
        4.33, 4.67, 5.33, 6.0, 7.0, 8.33, 10.0, 12.0,
        14.67, 17.33, 21.33, 25.33, 29.33, 33.33, 37.33, 45.0,
    ],
    32: [
        -16.0, -15.33, -13.33, -11.33, -9.33, -7.33, -5.67, -5.0,
        -4.0, -3.33, -2.33, -1.67, -1.0, -0.33, 0.33, 1.0,
        1.67, 2.33, 3.0, 4.0, 5.0, 6.67, 8.0, 10.0,
        12.0, 14.67, 17.33, 21.33, 25.33, 29.33, 33.33, 37.33,
    ],
    64: [
        -25.0, -16.0, -12.33, -10.67, -9.0, -7.67, -6.33, -5.33,
        -4.67, -4.0, -3.33, -3.0, -2.67, -2.33, -2.0, -1.67,
        -1.33, -1.0, -0.67, -0.33, 0.0, 0.33, 0.67, 1.0,
        1.33, 1.67, 2.0, 2.33, 2.67, 3.0, 3.33, 4.0,
        4.67, 5.33, 6.33, 7.67, 9.0, 11.33, 14.0, 17.33,
        21.33, 25.0, 29.33, 33.33, 37.33, 45.0,
        -8.0, -6.0, -5.0, -3.0, -2.0, -1.0, 0.0, 1.0,
        2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0,
        10.0, 11.0,
    ],
}

# Robosense RS-LiDAR-16 elevation angles (degrees)
_RS16_ELEV: list[float] = [
    -15.0, 1.0, -13.0, 3.0, -11.0, 5.0, -9.0, 7.0,
    -7.0, 9.0, -5.0, 11.0, -3.0, 13.0, -1.0, 15.0,
]
# Robosense RS-LiDAR-32 elevation angles (degrees)
_RS32_ELEV: list[float] = [
    -25.0, -1.0, -1.667, -15.639, -11.31, 0.0, -0.667, -8.843,
    -7.254, 0.333, -0.333, -6.148, -5.333, 1.333, 0.667, -4.0,
    -4.667, 1.667, 1.0, -3.667, -3.333, 3.333, 2.333, -2.667,
    -3.0, 7.0, 4.667, -2.333, -2.0, 15.0, 10.333, -1.333,
]

# Maximum PCAP frames to decode (prevents OOM on large captures)
_MAX_PCAP_FRAMES = 200


@dataclass
class PointCloudData:
    points: np.ndarray
    colors: np.ndarray | None
    source_path: str
    source_format: str
    intensities: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=np.float32)
        if self.points.ndim != 2 or self.points.shape[1] != 3 or len(self.points) == 0:
            raise ValueError("Point cloud must contain at least one XYZ point.")
        finite_mask = np.all(np.isfinite(self.points), axis=1)
        if not np.all(finite_mask):
            self.points = self.points[finite_mask]
            if len(self.points) == 0:
                raise ValueError("Point cloud contains no valid finite XYZ points.")
        if self.colors is not None:
            colors = np.asarray(self.colors, dtype=np.float32)
            if not np.all(finite_mask):
                colors = colors[finite_mask]
            if colors.shape != self.points.shape:
                raise ValueError("Color array must match point array shape.")
            colors = np.nan_to_num(colors, nan=0.0, posinf=0.0, neginf=0.0)
            self.colors = _normalize_colors(colors)
        if self.intensities is not None:
            intensities = np.asarray(self.intensities, dtype=np.float32)
            if not np.all(finite_mask):
                intensities = intensities[finite_mask]
            if intensities.shape != (len(self.points),):
                raise ValueError("Intensity array must match point count.")
            self.intensities = np.nan_to_num(intensities, nan=0.0, posinf=1.0, neginf=0.0)

    @property
    def point_count(self) -> int:
        return int(len(self.points))

    def sampled(self, max_points: int = DEFAULT_PREVIEW_POINTS) -> "PointCloudData":
        if max_points <= 0 or self.point_count <= max_points:
            return self
        indices = np.linspace(0, self.point_count - 1, num=max_points, dtype=np.int32)
        colors = self.colors[indices] if self.colors is not None else None
        intensities = self.intensities[indices] if self.intensities is not None else None
        return PointCloudData(
            points=self.points[indices],
            colors=colors,
            source_path=self.source_path,
            source_format=self.source_format,
            intensities=intensities,
        )

    def to_preview_payload(self, max_points: int = DEFAULT_PREVIEW_POINTS) -> dict:
        sampled = self.sampled(max_points=max_points)
        bounds_min = self.points.min(axis=0)
        bounds_max = self.points.max(axis=0)
        center = ((bounds_min + bounds_max) / 2.0).tolist()
        extent = (bounds_max - bounds_min).tolist()

        return {
            "format": self.source_format,
            "point_count": self.point_count,
            "preview_count": sampled.point_count,
            "has_color": sampled.colors is not None,
            "has_intensity": sampled.intensities is not None,
            "bounds": {
                "min": bounds_min.round(4).tolist(),
                "max": bounds_max.round(4).tolist(),
                "center": [round(value, 4) for value in center],
                "extent": [round(value, 4) for value in extent],
            },
            "points": sampled.points.round(5).tolist(),
            "colors": sampled.colors.round(4).tolist() if sampled.colors is not None else None,
            "intensities": sampled.intensities.round(4).tolist() if sampled.intensities is not None else None,
        }


def supported_extensions() -> list[str]:
    return sorted(SUPPORTED_EXTENSIONS)


def load_point_cloud(file_path: str) -> PointCloudData:
    path = Path(file_path)
    extension = path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(supported_extensions())
        raise ValueError(f"Unsupported file type '{extension or 'unknown'}'. Supported: {supported}")

    if extension in PCAP_EXTENSIONS:
        return _load_pcap_cloud(path)

    if extension in LAS_EXTENSIONS:
        return _load_las_cloud(path)

    if extension in OPEN3D_EXTENSIONS:
        if o3d is None and extension in {".pcd", ".ply"}:
            raise ValueError(f"Reading {extension} files requires the 'open3d' package to be installed.")
        point_cloud = _load_with_open3d(path)
        if point_cloud is not None:
            return point_cloud

    if extension in TEXT_EXTENSIONS:
        return _load_text_cloud(path)

    raise ValueError(f"Unable to load point cloud from {file_path}")


def load_and_view(file_path: str) -> None:
    if o3d is None:
        raise ValueError("Open3D is required for desktop visualization.")
    cloud = load_point_cloud(file_path)
    geometry = o3d.geometry.PointCloud()
    geometry.points = o3d.utility.Vector3dVector(cloud.points)
    if cloud.colors is not None:
        geometry.colors = o3d.utility.Vector3dVector(cloud.colors)
    o3d.visualization.draw_geometries([geometry], window_name=f"LiDAR Viewer - {Path(file_path).name}")


def _load_with_open3d(path: Path) -> PointCloudData | None:
    if o3d is None:
        return None
    try:
        point_cloud = o3d.io.read_point_cloud(str(path))
    except Exception:
        return None

    if point_cloud.is_empty():
        return None

    points = np.asarray(point_cloud.points)
    colors = np.asarray(point_cloud.colors) if point_cloud.has_colors() else None
    return PointCloudData(points=points, colors=colors, source_path=str(path), source_format=path.suffix.lower())


def _load_las_cloud(path: Path) -> PointCloudData:
    if laspy is None:
        raise ValueError("LAS/LAZ support requires the 'laspy' package to be installed.")

    las = laspy.read(str(path))
    points = np.column_stack((las.x, las.y, las.z)).astype(np.float32)
    colors = None
    intensities = None

    if all(hasattr(las, channel) for channel in ("red", "green", "blue")):
        colors = np.column_stack((las.red, las.green, las.blue)).astype(np.float32)

    if hasattr(las, "intensity"):
        raw = np.asarray(las.intensity, dtype=np.float32)
        max_val = raw.max()
        intensities = raw / max_val if max_val > 0 else raw

    return PointCloudData(points=points, colors=colors, source_path=str(path), source_format=path.suffix.lower(), intensities=intensities)


def _load_text_cloud(path: Path) -> PointCloudData:
    points: list[list[float]] = []
    colors: list[list[float] | None] = []
    intensities: list[float | None] = []

    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw_line in handle:
            stripped = raw_line.strip()
            if not stripped or stripped.startswith(("#", "//")):
                continue

            parts = [part for part in re.split(r"[\s,;]+", stripped) if part]
            if len(parts) == 1:
                # Common .pts header: first line stores point count.
                try:
                    int(parts[0])
                    continue
                except ValueError:
                    pass

            try:
                row = [float(value) for value in parts]
            except ValueError:
                continue

            if len(row) >= 3:
                points.append(row[:3])
                colors.append(_extract_row_color(row))
                intensities.append(_extract_row_intensity(row))

    if not points:
        raise ValueError("No valid XYZ rows were found in the uploaded file.")

    point_data = np.asarray(points, dtype=np.float32)
    color_data = None
    if colors and all(color is not None for color in colors):
        color_data = np.asarray(colors, dtype=np.float32)

    intensity_data = None
    if intensities and all(val is not None for val in intensities):
        raw_int = np.asarray(intensities, dtype=np.float32)
        finite_int = raw_int[np.isfinite(raw_int)]
        if finite_int.size > 0:
            min_i = float(finite_int.min())
            max_i = float(finite_int.max())
            if max_i > 1.0 or min_i < 0.0:
                span = max_i - min_i
                intensity_data = (raw_int - min_i) / span if span > 0 else np.zeros_like(raw_int)
            else:
                intensity_data = raw_int

    return PointCloudData(
        points=point_data,
        colors=color_data,
        source_path=str(path),
        source_format=path.suffix.lower(),
        intensities=intensity_data,
    )


def _extract_row_intensity(row: list[float]) -> float | None:
    # 4 columns: x y z intensity
    # 7+ columns (e.g. .pts): x y z intensity r g b
    if len(row) == 4 or len(row) >= 7:
        val = row[3]
        if math.isfinite(val):
            return val
    return None


def export_point_cloud_bytes(
    points: np.ndarray,
    *,
    fmt: str = "ply",
    colors: np.ndarray | None = None,
    intensities: np.ndarray | None = None,
) -> bytes:
    """Serialize point cloud arrays to ASCII PLY or XYZ bytes."""
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        raise ValueError("Cannot export empty point cloud.")

    fmt_clean = fmt.strip().lower().lstrip(".")
    has_color = colors is not None and len(colors) == len(pts)
    has_intensity = intensities is not None and len(intensities) == len(pts)

    rgb_u8 = None
    if has_color:
        norm_c = _normalize_colors(np.asarray(colors, dtype=np.float32))
        rgb_u8 = np.clip(np.round(norm_c * 255.0), 0, 255).astype(np.uint8)

    ints = np.asarray(intensities, dtype=np.float32) if has_intensity else None

    if fmt_clean == "xyz":
        lines: list[str] = []
        for i in range(len(pts)):
            x, y, z = pts[i]
            if rgb_u8 is not None and ints is not None:
                r, g, b = rgb_u8[i]
                lines.append(f"{x:.5f} {y:.5f} {z:.5f} {ints[i]:.4f} {r} {g} {b}\n")
            elif rgb_u8 is not None:
                r, g, b = rgb_u8[i]
                lines.append(f"{x:.5f} {y:.5f} {z:.5f} {r} {g} {b}\n")
            elif ints is not None:
                lines.append(f"{x:.5f} {y:.5f} {z:.5f} {ints[i]:.4f}\n")
            else:
                lines.append(f"{x:.5f} {y:.5f} {z:.5f}\n")
        return "".join(lines).encode("utf-8")

    if fmt_clean == "ply":
        header = [
            "ply",
            "format ascii 1.0",
            f"element vertex {len(pts)}",
            "property float x",
            "property float y",
            "property float z",
        ]
        if ints is not None:
            header.append("property float intensity")
        if rgb_u8 is not None:
            header.extend([
                "property uchar red",
                "property uchar green",
                "property uchar blue",
            ])
        header.append("end_header")

        body_lines: list[str] = []
        for i in range(len(pts)):
            x, y, z = pts[i]
            row_parts = [f"{x:.5f}", f"{y:.5f}", f"{z:.5f}"]
            if ints is not None:
                row_parts.append(f"{ints[i]:.4f}")
            if rgb_u8 is not None:
                r, g, b = rgb_u8[i]
                row_parts.extend([str(int(r)), str(int(g)), str(int(b))])
            body_lines.append(" ".join(row_parts))

        return ("\n".join(header) + "\n" + "\n".join(body_lines) + "\n").encode("utf-8")

    raise ValueError(f"Unsupported export format {fmt!r}. Supported: ply, xyz")


def _extract_row_color(row: list[float]) -> list[float] | None:
    if len(row) >= 7 and _looks_like_rgb(np.asarray(row[4:7], dtype=np.float32)):
        return row[4:7]
    if len(row) >= 6 and _looks_like_rgb(np.asarray(row[3:6], dtype=np.float32)):
        return row[3:6]
    return None


def _looks_like_rgb(values: np.ndarray) -> bool:
    if values.size == 0:
        return False
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return False
    return bool(np.all((finite >= 0.0) & (finite <= 255.0)))


def _normalize_colors(colors: np.ndarray) -> np.ndarray:
    if colors.size == 0:
        return colors
    max_value = float(np.max(colors))
    if max_value > 255.0:
        colors = colors / 65535.0
    elif max_value > 1.0:
        colors = colors / 255.0
    return np.clip(colors, 0.0, 1.0).astype(np.float32)


# ── PCAP loaders (Hesai / Robosense / Huawei-MDC) ─────────────────────────────

def _load_pcap_cloud(path: Path) -> PointCloudData:
    """Parse a raw PCAP capture from Hesai or Robosense LiDAR.

    Supported models:
      禾赛 (Hesai): Pandar40P, Pandar64, XT32 (port 2368/2369)
                   AT128, OT128 (port 9870/9871)
      速腾 (Robosense): RS-LiDAR-16, RS-LiDAR-32 (port 6699/25100)
      华为 (Huawei): MDC 平台导出的 PCD/PLY 格式直接加载；
                    使用禾赛 AT128 的车型按 AT128 协议解析 PCAP。
    """
    try:
        import dpkt
    except ImportError:
        raise ValueError("PCAP 格式需要安装 dpkt 库：pip install dpkt")

    all_points: list[list[float]] = []
    all_intensities: list[float] = []
    manufacturer: str | None = None
    frames = 0

    with open(str(path), "rb") as fh:
        try:
            reader = dpkt.pcap.Reader(fh)
        except Exception as exc:
            raise ValueError(f"无法解析 PCAP 文件头：{exc}") from exc

        for _ts, raw in reader:
            if frames >= _MAX_PCAP_FRAMES:
                break
            try:
                port, payload = _pcap_udp_payload(raw, dpkt)
            except Exception:
                continue
            if payload is None:
                continue

            pts: list[list[float]] = []
            ints: list[float] = []

            if port in _HESAI_PANDAR_PORTS:
                pts, ints = _decode_hesai_pandar(payload)
                manufacturer = manufacturer or "禾赛-Pandar"
            elif port in _HESAI_AT_PORTS:
                pts, ints = _decode_hesai_at(payload)
                manufacturer = manufacturer or "禾赛-AT128"
            elif port in _RS_MSOP_PORTS:
                pts, ints = _decode_robosense(payload)
                manufacturer = manufacturer or "速腾-RS"

            if pts:
                all_points.extend(pts)
                all_intensities.extend(ints)
                frames += 1

    if not all_points:
        raise ValueError(
            "PCAP 文件中未找到有效点云数据。"
            "支持禾赛 Pandar/XT/AT128 和速腾 RS-16/32 系列 PCAP。"
            "华为 MDC 导出的 PCD/PLY 文件请直接上传。"
        )

    pts_arr = np.array(all_points, dtype=np.float32)
    int_arr = np.array(all_intensities, dtype=np.float32)
    max_i = float(int_arr.max())
    if max_i > 0:
        int_arr = int_arr / max_i

    return PointCloudData(
        points=pts_arr,
        colors=None,
        source_path=str(path),
        source_format=f".pcap ({manufacturer or 'unknown'})",
        intensities=int_arr if len(int_arr) > 0 else None,
    )


def _pcap_udp_payload(raw: bytes, dpkt) -> tuple[int, bytes] | tuple[None, None]:
    """Extract (dst_port, udp_payload) from a raw pcap frame buffer."""
    eth = dpkt.ethernet.Ethernet(raw)
    ip = eth.data
    if not isinstance(ip, dpkt.ip.IP):
        return None, None
    udp = ip.data
    if not isinstance(udp, dpkt.udp.UDP):
        return None, None
    return int(udp.dport), bytes(udp.data)


def _decode_hesai_pandar(data: bytes) -> tuple[list, list]:
    """Decode Hesai Pandar40P / Pandar64 / XT32 UDP data block.

    Block layout: flag(2) + azimuth_uint16(2) + laser_n × [dist_uint16 + refl_uint8]
    Distance unit: 4 mm.  Azimuth unit: 0.01°.
    """
    DIST_M = 0.004
    n = len(data)
    if n < 12:
        return [], []

    # Locate first block flag and infer laser count from packet geometry
    start = 0
    while start < n - 4:
        if struct.unpack_from("<H", data, start)[0] == _BLOCK_FLAG:
            break
        start += 1
    else:
        return [], []

    for laser_n in (40, 32, 64):
        if laser_n not in _HESAI_ELEV:
            continue
        bsz = 4 + laser_n * 3
        pos, ok = start, 0
        while pos + bsz <= n:
            if struct.unpack_from("<H", data, pos)[0] == _BLOCK_FLAG:
                ok += 1
                pos += bsz
            else:
                break
        if ok < 4:
            continue

        elev_rad = [math.radians(a) for a in _HESAI_ELEV[laser_n]]
        sin_el = [math.sin(e) for e in elev_rad]
        cos_el = [math.cos(e) for e in elev_rad]
        pts: list[list[float]] = []
        ints: list[float] = []

        pos = start
        while pos + bsz <= n:
            if struct.unpack_from("<H", data, pos)[0] != _BLOCK_FLAG:
                break
            az_rad = math.radians(struct.unpack_from("<H", data, pos + 2)[0] / 100.0)
            sin_az, cos_az = math.sin(az_rad), math.cos(az_rad)
            for ch in range(laser_n):
                off = pos + 4 + ch * 3
                if off + 2 >= n:
                    break
                d_raw = struct.unpack_from("<H", data, off)[0]
                if d_raw == 0:
                    continue
                d = d_raw * DIST_M
                r = d * cos_el[ch]
                pts.append([r * sin_az, r * cos_az, d * sin_el[ch]])
                ints.append(float(data[off + 2]))
            pos += bsz

        return pts, ints

    return [], []


def _decode_hesai_at(data: bytes) -> tuple[list, list]:
    """Decode Hesai AT128 / OT128 UDP data (port 9870/9871).

    AT128 uses 128 channels distributed roughly ±12.5° vertically.
    Block layout: flag(2) + azimuth_uint16(2) + 128 × [dist_uint16 + conf_uint8]
    Distance unit: 4 mm.
    """
    LASER_N = 128
    DIST_M = 0.004
    bsz = 4 + LASER_N * 3
    n = len(data)
    if n < bsz:
        return [], []

    # AT128 elevation: linearly spaced -12.5° to +12.5° (simplified; actual
    # angles are non-uniform per firmware but this is a good first approximation)
    elev_deg = [-12.5 + 25.0 * i / (LASER_N - 1) for i in range(LASER_N)]
    sin_el = [math.sin(math.radians(a)) for a in elev_deg]
    cos_el = [math.cos(math.radians(a)) for a in elev_deg]

    pts: list[list[float]] = []
    ints: list[float] = []

    # Find first block flag
    start = 0
    while start < n - 4:
        if struct.unpack_from("<H", data, start)[0] == _BLOCK_FLAG:
            break
        start += 1
    else:
        # No flag found — try treating entire payload as a single block
        start = 0

    pos = start
    while pos + bsz <= n:
        flag = struct.unpack_from("<H", data, pos)[0]
        if flag != _BLOCK_FLAG and pos != start:
            break
        az_raw = struct.unpack_from("<H", data, pos + 2)[0]
        if az_raw >= 36000:
            pos += bsz
            continue
        az_rad = math.radians(az_raw / 100.0)
        sin_az, cos_az = math.sin(az_rad), math.cos(az_rad)
        for ch in range(LASER_N):
            off = pos + 4 + ch * 3
            if off + 2 >= n:
                break
            d_raw = struct.unpack_from("<H", data, off)[0]
            if d_raw == 0 or d_raw > 25000:
                continue
            d = d_raw * DIST_M
            r = d * cos_el[ch]
            pts.append([r * sin_az, r * cos_az, d * sin_el[ch]])
            ints.append(float(data[off + 2]))
        pos += bsz

    return pts, ints


def _decode_robosense(data: bytes) -> tuple[list, list]:
    """Decode Robosense RS-LiDAR-EMX (812B/1004B) or RS-LiDAR-16 / RS-LiDAR-32 MSOP packet.

    - EMX: 812 bytes (192 ch) or 1004 bytes (240 ch) starting with 0x55 0xAA 0x5A 0xA5, 5 mm unit.
    - RS-16/32: 42-byte header starting with 0x55 0xAA 0x05 0x0A, 5 mm unit.
    """
    n = len(data)
    if n in (812, 1004) and data[:4] == _RS_EMX_MAGIC:
        from lidar_adapters.robosense import EMXPacketDecoder
        decoded = EMXPacketDecoder().decode_msop_points(data)
        if decoded is None:
            return [], []
        pts_arr, ints_arr, _rings, _seq = decoded
        return pts_arr.tolist(), (ints_arr * 255.0).tolist()

    DIST_M = 0.005
    RS_HEADER_LEN = 42
    if n < RS_HEADER_LEN + 4:
        return [], []
    if data[:4] != _RS_MSOP_MAGIC:
        return [], []

    pts: list[list[float]] = []
    ints: list[float] = []

    for laser_n, elev_list in ((16, _RS16_ELEV), (32, _RS32_ELEV)):
        bsz = 4 + laser_n * 3
        pos, ok = RS_HEADER_LEN, 0
        while pos + bsz <= n:
            if struct.unpack_from("<H", data, pos)[0] == _BLOCK_FLAG:
                ok += 1
                pos += bsz
            else:
                break
        if ok < 4:
            continue

        sin_el = [math.sin(math.radians(a)) for a in elev_list]
        cos_el = [math.cos(math.radians(a)) for a in elev_list]
        pos = RS_HEADER_LEN

        while pos + bsz <= n:
            if struct.unpack_from("<H", data, pos)[0] != _BLOCK_FLAG:
                break
            az_rad = math.radians(struct.unpack_from("<H", data, pos + 2)[0] / 100.0)
            sin_az, cos_az = math.sin(az_rad), math.cos(az_rad)
            for ch in range(laser_n):
                off = pos + 4 + ch * 3
                if off + 2 >= n:
                    break
                d_raw = struct.unpack_from("<H", data, off)[0]
                if d_raw == 0:
                    continue
                d = d_raw * DIST_M
                r = d * cos_el[ch]
                pts.append([r * sin_az, r * cos_az, d * sin_el[ch]])
                ints.append(float(data[off + 2]))
            pos += bsz

        return pts, ints

    return [], []


def main() -> None:
    parser = argparse.ArgumentParser(description="Open a point cloud file in Open3D.")
    parser.add_argument("file", help="Path to a point cloud file")
    args = parser.parse_args()
    load_and_view(args.file)


if __name__ == "__main__":
    main()
