from __future__ import annotations

import atexit
import os
import re
import socket
import ssl
import tempfile
import threading
import uuid
from io import BytesIO
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request, send_file
from werkzeug.serving import make_server
from werkzeug.utils import secure_filename

from laser_controller import LaserSimulator
from lidar_adapters import LidarStreamManager
from lidar_adapters.apple_iphone import AppleIPhoneLidarAdapter
from lidar_adapters.exceptions import LidarAdapterError
from viewer import (
    DEFAULT_PREVIEW_POINTS,
    export_point_cloud_bytes,
    load_point_cloud,
    supported_extensions,
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 256 * 1024 * 1024
app.config["MAX_PREVIEW_POINTS"] = int(os.environ.get("LIDAR_PREVIEW_POINTS", DEFAULT_PREVIEW_POINTS))

_laser = LaserSimulator()
_lidar = LidarStreamManager()

_MODEL_STORE: dict[str, Path] = {}
_MAX_STORED_MODELS = 20
_MODEL_EXTS = {".glb", ".gltf", ".obj", ".stl", ".ply", ".fbx", ".dae", ".stp", ".step"}
_SAFE_SUFFIX_RE = re.compile(r"^\.[a-z0-9]{1,10}$")

_SAMPLES_DIR = Path(__file__).resolve().parent / "samples"
_CERTS_DIR = Path(__file__).resolve().parent / ".certs"
_HTTPS_PORT = int(os.environ.get("HTTPS_PORT", 5443))
_SAMPLE_TITLES: dict[str, str] = {
    "road_lidar.pcd": "城市道路 LiDAR 扫描",
    "fragment.ply": "Open3D 室内 RGB-D 彩色场景",
    "zaghetto.pcd": "室内空间点云 (Zaghetto)",
    "lucy.ply": "斯坦福雕像 3D 扫描 (Lucy)",
}
_SAMPLE_CACHE: dict[str, tuple[float, object]] = {}


def _cleanup_stored_models() -> None:
    for path in list(_MODEL_STORE.values()):
        path.unlink(missing_ok=True)
    _MODEL_STORE.clear()


atexit.register(_cleanup_stored_models)
atexit.register(_lidar.disconnect)


def _extract_upload_names(raw_filename: str, fallback_stem: str) -> tuple[str, str, str]:
    """Return (display_name, safe_filename, suffix) preserving extension for non-ASCII names."""
    base_name = Path(raw_filename).name.strip()
    raw_suffix = Path(base_name).suffix.lower()
    suffix = raw_suffix if _SAFE_SUFFIX_RE.match(raw_suffix) else ""

    raw_stem = Path(base_name).stem if suffix else base_name
    safe_stem = secure_filename(raw_stem) or fallback_stem
    safe_name = f"{safe_stem}{suffix}"
    display_name = base_name or safe_name
    return display_name, safe_name, suffix


@app.get("/")
def index():
    return render_template(
        "index.html",
        accepted_extensions=",".join(supported_extensions()),
        supported_extensions=supported_extensions(),
        default_preview_points=app.config["MAX_PREVIEW_POINTS"],
    )


@app.post("/api/preview")
def preview_file():
    upload = request.files.get("file")
    if upload is None or upload.filename == "":
        return jsonify({"error": "Please choose a point cloud file to upload."}), 400

    max_points = _parse_preview_limit(request.form.get("max_points"))
    display_name, _safe_name, suffix = _extract_upload_names(upload.filename, "point-cloud")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        temp_path = Path(tmp.name)
        upload.save(str(temp_path))

    try:
        cloud = load_point_cloud(str(temp_path))
        payload = cloud.to_preview_payload(max_points=max_points)
        payload["filename"] = display_name
        payload["supported_extensions"] = supported_extensions()
        return jsonify(payload)
    except Exception as exc:
        app.logger.exception("Failed to build point cloud preview")
        return jsonify(
            {
                "error": str(exc),
                "filename": display_name,
                "supported_extensions": supported_extensions(),
            }
        ), 400
    finally:
        temp_path.unlink(missing_ok=True)


def _list_sample_files() -> list[Path]:
    if not _SAMPLES_DIR.is_dir():
        return []
    supported = set(supported_extensions())
    files = [
        p for p in _SAMPLES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in supported and p.stat().st_size > 0
    ]
    preferred_order = list(_SAMPLE_TITLES.keys())

    def _sort_key(p: Path) -> tuple[int, str]:
        try:
            idx = preferred_order.index(p.name)
        except ValueError:
            idx = len(preferred_order)
        return (idx, p.name.lower())

    return sorted(files, key=_sort_key)


@app.get("/api/samples")
def list_samples():
    items = [
        {
            "id": p.name,
            "filename": p.name,
            "title": _SAMPLE_TITLES.get(p.name, p.stem),
            "format": p.suffix.lower(),
            "size_bytes": p.stat().st_size,
        }
        for p in _list_sample_files()
    ]
    return jsonify({"samples": items})


@app.get("/api/samples/<sample_id>")
def get_sample_preview(sample_id: str):
    if Path(sample_id).name != sample_id:
        return jsonify({"error": "Invalid sample id"}), 400
    target = (_SAMPLES_DIR / sample_id).resolve()
    try:
        target.relative_to(_SAMPLES_DIR.resolve())
    except ValueError:
        return jsonify({"error": "Invalid sample id"}), 400

    if not target.is_file() or target.suffix.lower() not in set(supported_extensions()):
        return jsonify({"error": f"Sample not found: {sample_id}"}), 404

    max_points = _parse_preview_limit(request.args.get("max_points"))
    mtime = target.stat().st_mtime
    cached = _SAMPLE_CACHE.get(sample_id)
    try:
        if cached is not None and cached[0] == mtime:
            cloud = cached[1]
        else:
            cloud = load_point_cloud(str(target))
            _SAMPLE_CACHE[sample_id] = (mtime, cloud)
        payload = cloud.to_preview_payload(max_points=max_points)
        payload["filename"] = sample_id
        payload["title"] = _SAMPLE_TITLES.get(sample_id, target.stem)
        payload["sample_id"] = sample_id
        payload["is_sample"] = True
        payload["supported_extensions"] = supported_extensions()
        return jsonify(payload)
    except Exception as exc:
        app.logger.exception("Failed to load sample point cloud %s", sample_id)
        return jsonify({"error": str(exc), "sample_id": sample_id}), 400


@app.post("/api/upload-model")
def upload_model():
    f = request.files.get("model")
    if f is None or f.filename == "":
        return jsonify({"error": "请选择模型文件"}), 400

    display_name, safe_name, suffix = _extract_upload_names(f.filename, "model")

    if suffix not in _MODEL_EXTS:
        return jsonify({
            "error": f"不支持的格式 {suffix!r}，支持：{', '.join(sorted(_MODEL_EXTS))}"
        }), 400

    model_id = uuid.uuid4().hex
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp_path = Path(tmp.name)
        f.save(str(tmp_path))

    while len(_MODEL_STORE) >= _MAX_STORED_MODELS:
        oldest_id, oldest_path = next(iter(_MODEL_STORE.items()))
        _MODEL_STORE.pop(oldest_id, None)
        oldest_path.unlink(missing_ok=True)

    _MODEL_STORE[model_id] = tmp_path

    return jsonify({
        "model_id": model_id,
        "filename": display_name,
        "url": f"/api/model/{model_id}/{safe_name}",
    })


@app.get("/api/model/<model_id>/<path:filename>")
def serve_model(model_id: str, filename: str):
    fp = _MODEL_STORE.get(model_id)
    if fp is None or not fp.exists():
        return jsonify({"error": "模型不存在或已过期"}), 404
    return send_file(str(fp), download_name=filename)


def _parse_preview_limit(raw_value: str | None) -> int:
    if raw_value is None:
        return app.config["MAX_PREVIEW_POINTS"]
    try:
        value = int(raw_value)
    except ValueError:
        return app.config["MAX_PREVIEW_POINTS"]
    return max(1000, min(value, 120000))


# ── Live LiDAR adapter routes ─────────────────────────────────────────────

def _list_active_ipv4_interfaces() -> list[dict[str, str]]:
    """Return active non-loopback IPv4 interfaces for LiDAR Ethernet diagnostics."""
    results: list[dict[str, str]] = []
    try:
        import subprocess
        out = subprocess.run(["ifconfig"], capture_output=True, text=True, timeout=1.5).stdout
        cur_iface = ""
        for line in out.splitlines():
            if line and not line[0].isspace() and ":" in line:
                cur_iface = line.split(":", 1)[0]
            elif cur_iface and "\tinet " in line:
                parts = line.strip().split()
                if len(parts) >= 2:
                    ip = parts[1]
                    if not ip.startswith(("127.", "169.254.", "198.18.", "198.19.")):
                        results.append({"iface": cur_iface, "ip": ip})
    except Exception:
        pass
    return results


@app.get("/api/lidar/network")
def lidar_network_info():
    interfaces = _list_active_ipv4_interfaces()
    rs_ready = any(item["ip"].startswith("192.168.1.") for item in interfaces)
    return jsonify({
        "interfaces": interfaces,
        "robosense_subnet_ready": rs_ready,
        "default_host_ip": "192.168.1.102",
        "default_lidar_ip": "192.168.1.200",
        "default_msop_port": 6699,
        "default_difop_port": 7788,
        "default_difop2_port": 7766,
        "status": _lidar.get_status(),
    })


@app.get("/api/lidar/vendors")
def lidar_vendors():
    return jsonify({"vendors": _lidar.list_vendor_catalog()})


@app.get("/api/lidar/status")
def lidar_status():
    return jsonify(_lidar.get_status())


@app.post("/api/lidar/connect")
def lidar_connect():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"ok": False, "error": "invalid JSON payload"}), 400
    vendor = str(data.get("vendor", "")).strip()
    if not vendor:
        return jsonify({"ok": False, "error": "vendor is required"}), 400

    model = data.get("model")
    auto_stream = bool(data.get("auto_stream", True))
    kwargs: dict = {}
    if "host" in data and data["host"]:
        kwargs["host"] = str(data["host"]).strip()
    if "port" in data and data["port"] is not None:
        try:
            port_val = int(data["port"])
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "invalid port"}), 400
        if not (1 <= port_val <= 65535):
            return jsonify({"ok": False, "error": "port must be in 1..65535"}), 400
        if vendor.lower() == "robosense":
            kwargs["msop_port"] = port_val
        else:
            kwargs["port"] = port_val
    if "msop_port" in data and data["msop_port"] is not None:
        try:
            port_val = int(data["msop_port"])
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "invalid msop_port"}), 400
        if not (1 <= port_val <= 65535):
            return jsonify({"ok": False, "error": "msop_port must be in 1..65535"}), 400
        kwargs["msop_port"] = port_val
    if "difop_port" in data and data["difop_port"] is not None:
        try:
            port_val = int(data["difop_port"])
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "invalid difop_port"}), 400
        if not (1 <= port_val <= 65535):
            return jsonify({"ok": False, "error": "difop_port must be in 1..65535"}), 400
        kwargs["difop_port"] = port_val
    if "difop2_port" in data and data["difop2_port"] is not None:
        try:
            port_val = int(data["difop2_port"])
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "invalid difop2_port"}), 400
        if not (0 <= port_val <= 65535):
            return jsonify({"ok": False, "error": "difop2_port must be in 0..65535"}), 400
        kwargs["difop2_port"] = port_val
    if "bind_ip" in data and data["bind_ip"]:
        kwargs["bind_ip"] = str(data["bind_ip"]).strip()
    if "frame_rate" in data and data["frame_rate"] is not None:
        try:
            kwargs["frame_rate"] = float(data["frame_rate"])
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "invalid frame_rate"}), 400
    if "points_per_frame" in data and data["points_per_frame"] is not None:
        try:
            kwargs["points_per_frame"] = max(100, min(int(data["points_per_frame"]), 120000))
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "invalid points_per_frame"}), 400
    if "ptp_enabled" in data:
        kwargs["ptp_enabled"] = bool(data["ptp_enabled"])
    if "mode" in data and data["mode"]:
        kwargs["mode"] = str(data["mode"]).strip().lower()
    if "min_depth" in data and data["min_depth"] is not None:
        try:
            kwargs["min_depth"] = float(data["min_depth"])
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "invalid min_depth"}), 400
    if "max_depth" in data and data["max_depth"] is not None:
        try:
            kwargs["max_depth"] = float(data["max_depth"])
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "invalid max_depth"}), 400
    if "min_confidence" in data and data["min_confidence"] is not None:
        try:
            kwargs["min_confidence"] = int(data["min_confidence"])
        except (TypeError, ValueError):
            return jsonify({"ok": False, "error": "invalid min_confidence"}), 400

    try:
        status = _lidar.connect(vendor, model=model, auto_stream=auto_stream, **kwargs)
    except (LidarAdapterError, ValueError, TypeError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify({"ok": True, "status": status})


@app.post("/api/lidar/disconnect")
def lidar_disconnect():
    _lidar.disconnect()
    return jsonify({"ok": True, "status": _lidar.get_status()})


@app.post("/api/lidar/stream/start")
def lidar_stream_start():
    try:
        status = _lidar.start_stream()
    except LidarAdapterError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify({"ok": True, "status": status})


@app.post("/api/lidar/stream/stop")
def lidar_stream_stop():
    try:
        status = _lidar.stop_stream()
    except LidarAdapterError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify({"ok": True, "status": status})


@app.post("/api/lidar/config")
def lidar_config():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"ok": False, "error": "invalid JSON payload"}), 400
    try:
        result = _lidar.set_config(**data)
    except (LidarAdapterError, ValueError, TypeError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify({"ok": True, **result})


@app.get("/api/lidar/frame")
def lidar_frame():
    max_points = _parse_preview_limit(request.args.get("max_points"))
    try:
        since_frame_id = int(request.args.get("since_frame_id", 0))
    except (TypeError, ValueError):
        return jsonify({"error": "invalid since_frame_id"}), 400
    payload = _lidar.get_latest_frame_payload(
        max_points=max_points,
        since_frame_id=max(0, since_frame_id),
    )
    return jsonify(payload)


@app.get("/api/lidar/export")
def lidar_export():
    fmt = request.args.get("format", "ply").strip().lower()
    frame = _lidar.get_latest_frame()
    if frame is None:
        return jsonify({"error": "当前无实时点云帧可导出，请先连接并开始拉流"}), 400
    try:
        raw = export_point_cloud_bytes(
            frame.points,
            fmt=fmt,
            colors=frame.colors,
            intensities=frame.intensities,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    ext = "xyz" if fmt == "xyz" else "ply"
    fname = f"{frame.vendor.lower()}-{frame.model.lower()}-frame{frame.frame_id}.{ext}"
    return send_file(
        BytesIO(raw),
        mimetype="application/octet-stream",
        as_attachment=True,
        download_name=fname,
    )


def _is_real_lan_ip(ip: str) -> bool:
    if not ip or ip.startswith(("127.", "169.254.", "198.18.", "198.19.")):
        return False
    return ip.startswith(("192.168.", "10.")) or (
        ip.startswith("172.") and 16 <= int(ip.split(".")[1]) <= 31
    )


def _detect_lan_ip() -> str:
    # Prefer macOS/Unix active Wi-Fi / Ethernet interfaces via ipconfig/ifconfig fallback
    try:
        import subprocess
        for iface in ("en0", "en1"):
            res = subprocess.run(
                ["ipconfig", "getifaddr", iface],
                capture_output=True,
                text=True,
                timeout=1,
            )
            ip = res.stdout.strip()
            if _is_real_lan_ip(ip):
                return ip
    except Exception:
        pass
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.connect(("10.255.255.255", 1))
            ip = sock.getsockname()[0]
        finally:
            sock.close()
        if _is_real_lan_ip(ip):
            return ip
    except OSError:
        pass
    try:
        ip = socket.gethostbyname(socket.gethostname())
        if _is_real_lan_ip(ip):
            return ip
    except OSError:
        pass
    return "127.0.0.1"


def _ensure_iphone_adapter(device_model: str | None = None) -> AppleIPhoneLidarAdapter:
    active = _lidar.get_active_adapter()
    if isinstance(active, AppleIPhoneLidarAdapter) and active.is_connected():
        if not active.is_streaming():
            _lidar.start_stream()
        return active
    _lidar.connect(
        "apple_iphone",
        model=device_model or "iPhone 18 Pro",
        mode="live",
        auto_stream=True,
    )
    adapter = _lidar.get_active_adapter()
    assert isinstance(adapter, AppleIPhoneLidarAdapter)
    return adapter


def _has_https_cert() -> bool:
    return (_CERTS_DIR / "cert.pem").is_file() and (_CERTS_DIR / "key.pem").is_file()


@app.get("/api/lidar/iphone/info")
def lidar_iphone_info():
    lan_ip = _detect_lan_ip()
    host_header = request.host
    port_str = host_header.rsplit(":", 1)[1] if ":" in host_header else os.environ.get("PORT", "5000")
    push_url = f"http://{lan_ip}:{port_str}/api/lidar/iphone/push"
    https_mobile_url = f"https://{lan_ip}:{_HTTPS_PORT}/mobile" if _has_https_cert() else ""
    mobile_url = https_mobile_url or f"http://{lan_ip}:{port_str}/mobile"
    return jsonify({
        "lan_ip": lan_ip,
        "port": port_str,
        "https_port": _HTTPS_PORT if _has_https_cert() else None,
        "push_url": push_url,
        "mobile_url": mobile_url,
        "https_mobile_url": https_mobile_url,
        "protocols": [
            "JSON point cloud: {points: [[x,y,z],...], colors?: [[r,g,b],...], confidences?: [...]}",
            "JSON ARKit depth: {depth: HxW, width?, height?, intrinsics?: [fx,fy,cx,cy]|3x3, confidence?, rgb?, pose?}",
            "Binary float32 stream: Content-Type: application/octet-stream (?format=xyz|xyzrgb)",
            "Mobile scan file push: POST /api/lidar/iphone/upload-scan (multipart file)",
        ],
        "status": _lidar.get_status(),
    })


@app.get("/mobile")
def mobile_scanner():
    lan_ip = _detect_lan_ip()
    host_header = request.host
    port_str = host_header.rsplit(":", 1)[1] if ":" in host_header else os.environ.get("PORT", "5000")
    https_mobile_url = f"https://{lan_ip}:{_HTTPS_PORT}/mobile" if _has_https_cert() else ""
    return render_template(
        "mobile.html",
        accepted_extensions=",".join(supported_extensions()),
        push_url=f"http://{lan_ip}:{port_str}/api/lidar/iphone/push",
        desktop_url=f"http://{lan_ip}:{port_str}/",
        https_mobile_url=https_mobile_url,
    )


@app.post("/api/lidar/iphone/upload-scan")
def lidar_iphone_upload_scan():
    """Upload a point cloud scan exported from iPhone LiDAR apps and push live to desktop viewer."""
    upload = request.files.get("file")
    if upload is None or upload.filename == "":
        return jsonify({"ok": False, "error": "请选择手机导出的点云扫描文件"}), 400

    device_model = (request.form.get("device_model") or "iPhone 18 Pro").strip()
    display_name, _safe_name, suffix = _extract_upload_names(upload.filename, "iphone-scan")

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        temp_path = Path(tmp.name)
        upload.save(str(temp_path))

    try:
        cloud = load_point_cloud(str(temp_path))
        adapter = _ensure_iphone_adapter(device_model=device_model)
        frame = adapter.push_points(
            cloud.points,
            colors=cloud.colors,
            confidences=cloud.intensities,
            min_confidence=0,
            device_model=device_model,
        )
        return jsonify({
            "ok": True,
            "filename": display_name,
            "frame_id": frame.frame_id,
            "point_count": frame.point_count,
            "has_color": frame.colors is not None,
            "device_model": device_model,
        })
    except Exception as exc:
        app.logger.exception("Failed to push mobile scan file")
        return jsonify({"ok": False, "error": str(exc)}), 400
    finally:
        temp_path.unlink(missing_ok=True)


@app.post("/api/lidar/iphone/push")
def lidar_iphone_push():
    """Receive real-time LiDAR point clouds or ARKit depth maps from iPhone Pro."""
    content_type = (request.content_type or "").lower()

    # 1) Compact binary float32 stream: application/octet-stream
    if "application/octet-stream" in content_type:
        raw = request.get_data()
        if not raw:
            return jsonify({"ok": False, "error": "empty binary payload"}), 400
        bin_fmt = request.args.get("format", "xyz").strip().lower()
        device_model = request.args.get("model") or request.headers.get("X-Device-Model")
        try:
            floats = np.frombuffer(raw, dtype="<f4")
            if bin_fmt == "xyz":
                if floats.size == 0 or floats.size % 3 != 0:
                    return jsonify({"ok": False, "error": "binary xyz length must be multiple of 12 bytes"}), 400
                pts = floats.reshape(-1, 3)
                cols = None
            elif bin_fmt == "xyzrgb":
                if floats.size == 0 or floats.size % 6 != 0:
                    return jsonify({"ok": False, "error": "binary xyzrgb length must be multiple of 24 bytes"}), 400
                arr = floats.reshape(-1, 6)
                pts, cols = arr[:, :3], arr[:, 3:6]
            else:
                return jsonify({"ok": False, "error": f"unsupported binary format: {bin_fmt}"}), 400

            adapter = _ensure_iphone_adapter(device_model=device_model)
            frame = adapter.push_points(pts, colors=cols, device_model=device_model)
        except (LidarAdapterError, ValueError, TypeError) as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

        return jsonify({
            "ok": True,
            "frame_id": frame.frame_id,
            "point_count": frame.point_count,
            "has_color": frame.colors is not None,
        })

    # 2) JSON payload: either direct points or ARKit depth map
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"ok": False, "error": "expected JSON or application/octet-stream payload"}), 400

    device_model = data.get("device_model") or data.get("model")
    timestamp = data.get("timestamp")

    try:
        adapter = _ensure_iphone_adapter(device_model=device_model)

        if "depth" in data:
            depth_arr = np.asarray(data["depth"], dtype=np.float32)
            if depth_arr.ndim == 1:
                w = int(data.get("width", 0))
                h = int(data.get("height", 0))
                if w <= 0 or h <= 0 or w * h != depth_arr.size:
                    return jsonify({"ok": False, "error": "flat depth array requires valid width and height"}), 400
                depth_arr = depth_arr.reshape(h, w)

            h, w = depth_arr.shape[:2]
            conf_arr = None
            if data.get("confidence") is not None:
                conf_arr = np.asarray(data["confidence"], dtype=np.float32)
                if conf_arr.ndim == 1 and conf_arr.size == h * w:
                    conf_arr = conf_arr.reshape(h, w)

            rgb_arr = None
            if data.get("rgb") is not None:
                rgb_arr = np.asarray(data["rgb"], dtype=np.float32)
                if rgb_arr.ndim == 1 and rgb_arr.size == h * w * 3:
                    rgb_arr = rgb_arr.reshape(h, w, 3)

            pose_arr = np.asarray(data["pose"], dtype=np.float32) if data.get("pose") is not None else None
            if pose_arr is not None and pose_arr.size == 16:
                pose_arr = pose_arr.reshape(4, 4)

            frame = adapter.push_depth_frame(
                depth_arr,
                data.get("intrinsics"),
                confidence_map=conf_arr,
                rgb_image=rgb_arr,
                pose=pose_arr,
                timestamp=timestamp,
                min_depth=data.get("min_depth"),
                max_depth=data.get("max_depth"),
                min_confidence=data.get("min_confidence"),
                stride=int(data.get("stride", 1)),
                device_model=device_model,
            )
        elif "points" in data:
            pts = np.asarray(data["points"], dtype=np.float32)
            cols = np.asarray(data["colors"], dtype=np.float32) if data.get("colors") is not None else None
            confs = np.asarray(data["confidences"], dtype=np.float32) if data.get("confidences") is not None else None
            frame = adapter.push_points(
                pts,
                colors=cols,
                confidences=confs,
                timestamp=timestamp,
                min_confidence=data.get("min_confidence"),
                device_model=device_model,
            )
        else:
            return jsonify({"ok": False, "error": "payload must contain 'points' or 'depth'"}), 400
    except (LidarAdapterError, ValueError, TypeError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400

    return jsonify({
        "ok": True,
        "frame_id": frame.frame_id,
        "point_count": frame.point_count,
        "has_color": frame.colors is not None,
    })


# ── Laser control routes ──────────────────────────────────────────────────

@app.get("/laser")
def laser_index():
    return render_template("laser.html")


@app.post("/api/laser/connect")
def laser_connect():
    data = request.get_json(silent=True) or {}
    port = str(data.get("port", "COM1")).strip() or "COM1"
    try:
        baud = int(data.get("baudrate", 115200))
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "invalid baudrate"}), 400
    if baud <= 0:
        return jsonify({"ok": False, "error": "baudrate must be positive"}), 400
    ok = _laser.connect(port=port, baudrate=baud)
    return jsonify({"ok": ok})


@app.post("/api/laser/disconnect")
def laser_disconnect():
    _laser.disconnect()
    return jsonify({"ok": True})


@app.post("/api/laser/set_param")
def laser_set_param():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"ok": False, "error": "invalid JSON payload"}), 400
    try:
        ok = _laser.set_params(**data)
    except (TypeError, ValueError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    return jsonify({"ok": ok})


@app.post("/api/laser/command")
def laser_command():
    data = request.get_json(silent=True) or {}
    cmd = data.get("cmd", "")
    if cmd == "start":
        ok = _laser.start_laser()
    elif cmd == "stop":
        ok = _laser.stop_laser()
    elif cmd == "estop":
        ok = _laser.emergency_stop()
    elif cmd == "reset":
        ok = _laser.reset()
    else:
        return jsonify({"ok": False, "error": f"unknown command: {cmd}"}), 400
    return jsonify({"ok": ok})


@app.post("/api/laser/clear_alarms")
def laser_clear_alarms():
    removed = _laser.clear_alarms()
    return jsonify({"ok": True, "removed": removed})


@app.post("/api/laser/clear_logs")
def laser_clear_logs():
    _laser.clear_logs()
    return jsonify({"ok": True})


@app.get("/api/laser/status")
def laser_status():
    return jsonify(_laser.get_snapshot())


@app.get("/api/laser/history")
def laser_history():
    try:
        since_id = int(request.args.get("since_id", 0))
    except (TypeError, ValueError):
        return jsonify({"error": "invalid since_id"}), 400
    return jsonify(_laser.get_history(since_id=max(0, since_id)))


@app.get("/api/laser/logs")
def laser_logs():
    try:
        limit = int(request.args.get("limit", 200))
        since_id = int(request.args.get("since_id", 0))
    except (TypeError, ValueError):
        return jsonify({"error": "invalid limit or since_id"}), 400
    return jsonify(_laser.get_logs(limit=max(0, limit), since_id=max(0, since_id)))


# ── Entry point ───────────────────────────────────────────────────────────

def _start_https_companion(host: str, https_port: int) -> None:
    """Start a companion HTTPS server sharing the same Flask app for iOS camera access."""
    if not _has_https_cert():
        return
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(str(_CERTS_DIR / "cert.pem"), str(_CERTS_DIR / "key.pem"))
    try:
        server = make_server(host, https_port, app, threaded=True, ssl_context=ctx)
    except OSError as exc:
        app.logger.warning("HTTPS companion server on port %s failed to bind: %s", https_port, exc)
        return
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    lan_ip = _detect_lan_ip()
    print(f" * HTTPS mobile scanner active on https://{lan_ip}:{https_port}/mobile", flush=True)


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", 5000))
    debug = True
    if not debug or os.environ.get("WERKZEUG_RUN_MAIN") == "true":
        _start_https_companion(host, _HTTPS_PORT)
    app.run(host=host, debug=debug, port=port, threaded=True)
