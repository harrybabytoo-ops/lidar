from __future__ import annotations

import math
import random
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class LaserMode(str, Enum):
    CW = "CW"
    PULSED = "Pulsed"
    BURST = "Burst"


class LaserState(str, Enum):
    DISCONNECTED = "disconnected"
    CONNECTED = "connected"
    READY = "ready"
    LASING = "lasing"
    ERROR = "error"
    ESTOP = "estop"


@dataclass
class AlarmRecord:
    timestamp: float
    code: str
    message: str
    level: str  # "info" | "warning" | "error" | "critical"
    cleared: bool = False


@dataclass
class LaserParams:
    power_setpoint: float = 50.0
    frequency: float = 10.0       # kHz
    pulse_width: float = 100.0    # μs
    mode: LaserMode = LaserMode.CW


@dataclass
class LaserStatus:
    state: LaserState = LaserState.DISCONNECTED
    power_actual: float = 0.0
    temperature_head: float = 25.0
    temperature_ctrl: float = 30.0
    current: float = 0.0
    voltage: float = 0.0
    uptime: float = 0.0
    shot_count: int = 0
    alarms: list = field(default_factory=list)


class LaserSimulator:
    """Simulates a laser controller device."""

    MAX_HISTORY = 300  # ~5 min at 1 Hz
    MAX_LOGS = 1000

    def __init__(self):
        self.params = LaserParams()
        self.status = LaserStatus()
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._connect_time: Optional[float] = None
        self._logs: list[dict] = []
        self._history: list[dict] = []
        self._next_log_id: int = 1
        self._next_history_id: int = 1

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def connect(self, port: str = "COM1", baudrate: int = 115200) -> bool:
        with self._lock:
            if self.status.state != LaserState.DISCONNECTED:
                return False
            self.status.state = LaserState.CONNECTED
            self._connect_time = time.time()
            self.status.uptime = 0.0
            self._history.clear()
            self._running = True

        self._thread = threading.Thread(target=self._simulation_loop, daemon=True)
        self._thread.start()
        self._add_log("info", f"已连接设备 {port} @ {baudrate} bps")

        # brief init delay
        time.sleep(0.4)
        ready = False
        with self._lock:
            if self._running and self.status.state == LaserState.CONNECTED:
                self.status.state = LaserState.READY
                ready = True
        if ready:
            self._add_log("info", "设备初始化完成，系统就绪")
        return ready

    def disconnect(self):
        with self._lock:
            self._running = False
            self._connect_time = None
            self.status.state = LaserState.DISCONNECTED
            self.status.power_actual = 0.0
            self.status.current = 0.0
            self.status.voltage = 0.0
            self.status.uptime = 0.0
            self._history.clear()
            thread = self._thread
            self._thread = None
        if thread:
            thread.join(timeout=2)
        self._add_log("info", "设备已断开")

    def start_laser(self) -> bool:
        with self._lock:
            if self.status.state != LaserState.READY:
                return False
            self.status.state = LaserState.LASING
        self._add_log("info", (
            f"激光启动 — 模式:{self.params.mode.value}  "
            f"功率:{self.params.power_setpoint:.1f}%  "
            f"频率:{self.params.frequency:.1f}kHz"
        ))
        return True

    def stop_laser(self) -> bool:
        with self._lock:
            if self.status.state != LaserState.LASING:
                return False
            self.status.state = LaserState.READY
        self._add_log("info", "激光停止")
        return True

    def emergency_stop(self) -> bool:
        with self._lock:
            if self.status.state == LaserState.DISCONNECTED:
                return False
            self.status.state = LaserState.ESTOP
            self.status.power_actual = 0.0
            self.status.current = 0.0
        self._add_log("critical", "⚡ 紧急停止触发！")
        return True

    def reset(self) -> bool:
        with self._lock:
            if self.status.state not in (LaserState.ESTOP, LaserState.ERROR):
                return False
            for a in self.status.alarms:
                a.cleared = True
            self.status.state = LaserState.READY
        self._add_log("info", "系统复位成功")
        return True

    def set_params(self, **kwargs) -> bool:
        allowed = {"power", "frequency", "pulse_width", "mode"}
        unknown = set(kwargs) - allowed
        if unknown:
            raise ValueError(f"unsupported parameters: {sorted(unknown)}")
        if not kwargs:
            return True

        parsed_power: Optional[float] = None
        parsed_freq: Optional[float] = None
        parsed_pw: Optional[float] = None
        parsed_mode: Optional[LaserMode] = None

        if "power" in kwargs:
            val = float(kwargs["power"])
            if not math.isfinite(val):
                raise ValueError("power must be a finite number")
            parsed_power = max(0.0, min(100.0, val))
        if "frequency" in kwargs:
            val = float(kwargs["frequency"])
            if not math.isfinite(val):
                raise ValueError("frequency must be a finite number")
            parsed_freq = max(0.1, min(100.0, val))
        if "pulse_width" in kwargs:
            val = float(kwargs["pulse_width"])
            if not math.isfinite(val):
                raise ValueError("pulse_width must be a finite number")
            parsed_pw = max(1.0, min(10000.0, val))
        if "mode" in kwargs:
            parsed_mode = LaserMode(kwargs["mode"])

        with self._lock:
            if self.status.state == LaserState.DISCONNECTED:
                return False
            if parsed_power is not None:
                self.params.power_setpoint = parsed_power
            if parsed_freq is not None:
                self.params.frequency = parsed_freq
            if parsed_pw is not None:
                self.params.pulse_width = parsed_pw
            if parsed_mode is not None:
                self.params.mode = parsed_mode

        parts = [f"{k}={v}" for k, v in kwargs.items()]
        self._add_log("info", "参数更新: " + ", ".join(parts))
        return True

    def clear_alarms(self) -> int:
        """Remove cleared alarms; returns number of removed alarm records."""
        with self._lock:
            before = len(self.status.alarms)
            self.status.alarms = [a for a in self.status.alarms if not a.cleared]
            return before - len(self.status.alarms)

    def clear_logs(self) -> None:
        with self._lock:
            self._logs.clear()

    def get_snapshot(self) -> dict:
        with self._lock:
            alarms = [
                {
                    "timestamp": a.timestamp,
                    "code": a.code,
                    "message": a.message,
                    "level": a.level,
                    "cleared": a.cleared,
                }
                for a in self.status.alarms[-30:]
            ]
            return {
                "state": self.status.state.value,
                "power_actual": round(self.status.power_actual, 2),
                "power_setpoint": round(self.params.power_setpoint, 2),
                "temperature_head": round(self.status.temperature_head, 1),
                "temperature_ctrl": round(self.status.temperature_ctrl, 1),
                "current": round(self.status.current, 3),
                "voltage": round(self.status.voltage, 2),
                "uptime": round(self.status.uptime, 1),
                "shot_count": self.status.shot_count,
                "mode": self.params.mode.value,
                "frequency": self.params.frequency,
                "pulse_width": self.params.pulse_width,
                "alarms": alarms,
            }

    def get_history(self, since_id: int = 0) -> list[dict]:
        with self._lock:
            if since_id > 0:
                return [p for p in self._history if p["id"] > since_id]
            return list(self._history)

    def get_logs(self, limit: int = 200, since_id: int = 0) -> list[dict]:
        if limit <= 0:
            return []
        with self._lock:
            entries = self._logs
            if since_id > 0:
                entries = [e for e in entries if e["id"] > since_id]
            return list(entries[-limit:])

    # ------------------------------------------------------------------ #
    # Simulation loop                                                      #
    # ------------------------------------------------------------------ #

    def _simulation_loop(self):
        t0 = time.time()
        while True:
            with self._lock:
                if not self._running:
                    break
                state = self.status.state

            now = time.time()
            elapsed = now - t0

            with self._lock:
                self.status.uptime = now - self._connect_time if self._connect_time else 0

                if state == LaserState.LASING:
                    target = self.params.power_setpoint
                    noise = random.gauss(0, 0.25)
                    ripple = math.sin(elapsed * 0.7) * 0.4
                    self.status.power_actual = max(0.0, min(100.0, target + noise + ripple))
                    self.status.current = (self.status.power_actual / 100.0) * 15.0 + random.gauss(0, 0.04)
                    self.status.voltage = 24.0 + random.gauss(0, 0.08)
                    if self.params.mode != LaserMode.CW:
                        self.status.shot_count += max(1, int(self.params.frequency * 100))
                elif state == LaserState.ESTOP:
                    self.status.power_actual = 0.0
                    self.status.current = 0.0
                else:
                    self.status.power_actual *= 0.92
                    self.status.current = max(0.0, self.status.current * 0.85)
                    self.status.voltage = 24.0 if state != LaserState.DISCONNECTED else 0.0

                # Thermal model
                if state == LaserState.LASING:
                    load = self.params.power_setpoint / 100.0
                    self.status.temperature_head = min(
                        60.0,
                        self.status.temperature_head + load * 0.06 + random.gauss(0, 0.04)
                    )
                    self.status.temperature_ctrl = min(
                        50.0,
                        self.status.temperature_ctrl + load * 0.03 + random.gauss(0, 0.02)
                    )
                else:
                    self.status.temperature_head = max(25.0, self.status.temperature_head - 0.03 + random.gauss(0, 0.02))
                    self.status.temperature_ctrl = max(28.0, self.status.temperature_ctrl - 0.015)

                # Alarm logic
                if state not in (LaserState.DISCONNECTED,):
                    th = self.status.temperature_head
                    if th > 52.0:
                        self._trigger_alarm_unsafe("TEMP_HEAD_CRIT", f"激光头温度临界 {th:.1f}°C，强制停止！", "critical")
                        if state == LaserState.LASING:
                            self.status.state = LaserState.ERROR
                            self.status.power_actual = 0.0
                    elif th > 48.0:
                        self._trigger_alarm_unsafe("TEMP_HEAD_HIGH", f"激光头温度偏高 {th:.1f}°C", "warning")

                # Record history point
                self._history.append({
                    "id": self._next_history_id,
                    "t": round(now, 2),
                    "power": round(self.status.power_actual, 2),
                    "power_setpoint": round(self.params.power_setpoint, 2),
                    "temp_head": round(self.status.temperature_head, 1),
                    "temp_ctrl": round(self.status.temperature_ctrl, 1),
                    "current": round(self.status.current, 3),
                })
                self._next_history_id += 1
                if len(self._history) > self.MAX_HISTORY:
                    self._history.pop(0)

            time.sleep(1.0)

    def _trigger_alarm_unsafe(self, code: str, message: str, level: str):
        for a in self.status.alarms:
            if a.code == code and not a.cleared:
                return
        self.status.alarms.append(AlarmRecord(
            timestamp=time.time(),
            code=code,
            message=message,
            level=level,
        ))
        self._append_log_unsafe(level, f"[{code}] {message}")

    def _append_log_unsafe(self, level: str, message: str):
        self._logs.append({
            "id": self._next_log_id,
            "timestamp": time.time(),
            "level": level,
            "message": message,
        })
        self._next_log_id += 1
        if len(self._logs) > self.MAX_LOGS:
            self._logs.pop(0)

    def _add_log(self, level: str, message: str):
        with self._lock:
            self._append_log_unsafe(level, message)
