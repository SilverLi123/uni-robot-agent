"""Hardware and synthetic drivers for Dobot X-Trainer arms, Feetech grippers, and RealSense cameras."""
from __future__ import annotations

import math
import re
import socket
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import numpy as np
from PIL import Image, ImageDraw

DEFAULT_DASHBOARD_PORT = 29999
DEFAULT_MOTION_PORT = 30003
DEFAULT_TIMEOUT_S = 5.0
DEFAULT_CONTROL_HZ = 33.0
DEFAULT_SERVO_GAIN = 500
_FLOAT_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")

TOP_CAMERA_SERIAL = "409122273405"
LEFT_WRIST_CAMERA_SERIAL = "412622272997"
RIGHT_WRIST_CAMERA_SERIAL = "412622271417"

# [left arm 6 joints, left gripper, right arm 6 joints, right gripper]; matches
# X-Trainer-Pi05-Lerobot/deploy/xtrainer/real/constants.py.
XTRAINER_RESET_POSE: tuple[float, ...] = (
    -1.57,
    0.0,
    -1.57,
    0.0,
    1.57,
    1.57,
    1.0,
    1.57,
    0.0,
    1.57,
    0.0,
    -1.57,
    -1.57,
    1.0,
)

_SMS_HEADER = b"\xff\xff"
_SMS_PING = 1
_SMS_READ = 2
_SMS_WRITE = 3
_SMS_MODEL_ADDRESS = 3
_SMS_ACCEL_ADDRESS = 41
_SMS_POS_ADDRESS = 56


class DobotProtocolError(RuntimeError):
    """Raised when the Dobot controller returns an error or malformed response."""


class SmsStsProtocolError(RuntimeError):
    """Raised when a Feetech SMS/STS gripper returns an invalid status packet."""


class SocketLike(Protocol):
    def settimeout(self, timeout: float) -> None: ...
    def connect(self, address: tuple[str, int]) -> None: ...
    def sendall(self, data: bytes) -> None: ...
    def recv(self, bufsize: int) -> bytes: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class DobotResponse:
    error_id: int | None
    payload: str
    command: str | None
    raw: str


@dataclass(frozen=True)
class DobotArmConfig:
    ip: str
    dashboard_port: int = DEFAULT_DASHBOARD_PORT
    motion_port: int = DEFAULT_MOTION_PORT
    timeout_s: float = DEFAULT_TIMEOUT_S
    joint_unit: str = "rad"
    control_hz: float = DEFAULT_CONTROL_HZ

    def __post_init__(self) -> None:
        if not math.isfinite(self.control_hz) or not 1 / 3600 <= self.control_hz <= 50:
            raise ValueError("control_hz must produce a ServoJ duration within [0.02, 3600] seconds")


def parse_dobot_response(raw: str) -> DobotResponse:
    text = raw.strip().strip("\x00")
    command = None
    if "," in text:
        prefix, rest = text.split(",", 1)
        try:
            error_id = int(prefix)
        except ValueError:
            error_id = None
            payload = text
        else:
            payload = rest
            if "," in rest:
                payload, command = rest.rsplit(",", 1)
                command = command.strip() or None
            return DobotResponse(error_id=error_id, payload=payload.strip(), command=command, raw=text)
    return DobotResponse(error_id=None, payload=text, command=command, raw=text)


def make_joint_command(joints_deg: np.ndarray | list[float], *, duration_s: float = 1.0 / DEFAULT_CONTROL_HZ) -> str:
    array = np.asarray(joints_deg, dtype=np.float64)
    if array.shape != (6,) or not np.all(np.isfinite(array)):
        raise ValueError("joints_deg must be a finite 6-vector")
    if not math.isfinite(duration_s) or not 0.02 <= duration_s <= 3600:
        raise ValueError("ServoJ duration must be within [0.02, 3600] seconds")
    args = ",".join(f"{value:.6f}" for value in array)
    return f"ServoJ({args},{duration_s:.6f},gain={DEFAULT_SERVO_GAIN})"


class DobotTcpClient:
    """Synchronous TCP client for one Dobot Dashboard or Motion port."""

    def __init__(
        self,
        host: str,
        port: int,
        *,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        socket_factory=socket.socket,
    ) -> None:
        self.host = host
        self.port = port
        self.timeout_s = timeout_s
        self.socket_factory = socket_factory
        self.sock: SocketLike | None = None

    @property
    def is_connected(self) -> bool:
        return self.sock is not None

    def connect(self) -> None:
        if self.sock is not None:
            return
        sock = self.socket_factory(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.settimeout(self.timeout_s)
            sock.connect((self.host, self.port))
        except BaseException:
            sock.close()
            raise
        self.sock = sock

    def close(self) -> None:
        sock, self.sock = self.sock, None
        if sock is not None:
            sock.close()

    def request(self, command: str, *, check_ack: bool = True) -> DobotResponse:
        if self.sock is None:
            raise ConnectionError("Dobot TCP client is not connected")
        wire = command if command.endswith("\n") else f"{command}\n"
        self.sock.sendall(wire.encode("ascii"))
        raw = self.sock.recv(4096).decode("ascii", errors="replace")
        response = parse_dobot_response(raw)
        if check_ack and response.error_id not in (None, 0):
            raise DobotProtocolError(f"Dobot command failed: {response.raw}")
        return response


@dataclass
class DobotTcpArm:
    """Dobot arm wrapper speaking Dashboard (29999) + Motion (30003) TCP protocols."""

    config: DobotArmConfig
    socket_factory: object = socket.socket
    dashboard: DobotTcpClient = field(init=False)
    motion: DobotTcpClient = field(init=False)

    def __post_init__(self) -> None:
        self.dashboard = DobotTcpClient(
            self.config.ip,
            self.config.dashboard_port,
            timeout_s=self.config.timeout_s,
            socket_factory=self.socket_factory,
        )
        self.motion = DobotTcpClient(
            self.config.ip,
            self.config.motion_port,
            timeout_s=self.config.timeout_s,
            socket_factory=self.socket_factory,
        )

    def connect(self) -> None:
        self.dashboard.connect()
        try:
            self.motion.connect()
        except BaseException:
            self.dashboard.close()
            raise

    def close(self) -> None:
        self.motion.close()
        self.dashboard.close()

    def enable(self) -> None:
        self.dashboard.request("EnableRobot()")

    def disable(self) -> None:
        self.dashboard.request("DisableRobot()")

    def clear_error(self) -> None:
        self.dashboard.request("ClearError()")

    def read_joints(self) -> np.ndarray:
        response = self.dashboard.request("GetAngle()")
        values = [float(match.group(0)) for match in _FLOAT_RE.finditer(response.payload)]
        if len(values) < 6:
            raise DobotProtocolError(f"Expected 6 joint values in Dobot response, got {response.raw!r}")
        joints = np.asarray(values[:6], dtype=np.float64)
        if not np.all(np.isfinite(joints)):
            raise DobotProtocolError(f"Non-finite joint values: {response.raw!r}")
        return np.deg2rad(joints) if self.config.joint_unit == "rad" else joints

    def move_joints(self, joints: np.ndarray | list[float]) -> None:
        array = np.asarray(joints, dtype=np.float64)
        if array.shape != (6,) or not np.all(np.isfinite(array)):
            raise ValueError("Dobot joint command must be a finite 6-vector")
        values = np.rad2deg(array) if self.config.joint_unit == "rad" else array
        if np.any(np.abs(values) > 360.0 * 4):
            raise ValueError("Dobot joint command outside plausible range")
        self.motion.request(make_joint_command(values, duration_s=1.0 / self.config.control_hz))


def _sms_checksum(payload: bytes) -> int:
    return (~sum(payload)) & 0xFF


class SmsStsGripperBus:
    """Protocol-0 Feetech SMS/STS bus with delayed pyserial import."""

    def __init__(
        self,
        *,
        port: str,
        motor_id: int,
        baudrate: int = 1_000_000,
        timeout_s: float = 0.1,
        serial_factory: Callable[..., Any] | None = None,
        monotonic_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        if not 0 <= motor_id < 0xFE:
            raise ValueError("motor_id must be in [0, 253]")
        self.port = port
        self.motor_id = motor_id
        self.baudrate = baudrate
        self.timeout_s = timeout_s
        self._serial_factory = serial_factory
        self._monotonic = monotonic_fn
        self._serial: Any | None = None
        self.model_number: int | None = None

    @property
    def is_connected(self) -> bool:
        return self._serial is not None and bool(getattr(self._serial, "is_open", True))

    def connect(self) -> int:
        if self.is_connected:
            assert self.model_number is not None
            return self.model_number
        factory = self._serial_factory or self._default_serial_factory
        serial_port = factory(port=self.port, baudrate=self.baudrate, timeout=self.timeout_s)
        self._serial = serial_port
        try:
            self._request(_SMS_PING)
            model_bytes = self.read_bytes(_SMS_MODEL_ADDRESS, 2)
            self.model_number = model_bytes[0] | (model_bytes[1] << 8)
            return self.model_number
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        serial_port, self._serial = self._serial, None
        self.model_number = None
        if serial_port is not None:
            serial_port.close()

    def read_position(self) -> int:
        data = self.read_bytes(_SMS_POS_ADDRESS, 2)
        raw = data[0] | (data[1] << 8)
        return -(raw & 0x7FFF) if (raw & 0x8000) else raw

    def write_position(self, position: int, *, speed: int = 4096, acceleration: int = 0) -> None:
        if not 0 <= position <= 0xFFFF:
            raise ValueError("position must fit in uint16")
        payload = bytes(
            [
                _SMS_ACCEL_ADDRESS,
                acceleration & 0xFF,
                position & 0xFF,
                position >> 8,
                0,
                0,
                speed & 0xFF,
                speed >> 8,
            ]
        )
        self._request(_SMS_WRITE, payload)

    def read_bytes(self, address: int, length: int) -> bytes:
        return self._request(_SMS_READ, bytes([address, length]), response_length=length)

    def _request(self, instruction: int, parameters: bytes = b"", *, response_length: int = 0) -> bytes:
        if not self.is_connected or self._serial is None:
            raise ConnectionError("SMS/STS gripper is not connected")
        length = len(parameters) + 2
        body = bytes([self.motor_id, length, instruction]) + parameters
        packet = _SMS_HEADER + body + bytes([_sms_checksum(body)])
        written = self._serial.write(packet)
        if written != len(packet):
            raise SmsStsProtocolError(f"Incomplete serial write to {self.port}: {written}/{len(packet)}")
        return self._read_status(response_length)

    def _read_status(self, response_length: int) -> bytes:
        assert self._serial is not None
        size = 6 + response_length
        deadline = self._monotonic() + self.timeout_s
        buf = bytearray()
        while len(buf) < size and self._monotonic() < deadline:
            chunk = self._serial.read(size - len(buf))
            if chunk:
                buf.extend(chunk)
        if len(buf) != size:
            raise SmsStsProtocolError(f"Timed out reading SMS/STS packet: {len(buf)}/{size}")
        packet = bytes(buf)
        if packet[:2] != _SMS_HEADER or packet[2] != self.motor_id:
            raise SmsStsProtocolError("Invalid SMS/STS header or motor ID")
        if packet[3] != response_length + 2 or packet[-1] != _sms_checksum(packet[2:-1]):
            raise SmsStsProtocolError("Invalid SMS/STS length or checksum")
        if packet[4]:
            raise SmsStsProtocolError(f"SMS/STS motor {self.motor_id} error {packet[4]}")
        return packet[5:-1]

    @staticmethod
    def _default_serial_factory(**kwargs: Any) -> Any:
        try:
            import serial  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("pyserial is required for X-Trainer Feetech grippers") from exc
        return serial.Serial(**kwargs)


@dataclass(frozen=True)
class FeetechGripperConfig:
    port: str
    motor_id: int
    name: str = "gripper"
    min_position: int = 2048
    max_position: int = 3052
    baudrate: int = 1_000_000
    timeout_s: float = 0.1


class FeetechGripper:
    """Normalized [0, 1] Feetech gripper wrapper."""

    def __init__(self, config: FeetechGripperConfig, *, bus_factory: Callable[..., Any] | None = None) -> None:
        if config.max_position <= config.min_position:
            raise ValueError("Invalid gripper position range")
        self.config = config
        self._bus_factory = bus_factory or SmsStsGripperBus
        self._bus: Any | None = None

    def connect(self) -> None:
        if self._bus is not None:
            return
        bus = self._bus_factory(
            port=self.config.port,
            motor_id=self.config.motor_id,
            baudrate=self.config.baudrate,
            timeout_s=self.config.timeout_s,
        )
        bus.connect()
        self._bus = bus

    def close(self) -> None:
        bus, self._bus = self._bus, None
        if bus is not None:
            bus.close()

    def read(self) -> float:
        if self._bus is None:
            raise ConnectionError("Feetech gripper is not connected")
        raw = float(self._bus.read_position())
        span = self.config.max_position - self.config.min_position
        return float(np.clip((raw - self.config.min_position) / span, 0.0, 1.0))

    def write(self, normalized_position: float) -> None:
        if self._bus is None:
            raise ConnectionError("Feetech gripper is not connected")
        if not math.isfinite(normalized_position):
            raise ValueError("Gripper command must be finite")
        clamped = float(np.clip(normalized_position, 0.0, 1.0))
        raw = int(round(self.config.min_position + clamped * (self.config.max_position - self.config.min_position)))
        self._bus.write_position(raw)


@dataclass(frozen=True)
class RealSenseCameraConfig:
    name: str
    serial: str
    width: int = 640
    height: int = 480
    fps: int = 30
    warmup_frames: int = 10


def _find_realsense_device(rs_mod: Any, serial: str) -> tuple[Any | None, list[str]]:
    """Return the matching pyrealsense2 device for `serial` and all visible serials."""
    visible: list[str] = []
    matched: Any | None = None
    context_cls = getattr(rs_mod, "context", None)
    camera_info = getattr(rs_mod, "camera_info", None)
    serial_key = getattr(camera_info, "serial_number", None) if camera_info is not None else None
    if not callable(context_cls) or serial_key is None:
        return None, visible
    ctx = context_cls()
    for dev in ctx.query_devices():
        try:
            supports = getattr(dev, "supports", None)
            if callable(supports) and not supports(serial_key):
                continue
            dev_serial = str(dev.get_info(serial_key))
        except Exception:
            continue
        visible.append(dev_serial)
        if dev_serial == serial and matched is None:
            matched = dev
    return matched, visible


class _PyRealSense2Camera:
    """Lightweight pyrealsense2 RGB reader with background fresh-frame buffering."""

    def __init__(
        self,
        *,
        serial_number_or_name: str,
        fps: int,
        width: int,
        height: int,
        camera_name: str = "",
        rs_module: Any | None = None,
        reset_wait_s: float = 2.5,
        wait_timeout_ms: int = 500,
    ) -> None:
        self.serial = str(serial_number_or_name)
        self.camera_name = str(camera_name)
        self.fps = int(fps)
        self.width = int(width)
        self.height = int(height)
        self._rs_module = rs_module
        self._reset_wait_s = max(0.0, float(reset_wait_s))
        self.wait_timeout_ms = max(50, int(wait_timeout_ms))
        self._pipeline: Any | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._cond = threading.Condition()
        self._latest_rgb: np.ndarray | None = None
        self._latest_ts: float = 0.0
        self._seq: int = 0
        self._reader_error: BaseException | None = None

    @property
    def _label(self) -> str:
        return f"{self.camera_name}({self.serial})" if self.camera_name else self.serial

    def _import_realsense(self) -> Any:
        if self._rs_module is not None:
            return self._rs_module
        try:
            import pyrealsense2 as rs  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("pyrealsense2 is required for RealSense cameras") from exc
        return rs

    def hardware_reset(self) -> bool:
        """Issue a USB hardware_reset() on the target RealSense device if visible."""
        try:
            rs = self._import_realsense()
            dev, _ = _find_realsense_device(rs, self.serial)
        except Exception:
            return False
        if dev is None or not callable(getattr(dev, "hardware_reset", None)):
            return False
        try:
            dev.hardware_reset()
        except Exception:
            return False
        if self._reset_wait_s > 0.0:
            time.sleep(self._reset_wait_s)
        return True

    def _start_pipeline(self, rs: Any) -> None:
        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(self.serial)
        config.enable_stream(rs.stream.color, self.width, self.height, rs.format.rgb8, self.fps)
        pipeline.start(config)
        self._pipeline = pipeline
        self._stop_event.clear()
        with self._cond:
            self._latest_rgb = None
            self._latest_ts = 0.0
            self._reader_error = None
        self._thread = threading.Thread(
            target=self._reader_loop,
            name=f"realsense-{self.serial}",
            daemon=True,
        )
        self._thread.start()

    def connect(self) -> None:
        if self._pipeline is not None:
            return
        rs = self._import_realsense()
        if callable(getattr(rs, "context", None)) and getattr(rs, "camera_info", None) is not None:
            dev, visible = _find_realsense_device(rs, self.serial)
            if dev is None:
                visible_str = ", ".join(visible) if visible else "none"
                raise RuntimeError(
                    f"RealSense {self._label} is not connected on USB (visible serials: {visible_str}). "
                    "Check the USB-C cable/hub connection and wait 2s before retrying."
                )
        try:
            self._start_pipeline(rs)
        except RuntimeError as first_exc:
            self.disconnect()
            if not self.hardware_reset():
                raise RuntimeError(f"Failed to start RealSense {self._label}: {first_exc}") from first_exc
            try:
                self._start_pipeline(rs)
            except Exception as retry_exc:
                self.disconnect()
                raise RuntimeError(
                    f"Failed to start RealSense {self._label} even after hardware_reset(): {retry_exc}"
                ) from retry_exc

    def _reader_loop(self) -> None:
        pipeline = self._pipeline
        while not self._stop_event.is_set() and pipeline is not None:
            try:
                frames = pipeline.wait_for_frames(timeout_ms=self.wait_timeout_ms)
                if self._stop_event.is_set():
                    break
                color = frames.get_color_frame()
                if not color:
                    continue
                rgb = np.asanyarray(color.get_data()).astype(np.uint8, copy=True)
                with self._cond:
                    self._latest_rgb = rgb
                    self._latest_ts = time.monotonic()
                    self._seq += 1
                    self._reader_error = None
                    self._cond.notify_all()
            except Exception as exc:
                if self._stop_event.is_set():
                    break
                with self._cond:
                    self._reader_error = exc
                time.sleep(0.05)

    def read(self, *, timeout_s: float = 5.0) -> np.ndarray:
        deadline = time.monotonic() + timeout_s
        with self._cond:
            if self._stop_event.is_set() or self._pipeline is None:
                raise RuntimeError(f"RealSense {self._label} is disconnected")
            target_seq = self._seq + 1
            while self._seq < target_seq:
                if self._stop_event.is_set() or self._pipeline is None:
                    raise RuntimeError(f"RealSense {self._label} disconnected during read")
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    if self._reader_error is not None:
                        raise RuntimeError(f"RealSense {self._label} read failed: {self._reader_error}") from self._reader_error
                    raise TimeoutError(f"Timed out waiting for RealSense {self._label} frame")
                self._cond.wait(timeout=remaining)
            assert self._latest_rgb is not None
            return self._latest_rgb.copy()

    def read_latest(self, *, max_age_ms: float = 100.0) -> np.ndarray:
        max_age_s = max(0.0, float(max_age_ms) / 1000.0)
        with self._cond:
            if self._latest_rgb is not None and (time.monotonic() - self._latest_ts) <= max_age_s:
                return self._latest_rgb.copy()
        return self.read(timeout_s=max(1.0, max_age_s + 0.5))

    def disconnect(self) -> None:
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        thread, self._thread = self._thread, None
        if thread is not None:
            join_timeout = max(2.0, float(self.wait_timeout_ms) / 1000.0 + 1.0)
            thread.join(timeout=join_timeout)
        pipeline, self._pipeline = self._pipeline, None
        if pipeline is not None:
            try:
                pipeline.stop()
            except Exception:
                pass


class RealSenseCamera:
    """Thin RealSense camera wrapper with delayed SDK import."""

    def __init__(self, config: RealSenseCameraConfig, *, camera_factory=None, camera_config_factory=None) -> None:
        self.config = config
        self._camera_factory = camera_factory
        self._camera_config_factory = camera_config_factory
        self._camera = None

    def connect(self) -> None:
        if self._camera is not None:
            return
        if self._camera_factory and self._camera_config_factory:
            cam_cls, cfg_cls = self._camera_factory, self._camera_config_factory
            cam = cam_cls(
                cfg_cls(
                    serial_number_or_name=self.config.serial,
                    fps=self.config.fps,
                    width=self.config.width,
                    height=self.config.height,
                )
            )
        else:
            try:
                from lerobot.cameras.realsense import RealSenseCamera as LeRobotRS, RealSenseCameraConfig as LeRobotRSConfig

                cam_cls = self._camera_factory or LeRobotRS
                cfg_cls = self._camera_config_factory or LeRobotRSConfig
                cam = cam_cls(
                    cfg_cls(
                        serial_number_or_name=self.config.serial,
                        fps=self.config.fps,
                        width=self.config.width,
                        height=self.config.height,
                    )
                )
            except ImportError:
                cam = _PyRealSense2Camera(
                    serial_number_or_name=self.config.serial,
                    fps=self.config.fps,
                    width=self.config.width,
                    height=self.config.height,
                    camera_name=self.config.name,
                )
        cam.connect()
        try:
            for _ in range(max(0, self.config.warmup_frames)):
                cam.read()
        except BaseException as exc:
            cam.disconnect()
            reset_fn = getattr(cam, "hardware_reset", None)
            if callable(reset_fn) and reset_fn():
                try:
                    cam.connect()
                    for _ in range(max(0, self.config.warmup_frames)):
                        cam.read()
                except BaseException as retry_exc:
                    cam.disconnect()
                    raise RuntimeError(
                        f"Failed to connect/warmup RealSense {self.config.name}({self.config.serial}) "
                        f"after hardware_reset(): {retry_exc}"
                    ) from retry_exc
            else:
                raise RuntimeError(
                    f"Failed to warmup RealSense {self.config.name}({self.config.serial}): {exc}"
                ) from exc
        self._camera = cam

    def read_rgb(self) -> np.ndarray:
        if self._camera is None:
            raise ConnectionError("RealSense camera is not connected")
        image = np.asarray(self._camera.read_latest(max_age_ms=100))
        if image.ndim != 3 or image.shape[2] != 3:
            raise RuntimeError(f"Expected HxWx3 RGB frame, got {image.shape}")
        rgb = image.astype(np.uint8, copy=False)
        if self.config.name == "top":
            # Physical gantry top D405 is mounted 180 deg inverted; match canonical upright optical frame.
            rgb = rgb[::-1, ::-1]
        return np.ascontiguousarray(rgb, dtype=np.uint8)

    def close(self) -> None:
        cam, self._camera = self._camera, None
        if cam is not None:
            cam.disconnect()


def build_realsense_cameras(
    *,
    top_serial: str = TOP_CAMERA_SERIAL,
    left_wrist_serial: str = LEFT_WRIST_CAMERA_SERIAL,
    right_wrist_serial: str = RIGHT_WRIST_CAMERA_SERIAL,
    width: int = 640,
    height: int = 480,
    fps: int = 30,
    warmup_frames: int = 10,
) -> dict[str, RealSenseCamera]:
    return {
        name: RealSenseCamera(
            RealSenseCameraConfig(
                name=name,
                serial=serial,
                width=width,
                height=height,
                fps=fps,
                warmup_frames=warmup_frames,
            )
        )
        for name, serial in (
            ("top", top_serial),
            ("left_wrist", left_wrist_serial),
            ("right_wrist", right_wrist_serial),
        )
    }


# ---------------------------------------------------------------------------
# In-memory synthetic devices for --fake-hardware CLI runs and offline testing
# ---------------------------------------------------------------------------

class FakeDobotArm:
    """In-memory Dobot arm matching DobotTcpArm's interface."""

    def __init__(self, initial_joints: list[float] | None = None) -> None:
        self._lock = threading.Lock()
        self.connected = False
        self.enabled = False
        self.joints = np.asarray(initial_joints or [0.0, -0.3, 0.5, 0.0, 0.4, 0.0], dtype=np.float64)
        self.commands: list[list[float]] = []

    def connect(self) -> None:
        self.connected = True

    def close(self) -> None:
        self.connected = False

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False

    def read_joints(self) -> np.ndarray:
        with self._lock:
            return self.joints.copy()

    def move_joints(self, joints: np.ndarray | list[float]) -> None:
        arr = np.asarray(joints, dtype=np.float64)
        if arr.shape != (6,) or not np.all(np.isfinite(arr)):
            raise ValueError("Invalid 6-DOF joint command")
        with self._lock:
            if not self.enabled:
                raise RuntimeError("FakeDobotArm is not enabled")
            self.joints = arr.copy()
            self.commands.append(arr.tolist())


class FakeFeetechGripper:
    """In-memory normalized gripper matching FeetechGripper's interface."""

    def __init__(self, initial_opening: float = 1.0) -> None:
        self._lock = threading.Lock()
        self.connected = False
        self.opening = float(initial_opening)

    def connect(self) -> None:
        self.connected = True

    def close(self) -> None:
        self.connected = False

    def read(self) -> float:
        with self._lock:
            return self.opening

    def write(self, normalized_position: float) -> None:
        with self._lock:
            self.opening = float(np.clip(normalized_position, 0.0, 1.0))


class SyntheticXTrainerCamera:
    """Synthetic PIL RGB camera reflecting live joint/gripper state for --fake-hardware."""

    def __init__(
        self,
        name: str,
        state_provider: Callable[[], dict[str, Any]],
        *,
        width: int = 320,
        height: int = 240,
    ) -> None:
        self.name = name
        self._state_provider = state_provider
        self.width = width
        self.height = height
        self.connected = False

    def connect(self) -> None:
        self.connected = True

    def close(self) -> None:
        self.connected = False

    def read_rgb(self) -> np.ndarray:
        state = self._state_provider()
        image = Image.new("RGB", (self.width, self.height), color=(24, 28, 36))
        draw = ImageDraw.Draw(image)
        accent = (80, 175, 255) if "left" in self.name else (255, 160, 75) if "right" in self.name else (110, 210, 145)
        draw.rectangle([0, 0, self.width - 1, 24], fill=(14, 16, 22))
        draw.text((8, 6), f"XTRAINER {self.name.upper()} step={state['step']}", fill=accent)

        # Draw joint angle bars so each step produces a distinct, observable image.
        bars = state.get("left_joints", []) + state.get("right_joints", [])
        bar_w = max(8, (self.width - 40) // max(1, len(bars)))
        cy = self.height // 2 + 12
        for idx, angle in enumerate(bars):
            x0 = 20 + idx * bar_w
            x1 = x0 + bar_w - 4
            h = int(np.clip(angle * 22.0, -55, 55))
            color = (80, 175, 255) if idx < 6 else (255, 160, 75)
            y0, y1 = (cy - h, cy) if h >= 0 else (cy, cy - h)
            draw.rectangle([x0, y0, x1, max(y0 + 2, y1)], fill=color)
        draw.text(
            (10, self.height - 20),
            f"L_grip={state['left_gripper']:.2f} R_grip={state['right_gripper']:.2f}",
            fill=(230, 235, 240),
        )
        return np.asarray(image, dtype=np.uint8)
