"""Zero-extra-dependency MessagePack, JPEG, and RFC 6455 binary WebSocket wire codec for X-Trainer."""
from __future__ import annotations

import base64
import hashlib
import io
import math
import os
import socket
import struct
from typing import Any
from urllib.parse import urlsplit

import numpy as np
from PIL import Image

PROTOCOL_VERSION = 1
SCHEMA_VERSION = 1
MAX_PAYLOAD_BYTES = 64 * 1024 * 1024
MAX_ARRAY_BYTES = 48 * 1024 * 1024
MAX_ARRAY_NDIM = 5
MAX_ARRAY_ELEMENTS = 64 * 1024 * 1024

NDARRAY_MARKER = "__xtrainer_ndarray__"
JPEG_RGB_ENCODING = "jpeg_rgb"
JPEG_IMAGE_MARKER = "__xtrainer_jpeg_rgb__"
_SUPPORTED_KINDS = {"b", "i", "u", "f"}
_WS_GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


class XTrainerProtocolError(ValueError):
    """Raised when an X-Trainer MessagePack or WebSocket frame violates the contract."""


# ---------------------------------------------------------------------------
# Pure-Python MessagePack fallback (used when `msgpack` is not installed)
# ---------------------------------------------------------------------------

def _mp_pack(obj: Any, out: bytearray) -> None:
    if obj is None:
        out.append(0xC0)
    elif isinstance(obj, bool):
        out.append(0xC3 if obj else 0xC2)
    elif isinstance(obj, int):
        if 0 <= obj <= 0x7F:
            out.append(obj)
        elif -32 <= obj < 0:
            out.append(obj & 0xFF)
        elif 0 <= obj <= 0xFF:
            out.extend((0xCC, obj))
        elif 0 <= obj <= 0xFFFF:
            out.append(0xCD)
            out.extend(struct.pack(">H", obj))
        elif 0 <= obj <= 0xFFFFFFFF:
            out.append(0xCE)
            out.extend(struct.pack(">I", obj))
        elif 0 <= obj <= 0xFFFFFFFFFFFFFFFF:
            out.append(0xCF)
            out.extend(struct.pack(">Q", obj))
        elif -128 <= obj < 0:
            out.append(0xD0)
            out.extend(struct.pack(">b", obj))
        elif -32768 <= obj < 0:
            out.append(0xD1)
            out.extend(struct.pack(">h", obj))
        elif -2147483648 <= obj < 0:
            out.append(0xD2)
            out.extend(struct.pack(">i", obj))
        elif -9223372036854775808 <= obj < 0:
            out.append(0xD3)
            out.extend(struct.pack(">q", obj))
        else:
            raise XTrainerProtocolError(f"Integer out of MessagePack 64-bit range: {obj}")
    elif isinstance(obj, float):
        out.append(0xCB)
        out.extend(struct.pack(">d", obj))
    elif isinstance(obj, (bytes, bytearray, memoryview)):
        raw = bytes(obj)
        n = len(raw)
        if n <= 0xFF:
            out.extend((0xC4, n))
        elif n <= 0xFFFF:
            out.append(0xC5)
            out.extend(struct.pack(">H", n))
        elif n <= 0xFFFFFFFF:
            out.append(0xC6)
            out.extend(struct.pack(">I", n))
        else:
            raise XTrainerProtocolError("Binary payload exceeds 4GiB")
        out.extend(raw)
    elif isinstance(obj, str):
        raw = obj.encode("utf-8")
        n = len(raw)
        if n <= 31:
            out.append(0xA0 | n)
        elif n <= 0xFF:
            out.extend((0xD9, n))
        elif n <= 0xFFFF:
            out.append(0xDA)
            out.extend(struct.pack(">H", n))
        elif n <= 0xFFFFFFFF:
            out.append(0xDB)
            out.extend(struct.pack(">I", n))
        else:
            raise XTrainerProtocolError("String payload exceeds 4GiB")
        out.extend(raw)
    elif isinstance(obj, (list, tuple)):
        n = len(obj)
        if n <= 15:
            out.append(0x90 | n)
        elif n <= 0xFFFF:
            out.append(0xDC)
            out.extend(struct.pack(">H", n))
        elif n <= 0xFFFFFFFF:
            out.append(0xDD)
            out.extend(struct.pack(">I", n))
        else:
            raise XTrainerProtocolError("Array exceeds 4GiB items")
        for item in obj:
            _mp_pack(item, out)
    elif isinstance(obj, dict):
        n = len(obj)
        if n <= 15:
            out.append(0x80 | n)
        elif n <= 0xFFFF:
            out.append(0xDE)
            out.extend(struct.pack(">H", n))
        elif n <= 0xFFFFFFFF:
            out.append(0xDF)
            out.extend(struct.pack(">I", n))
        else:
            raise XTrainerProtocolError("Map exceeds 4GiB items")
        for k, v in obj.items():
            _mp_pack(k, out)
            _mp_pack(v, out)
    else:
        raise XTrainerProtocolError(f"Unsupported MessagePack type: {type(obj).__name__}")


def _mp_unpack(buf: memoryview, offset: int) -> tuple[Any, int]:
    if offset >= len(buf):
        raise XTrainerProtocolError("Truncated MessagePack stream")
    tag = buf[offset]
    offset += 1
    if tag <= 0x7F:
        return tag, offset
    if tag >= 0xE0:
        return tag - 256, offset
    if 0x80 <= tag <= 0x8F:
        return _mp_unpack_map(buf, offset, tag & 0x0F)
    if 0x90 <= tag <= 0x9F:
        return _mp_unpack_array(buf, offset, tag & 0x0F)
    if 0xA0 <= tag <= 0xBF:
        n = tag & 0x1F
        return _mp_read_str(buf, offset, n)
    if tag == 0xC0:
        return None, offset
    if tag == 0xC2:
        return False, offset
    if tag == 0xC3:
        return True, offset
    if tag == 0xC4:
        n = buf[offset]
        return _mp_read_bytes(buf, offset + 1, n)
    if tag == 0xC5:
        (n,) = struct.unpack_from(">H", buf, offset)
        return _mp_read_bytes(buf, offset + 2, n)
    if tag == 0xC6:
        (n,) = struct.unpack_from(">I", buf, offset)
        return _mp_read_bytes(buf, offset + 4, n)
    if tag == 0xCA:
        (val,) = struct.unpack_from(">f", buf, offset)
        return val, offset + 4
    if tag == 0xCB:
        (val,) = struct.unpack_from(">d", buf, offset)
        return val, offset + 8
    if tag == 0xCC:
        return buf[offset], offset + 1
    if tag == 0xCD:
        (val,) = struct.unpack_from(">H", buf, offset)
        return val, offset + 2
    if tag == 0xCE:
        (val,) = struct.unpack_from(">I", buf, offset)
        return val, offset + 4
    if tag == 0xCF:
        (val,) = struct.unpack_from(">Q", buf, offset)
        return val, offset + 8
    if tag == 0xD0:
        (val,) = struct.unpack_from(">b", buf, offset)
        return val, offset + 1
    if tag == 0xD1:
        (val,) = struct.unpack_from(">h", buf, offset)
        return val, offset + 2
    if tag == 0xD2:
        (val,) = struct.unpack_from(">i", buf, offset)
        return val, offset + 4
    if tag == 0xD3:
        (val,) = struct.unpack_from(">q", buf, offset)
        return val, offset + 8
    if tag == 0xD9:
        n = buf[offset]
        return _mp_read_str(buf, offset + 1, n)
    if tag == 0xDA:
        (n,) = struct.unpack_from(">H", buf, offset)
        return _mp_read_str(buf, offset + 2, n)
    if tag == 0xDB:
        (n,) = struct.unpack_from(">I", buf, offset)
        return _mp_read_str(buf, offset + 4, n)
    if tag == 0xDC:
        (n,) = struct.unpack_from(">H", buf, offset)
        return _mp_unpack_array(buf, offset + 2, n)
    if tag == 0xDD:
        (n,) = struct.unpack_from(">I", buf, offset)
        return _mp_unpack_array(buf, offset + 4, n)
    if tag == 0xDE:
        (n,) = struct.unpack_from(">H", buf, offset)
        return _mp_unpack_map(buf, offset + 2, n)
    if tag == 0xDF:
        (n,) = struct.unpack_from(">I", buf, offset)
        return _mp_unpack_map(buf, offset + 4, n)
    raise XTrainerProtocolError(f"Unsupported MessagePack tag: 0x{tag:02x}")


def _mp_read_bytes(buf: memoryview, offset: int, n: int) -> tuple[bytes, int]:
    end = offset + n
    if end > len(buf):
        raise XTrainerProtocolError("Truncated MessagePack bin payload")
    return bytes(buf[offset:end]), end


def _mp_read_str(buf: memoryview, offset: int, n: int) -> tuple[str, int]:
    end = offset + n
    if end > len(buf):
        raise XTrainerProtocolError("Truncated MessagePack str payload")
    return bytes(buf[offset:end]).decode("utf-8"), end


def _mp_unpack_array(buf: memoryview, offset: int, count: int) -> tuple[list[Any], int]:
    items: list[Any] = []
    for _ in range(count):
        item, offset = _mp_unpack(buf, offset)
        items.append(item)
    return items, offset


def _mp_unpack_map(buf: memoryview, offset: int, count: int) -> tuple[dict[Any, Any], int]:
    result: dict[Any, Any] = {}
    for _ in range(count):
        key, offset = _mp_unpack(buf, offset)
        val, offset = _mp_unpack(buf, offset)
        result[key] = val
    return result, offset


def _packb(encoded: Any) -> bytes:
    try:
        import msgpack  # type: ignore[import-not-found]
        return msgpack.packb(encoded, use_bin_type=True)
    except ModuleNotFoundError:
        out = bytearray()
        _mp_pack(encoded, out)
        return bytes(out)


def _unpackb(buffer: bytes) -> Any:
    try:
        import msgpack  # type: ignore[import-not-found]
        return msgpack.unpackb(buffer, raw=False)
    except ModuleNotFoundError:
        val, end = _mp_unpack(memoryview(buffer), 0)
        if end != len(buffer):
            raise XTrainerProtocolError("Trailing bytes after MessagePack payload")
        return val


# ---------------------------------------------------------------------------
# NumPy array and JPEG codec compatible with X-Trainer-Pi05-Lerobot
# ---------------------------------------------------------------------------

def _validate_array(array: np.ndarray) -> np.ndarray:
    if array.dtype.kind not in _SUPPORTED_KINDS:
        raise XTrainerProtocolError(f"Unsupported array dtype: {array.dtype}")
    if array.ndim > MAX_ARRAY_NDIM:
        raise XTrainerProtocolError(f"Array has too many dimensions: {array.ndim}")
    if any(dim < 0 for dim in array.shape):
        raise XTrainerProtocolError(f"Invalid array shape: {array.shape}")
    if array.size > MAX_ARRAY_ELEMENTS:
        raise XTrainerProtocolError(f"Array has too many elements: {array.size}")
    if array.nbytes > MAX_ARRAY_BYTES:
        raise XTrainerProtocolError(f"Array is too large: {array.nbytes} bytes")
    return np.ascontiguousarray(array)


def _encode(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        array = _validate_array(value)
        return {
            NDARRAY_MARKER: True,
            "dtype": array.dtype.str,
            "shape": list(array.shape),
            "data": array.tobytes(order="C"),
        }
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _encode(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode(item) for item in value]
    return value


def _decode(value: Any) -> Any:
    if isinstance(value, dict):
        if value.get(NDARRAY_MARKER):
            return _decode_array(value)
        return {key: _decode(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode(item) for item in value]
    return value


def _decode_array(payload: dict[str, Any]) -> np.ndarray:
    try:
        dtype = np.dtype(payload["dtype"])
        shape = tuple(int(dim) for dim in payload["shape"])
        data = payload["data"]
    except (KeyError, TypeError, ValueError) as exc:
        raise XTrainerProtocolError("Invalid ndarray payload") from exc
    if not isinstance(data, (bytes, bytearray)):
        raise XTrainerProtocolError("ndarray data must be bytes")
    if dtype.kind not in _SUPPORTED_KINDS:
        raise XTrainerProtocolError(f"Unsupported array dtype: {dtype}")
    if len(shape) > MAX_ARRAY_NDIM or any(dim < 0 for dim in shape):
        raise XTrainerProtocolError(f"Invalid array shape: {shape}")
    expected = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize if shape else dtype.itemsize
    if expected != len(data):
        raise XTrainerProtocolError(f"ndarray byte length mismatch: expected {expected}, got {len(data)}")
    array = np.frombuffer(data, dtype=dtype).reshape(shape)
    return _validate_array(array).copy()


def dumps(payload: dict[str, Any], *, max_payload_bytes: int = MAX_PAYLOAD_BYTES) -> bytes:
    """Serialize a dictionary with X-Trainer NumPy array markers."""
    packed = _packb(_encode(payload))
    if len(packed) > max_payload_bytes:
        raise XTrainerProtocolError(f"Payload too large: {len(packed)} bytes")
    return packed


def loads(buffer: bytes, *, max_payload_bytes: int = MAX_PAYLOAD_BYTES) -> dict[str, Any]:
    """Deserialize a MessagePack payload and restore NumPy arrays."""
    if not isinstance(buffer, (bytes, bytearray)):
        raise XTrainerProtocolError("Payload must be bytes")
    if len(buffer) > max_payload_bytes:
        raise XTrainerProtocolError(f"Payload too large: {len(buffer)} bytes")
    unpacked = _unpackb(bytes(buffer))
    if not isinstance(unpacked, dict):
        raise XTrainerProtocolError("Payload must be a map")
    return _decode(unpacked)


def preprocess_top_image(image: np.ndarray) -> np.ndarray:
    """Match X-Trainer-Pi05-Lerobot top-camera 20% border crop and resize (frame arrives already upright)."""
    array = np.asarray(image)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"Top camera image must be uint8 HxWx3, got {array.dtype} {array.shape}")
    height, width, _ = array.shape
    top_px = max(0, min(int(0.2 * height), height - 1))
    bottom_px = max(0, min(int(0.2 * height), height - 1 - top_px))
    left_px = max(0, min(int(0.2 * width), width - 1))
    right_px = max(0, min(int(0.2 * width), width - 1 - left_px))
    cropped = array[top_px : height - bottom_px, left_px : width - right_px]
    resized = np.asarray(
        Image.fromarray(cropped).resize((width, height), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    return np.ascontiguousarray(resized)


def encode_jpeg_rgb(image: np.ndarray, quality: int = 85) -> dict[str, Any]:
    """Encode a uint8 RGB array using X-Trainer's JPEG marker."""
    array = np.asarray(image)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"JPEG input must be uint8 HxWx3 RGB, got {array.dtype} {array.shape}")
    if not 1 <= quality <= 100:
        raise ValueError("JPEG quality must be in [1, 100]")
    stream = io.BytesIO()
    Image.fromarray(array).save(stream, format="JPEG", quality=quality)
    return {JPEG_IMAGE_MARKER: True, "data": stream.getvalue()}


def decode_jpeg_rgb(payload: dict[str, Any]) -> np.ndarray:
    """Decode an X-Trainer JPEG marker payload back into uint8 RGB."""
    data = payload.get("data")
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise XTrainerProtocolError("JPEG payload requires non-empty bytes")
    with Image.open(io.BytesIO(bytes(data))) as img:
        return np.ascontiguousarray(np.asarray(img.convert("RGB"), dtype=np.uint8))


def encode_policy_images(payload: dict[str, Any], quality: int) -> dict[str, Any]:
    images = payload.get("images")
    if not isinstance(images, dict) or quality <= 0:
        return payload
    copied = dict(payload)
    copied["images"] = {name: encode_jpeg_rgb(np.asarray(img), quality) for name, img in images.items()}
    return copied


# ---------------------------------------------------------------------------
# Synchronous RFC 6455 binary WebSocket client
# ---------------------------------------------------------------------------

class XTrainerWebSocketClient:
    """Synchronous RFC 6455 client speaking X-Trainer's binary MessagePack protocol."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout_s: float = 30.0,
        image_jpeg_quality: int = 85,
        max_payload_bytes: int = MAX_PAYLOAD_BYTES,
    ) -> None:
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if not 0 <= image_jpeg_quality <= 100:
            raise ValueError("image_jpeg_quality must be in [0, 100]")
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.image_jpeg_quality = int(image_jpeg_quality)
        self.max_payload_bytes = int(max_payload_bytes)
        self._sock: socket.socket | None = None
        self._rx = bytearray()
        self.metadata: dict[str, Any] | None = None

    def connect(self) -> dict[str, Any]:
        if self._sock is not None:
            assert self.metadata is not None
            return self.metadata
        parsed = urlsplit(self.base_url)
        if parsed.scheme not in {"ws", "http"} or not parsed.hostname:
            raise ValueError("X-Trainer policy URL must use ws:// or http:// (trusted LAN only)")
        host = parsed.hostname
        port = parsed.port or 80
        path = parsed.path.rstrip("/")
        if not path:
            path = "/ws"
        elif not path.endswith("/ws"):
            path = f"{path}/ws"

        sock = socket.create_connection((host, port), timeout=self.timeout_s)
        try:
            key = base64.b64encode(os.urandom(16)).decode("ascii")
            request = (
                f"GET {path} HTTP/1.1\r\n"
                f"Host: {host}:{port}\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {key}\r\n"
                "Sec-WebSocket-Version: 13\r\n"
                "\r\n"
            ).encode("ascii")
            sock.sendall(request)
            self._sock = sock
            self._rx.clear()

            header_bytes = self._read_http_headers()
            lines = header_bytes.decode("latin-1").split("\r\n")
            if not lines or " 101 " not in lines[0]:
                raise XTrainerProtocolError(f"WebSocket upgrade failed: {lines[0] if lines else 'empty'}")
            headers = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            expected_accept = base64.b64encode(hashlib.sha1(key.encode("ascii") + _WS_GUID).digest()).decode("ascii")
            if headers.get("sec-websocket-accept") != expected_accept:
                raise XTrainerProtocolError("Invalid Sec-WebSocket-Accept from server")

            handshake = loads(self._recv_binary_frame(), max_payload_bytes=self.max_payload_bytes)
            self._raise_for_error(handshake)
            metadata = handshake.get("metadata")
            if not isinstance(metadata, dict):
                raise XTrainerProtocolError("Server handshake is missing metadata")
            self.metadata = metadata
            return metadata
        except BaseException:
            self.close()
            raise

    def reset(self) -> dict[str, Any]:
        return self._request({"type": "reset"})

    def infer(self, payload: dict[str, Any]) -> dict[str, Any]:
        encodings = self.metadata.get("image_encodings", []) if self.metadata else []
        if self.image_jpeg_quality > 0 and JPEG_RGB_ENCODING in encodings:
            payload = encode_policy_images(payload, self.image_jpeg_quality)
        response = self._request({"type": "infer", "payload": payload})
        result = response.get("payload")
        if not isinstance(result, dict):
            raise XTrainerProtocolError("infer response payload must be a map")
        return result

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._sock is None:
            raise RuntimeError("XTrainerWebSocketClient is not connected")
        wire_payload = {"protocol_version": PROTOCOL_VERSION, **payload}
        self._send_frame(0x02, dumps(wire_payload, max_payload_bytes=self.max_payload_bytes))
        response = loads(self._recv_binary_frame(), max_payload_bytes=self.max_payload_bytes)
        self._raise_for_error(response)
        return response

    def close(self) -> None:
        sock, self._sock = self._sock, None
        self._rx.clear()
        if sock is not None:
            try:
                # Best-effort close frame (masked, FIN=1, opcode=0x8).
                mask = os.urandom(4)
                sock.sendall(bytes([0x88, 0x80]) + mask)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass

    def _read_http_headers(self) -> bytes:
        assert self._sock is not None
        while True:
            idx = self._rx.find(b"\r\n\r\n")
            if idx != -1:
                header = bytes(self._rx[:idx])
                del self._rx[: idx + 4]
                return header
            if len(self._rx) > 65536:
                raise XTrainerProtocolError("HTTP upgrade header too large")
            chunk = self._sock.recv(4096)
            if not chunk:
                raise XTrainerProtocolError("Connection closed during WebSocket upgrade")
            self._rx.extend(chunk)

    def _recv_exact(self, size: int) -> bytes:
        assert self._sock is not None
        while len(self._rx) < size:
            chunk = self._sock.recv(max(4096, size - len(self._rx)))
            if not chunk:
                raise XTrainerProtocolError("WebSocket connection closed unexpectedly")
            self._rx.extend(chunk)
        data = bytes(self._rx[:size])
        del self._rx[:size]
        return data

    def _send_frame(self, opcode: int, data: bytes) -> None:
        assert self._sock is not None
        length = len(data)
        header = bytearray([0x80 | (opcode & 0x0F)])
        if length < 126:
            header.append(0x80 | length)
        elif length <= 0xFFFF:
            header.append(0x80 | 126)
            header.extend(struct.pack(">H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack(">Q", length))
        mask = os.urandom(4)
        header.extend(mask)
        masked = (np.frombuffer(data, dtype=np.uint8) ^ np.frombuffer(mask, dtype=np.uint8)[np.arange(length) & 3]).tobytes()
        self._sock.sendall(bytes(header) + masked)

    def _recv_binary_frame(self) -> bytes:
        message = bytearray()
        expect_binary = True
        while True:
            b1, b2 = self._recv_exact(2)
            fin = bool(b1 & 0x80)
            opcode = b1 & 0x0F
            masked = bool(b2 & 0x80)
            length = b2 & 0x7F
            if length == 126:
                (length,) = struct.unpack(">H", self._recv_exact(2))
            elif length == 127:
                (length,) = struct.unpack(">Q", self._recv_exact(8))
            if length > self.max_payload_bytes:
                raise XTrainerProtocolError(f"WebSocket frame exceeds {self.max_payload_bytes} bytes")
            mask_key = self._recv_exact(4) if masked else b""
            payload = self._recv_exact(length)
            if masked:
                payload = (
                    np.frombuffer(payload, dtype=np.uint8)
                    ^ np.frombuffer(mask_key, dtype=np.uint8)[np.arange(length) & 3]
                ).tobytes()

            if opcode == 0x09:  # Ping -> Pong
                self._send_frame(0x0A, payload)
                continue
            if opcode == 0x0A:  # Pong
                continue
            if opcode == 0x08:  # Close
                raise XTrainerProtocolError("Server closed WebSocket connection")
            if opcode == 0x01:
                raise XTrainerProtocolError("Expected binary WebSocket frame, got text")
            if opcode not in (0x00, 0x02):
                raise XTrainerProtocolError(f"Unsupported WebSocket opcode: 0x{opcode:02x}")
            if expect_binary and opcode != 0x02:
                raise XTrainerProtocolError("Expected initial binary frame")
            expect_binary = False
            message.extend(payload)
            if len(message) > self.max_payload_bytes:
                raise XTrainerProtocolError("Assembled WebSocket message exceeds limit")
            if fin:
                return bytes(message)

    @staticmethod
    def _raise_for_error(response: dict[str, Any]) -> None:
        if response.get("ok") is False:
            error = response.get("error") or {}
            raise XTrainerProtocolError(f"{error.get('code', 'error')}: {error.get('message', 'unknown error')}")
