"""External Antigravity CLI (`agy`) agent backend connected over authenticated HTTP MCP."""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from typing import Any
from uuid import uuid4

from uni_robot_agent.agents.contracts import AgentCapabilities, AgentInterrupted, AgentResult
from uni_robot_agent.events import (
    AgentRunStarted,
    AssistantText,
    ReasoningSummary,
    ToolCall as ToolCallEvent,
)
from uni_robot_agent.execution.correlation import call_context
from uni_robot_agent.services.mcp.http import HttpMcpServer
from uni_robot_agent.services.mcp.results import encode_call_error, encode_call_result
from uni_robot_agent.telemetry.logging import get_logger

from .config import AgyCliConfig

logger = get_logger("agy_cli")

_MCP_LOCK_PATH = Path(tempfile.gettempdir()) / "uni_robot_agent_agy_mcp.lock"


@contextmanager
def _mcp_registry_lock():
    """Serialize `agy mcp add/remove` mutations across concurrent local runs."""
    lock_file = _MCP_LOCK_PATH.open("a+", encoding="utf-8")
    try:
        try:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        except ImportError:
            pass
        yield
    finally:
        try:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
        lock_file.close()


def _with_local_no_proxy(env: dict[str, str]) -> dict[str, str]:
    updated = dict(env)
    for key in ("NO_PROXY", "no_proxy"):
        existing = [item.strip() for item in updated.get(key, "").split(",") if item.strip()]
        for host in ("127.0.0.1", "localhost"):
            if host not in existing:
                existing.append(host)
        updated[key] = ",".join(existing)
    return updated


def _resolve_binary(binary: str) -> str:
    candidate = Path(binary).expanduser()
    if candidate.is_file():
        return str(candidate.resolve())
    found = shutil.which(binary)
    if found:
        return found
    raise FileNotFoundError(
        f"Antigravity CLI executable {binary!r} not found in PATH; install `agy` or pass --agy-binary"
    )


def _format_initial_images(images, directory: Path) -> list[str]:
    if not images:
        return []
    img_dir = directory / "initial_images"
    img_dir.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    for idx, image in enumerate(images):
        mime_raw = (image.mime_type or "image/png").lower()
        ext = ".jpg" if "jpeg" in mime_raw or "jpg" in mime_raw else ".webp" if "webp" in mime_raw else ".png" if "png" in mime_raw else ".img"
        safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in (image.name or f"image_{idx}"))
        out = img_dir / f"{idx:02d}_{safe_name}{ext}"
        out.write_bytes(image.data)
        paths.append(f"- {image.name or f'image_{idx}'}: {out}")
    return paths


def _build_combined_prompt(prompt, mcp_server_name: str, tool_names: list[str], image_lines: list[str]) -> str:
    tools_csv = ", ".join(f"`{name}`" for name in sorted(tool_names))
    preamble = (
        f"You are operating a robot episode through the MCP server `{mcp_server_name}`.\n"
        f"Available robot MCP tools on `{mcp_server_name}`: {tools_csv}.\n"
        "Operate the robot exclusively through these MCP tools; do not edit repository source code "
        "or bypass the environment service. You may use `read_file` to inspect saved camera "
        "images and calibration artifacts returned by the robot tools."
    )
    sections = [
        preamble,
        "=== SYSTEM INSTRUCTIONS ===\n" + prompt.system.strip(),
        "=== TASK ===\n" + prompt.user.strip(),
    ]
    if image_lines:
        sections.append("=== INITIAL OBSERVATION IMAGES ===\n" + "\n".join(image_lines))
    return "\n\n".join(sections) + "\n"


def _terminate_process(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.send_signal(signal.SIGINT)
        proc.wait(timeout=3.0)
        return
    except Exception:
        pass
    if proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=3.0)
            return
        except Exception:
            pass
    if proc.poll() is None:
        try:
            proc.kill()
            proc.wait(timeout=3.0)
        except Exception:
            pass


class AgyCliAgent(AgyCliConfig):
    """Run an external `agy` CLI process against the shared harness MCP server and executor."""

    name = "agy_cli"
    trace_format = "agy_cli_stream"
    capabilities = AgentCapabilities(tool_event_source="execution")

    def __init__(
        self,
        *,
        model: str,
        timeout_s: float | None = 10800,
        binary: str = "agy",
        print_timeout_s: int = 0,
        effort: str | None = None,
    ) -> None:
        self.model = model
        self.timeout_s = timeout_s
        self.binary = binary
        self.print_timeout_s = int(print_timeout_s)
        self.effort = effort

        self._lock = threading.RLock()
        self._started: float | None = None
        self._resolved_binary: str | None = None
        self._mcp: HttpMcpServer | None = None
        self._mcp_server_name: str | None = None
        self._mcp_registered = False
        self._proc: subprocess.Popen[str] | None = None
        self._bus = None
        self._executor = None
        self._cancelled = False
        self._stop_reason: str | None = None
        self._cleanup_error: str | None = None
        self._finish_submitted = False
        self._tool_calls = 0
        self._turns = 0
        self._conversation_id = ""
        self._texts: list[str] = []
        self._seen_thought_steps: set[int] = set()
        self._usage: dict[str, Any] = {}
        self._env: dict[str, str] = {}

    def model_runtime(self, profile: str, event_bus=None):
        del profile, event_bus
        raise RuntimeError("agy_cli uses native agy CLI authentication without a provider gateway")

    def finalize_without_provider(self, result: AgentResult, session_dir: Path | None) -> None:
        del result, session_dir

    def _handle_mcp_call(self, params: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._cancelled:
                return {
                    "content": [{"type": "text", "text": "Agent session has been cancelled"}],
                    "isError": True,
                }
            executor = self._executor
            bus = self._bus
        name, arguments = params.get("name", ""), params.get("arguments", {})
        if not isinstance(name, str) or not isinstance(arguments, dict):
            return {
                "content": [{"type": "text", "text": "Invalid tool name or arguments"}],
                "isError": True,
            }
        transport_call_id = "mcp_" + uuid4().hex
        with self._lock:
            self._tool_calls += 1
            step_num = self._tool_calls
        if bus is not None:
            bus.emit(
                ToolCallEvent(
                    tool_name=name,
                    arguments=arguments,
                    call_id=transport_call_id,
                    source_step=step_num,
                )
            )
        try:
            assert executor is not None
            with call_context(transport_call_id):
                result = executor.call(name, arguments)
            output = getattr(result, "output", None)
            if (
                name == "finish"
                and output is not None
                and output.success
                and isinstance(output.extra, dict)
                and output.extra.get("submitted") is True
            ):
                with self._lock:
                    self._finish_submitted = True
            encoded = encode_call_result(result)
        except Exception as error:  # noqa: BLE001 - tool errors return as MCP results.
            encoded = encode_call_error(error)
        encoded["_meta"] = {"uni_robot_agent/call_id": transport_call_id}
        return encoded

    def _register_mcp(self, binary: str, server_name: str, url: str, token: str) -> None:
        with _mcp_registry_lock():
            completed = subprocess.run(
                [
                    binary,
                    "mcp",
                    "add",
                    "--type",
                    "http",
                    "--header",
                    f"Authorization: Bearer {token}",
                    server_name,
                    url,
                ],
                env=self._env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if completed.returncode != 0:
                detail = (completed.stderr or completed.stdout or "").strip()
                raise RuntimeError(f"Failed to register temporary agy MCP server {server_name!r}: {detail}")
            with self._lock:
                self._mcp_registered = True

    def _unregister_mcp(self) -> str | None:
        with self._lock:
            if not self._mcp_registered or not self._resolved_binary or not self._mcp_server_name:
                return None
            binary = self._resolved_binary
            server_name = self._mcp_server_name
            self._mcp_registered = False
        try:
            with _mcp_registry_lock():
                completed = subprocess.run(
                    [binary, "mcp", "remove", server_name],
                    env=self._env or _with_local_no_proxy(os.environ),
                    capture_output=True,
                    text=True,
                    timeout=20,
                    check=False,
                )
            if completed.returncode != 0:
                detail = (completed.stderr or completed.stdout or "").strip()
                return f"Failed to remove temporary agy MCP server {server_name!r}: {detail}"
        except Exception as exc:  # noqa: BLE001
            return f"Failed to remove temporary agy MCP server {server_name!r}: {exc}"
        return None

    def _sync_transcript_thoughts(self) -> None:
        conv_id = self._conversation_id
        bus = self._bus
        if not conv_id or bus is None:
            return
        transcript = (
            Path.home()
            / ".gemini"
            / "antigravity-cli"
            / "brain"
            / conv_id
            / ".system_generated"
            / "logs"
            / "transcript.jsonl"
        )
        if not transcript.is_file():
            return
        try:
            lines = transcript.read_text(encoding="utf-8").splitlines()
        except OSError:
            return
        for line in lines:
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if entry.get("type") != "PLANNER_RESPONSE":
                continue
            step_idx = entry.get("step_index")
            if not isinstance(step_idx, int) or step_idx in self._seen_thought_steps:
                continue
            self._seen_thought_steps.add(step_idx)
            thinking = (entry.get("thinking") or "").strip()
            if thinking:
                bus.emit(ReasoningSummary(text=" ".join(thinking.split())))

    def _result(self, error: str | None = None) -> AgentResult:
        with self._lock:
            elapsed = time.monotonic() - self._started if self._started is not None else 0.0
            return AgentResult(
                success=bool(
                    self._finish_submitted
                    and not error
                    and not self._stop_reason
                    and not self._cleanup_error
                ),
                message="".join(self._texts).strip(),
                error=error,
                stop_reason=self._stop_reason,
                cleanup_error=self._cleanup_error,
                turns_used=self._turns,
                tool_calls=self._tool_calls,
                steps_used=self._turns + self._tool_calls,
                elapsed_s=elapsed,
                main_thread_id=self._conversation_id,
                trace_format=self.trace_format,
            )

    def cancel(self, reason: str) -> None:
        with self._lock:
            self._stop_reason = self._stop_reason or reason
            self._cancelled = True
            proc = self._proc
        if proc is not None and proc.poll() is None:
            _terminate_process(proc)

    def run(
        self,
        *,
        prompt,
        task: str,
        toolkit,
        executor,
        max_turns: int = 0,
        event_bus=None,
        session_dir: Path | None = None,
        model_endpoint: str | None = None,
        code_policy=None,
    ) -> AgentResult:
        del toolkit
        if code_policy is not None:
            raise ValueError("agy_cli currently supports tool_calling interaction only")
        if model_endpoint is not None:
            raise ValueError("agy_cli uses native agy CLI authentication without a model gateway")
        if session_dir is None:
            raise ValueError("agy_cli requires a session directory")
        if not prompt.system.strip():
            raise ValueError("Robot system prompt must not be empty")
        with self._lock:
            if self._started is not None:
                raise RuntimeError("AgyCliAgent instances support one episode")
            self._started = time.monotonic()
            self._bus = event_bus
            self._executor = executor

        directory = Path(session_dir).resolve() / self.name
        directory.mkdir(parents=True, exist_ok=True)
        scratch = Path(session_dir).resolve() / "scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        (directory / "system.md").write_text(prompt.system, encoding="utf-8")
        (directory / "user.md").write_text(prompt.user, encoding="utf-8")

        self._env = _with_local_no_proxy(os.environ)
        binary = _resolve_binary(self.binary)
        self._resolved_binary = binary

        token = uuid4().hex
        server_name = f"ura_{uuid4().hex[:8]}"
        self._mcp_server_name = server_name
        self._mcp = HttpMcpServer(
            executor,
            host="127.0.0.1",
            port=0,
            event_bus=event_bus,
            call_handler=self._handle_mcp_call,
            auth_token=token,
        )
        self._mcp.start()

        tool_names = [spec["name"] for spec in executor.get_tool_schemas()]
        image_lines = _format_initial_images(getattr(prompt, "images", ()), directory)
        combined_prompt = _build_combined_prompt(prompt, server_name, tool_names, image_lines)
        (directory / "combined_prompt.md").write_text(combined_prompt, encoding="utf-8")

        effective_timeout_s = self.print_timeout_s or (int(self.timeout_s) if self.timeout_s else 0)
        watchdog: threading.Timer | None = None
        stderr_chunks: list[str] = []

        try:
            self._register_mcp(binary, server_name, self._mcp.url, token)
            if event_bus is not None:
                event_bus.emit(
                    AgentRunStarted(
                        instruction=task,
                        model=self.model,
                        agent_backend=self.name,
                        tool_event_source=self.capabilities.tool_event_source,
                    )
                )

            cmd = [
                binary,
                "--dangerously-skip-permissions",
                "--disable-slash-commands",
                "--model",
                self.model,
                "--output-format",
                "stream-json",
            ]
            if self.effort:
                cmd.extend(["--effort", self.effort])
            if effective_timeout_s > 0:
                cmd.extend(["--print-timeout", f"{effective_timeout_s}s"])
            cmd.extend(["--print", combined_prompt])

            proc = subprocess.Popen(
                cmd,
                cwd=str(scratch),
                env=self._env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            with self._lock:
                self._proc = proc

            def _read_stderr():
                assert proc.stderr is not None
                with (directory / "stderr.log").open("w", encoding="utf-8") as err_log:
                    for line in proc.stderr:
                        err_log.write(line)
                        err_log.flush()
                        stderr_chunks.append(line)

            stderr_thread = threading.Thread(target=_read_stderr, name="agy-cli-stderr", daemon=True)
            stderr_thread.start()

            if self.timeout_s and self.timeout_s > 0:
                watchdog = threading.Timer(float(self.timeout_s), lambda: self.cancel("wall_time_limit"))
                watchdog.daemon = True
                watchdog.start()

            result_error: str | None = None
            assert proc.stdout is not None
            with (directory / "stream.jsonl").open("w", encoding="utf-8") as stream_log:
                for line in proc.stdout:
                    stream_log.write(line)
                    stream_log.flush()
                    raw = line.strip()
                    if not raw:
                        continue
                    try:
                        event = json.loads(raw)
                    except ValueError:
                        continue
                    if not isinstance(event, dict):
                        continue
                    if not self._conversation_id and isinstance(event.get("conversation_id"), str):
                        self._conversation_id = event["conversation_id"]

                    ev_kind = event.get("event")
                    if ev_kind == "step_update" and isinstance(event.get("step_update"), dict):
                        su = event["step_update"]
                        if not self._conversation_id and isinstance(su.get("conversation_id"), str):
                            self._conversation_id = su["conversation_id"]
                        if su.get("step_type") == "agent_response" and su.get("state") == "DONE":
                            with self._lock:
                                self._turns += 1
                                turns_now = self._turns
                            self._sync_transcript_thoughts()
                            delta = su.get("text_delta")
                            if isinstance(delta, str) and delta:
                                self._texts.append(delta)
                                if event_bus is not None:
                                    event_bus.emit(AssistantText(text=delta, turn=turns_now, agent_step=turns_now))
                            if max_turns > 0 and turns_now >= max_turns and not self._finish_submitted:
                                self.cancel("max_turns")
                    elif ev_kind == "result" and isinstance(event.get("result"), dict):
                        res_obj = event["result"]
                        if not self._conversation_id and isinstance(res_obj.get("conversation_id"), str):
                            self._conversation_id = res_obj["conversation_id"]
                        if isinstance(res_obj.get("usage"), dict):
                            self._usage = dict(res_obj["usage"])
                        resp_text = res_obj.get("response")
                        if isinstance(resp_text, str) and resp_text.strip() and not "".join(self._texts).strip():
                            self._texts.append(resp_text)
                            if event_bus is not None:
                                event_bus.emit(
                                    AssistantText(
                                        text=resp_text,
                                        turn=max(self._turns, 1),
                                        agent_step=max(self._turns, 1),
                                    )
                                )
                        if res_obj.get("status") == "ERROR" and not self._stop_reason:
                            result_error = str(res_obj.get("error") or "agy returned ERROR status")

            rc = proc.wait(timeout=15)
            stderr_thread.join(timeout=5)
            self._sync_transcript_thoughts()

            if rc != 0 and not self._stop_reason and not result_error:
                err_tail = "".join(stderr_chunks[-10:]).strip()
                result_error = f"agy exited with status {rc}" + (f": {err_tail}" if err_tail else "")

            (directory / "runtime.json").write_text(
                json.dumps(
                    {
                        "binary": binary,
                        "model": self.model,
                        "effort": self.effort,
                        "mcp_server_name": server_name,
                        "conversation_id": self._conversation_id,
                        "return_code": rc,
                        "turns": self._turns,
                        "tool_calls": self._tool_calls,
                        "finish_submitted": self._finish_submitted,
                        "stop_reason": self._stop_reason,
                        "usage": self._usage,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            return self._result(result_error)
        except KeyboardInterrupt:
            self.cancel("interrupted")
            raise AgentInterrupted(self._result("Interrupted by user"))
        except Exception as exc:  # noqa: BLE001
            self.cancel("agent_error")
            return self._result(f"{type(exc).__name__}: {exc}")
        finally:
            if watchdog is not None:
                watchdog.cancel()
            with self._lock:
                proc = self._proc
                self._proc = None
            if proc is not None:
                if proc.poll() is None:
                    _terminate_process(proc)
                for pipe in (proc.stdout, proc.stderr, proc.stdin):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except Exception:
                            pass
            rm_err = self._unregister_mcp()
            if rm_err:
                logger.warning(rm_err)
                with self._lock:
                    self._cleanup_error = self._cleanup_error or rm_err

    def close(self) -> None:
        errors: list[str] = []
        with self._lock:
            self._cancelled = True
            proc = self._proc
            self._proc = None
        if proc is not None and proc.poll() is None:
            _terminate_process(proc)
            if proc.poll() is None:
                errors.append("agy CLI subprocess did not terminate")
        rm_err = self._unregister_mcp()
        if rm_err:
            errors.append(rm_err)
        if self._mcp is not None:
            try:
                self._mcp.stop()
            except Exception as exc:  # noqa: BLE001
                errors.append(f"HttpMcpServer stop failed: {exc}")
            finally:
                self._mcp = None
        if errors:
            msg = "; ".join(errors)
            with self._lock:
                self._cleanup_error = self._cleanup_error or msg
            raise RuntimeError(msg)
