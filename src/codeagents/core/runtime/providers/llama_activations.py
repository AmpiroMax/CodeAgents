"""Explicit local GGUF profiling provider. Only the selected worker imports llama_cpp."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Generator
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor, wait
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from threading import Lock
from typing import Any

from codeagents.core.cancellation import run_cancelled
from codeagents.core.config import ModelProfile
from codeagents.core.runtime.activation_capture import ActivationCapture
from codeagents.core.runtime.model_usage import track_model_call
from codeagents.core.runtime.providers.base import (
    BaseProvider,
    resolve_messages,
    resolve_tool_schemas,
    single_system_prompt,
)
from codeagents.core.schemas import Chat, FunctionSpec


_device_probe_lock = Lock()
_device_probe_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gguf-device")
_device_probe: Future[str] | None = None
_retry_device_probe_at = 0.0
_FIRST_PROBE_WAIT = 1.5


def _probe_auto_device() -> str:
    # Keep native libraries out of the HTTP process. No GGUF is opened.
    script = (
        "import llama_cpp\n"
        "from codeagents.core.runtime.instrumentation import auto_device\n"
        "print(auto_device(llama_cpp))"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True, text=True, check=True, timeout=20,
    )
    device = result.stdout.strip()
    if device not in ("metal", "cpu", "gpu"):
        raise ValueError("Unexpected GGUF device probe result.")
    return device


class LlamaActivationProvider(BaseProvider):
    kind = "llama_activations"

    def device_policy(self) -> str:
        device = self.quirks.get("device", "auto")
        if device not in ("auto", "cpu"):
            raise ValueError('GGUF profiling device must be "auto" or "cpu".')
        return device

    def display_device(self) -> str:
        if self.device_policy() == "cpu":
            return "cpu"
        global _device_probe, _retry_device_probe_at
        with _device_probe_lock:
            timeout = 0.0
            if _device_probe is None:
                if time.monotonic() < _retry_device_probe_at:
                    return "auto"
                _device_probe = _device_probe_pool.submit(_probe_auto_device)
                timeout = _FIRST_PROBE_WAIT
            probe = _device_probe
        if not probe.done() and not wait((probe,), timeout=timeout).done:
            return "auto"  # A later status request can use the completed probe.
        try:
            return probe.result()
        except (OSError, ValueError, subprocess.SubprocessError):
            with _device_probe_lock:
                if _device_probe is probe:
                    _device_probe = None
                    _retry_device_probe_at = time.monotonic() + 60
            return "auto"

    def source_model(self, name: str) -> str | None:
        """The Ollama tag whose local manifest supplies the GGUF, if configured."""
        ref = self.quirks.get("models", {}).get(name)
        if isinstance(ref, str) and ref.startswith("ollama:"):
            return ref.removeprefix("ollama:")
        return None

    def weights(self, name: str) -> Path:
        """Resolve the configured text GGUF without starting a worker."""
        from codeagents.core.runtime.llama_server import local_gguf

        path = self.quirks.get("models", {}).get(name)
        if not isinstance(path, str) or not path:
            raise ValueError(f"No local GGUF configured for {name}.")
        if path.startswith("ollama:"):
            return local_gguf(path.removeprefix("ollama:"))
        return local_gguf(name, path)

    def list_models(self) -> list[str]:
        available = []
        for name in self.quirks.get("models", {}):
            try:
                self.weights(name)
            except ValueError:
                continue
            available.append(name)
        return available

    def context_window_hint(self, model: ModelProfile) -> int:
        return model.context_tokens

    @staticmethod
    def dependency_issue() -> str | None:
        from codeagents.core.runtime.instrumentation import WHEEL_VERSION

        if os.getenv("LLAMA_CPP_LIB_PATH"):
            return "Activation capture requires the native libraries bundled with the wheel."
        try:
            installed = version("llama-cpp-python")
        except PackageNotFoundError:
            return f"Install llama-cpp-python=={WHEEL_VERSION} in the profiling API environment."
        if installed != WHEEL_VERSION:
            return f"Activation capture requires llama-cpp-python=={WHEEL_VERSION}; found {installed}."
        return None

    def capture_parameters(self, layer: int | None = None) -> dict[str, Any]:
        from codeagents.core.runtime.instrumentation import FFN_TENSORS

        layer = self.quirks.get("layer", 0) if layer is None else layer
        if type(layer) is not int or layer < 0:
            raise ValueError("Activation layer must be a non-negative integer.")
        tensor = self.quirks.get("tensor")
        if tensor is not None and tensor not in FFN_TENSORS:
            raise ValueError(f"Supported activation tensors: {', '.join(FFN_TENSORS)}.")
        neuron_start = self.quirks.get("neuron_start", 0)
        if type(neuron_start) is not int or neuron_start < 0:
            raise ValueError("neuron_start must be a non-negative integer.")
        capture_router = self.quirks.get("moe_router", True)
        if type(capture_router) is not bool:
            raise ValueError("moe_router must be true or false.")
        return {
            "layer": layer, "tensor": tensor, "neuron_start": neuron_start, "moe_router": capture_router,
        }

    @track_model_call(stream=True)
    def chat_stream(
        self,
        *,
        model: ModelProfile,
        chat: Chat | None = None,
        messages: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        tools: list[FunctionSpec] | None = None,
        tool_schemas: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
        activation_capture: ActivationCapture | None = None,
    ) -> Generator[dict[str, Any], None, None]:
        import multiprocessing

        from codeagents.core.runtime.instrumentation import run_worker

        capture = activation_capture or ActivationCapture.from_meta(chat.meta if chat else {})

        try:
            path = self.weights(model.name)
            device = self.device_policy()
            parameters = self.capture_parameters(capture.layer) if capture.enabled else {}
        except ValueError as exc:
            yield {"type": "error", "message": str(exc)}
            return
        messages, report = self._prepare_audio(model, resolve_messages(chat, messages))
        yield from self._audio_notice(model, report)
        request = {
            "path": str(path),
            "device": device,
            "activation_capture": capture.enabled,
            **parameters,
            "window": model.context_tokens,
            "messages": single_system_prompt(messages),
            "tools": resolve_tool_schemas(tools, tool_schemas),
            "temperature": model.temperature if temperature is None else temperature,
            "max_tokens": max_tokens,
            "chat_format": self.quirks.get("chat_format"),
        }
        ctx = multiprocessing.get_context("spawn")
        reader, writer = ctx.Pipe(duplex=False)
        process = ctx.Process(target=run_worker, args=(writer, request), daemon=True)
        started = time.monotonic()
        cancelled = run_cancelled.get()
        try:
            process.start()
            writer.close()
            while True:
                if cancelled and cancelled():
                    raise CancelledError()
                if self.config.timeout > 0 and time.monotonic() - started > self.config.timeout:
                    yield {"type": "error", "message": "Instrumented llama.cpp request timed out."}
                    break
                if reader.poll(0.2):
                    event = reader.recv()
                    yield event
                    if event["type"] == "done":
                        break
        except (EOFError, OSError) as exc:
            yield {
                "type": "error",
                "message": f"Instrumented llama.cpp worker interrupted: {exc!r}",
            }
        finally:
            reader.close()
            writer.close()
            if process.pid is not None:
                if process.is_alive():
                    process.terminate()
                process.join(2)
                if process.is_alive():
                    process.kill()
                    process.join()
            process.close()
