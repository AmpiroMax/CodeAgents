"""Sample FFN neurons and selected MoE expert IDs during llama.cpp generation.

The optional worker uses the wheel's own ggml library and context ABI. No tensor
pointers survive the scheduler callback. One fresh context serves one request.
"""

from __future__ import annotations

import ctypes as C
import math
import os
import re
import sys
import uuid
from contextlib import closing
from pathlib import Path

from codeagents.core.runtime.providers.base import (
    collect_tool_call_deltas,
    emit_tool_calls,
    output_limit_event,
)

MAX_SAMPLES = 16
MAX_NEURONS = 8
MAX_ROUTER_SAMPLES = 256
MAX_EXPERT_IDS = 64
MAX_MARKER_SAMPLES = 8  # additional rows per tensor kind on the selected layer
LIVE_SAMPLE_INTERVAL = 64
WHEEL_VERSION = "0.3.38"
FFN_TENSORS = ("ffn_swiglu", "ffn_silu", "ffn_gelu")


def auto_device(package):
    if not package.llama_supports_gpu_offload():
        return "cpu"
    if sys.platform == "darwin" and b"MTL :" in package.llama_print_system_info():
        return "metal"
    return "gpu"


def decoder_layer_count(metadata):
    arch = metadata["general.architecture"]
    # Plain autoregressive inference only evaluates the decoder trunk.
    return int(metadata[f"{arch}.block_count"]) - int(metadata.get(f"{arch}.nextn_predict_layers", 0))


def _ggml_api(package):
    from llama_cpp._ctypes_extensions import load_shared_library

    lib = load_shared_library("ggml-base", Path(package.__file__).parent / "lib")
    for name, result, args in (
        ("ggml_get_name", C.c_char_p, [C.c_void_p]),
        ("ggml_backend_tensor_get", None, [C.c_void_p, C.c_void_p, C.c_size_t, C.c_size_t]),
    ):
        function = getattr(lib, name)
        function.argtypes = args
        function.restype = result
    return lib


class TensorHeader(C.Structure):
    """Prefix of ggml_tensor from the headers shipped with the pinned wheel."""

    _fields_ = [
        ("type", C.c_int),
        ("buffer", C.c_void_p),
        ("ne", C.c_int64 * 4),
        ("nb", C.c_size_t * 4),
    ]


class ActivationSampler:
    def __init__(self, ggml, layer, send, *, tensor=None, neuron_start=0, full_rows=False):
        self.ggml = ggml
        self.layer = layer
        self.tensor_names = (tensor,) if tensor else FFN_TENSORS
        self.ffn_layers = {f"{name}-{layer}".encode(): layer for name in self.tensor_names}
        self.neuron_start = neuron_start
        self.full_rows = full_rows
        self.request_id = uuid.uuid4().hex
        self.stats_by_tensor = {}
        self.send = send
        self.samples = self.values = 0
        self.focus_samples = 0
        self.last_ffn_index = {}
        self.router_layers = {}
        self.router_samples = self.router_ids = self.top_k = 0
        self.last_layer = -1
        self.last_router_index = {}
        self.error = None
        self.markers = {}
        self.marker = None
        self.extra_ffn = self.extra_router = 0

    def configure_markers(self, model):
        for marker in ("</think>", "<tool_call>"):
            encoded = marker.encode()
            ids = model.tokenize(encoded, add_bos=False, special=True)
            if len(ids) == 1 and model.detokenize(ids, special=True) == encoded:
                self.markers[ids[0]] = marker

    def configure_layers(self, metadata, capture_router):
        arch = metadata["general.architecture"]
        blocks = decoder_layer_count(metadata)
        if not 0 <= self.layer < blocks:
            raise ValueError(f"Activation layer {self.layer} is outside the {blocks} decoder layers.")
        self.last_layer = blocks - 1
        if self.full_rows:
            self.ffn_layers = {
                f"{name}-{i}".encode(): i for i in range(blocks) for name in self.tensor_names
            }
        if capture_router:
            self.top_k = int(metadata.get(f"{arch}.expert_used_count", 0))
            if 0 < self.top_k <= MAX_EXPERT_IDS:
                self.router_layers = {f"ffn_moe_topk-{i}".encode(): i for i in range(blocks)}

    def observe(self, tensor, ask, *, first, end, batch_size, phase):
        """Final prompt row or current decode row. Never copy an entire tensor."""
        rows = end - first
        if self.error or not 0 < rows <= batch_size:
            return not ask
        index = end - 1
        marker_ffn = self.marker and self.extra_ffn < MAX_MARKER_SAMPLES
        marker_router = self.marker and self.extra_router < MAX_MARKER_SAMPLES
        periodic = self.full_rows and phase == "decode" and index % LIVE_SAMPLE_INTERVAL == 0
        overview = self.full_rows and (phase == "prefill" or periodic)
        focus_ffn = self.focus_samples < MAX_SAMPLES or marker_ffn
        want_ffn = overview or focus_ffn or periodic
        want_router = self.router_layers and (self.router_samples < MAX_ROUTER_SAMPLES or marker_router or periodic)
        if not (want_ffn or want_router):
            return not ask
        name = self.ggml.ggml_get_name(tensor)
        router_layer = self.router_layers.get(name) if want_router else None
        if router_layer is not None:
            if self.router_samples >= MAX_ROUTER_SAMPLES and not periodic and router_layer != self.layer:
                return not ask
            if self.last_router_index.get(router_layer) == index:
                return not ask
            layer = router_layer
        elif want_ffn and name in self.ffn_layers:
            layer = self.ffn_layers[name]
            if (layer != self.layer and not overview) or self.last_ffn_index.get(layer) == index:
                return not ask
        else:
            return not ask

        header = TensorHeader.from_address(tensor)
        width, token_rows, outer2, outer3 = header.ne
        # With logits_all=False the last block can gather the final output row
        # before evaluating its FFN. This worker runs a single sequence.
        if token_rows != rows and not (layer == self.last_layer and token_rows == 1):
            return not ask
        if outer2 != 1 or outer3 != 1 or header.nb[0] != 4:
            return not ask
        if router_layer is not None:
            if header.type != 26 or width != self.top_k:  # GGML_TYPE_I32
                return not ask
            start, count, element = 0, self.top_k, C.c_int32
        else:
            start = self.neuron_start
            count = min(MAX_NEURONS, width - start)
            if header.type != 0 or count <= 0:  # GGML_TYPE_F32
                return not ask
            element = C.c_float
            if self.full_rows and width <= 131072:
                start, count = 0, width
        if ask:
            return True
        buffer = (element * count)()
        # nb[1] is the token stride. A top-k view can retain the byte stride
        # of the full sorted expert list, which is larger than k * sizeof(ID).
        offset = (token_rows - 1) * header.nb[1] + start * header.nb[0]
        self.ggml.ggml_backend_tensor_get(tensor, buffer, offset, C.sizeof(buffer))
        event = {
            "type": "activation_sample",
            "request_id": self.request_id,
            "layer": layer,
            "tensor": name.decode(),
            "token_index": index,
            "phase": phase,
        }
        if self.marker is not None:
            event["marker"] = self.marker
        if router_layer is not None:
            self.last_router_index[layer] = index
            ids = list(buffer)
            if any(i < 0 for i in ids):
                return True
            self.send(dict(event, sample_kind="moe_router", expert_ids=ids, neurons=[]))
            if marker_router and self.router_samples >= MAX_ROUTER_SAMPLES and layer == self.layer:
                self.extra_router += 1
            self.router_samples += 1
            self.router_ids += len(ids)
        else:
            self.last_ffn_index[layer] = index
            if self.full_rows and count == width:
                from codeagents.core.runtime.activation_stats import ActivationRowStats

                if name not in self.stats_by_tensor:
                    self.stats_by_tensor[name] = ActivationRowStats(width)
                stats = self.stats_by_tensor[name].observe(buffer)
                if stats is not None:
                    event["row_stats"] = stats
                start = self.neuron_start
                buffer = buffer[start:start + MAX_NEURONS]
            neurons = [
                {"index": i, "value": x} for i, x in enumerate(buffer, start) if math.isfinite(x)
            ]
            if neurons:
                self.send(dict(event, sample_kind="ffn", neurons=neurons))
                if layer == self.layer:
                    if marker_ffn and self.focus_samples >= MAX_SAMPLES:
                        self.extra_ffn += 1
                    self.focus_samples += 1
                self.samples += 1
                self.values += len(neurons)
        return True


def _request_model(package, sampler=None):
    from llama_cpp import llama_cpp as api

    class CountedLlama(package.Llama):
        prompt_tokens = 0
        completion_tokens = 0

        def eval(self, tokens):
            if not self.prompt_tokens:
                self.prompt_tokens = self.n_tokens + len(tokens)
            return super().eval(tokens)

        def generate(self, *args, **kwargs):
            for token in super().generate(*args, **kwargs):
                if not api.llama_vocab_is_eog(self._model.vocab, token):
                    self.completion_tokens += 1
                yield token

    if sampler is None:
        return CountedLlama

    class SampledLlama(CountedLlama):
        eval_end = 0
        phase = "prefill"

        @property
        def context_params(self):
            return self._params

        @context_params.setter
        def context_params(self, params):
            # The high-level chat formatter constructs its context from these
            # params. Install on this instance before llama_init_from_model.
            self._callback = api.ggml_backend_sched_eval_callback(self._observe)
            params.cb_eval = self._callback
            self._params = params

        def _observe(self, tensor, ask, _user_data):
            if not self.eval_end:
                return not ask
            try:
                return sampler.observe(
                    tensor,
                    ask,
                    first=self.n_tokens,
                    end=self.eval_end,
                    batch_size=self.n_batch,
                    phase=self.phase,
                )
            except Exception as exc:  # noqa: BLE001
                # ctypes cannot propagate exceptions across a C callback.
                sampler.error = str(exc)
                return not ask

        def eval(self, tokens):
            self.eval_end = self.n_tokens + len(tokens)
            self.phase = "decode" if self.prompt_tokens else "prefill"
            # This row processes the emitted delimiter. It predicts the next
            # token, so it must not be labelled as the cause of the delimiter.
            sampler.marker = sampler.markers.get(tokens[0]) if self.prompt_tokens and len(tokens) == 1 else None
            try:
                return super().eval(tokens)
            finally:
                self.eval_end = 0
                sampler.marker = None

    return SampledLlama


def _complete(package, request, send):
    device = request["device"]
    if device == "auto":
        device = auto_device(package)
    offload = device != "cpu"
    sampler = None
    if request.get("activation_capture") is True:
        sampler = ActivationSampler(
            _ggml_api(package),
            request["layer"],
            send,
            tensor=request["tensor"],
            neuron_start=request["neuron_start"],
            full_rows=True,
        )
    model_cls = _request_model(package, sampler)
    # Match physical and logical batch sizes so n_tokens identifies the first
    # row, even for prompts spanning several calls to llama_decode.
    with closing(
        model_cls(
            model_path=request["path"],
            n_ctx=request["window"],
            n_batch=256,
            n_ubatch=256,
            n_gpu_layers=-1 if offload else 0,
            offload_kqv=offload,
            op_offload=None if offload else False,
            chat_format=request["chat_format"],
            verbose=False,
        )
    ) as model:
        if sampler is not None:
            sampler.configure_layers(model.metadata, request["moe_router"])
            sampler.configure_markers(model)
        chunks = model.create_chat_completion(
            messages=request["messages"],
            tools=request["tools"],
            stream=True,
            temperature=request["temperature"],
            max_tokens=request["max_tokens"],
        )
        calls = {}
        finish = None
        for chunk in chunks:
            for choice in chunk["choices"]:
                delta = choice["delta"]
                if reasoning := delta.get("reasoning_content") or delta.get("reasoning"):
                    send({"type": "thinking", "content": reasoning})
                if delta.get("content"):
                    send({"type": "delta", "content": delta["content"]})
                for event in collect_tool_call_deltas(delta.get("tool_calls") or [], calls):
                    send(event)
                finish = choice.get("finish_reason") or finish
        for event in emit_tool_calls(calls):
            send(event)
        prompt, output = model.prompt_tokens, model.completion_tokens
        usage = {
            "type": "context_usage",
            "prompt_tokens": prompt,
            "completion_tokens": output,
            "total_tokens": prompt + output,
            "context_window": model.n_ctx(),
            "runtime_context_window": model.n_ctx(),
        }
        if sampler is not None:
            if sampler.top_k and not sampler.router_samples:
                send({"type": "notice", "level": "warn", "message": "No supported MoE top-k ID rows observed."})
            if not (sampler.samples or sampler.router_samples) or sampler.error:
                detail = sampler.error or f"No matching F32 FFN rows/neurons at layer {sampler.layer}."
                send({"type": "notice", "level": "warn", "message": detail})
            usage.update(
                activation_samples=sampler.samples + sampler.router_samples,
                activation_values=sampler.values,
                router_samples=sampler.router_samples,
                router_expert_ids=sampler.router_ids,
            )
        send(usage)
        if finish == "length":
            send(output_limit_event(prompt, output, model.n_ctx()))


def run_worker(writer, request):
    with writer:
        try:
            if os.getenv("LLAMA_CPP_LIB_PATH"):
                raise ValueError(
                    "Activation capture requires the native libraries bundled with the wheel."
                )
            import llama_cpp

            if llama_cpp.__version__ != WHEEL_VERSION:
                raise ValueError(
                    f"Activation capture requires llama-cpp-python=={WHEEL_VERSION}; found {llama_cpp.__version__}"
                )
            _complete(llama_cpp, request, writer.send)
        except ValueError as exc:
            error = {"type": "error", "message": str(exc)}
            overflow = re.fullmatch(
                r"Requested tokens \((\d+)\) exceed context window of (\d+)", str(exc)
            )
            if overflow:
                error.update(
                    code="context_overflow",
                    prompt_tokens=int(overflow[1]),
                    context_window=int(overflow[2]),
                )
            writer.send(error)
        except ImportError as exc:
            writer.send(
                {
                    "type": "error",
                    "message": f"Install llama-cpp-python=={WHEEL_VERSION} "
                    f"in the profiling API environment ({exc}).",
                }
            )
        except Exception as exc:  # noqa: BLE001 - serialize worker failures for the stream
            writer.send({"type": "error", "message": str(exc)})
        writer.send({"type": "done"})
