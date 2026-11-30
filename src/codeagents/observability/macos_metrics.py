"""Unprivileged macOS thermal state and Apple Silicon frequency sampling."""

from __future__ import annotations

import ctypes as c
import os
import plistlib
import re
import struct
import subprocess
import sys
import threading
from functools import cache
from typing import Any

_UTF8 = 0x08000100
_IDLE = frozenset({"IDLE", "DOWN", "OFF"})
_THERMAL_STATES = {0: "nominal", 1: "fair", 2: "serious", 3: "critical"}


def _bind(lib: c.CDLL, name: str, result: Any, *args: Any) -> Any:
    fn = getattr(lib, name)
    fn.restype = result
    fn.argtypes = args
    return fn


@cache
def _load_library(path: str) -> c.CDLL:
    # CDLL(path) opens the framework while holding the GIL. Calling dlopen
    # through a CDLL function lets the metrics thread keep running during dyld setup.
    dlopen = _bind(c.CDLL(None), "dlopen", c.c_void_p, c.c_char_p, c.c_int)
    handle = dlopen(os.fsencode(path), os.RTLD_LOCAL | os.RTLD_NOW)
    if not handle:
        raise OSError(f"Cannot load {path}")
    return c.CDLL(path, handle=handle)


def _thermal_reader():
    _load_library("/System/Library/Frameworks/Foundation.framework/Foundation")
    objc = _load_library("/usr/lib/libobjc.A.dylib")
    cls = _bind(objc, "objc_getClass", c.c_void_p, c.c_char_p)(b"NSProcessInfo")
    selector = _bind(objc, "sel_registerName", c.c_void_p, c.c_char_p)
    send = _bind(objc, "objc_msgSend", c.c_void_p, c.c_void_p, c.c_void_p)
    process = send(cls, selector(b"processInfo"))
    thermal = selector(b"thermalState")
    return lambda: _THERMAL_STATES.get(send(process, thermal) or 0) if process else None


def _frequency_tables() -> dict[str, list[int]]:
    chip = subprocess.check_output(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], timeout=1)
    # Only use this PMGR layout where the table ids and units are known.
    if not re.match(rb"Apple M[1-3](?:\s|$)", chip):
        return {}
    registry = subprocess.check_output(["/usr/sbin/ioreg", "-a", "-r", "-n", "pmgr", "-d", "1"], timeout=2)
    nodes = plistlib.loads(registry)
    if not isinstance(nodes, list):
        return {}
    tables = {"PCPU": "voltage-states5-sram", "GPU": "voltage-states9"}
    for node in nodes:
        if isinstance(node, dict) and any(key in node for key in tables.values()):
            result = {}
            for group, key in tables.items():
                raw = node.get(key)
                if isinstance(raw, bytes) and len(raw) % 8 == 0:
                    result[group] = [hz // 1_000_000 for hz, _ in struct.iter_unpack("<II", raw) if hz]
            return result
    return {}


class _IOReportFrequencies:
    def __init__(self, tables: dict[str, list[int]]) -> None:
        # IOReport is optional. A missing symbol or unfamiliar state table
        # leaves the corresponding frequency unavailable.
        io = _load_library("/usr/lib/libIOReport.dylib")
        cf = _load_library("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        ptr, uint = c.c_void_p, c.c_uint64
        string = _bind(cf, "CFStringCreateWithCString", ptr, ptr, c.c_char_p, c.c_uint32)
        self._release = _bind(cf, "CFRelease", None, ptr)
        self._lookup = _bind(cf, "CFDictionaryGetValue", ptr, ptr, ptr)
        self._count = _bind(cf, "CFArrayGetCount", c.c_long, ptr)
        self._at = _bind(cf, "CFArrayGetValueAtIndex", ptr, ptr, c.c_long)
        self._text = _bind(cf, "CFStringGetCString", c.c_ubyte, ptr, c.c_char_p, c.c_long, c.c_uint32)
        self._group = _bind(io, "IOReportChannelGetGroup", ptr, ptr)
        self._name = _bind(io, "IOReportChannelGetChannelName", ptr, ptr)
        self._state_count = _bind(io, "IOReportStateGetCount", c.c_int32, ptr)
        self._state_name = _bind(io, "IOReportStateGetNameForIndex", ptr, ptr, c.c_int32)
        self._residency = _bind(io, "IOReportStateGetResidency", c.c_int64, ptr, c.c_int32)
        self._sample = _bind(io, "IOReportCreateSamples", ptr, ptr, ptr, ptr)
        copy = _bind(io, "IOReportCopyChannelsInGroup", ptr, ptr, ptr, uint, uint, uint)
        merge = _bind(io, "IOReportMergeChannels", None, ptr, ptr, ptr)
        subscribe = _bind(io, "IOReportCreateSubscription", ptr, ptr, ptr, c.POINTER(ptr), uint, ptr)
        self._tables = tables
        self._previous: dict[tuple[str, str], list[tuple[int, int]]] = {}
        self._key = string(None, b"IOReportChannels", _UTF8)
        self._channels: int | None = None
        self._subscription: int | None = None
        self._subscribed_channels = ptr()
        try:
            for group, subgroup in ((b"CPU Stats", b"CPU Core Performance States"), (b"GPU Stats", b"GPU Performance States")):
                group_ref = string(None, group, _UTF8)
                subgroup_ref = string(None, subgroup, _UTF8)
                try:
                    channels = copy(group_ref, subgroup_ref, 0, 0, 0)
                finally:
                    self._release(group_ref)
                    self._release(subgroup_ref)
                if channels and self._channels:
                    merge(self._channels, channels, None)
                    self._release(channels)
                elif channels:
                    self._channels = channels
            if not self._channels or not self._lookup(self._channels, self._key):
                raise RuntimeError("IOReport frequency channels unavailable")
            self._subscription = subscribe(None, self._channels, c.byref(self._subscribed_channels), 0, None)
            if not self._subscription:
                raise RuntimeError("IOReport frequency subscription unavailable")
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        # Some systems return the original channel dictionary in the out parameter.
        for pointer in dict.fromkeys((self._subscription, self._subscribed_channels.value, self._channels, self._key)):
            if pointer:
                self._release(pointer)
        self._subscription = self._channels = self._key = None
        self._subscribed_channels.value = None

    def _read_text(self, pointer: int | None) -> str:
        buffer = c.create_string_buffer(96)
        if pointer and self._text(pointer, buffer, len(buffer), _UTF8):
            return buffer.value.decode("ascii", errors="replace")
        return ""

    def _states(self, sample: int) -> dict[tuple[str, str], list[tuple[int, int]]]:
        result = {}
        channels = self._lookup(sample, self._key)
        if not channels:
            return result
        for index in range(self._count(channels)):
            item = self._at(channels, index)
            name = self._read_text(self._name(item))
            group = self._read_text(self._group(item))
            if group == "CPU Stats" and "PCPU" in name:
                table = "PCPU"
            elif group == "GPU Stats" and name.endswith("GPUPH"):
                table = "GPU"
            else:
                continue
            freqs = self._tables.get(table, [])
            if not freqs:
                continue
            active = [i for i in range(self._state_count(item))
                      if (state := self._read_text(self._state_name(item, i))) and state not in _IDLE]
            if len(active) == len(freqs) or (table == "GPU" and len(active) > len(freqs)):
                # Some GPUs expose extra P-state counters absent from PMGR.
                # Keep their residency so we can omit samples that use them.
                result[(table, name)] = [
                    (freqs[index] if index < len(freqs) else 0, self._residency(item, state))
                    for index, state in enumerate(active)
                ]
        return result

    def read(self) -> tuple[float | None, float | None]:
        sample = self._sample(self._subscription, self._channels, None)
        if not sample:
            return None, None
        try:
            current = self._states(sample)
        finally:
            self._release(sample)
        weighted = {"PCPU": 0, "GPU": 0}
        residency = weighted.copy()
        incomplete: set[str] = set()
        for key, states in current.items():
            previous = self._previous.get(key)
            if previous is None or len(previous) != len(states):
                continue
            changes = [(mhz, new - old) for (mhz, new), (_, old) in zip(states, previous)]
            if any(delta < 0 for _, delta in changes):
                continue
            bucket = key[0]
            for mhz, delta in changes:
                if not mhz and delta:
                    incomplete.add(bucket)
                weighted[bucket] += mhz * delta
                residency[bucket] += delta
        self._previous = current

        def average(group: str) -> float | None:
            if group in incomplete or not residency[group]:
                return None
            return round(weighted[group] / residency[group], 1)

        return average("PCPU"), average("GPU")


class MacTelemetrySampler:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._setup: object | None = None
        self._thermal = None
        self._frequencies: _IOReportFrequencies | None = None

    def _initialize(self, setup: object) -> None:
        thermal = None
        frequencies = None
        try:
            thermal = _thermal_reader()
        except (OSError, AttributeError):
            pass
        try:
            tables = _frequency_tables()
            if tables:
                frequencies = _IOReportFrequencies(tables)
        except (OSError, ValueError, AttributeError, RuntimeError, subprocess.SubprocessError):
            pass
        with self._lock:
            if self._setup is setup:
                self._thermal = thermal
                self._frequencies = frequencies
            elif frequencies is not None:
                frequencies.close()

    def close(self) -> None:
        with self._lock:
            if self._frequencies is not None:
                self._frequencies.close()
            self._frequencies = self._thermal = self._setup = None

    def read(self) -> dict[str, Any]:
        with self._lock:
            if sys.platform == "darwin" and self._setup is None:
                self._setup = object()
                # Framework loading and the PMGR query happen off the metrics timer.
                threading.Thread(target=self._initialize, args=(self._setup,),
                                 name="codeagents-mac-metrics", daemon=True).start()
            state = self._thermal() if self._thermal else None
            cpu, gpu = self._frequencies.read() if self._frequencies else (None, None)
        sources = []
        if state is not None:
            sources.append("NSProcessInfo")
        if cpu is not None or gpu is not None:
            sources.append("IOReport (active residency; CPU uses performance cores)")
        return {
            "thermal_state": state, "cpu_frequency_mhz": cpu, "gpu_frequency_mhz": gpu,
            "source": " + ".join(sources) or None,
        }
