"""CUDA runtime via JetPack libcudart (no pycuda / cuda-python compile)."""

from __future__ import annotations

import ctypes
import numpy as np

# JetPack ships libcudart here
for _lib in ("libcudart.so", "/usr/local/cuda/lib64/libcudart.so"):
    try:
        _libcudart = ctypes.CDLL(_lib)
        break
    except OSError:
        _libcudart = None
else:
    raise ImportError("libcudart.so not found. Is JetPack CUDA installed?")

_cudaMemcpyHostToDevice = 1
_cudaMemcpyDeviceToHost = 2


def _check(err: int) -> None:
    if err != 0:
        raise RuntimeError(f"CUDA driver error code {err}")


def device_count() -> int:
    n = ctypes.c_int()
    _check(_libcudart.cudaGetDeviceCount(ctypes.byref(n)))
    return n.value


class CudaRuntime:
    def __init__(self, device: int = 0):
        _check(_libcudart.cudaSetDevice(device))
        self.stream = ctypes.c_void_p()
        _check(_libcudart.cudaStreamCreate(ctypes.byref(self.stream)))

    @property
    def stream_handle(self) -> int:
        return self.stream.value or 0

    def malloc(self, nbytes: int) -> int:
        ptr = ctypes.c_void_p()
        _check(_libcudart.cudaMalloc(ctypes.byref(ptr), nbytes))
        return ptr.value

    def free(self, ptr: int) -> None:
        _check(_libcudart.cudaFree(ctypes.c_void_p(ptr)))

    def memcpy_htod(self, dst: int, src: np.ndarray) -> None:
        src = np.ascontiguousarray(src)
        _check(
            _libcudart.cudaMemcpy(
                ctypes.c_void_p(dst),
                ctypes.c_void_p(int(src.ctypes.data)),
                src.nbytes,
                _cudaMemcpyHostToDevice,
            )
        )

    def memcpy_htod_async(self, dst: int, host: np.ndarray) -> None:
        host = np.ascontiguousarray(host)
        _check(
            _libcudart.cudaMemcpyAsync(
                ctypes.c_void_p(dst),
                ctypes.c_void_p(int(host.ctypes.data)),
                host.nbytes,
                _cudaMemcpyHostToDevice,
                self.stream,
            )
        )

    def memcpy_dtoh_async(self, host: np.ndarray, src: int) -> None:
        host = np.ascontiguousarray(host)
        _check(
            _libcudart.cudaMemcpyAsync(
                ctypes.c_void_p(int(host.ctypes.data)),
                ctypes.c_void_p(src),
                host.nbytes,
                _cudaMemcpyDeviceToHost,
                self.stream,
            )
        )

    def synchronize(self) -> None:
        _check(_libcudart.cudaStreamSynchronize(self.stream))
