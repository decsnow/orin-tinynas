#!/usr/bin/env python3
"""OrinEngine — TinyEngine-inspired TensorRT inference wrapper."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np

try:
    import tensorrt as trt
except ImportError as exc:
    raise ImportError(
        "tensorrt required. Activate conda env: conda activate orin-tinynas"
  ) from exc

from deploy.cuda_runtime import CudaRuntime


class OrinEngine:
  """Load a serialized .plan engine and run inference with pre-allocated buffers."""

  def __init__(self, engine_path: Union[str, Path]):
    self.logger = trt.Logger(trt.Logger.WARNING)
    self.runtime = trt.Runtime(self.logger)
    engine_bytes = Path(engine_path).read_bytes()
    self.engine = self.runtime.deserialize_cuda_engine(engine_bytes)
    if self.engine is None:
      raise RuntimeError(f"Failed to load engine: {engine_path}")

    self.cuda = CudaRuntime()
    self.context = self.engine.create_execution_context()
    self.inputs = []
    self.outputs = []

    for i in range(self.engine.num_io_tensors):
      name = self.engine.get_tensor_name(i)
      shape = self.engine.get_tensor_shape(name)
      dtype = trt.nptype(self.engine.get_tensor_dtype(name))
      size = int(np.prod(shape))
      host = np.empty(size, dtype=dtype)
      device = self.cuda.malloc(host.nbytes)
      entry = {"name": name, "host": host, "device": device, "shape": tuple(shape)}
      if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
        self.inputs.append(entry)
      else:
        self.outputs.append(entry)

  def forward(self, image: np.ndarray) -> np.ndarray:
    """Run one forward pass. image: (1,3,H,W) float32."""
    inp = self.inputs[0]
    flat = np.ascontiguousarray(image.astype(inp["host"].dtype)).ravel()
    if flat.size != inp["host"].size:
      raise ValueError(f"Input size mismatch: got {flat.size}, expected {inp['host'].size}")
    np.copyto(inp["host"], flat)
    self.cuda.memcpy_htod_async(inp["device"], inp["host"])

    for t in self.inputs:
      self.context.set_tensor_address(t["name"], t["device"])
    for t in self.outputs:
      self.context.set_tensor_address(t["name"], t["device"])

    self.context.execute_async_v3(stream_handle=self.cuda.stream_handle)

    out = self.outputs[0]
    self.cuda.memcpy_dtoh_async(out["host"], out["device"])
    self.cuda.synchronize()
    return out["host"].reshape(out["shape"])
