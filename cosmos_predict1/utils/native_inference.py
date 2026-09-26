"""Explicit single-GPU inference mode for platforms without Transformer Engine.

Windows selects this mode by default. Set COSMOS_NATIVE_INFERENCE=1 on Linux
to validate the same operators against the original CUDA/TE implementation.
This does not change the model, checkpoint, precision or sampling schedule.
"""
import os

NATIVE_INFERENCE = os.environ.get("COSMOS_NATIVE_INFERENCE", "1" if os.name == "nt" else "0") == "1"


def sequential_cpu_offload_enabled():
    enabled = os.environ.get("COSMOS_SEQUENTIAL_CPU_OFFLOAD", "0") == "1" or mmap_cpu_offload_enabled()
    if enabled and not NATIVE_INFERENCE:
        raise RuntimeError("Sequential offload requires COSMOS_NATIVE_INFERENCE=1")
    return enabled


def mmap_cpu_offload_enabled():
    enabled = os.environ.get("COSMOS_MMAP_CPU_OFFLOAD", "0") == "1"
    if enabled and not NATIVE_INFERENCE:
        raise RuntimeError("Memory-mapped offload requires COSMOS_NATIVE_INFERENCE=1")
    return enabled


def require_single_gpu():
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("Native Cosmos inference supports a single GPU/process only.")


class _SingleGPUState:
    def is_initialized(self):
        require_single_gpu()
        return False

    def __getattr__(self, name):
        raise RuntimeError(f"Megatron operation {name} is unavailable in native single-GPU inference.")


if NATIVE_INFERENCE:
    require_single_gpu()
    parallel_state = _SingleGPUState()
else:
    from megatron.core import parallel_state
