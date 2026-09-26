"""Original 7B model, one full-resolution frame, one normal pass, one step.

This bounded integration smoke checks execution/finite outputs and memory, not
reconstruction quality. It invokes the production inverse-renderer entrypoint.
"""
import argparse
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
import time


def host_memory():
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                    "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage", "PrivateUsage")]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        ctypes.windll.kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        api = ctypes.windll.psapi.GetProcessMemoryInfo
        api.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if not api(handle, ctypes.byref(counters), counters.cb):
            raise ctypes.WinError()
        return {"peak_working_set_bytes": counters.PeakWorkingSetSize,
                "working_set_bytes": counters.WorkingSetSize,
                "private_bytes": counters.PrivateUsage,
                "peak_pagefile_bytes": counters.PeakPagefileUsage}
    import resource
    status = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(("VmRSS:", "RssAnon:", "RssFile:")):
            key, value, _unit = line.split()
            status[key.rstrip(":") + "_bytes"] = int(value) * 1024
    status["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    os.environ["COSMOS_NATIVE_INFERENCE"] = "1"
    os.environ["COSMOS_MMAP_CPU_OFFLOAD"] = "1"
    args.output.mkdir(parents=True, exist_ok=True)
    inputs = args.output / "input"
    inputs.mkdir(exist_ok=True)
    shutil.copyfile(args.input, inputs / args.input.name)
    import torch
    from PIL import Image
    from cosmos_predict1.diffusion.networks.general_dit import GeneralDIT
    from cosmos_predict1.diffusion.model.model_t2w import DiffusionT2WModel
    counts = {"denoiser": 0, "decode": 0}
    memory_samples = {}
    forward = GeneralDIT.forward
    decode = DiffusionT2WModel.decode
    def checked_forward(self, *values, **kwargs):
        value = forward(self, *values, **kwargs)
        if not torch.isfinite(value).all():
            raise RuntimeError("Nonfinite original-model denoiser output")
        counts["denoiser"] += 1
        memory_samples["after_denoiser"] = host_memory()
        return value
    def checked_decode(self, *values, **kwargs):
        value = decode(self, *values, **kwargs)
        if not torch.isfinite(value).all():
            raise RuntimeError("Nonfinite original-tokenizer decoded output")
        counts["decode"] += 1
        memory_samples["after_decode"] = host_memory()
        return value
    GeneralDIT.forward = checked_forward
    DiffusionT2WModel.decode = checked_decode
    torch.cuda.reset_peak_memory_stats()
    begin = time.monotonic()
    sys.argv = ["inference_inverse_renderer.py", "--checkpoint_dir", str(args.checkpoints),
        "--diffusion_transformer_dir", "Diffusion_Renderer_Inverse_Cosmos_7B",
        "--dataset_path", str(inputs), "--num_video_frames", "1", "--overlap_n_frames", "0",
        "--group_mode", "image", "--video_save_folder", str(args.output / "output"),
        "--clip_name_prefix", "mmap_smoke", "--save_video", "False", "--chunk_mode", "all",
        "--inference_passes", "normal", "--num_steps", "1", "--mmap_cpu_offload"]
    runpy.run_module("cosmos_predict1.diffusion.inference.inference_inverse_renderer", run_name="__main__")
    torch.cuda.synchronize()
    outputs = list((args.output / "output").rglob("*.normal.png"))
    assert len(outputs) == 1, outputs
    with Image.open(outputs[0]) as output:
        assert output.size == (1280, 704), output.size
    assert counts == {"denoiser": 1, "decode": 1}, counts
    report = {"original_model": "Diffusion_Renderer_Inverse_Cosmos_7B", "resolution": [1280, 704],
        "steps": 1, "passes": ["normal"], "all_outputs_finite": True, "calls": counts,
        "torch": torch.__version__, "platform": sys.platform, "gpu": torch.cuda.get_device_name(),
        "seconds": time.monotonic() - begin, "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(), "host_memory": host_memory(),
        "memory_during_inference": memory_samples,
        "output": str(outputs[0])}
    (args.output / "smoke.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
