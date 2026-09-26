"""Full-resolution, original-checkpoint comparison with controlled sampling noise.

Run each mode in a separate process on the same GPU, then run --mode summarize.
This is a validation harness, not an alternate production inference pipeline.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

PASSES = ("basecolor", "normal", "roughness", "metallic", "depth")


def comparison(root):
    import numpy as np
    from PIL import Image
    reports = {mode: json.loads((root / mode / "run.json").read_text())
               for mode in ("te", "native", "offload")}
    for report in reports.values():
        assert report["noise_sha256"] == reports["te"]["noise_sha256"]
        assert report["input_sha256"] == reports["te"]["input_sha256"]
        assert report["resolution"] == [1280, 704]
        assert report["steps"] == 15
        assert report["passes"] == list(PASSES)
    results = {"runs": reports, "comparisons": {}}
    exact = True
    for left, right in (("te", "native"), ("native", "offload")):
        pair = {}
        for name in PASSES:
            metrics = {}
            for field in ("first_denoiser", "latent", "decoded"):
                a = np.load(root / left / f"{name}_{field}.npy").astype(np.float64)
                b = np.load(root / right / f"{name}_{field}.npy").astype(np.float64)
                assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
                d = a - b
                metrics[field] = {
                    "exact_equal": bool(np.array_equal(a, b)),
                    "max_abs": float(np.max(np.abs(d))),
                    "mae": float(np.mean(np.abs(d))),
                    "rmse": float(np.sqrt(np.mean(d * d))),
                    "relative_l2": float(np.linalg.norm(d.ravel()) / max(np.linalg.norm(a.ravel()), 1e-12)),
                }
                if left == "native":
                    exact &= metrics[field]["exact_equal"]
            a = np.asarray(Image.open(root / left / f"{name}.png"), dtype=np.float64) / 255
            b = np.asarray(Image.open(root / right / f"{name}.png"), dtype=np.float64) / 255
            mse = float(np.mean((a - b) ** 2))
            metrics["png"] = {"mae": float(np.mean(np.abs(a - b))),
                              "rmse": float(np.sqrt(mse)),
                              "psnr_db": float(-10 * np.log10(mse)) if mse else None,
                              "exact_equal": bool(np.array_equal(a, b))}
            pair[name] = metrics
        results["comparisons"][f"{left}_vs_{right}"] = pair
    results["offload_exactly_preserves_native_outputs"] = exact
    (root / "comparison.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2), flush=True)
    if not exact:
        raise RuntimeError("Sequential residency changed native outputs; investigate before acceptance")


def run(args):
    os.environ["COSMOS_NATIVE_INFERENCE"] = "0" if args.mode == "te" else "1"
    os.environ["COSMOS_SEQUENTIAL_CPU_OFFLOAD"] = "1" if args.mode == "offload" else "0"
    import numpy as np
    import torch
    from PIL import Image
    from unittest.mock import patch
    from cosmos_predict1.diffusion.inference.diffusion_renderer_pipeline import DiffusionRendererPipeline
    from cosmos_predict1.diffusion.inference.diffusion_renderer_utils.dataset_inference import VideoFramesDataset
    from cosmos_predict1.diffusion.inference.diffusion_renderer_utils.dataloader_utils import dict_collation_fn
    from cosmos_predict1.diffusion.inference.diffusion_renderer_utils.rendering_utils import GBUFFER_INDEX_MAPPING
    from cosmos_predict1.utils import misc

    torch.set_grad_enabled(False)
    misc.set_random_seed(1000)
    out = args.output / args.mode
    out.mkdir(parents=True, exist_ok=True)
    assert args.input.is_file()
    # A dedicated one-image directory prevents accidentally processing a shard.
    input_dir = out / "input"
    input_dir.mkdir(exist_ok=True)
    input_path = input_dir / args.input.name
    import shutil
    shutil.copyfile(args.input, input_path)
    with Image.open(input_path) as image:
        assert image.size == (1280, 704), image.size

    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    pipeline = DiffusionRendererPipeline(
        checkpoint_dir=str(args.checkpoints), checkpoint_name="Diffusion_Renderer_Inverse_Cosmos_7B",
        num_video_frames=1, height=704, width=1280, num_steps=15, guidance=0, seed=1000,
    )
    torch.cuda.synchronize()
    load_seconds = time.monotonic() - start
    dataset = VideoFramesDataset(root_dir=str(input_dir), sample_n_frames=1,
        overlap_n_frames=0, chunk_mode="all", group_mode="image", resolution=[704, 1280])
    assert len(dataset) == 1, len(dataset)
    noise = torch.randn((1, 16, 1, 88, 160), generator=torch.Generator().manual_seed(1000))
    noise_sha256 = hashlib.sha256(noise.numpy().tobytes()).hexdigest()
    original_randn = torch.randn
    original_generate = pipeline.model.generate_samples_from_batch
    original_decode = pipeline.model.decode
    current = {"pass": None, "forwards": 0, "noise_calls": 0}

    def fixed_noise(*values, **kwargs):
        shape = kwargs.get("size", values[0] if values else None)
        if isinstance(shape, (tuple, list, torch.Size)) and tuple(shape) == tuple(noise.shape):
            current["noise_calls"] += 1
            return noise.clone()
        return original_randn(*values, **kwargs)

    def save_tensor(value, field):
        array = value.detach().float().cpu().numpy()
        if not np.isfinite(array).all():
            raise RuntimeError(f"Nonfinite {current['pass']} {field}")
        np.save(out / f"{current['pass']}_{field}.npy", array)

    def generate(*values, **kwargs):
        with patch("torch.randn", side_effect=fixed_noise):
            result = original_generate(*values, **kwargs)
        save_tensor(result, "latent")
        return result

    def decode(*values, **kwargs):
        result = original_decode(*values, **kwargs)
        save_tensor(result, "decoded")
        return result

    def net_output(module, inputs, output):
        if not torch.isfinite(output).all():
            raise RuntimeError("Nonfinite denoiser output")
        if current["forwards"] == 0:
            save_tensor(output, "first_denoiser")
        current["forwards"] += 1

    pipeline.model.generate_samples_from_batch = generate
    pipeline.model.decode = decode
    handle = pipeline.model.net.register_forward_hook(net_output)
    passes = {}
    for name in PASSES:
        current.update({"pass": name, "forwards": 0, "noise_calls": 0})
        data = dict_collation_fn([dataset[0]])
        data["context_index"].fill_(GBUFFER_INDEX_MAPPING[name])
        tick = time.monotonic()
        output = pipeline.generate_video(data, normalize_normal=False)
        torch.cuda.synchronize()
        assert current["noise_calls"] == 1, current
        assert current["forwards"] == 15, current
        assert output.shape == (1, 1, 704, 1280, 3), output.shape
        Image.fromarray(output[0, 0]).save(out / f"{name}.png")
        passes[name] = {"seconds": time.monotonic() - tick,
                        "denoiser_forwards": current["forwards"],
                        "noise_calls": current["noise_calls"]}
        print(args.mode, name, passes[name], flush=True)
    handle.remove()
    report = {"mode": args.mode, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
        "checkpoint": str(args.checkpoints.resolve()), "input": str(args.input.resolve()),
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(), "noise_sha256": noise_sha256,
        "resolution": [1280, 704], "steps": 15, "passes": list(PASSES), "pass_metrics": passes,
        "load_seconds": load_seconds, "total_seconds": time.monotonic() - start,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(), "all_outputs_finite": True}
    (out / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("te", "native", "offload", "summarize"))
    parser.add_argument("--input", type=Path)
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.mode == "summarize":
        comparison(arguments.output)
    else:
        run(arguments)
