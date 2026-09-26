# Native single-GPU inverse rendering

The LightStage inverse-renderer entrypoint selects native PyTorch operators on
Windows. On Linux the original Transformer Engine/Megatron path stays the default;
set `COSMOS_NATIVE_INFERENCE=1` to exercise the native path for comparison.
Install PyTorch with CUDA and `requirements-native-inference.txt` in a separate
environment. The parent LightStage driver supplies the model/input/output paths.

This path uses the original inverse-renderer checkpoint, tokenizer, BF16 precision,
image resolution, scheduler and inference passes. Transformer Engine RMSNorm and
rotary embedding are implemented with PyTorch; attention uses PyTorch SDPA. This
changes floating-point rounding, so predictions need not be bit-identical to TE.
Native loading rejects missing parameters, unexpected parameters and shape
mismatches (only TE's non-parameter `_extra_state` metadata is ignored).

The native sampler honors its `seed` with a local CPU generator. The historical
sampler accepted this argument but sampled from the global RNG after model
construction. Consequently the native sample for a given CLI seed differs from
the historical realization. Native resident and offloaded models use the same
initial noise, independent of the memory strategy or initialization draws.

For GPUs with less memory, pass `--sequential_cpu_offload` to
`cosmos_predict1/diffusion/inference/inference_inverse_renderer.py`, or set
`COSMOS_SEQUENTIAL_CPU_OFFLOAD=1`. The model is initialized in BF16 on CPU and
loads the FP32 checkpoint through a memory map. Each DiT block is moved to CUDA
for its forward operation and synchronously returned to CPU. Preprocessing,
output layers and the tokenizer remain on GPU. The original model and resolution
are retained; PCIe transfers make this substantially slower. Actual full-resolution
peak memory must be measured on the target GPU: offload is not a guarantee that
every image/video shape fits an 8 GB card. Do not combine this with the older
`--offload_diffusion_transformer` flag unless repeated checkpoint reloads are
intended.

For limited system RAM, `--mmap_cpu_offload` (or
`COSMOS_MMAP_CPU_OFFLOAD=1`) keeps the original FP32 checkpoint tensors backed by
the checkpoint file. Linear layers are constructed without allocating weights;
strict checkpoint assignment materializes them. Each block receives a temporary
BF16 CUDA copy and restores its original CPU tensor references after execution.
This avoids a second whole-model BF16 CPU allocation. The checkpoint must remain
available throughout inference; mapped-load failures are reported instead of
falling back to an ordinary whole-file load. Disk paging can make this slower.
This option requires native mode and leaves the default and ordinary sequential
offload paths unchanged.

On Windows this does **not** eliminate checkpoint-sized commit requirements:
PyTorch 2.9.1 uses a copy-on-write file mapping, and Windows charges commit for
the entire mapped view. The 27 GB checkpoint cannot be loaded on the busy test
laptop with only about 4 GiB of commit headroom, even when physical file pages
are reclaimable. No actual-model Windows smoke was launched under that limit.
See [PyTorch's Windows mapping implementation](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/MapAllocator.cpp)
and [Microsoft's FILE_MAP_COPY contract](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-mapviewoffile).

Only single-process, single-GPU inverse rendering is supported by the native
compatibility mode. It does not emulate training or distributed communication.
Optional text-generation, prompt-enhancement and training modules are imported
only when used, so they do not add dependencies to inverse rendering.

Run operator tests from this checkout with native mode enabled:

```text
python -m unittest discover -s tests -p test_native_inference.py
```

CPU tests check known rotary values, both tensor layouts, RMSNorm checkpoint
compatibility, dense attention, and sampler seed independence (the last requires
the full inference dependencies). GPU tests additionally compare resident and
offloaded FP32/BF16 buffered blocks. A Linux environment with Transformer Engine
also compares native RMSNorm, fused RoPE and attention against TE. End-to-end
inference and target-machine peak memory remain separate integration checks.

The bounded integration helper `tests/smoke_mmap_inference.py` accepts `--input`,
`--checkpoints`, and `--output`. It runs the original 7B network at 1280×704 for
one frame, one denoising step and the normal pass, checking finite tensors and
writing memory measurements to `smoke.json`. It checks execution, not quality.
The Linux/A40 smoke completed under an 8 GiB host-memory cap: 561 seconds,
1.42 GiB peak CUDA allocation and 7.89 GiB peak RSS (mostly file-backed pages).
Windows operator fixtures passed, but original-model Windows execution remains
unverified under the test machine's commit limit described above.
