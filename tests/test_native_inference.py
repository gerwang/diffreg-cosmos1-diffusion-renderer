"""Run with COSMOS_NATIVE_INFERENCE=1 python -m unittest discover -s tests -p test_native_inference.py.

The CPU tests verify layouts and checkpoint naming. CUDA adds exact residency
equivalence; if Transformer Engine is installed it also checks the native ops
against TE. The latter is intended for the Linux validation machine.
"""
import os
os.environ["COSMOS_NATIVE_INFERENCE"] = "1"

import unittest
import importlib.util
import torch
from cosmos_predict1.diffusion.module.attention import Attention
from cosmos_predict1.diffusion.module.native_ops import RMSNorm, apply_rotary_pos_emb


class NativeOperators(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)

    def test_rope_known_rotation_and_partial_dimensions(self):
        x = torch.tensor([[[[1., 2., 3., 4., 5., 6.]]]])
        angles = torch.full((1, 1, 1, 4), torch.pi / 2)
        expected = torch.tensor([[[[-3., -4., 1., 2., 5., 6.]]]])
        torch.testing.assert_close(apply_rotary_pos_emb(x, angles), expected)

    def test_rope_layout_equivalence(self):
        x = torch.randn(7, 3, 2, 8)
        angles = torch.randn(9, 1, 1, 8)
        sbhd = apply_rotary_pos_emb(x, angles, "sbhd")
        bshd = apply_rotary_pos_emb(x.transpose(0, 1), angles, "bshd")
        torch.testing.assert_close(sbhd, bshd.transpose(0, 1), rtol=0, atol=0)

    def test_rmsnorm_checkpoint_and_reference(self):
        layer = RMSNorm(8)
        self.assertEqual(set(layer.state_dict()), {"weight"})
        layer.load_state_dict({"weight": torch.randn(8)}, strict=True)
        x = torch.randn(3, 4, 8)
        ref = x.double() / torch.sqrt(x.double().square().mean(-1, keepdim=True) + 1e-6)
        ref = (ref * layer.weight.double()).float()
        torch.testing.assert_close(layer(x), ref)

    def test_empty_linear_context_does_not_make_buffers_meta(self):
        from cosmos_predict1.diffusion.module.sequential_offload import empty_linear_weights
        with empty_linear_weights():
            layer = torch.nn.Linear(8, 16)
            ordinary_buffer = torch.arange(4)
        self.assertTrue(layer.weight.is_meta)
        self.assertEqual(ordinary_buffer.device.type, "cpu")
        self.assertFalse(torch.nn.Linear(8, 16).weight.is_meta)

    def test_attention_layouts_against_dense_reference(self):
        for layout in ("sbhd", "bshd"):
            with self.subTest(layout=layout):
                attn = Attention(query_dim=8, context_dim=8, heads=2, dim_head=4,
                                 qkv_format=layout, qkv_norm="III")
                q, k, v = [torch.randn(3, 2, 2, 4) for _ in range(3)]
                q_ref, k_ref, v_ref = [t.permute(1, 2, 0, 3).double() for t in (q, k, v)]
                probs = (q_ref @ k_ref.transpose(-1, -2) / 2).softmax(-1)
                ref = (probs @ v_ref).permute(2, 0, 1, 3).flatten(-2).float()
                if layout == "bshd":
                    q, k, v = [t.transpose(0, 1) for t in (q, k, v)]
                    ref = ref.transpose(0, 1)
                torch.testing.assert_close(attn.cal_attn(q, k, v), attn.to_out(ref))

    @unittest.skipUnless(importlib.util.find_spec("diffusers"), "Full Cosmos dependencies required")
    def test_sampler_seed_is_independent_of_offload_initialization(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from cosmos_predict1.diffusion.model.model_diffusion_renderer import DiffusionRendererModel
        class Scheduler:
            init_noise_sigma = 2.0
            def set_timesteps(self, steps):
                self.timesteps = torch.tensor([1.])
            def scale_model_input(self, x, timestep):
                return x
            def step(self, noise, t, x):
                return SimpleNamespace(prev_sample=x)
        class Net:
            is_context_parallel_enabled = False
            def __call__(self, x, timesteps, **kwargs):
                return torch.zeros_like(x)
        condition = SimpleNamespace(to_dict=lambda: {})
        model = SimpleNamespace(scheduler=Scheduler(), net=Net(),
            tensor_kwargs={"device": "cpu", "dtype": torch.float32},
            _get_conditions=lambda *args: (condition, condition))
        kwargs = dict(data_batch={}, state_shape=(2, 1, 2, 2), n_sample=1,
                      num_steps=1, guidance=0, seed=19)
        with patch.dict(os.environ, {"COSMOS_SEQUENTIAL_CPU_OFFLOAD": "0"}):
            resident = DiffusionRendererModel.generate_samples_from_batch(model, **kwargs)
        # BF16 CPU initialization consumes a different RNG stream than FP32.
        torch.randn(8192, dtype=torch.bfloat16)
        with patch.dict(os.environ, {"COSMOS_SEQUENTIAL_CPU_OFFLOAD": "1"}):
            offloaded = DiffusionRendererModel.generate_samples_from_batch(model, **kwargs)
        torch.testing.assert_close(resident, offloaded, rtol=0, atol=0)
        kwargs["seed"] = 20
        different = DiffusionRendererModel.generate_samples_from_batch(model, **kwargs)
        self.assertFalse(torch.equal(resident, different))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_transformer_engine_parity(self):
        try:
            from transformer_engine.pytorch import RMSNorm as TERMSNorm
            from transformer_engine.pytorch.attention import apply_rotary_pos_emb as te_rope
            from transformer_engine.pytorch.attention import DotProductAttention
        except ImportError:
            self.skipTest("Transformer Engine is only required for the Linux parity test")
        for dtype in (torch.float32, torch.bfloat16):
            x = torch.randn(13, 2, 4, 32, device="cuda", dtype=dtype)
            freqs = torch.randn(13, 1, 1, 32, device="cuda")
            for layout in ("sbhd", "bshd"):
                value = x if layout == "sbhd" else x.transpose(0, 1).contiguous()
                torch.testing.assert_close(apply_rotary_pos_emb(value, freqs, layout),
                    te_rope(value, freqs, tensor_format=layout, fused=True),
                    rtol=0.02 if dtype == torch.bfloat16 else 1e-5,
                    atol=0.032 if dtype == torch.bfloat16 else 1e-6)
            te_norm = TERMSNorm(32, eps=1e-6).cuda().to(dtype)
            native = RMSNorm(32).cuda().to(dtype)
            native.load_state_dict(te_norm.state_dict())
            torch.testing.assert_close(native(x), te_norm(x),
                rtol=0.01 if dtype == torch.bfloat16 else 1e-5,
                atol=0.016 if dtype == torch.bfloat16 else 1e-6)
            if dtype == torch.bfloat16:
                te_attn = DotProductAttention(4, 32, num_gqa_groups=4,
                    attention_dropout=0, qkv_format="sbhd", attn_mask_type="no_mask")
                q, k, v = [torch.randn_like(x) for _ in range(3)]
                actual = torch.nn.functional.scaled_dot_product_attention(
                    q.permute(1, 2, 0, 3), k.permute(1, 2, 0, 3), v.permute(1, 2, 0, 3))
                expected = te_attn(q, k, v).reshape(13, 2, 4, 32)
                torch.testing.assert_close(actual.permute(2, 0, 1, 3), expected, rtol=0.03, atol=0.016)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_sequential_offload_preserves_output_and_residency(self):
        from copy import deepcopy
        from types import SimpleNamespace
        from cosmos_predict1.diffusion.module.sequential_offload import install_block_offload
        class BufferedBlock(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(8, 8)
                self.register_buffer("scale", torch.rand(8))
            def forward(self, x):
                return self.linear(x) * self.scale
        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.head = torch.nn.Linear(8, 8)
                self.blocks = torch.nn.ModuleDict({str(i): BufferedBlock() for i in range(3)})
            def forward(self, x):
                x = self.head(x)
                for block in self.blocks.values():
                    x = block(x).relu()
                return x
        for dtype in (torch.float32, torch.bfloat16):
            net = Net().to(dtype)
            reference = deepcopy(net).cuda()
            model = SimpleNamespace(net=net, model=torch.nn.ModuleDict({"net": net}))
            install_block_offload(model)
            x = torch.randn(5, 8, device="cuda", dtype=dtype)
            with torch.no_grad():
                for _ in range(2):
                    torch.testing.assert_close(net(x), reference(x), rtol=0, atol=0)
                    self.assertTrue(all(p.device.type == "cpu" for p in net.blocks.parameters()))
                    self.assertTrue(all(b.device.type == "cpu" for b in net.blocks.buffers()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_mapped_offload_preserves_weights_outputs_and_storage(self):
        import hashlib
        import tempfile
        from pathlib import Path
        from copy import deepcopy
        from types import SimpleNamespace
        from cosmos_predict1.diffusion.module.sequential_offload import empty_linear_weights, install_mmap_block_offload
        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(8, 8)
                self.register_buffer("scale", torch.rand(8))
            def forward(self, x):
                return self.linear(x) * self.scale
        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.head = torch.nn.Linear(8, 8)
                self.blocks = torch.nn.ModuleDict({str(i): Block() for i in range(3)})
            def forward(self, x):
                x = self.head(x)
                for block in self.blocks.values():
                    x = block(x).relu()
                return x
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            original = Net()
            torch.save(original.state_dict(), path)
            before_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            for dtype in (torch.float32, torch.bfloat16):
                reference = deepcopy(original).to(device="cuda", dtype=dtype)
                with empty_linear_weights():
                    net = Net()
                checkpoint = torch.load(path, mmap=True, weights_only=True)
                net.load_state_dict(checkpoint, strict=True, assign=True)
                pointers = {name: value.data_ptr() for name, value in net.blocks.state_dict().items()}
                model = SimpleNamespace(net=net, model=torch.nn.ModuleDict({"net": net}), precision=dtype)
                install_mmap_block_offload(model)
                x = torch.randn(5, 8, device="cuda", dtype=dtype)
                with torch.no_grad():
                    for _ in range(2):
                        torch.testing.assert_close(net(x), reference(x), rtol=0, atol=0)
                        for name, value in net.blocks.state_dict().items():
                            self.assertEqual(value.device.type, "cpu")
                            self.assertEqual(value.dtype, torch.float32)
                            self.assertEqual(value.data_ptr(), pointers[name])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), before_hash)


if __name__ == "__main__":
    unittest.main()
