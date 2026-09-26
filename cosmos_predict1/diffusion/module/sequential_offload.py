"""Exact, synchronous CPU offload for the inverse renderer's DiT blocks.

Only residency changes: every block executes on CUDA in the original order
and dtype. No quantization, skipped layers or reduced image size are used.
"""
import torch
from contextlib import contextmanager
from unittest.mock import patch


@contextmanager
def empty_linear_weights():
    """Avoid allocating the large DiT matrices before binding mapped weights.

    Small buffers are constructed normally: GeneralDIT's positional embeddings
    explicitly create CUDA tensors and cannot be constructed on a global meta
    device. Checkpoint loading must assign every meta parameter before inference.
    """
    original = torch.nn.Linear.__init__
    def initialize(module, in_features, out_features, bias=True, device=None, dtype=None):
        original(module, in_features, out_features, bias=bias, device="meta", dtype=dtype)
    with patch.object(torch.nn.Linear, "__init__", initialize):
        yield


def install_mmap_block_offload(model):
    """Keep original checkpoint storage on CPU; release only temporary CUDA copies.

    CPU weights remain FP32 views of the mapped checkpoint. The OS can evict
    their file-backed pages; no resident BF16 copy of the whole model is created.
    CUDA executes the same BF16 parameters as normal native inference.
    """
    net = model.net
    if not hasattr(net, "blocks") or not isinstance(net.blocks, torch.nn.ModuleDict):
        raise TypeError("Mapped offload requires GeneralDIT's named block dictionary")
    if any(p.is_meta for p in model.model.parameters()):
        raise RuntimeError("Checkpoint did not materialize every meta parameter")
    if getattr(net, "_cpu_offload_handles", None):
        raise RuntimeError("Offload was already installed")
    dtype = model.precision
    for name, module in model.model.items():
        if name != "net":
            module.to(device="cuda", dtype=dtype)
    for name, module in net.named_children():
        if name != "blocks":
            module.to(device="cuda", dtype=dtype)
    for name, param in net.named_parameters(recurse=False):
        param.data = param.data.to(device="cuda", dtype=dtype)
    for name, value in net.named_buffers(recurse=False):
        setattr(net, name, value.to(device="cuda", dtype=dtype if value.is_floating_point() else value.dtype))

    handles = []
    for block in net.blocks.values():
        # Detached tensor objects preserve the original mapped storage even
        # when Module.to changes a Parameter object's data in place.
        parameters = [(module, name, value.detach())
            for module in block.modules() for name, value in module._parameters.items() if value is not None]
        buffers = [(module, name, value.detach())
            for module in block.modules() for name, value in module._buffers.items() if value is not None]
        if any(value.device.type != "cpu" for _, _, value in parameters):
            raise RuntimeError("Mapped weights must still be on CPU when offload is installed")
        def before(module, inputs):
            if torch.is_grad_enabled():
                raise RuntimeError("Mapped CPU offload is inference-only; disable autograd")
            module.to(device="cuda", dtype=dtype)
        def after(module, inputs, output, parameters=parameters, buffers=buffers):
            for owner, name, original in parameters:
                owner._parameters[name].data = original
            for owner, name, original in buffers:
                owner._buffers[name] = original
            return output
        handles.append(block.register_forward_pre_hook(before))
        handles.append(block.register_forward_hook(after, always_call=True))
    net._cpu_offload_handles = handles


def install_block_offload(model):
    net = model.net
    if not hasattr(net, "blocks") or not isinstance(net.blocks, torch.nn.ModuleDict):
        raise TypeError("Sequential offload requires GeneralDIT's named block dictionary")
    if getattr(net, "_cpu_offload_handles", None):
        raise RuntimeError("Sequential offload was already installed")

    # Move only the small components; moving the parent would bring all 7B
    # parameters onto the device at once. Tokenizer residency is independent.
    for name, module in model.model.items():
        if name != "net":
            module.cuda()
    for name, module in net.named_children():
        if name != "blocks":
            module.cuda()
    for name, param in net.named_parameters(recurse=False):
        param.data = param.data.cuda()
    for name, value in net.named_buffers(recurse=False):
        setattr(net, name, value.cuda())

    def before(module, inputs):
        if torch.is_grad_enabled():
            raise RuntimeError("Sequential CPU offload is inference-only; disable autograd")
        module.cuda()

    def after(module, inputs, output):
        # Blocking transfers guarantee the kernels have consumed the weights
        # before the CUDA storage is released. The output stays on CUDA.
        module.cpu()
        return output

    handles = []
    for block in net.blocks.values():
        block.cpu()
        handles.append(block.register_forward_pre_hook(before))
        handles.append(block.register_forward_hook(after, always_call=True))
    net._cpu_offload_handles = handles
