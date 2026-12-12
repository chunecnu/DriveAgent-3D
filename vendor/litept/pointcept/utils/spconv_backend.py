"""Explicit runtime selection for the spconv-rocm indice-pair implementation."""

import inspect
from functools import wraps


def configure_spconv_indice_backend(backend="auto"):
    """Select the existing PyTorch fallback without changing convolution weights.

    Call in every training/testing worker before constructing the model. The
    opt-in fallback avoids spconv-rocm's raw HIP hash-table allocations, which
    can launch kernels with invalid pointers after an unchecked hipMalloc.
    It does not disable FlashAttention or change the GEMM implementation.
    """
    if backend == "auto":
        return
    if backend != "torch":
        raise ValueError("spconv_indice_backend must be 'auto' or 'torch'")

    from spconv.pytorch import ops

    original = ops.get_indice_pairs
    if getattr(original, "_pointcept_torch_indices", False):
        return
    fallback = getattr(ops, "_get_indice_pairs_gpu", None)
    if not callable(fallback):
        raise RuntimeError(
            "spconv_indice_backend='torch' requires the spconv-rocm package "
            "with _get_indice_pairs_gpu; refusing to silently use HIP indices."
        )
    signature = inspect.signature(original)
    names = (
        "indices", "batch_size", "spatial_shape", "ksize", "stride",
        "padding", "dilation", "out_padding", "subm", "transposed",
    )
    if not set(names).issubset(signature.parameters):
        raise RuntimeError("Unsupported spconv get_indice_pairs signature")
    try:
        inspect.signature(fallback).bind(**dict.fromkeys(names))
    except TypeError as exc:
        raise RuntimeError("Unsupported spconv PyTorch fallback signature") from exc

    @wraps(original)
    def torch_indice_pairs(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        return fallback(**{name: bound.arguments[name] for name in names})

    torch_indice_pairs._pointcept_torch_indices = True
    ops.get_indice_pairs = torch_indice_pairs
    print(
        "[spconv] indice backend=torch: using sort/searchsorted; "
        "HIP indice hash kernels bypassed.",
        flush=True,
    )
