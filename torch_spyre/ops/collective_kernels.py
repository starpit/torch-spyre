# Copyright 2026 The Torch-Spyre Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The device kernel the card-to-card collectives reduce with.

The rt-ccl collectives run over the senlib-rs peer link with no collective
library, so their reduction step is this package's own compiled kernel: the
plain elementwise add, compiled through the same production path every eager
op uses (``torch.compile`` of the aten overload against the spyre backend).
The C++ plan op (``spyre::rt_ccl::allreduce_plan``) calls
:func:`compile_collective_add` once per (element count, dtype) and holds the
resulting ``JobPlan`` in its plan cache; every round of every all-reduce then
launches it from C++ with ``launch_jobplan``, with no Python on the serve
path.

This is deliberately not a hand-stated OpSpec: the dummy add below goes
through the production lowering, and the bundle is identified by holding the
``sdsc`` call the lowering makes for the one op — the compiled runner it
returns carries the bundle's directory and the exact symbolic-arg payload the
generated wrapper itself launches with.
"""

from __future__ import annotations

import torch

from torch_spyre.execution.kernel_runner import SpyreSDSCKernelRunner

# The bundles compile_collective_add has handed out, keyed (num_elems,
# dtype_code) — see its docstring.
_compiled_adds: dict[tuple[int, int], tuple[str, list]] = {}


def _dtype_of(dtype_code: int) -> torch.dtype:
    # The int is the c10::ScalarType code ir.py's _dtype_to_int produced; the
    # same table is its inverse, so no second mapping is stated here.
    from torch_spyre._inductor.ir import _DTYPE_TO_SCALAR_TYPE

    for dtype, code in _DTYPE_TO_SCALAR_TYPE.items():
        if code == dtype_code:
            return dtype
    raise RuntimeError(
        f"collective add: dtype code {dtype_code} is not one the collective "
        "planner produces"
    )


def _compile_collective_kernel(op_name: str, invoke) -> tuple[str, list]:
    """Compile one standalone op through the eager production path.

    ``invoke`` runs the op on freshly made spyre tensors. For the duration of
    that one call ``SpyreAsyncCompile.sdsc`` is wrapped by a delegating
    interceptor that records the runner the lowering returns for it; the
    wrapper calls through to the real ``sdsc`` unchanged, so every compile
    behaves exactly as it would without this. Returns the kernel's compile
    directory and its launch-time symbolic args.
    """
    from torch_spyre.execution.async_compile import SpyreAsyncCompile

    orig = SpyreAsyncCompile.sdsc
    captured: list[tuple[str, object]] = []

    def capturing_sdsc(self, kernel_name, specs, *args, **kwargs):
        runner = orig(self, kernel_name, specs, *args, **kwargs)
        captured.append((kernel_name, runner))
        return runner

    SpyreAsyncCompile.sdsc = capturing_sdsc
    try:
        invoke()
    finally:
        SpyreAsyncCompile.sdsc = orig

    if len(captured) != 1:
        raise RuntimeError(
            f"collective {op_name}: the call compiled {len(captured)} kernels "
            f"({[name for name, _ in captured]}); the collective's reduction "
            "kernel must be the one standalone op"
        )
    kernel_name, runner = captured[0]
    # An async compile hands back a future; the op has run to completion by
    # now, so resolving is immediate.
    if runner is not None and not isinstance(runner, SpyreSDSCKernelRunner):
        if hasattr(runner, "result"):
            runner = runner.result()
    if not isinstance(runner, SpyreSDSCKernelRunner):
        raise RuntimeError(
            f"collective {op_name}: kernel {kernel_name} compiled to "
            f"{type(runner).__name__}, not a runnable SDSC kernel"
        )
    if runner._symbolic_args is None or not runner.symbol_kinds:
        raise RuntimeError(
            f"collective {op_name}: kernel {kernel_name} carries no symbolic "
            "arg payload"
        )
    if runner.symbol_kinds[0].is_pool:
        raise RuntimeError(
            f"collective {op_name}: kernel {kernel_name} takes a frontend pool "
            "input; the card-to-card collectives do not run under frontend "
            "pool allocation"
        )
    if any(k.is_shard_kernel or k.is_loop_dimension for k in runner.symbol_kinds):
        raise RuntimeError(
            f"collective {op_name}: kernel {kernel_name} is not the plain "
            "static elementwise op the collective reduces with"
        )
    return runner.code_dir, list(runner._symbolic_args)


def compile_collective_add(num_elems: int, dtype_code: int) -> tuple[str, list]:
    """Compile the elementwise add the TP all-reduce reduces with.

    The bundle is the production lowering of the functional ``aten.add`` at
    ``(num_elems,)`` of the dtype — the same op every round of the previous
    eager all-reduce dispatched to — launched from C++ as
    ``add(input, slot, input)``. ``num_elems`` is the padded device element
    count the collective planner passes (storage bytes over scalar-type
    width), so the dummy allocation has exactly the device geometry every
    tensor this plan serves shares.

    Idempotent per (element count, dtype): the eager compile is cached by
    dynamo in-process, so a repeat call would compile nothing new — it
    returns the bundle the first call captured.
    """
    key = (num_elems, dtype_code)
    if key in _compiled_adds:
        return _compiled_adds[key]

    dtype = _dtype_of(dtype_code)
    a = torch.empty((num_elems,), dtype=dtype, device="spyre")
    b = torch.empty_like(a)

    def invoke():
        torch.add(a, b)

    result = _compile_collective_kernel("add", invoke)
    _compiled_adds[key] = result
    return result
