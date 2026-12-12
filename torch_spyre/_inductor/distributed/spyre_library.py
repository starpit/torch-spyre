import torch

# This provides:
# 1. Proper schema registration
# 2. Automatic fake kernel registration
# 3. Better integration with torch.compile
# 4. C++ implementation via TORCH_LIBRARY_IMPL in spyre_distributed.cpp
# This file only registers the abstract (fake/meta) kernels needed by torch.compile
# for shape inference during tracing.

# ──────────────────────────────────────────────────────────────────────────────
# Register _c10d_functional::reduce if not already provided by PyTorch.
# Older PyTorch versions only ship all_reduce/broadcast/wait_tensor in the
# functional c10d namespace. We add `reduce` so torch.compile can trace it.
# ──────────────────────────────────────────────────────────────────────────────
if not hasattr(torch.ops._c10d_functional, "reduce"):
    _c10d_lib = torch.library.Library("_c10d_functional", "FRAGMENT")
    _c10d_lib.define("reduce(Tensor self, int dst, str reduceOp, str tag) -> Tensor")

    @torch.library.register_fake("_c10d_functional::reduce")
    def _reduce_fake(
        self: torch.Tensor, dst: int, reduceOp: str, tag: str
    ) -> torch.Tensor:
        return torch.empty_like(self)


# The spyre::* distributed operators are compiled into the C++ extension by
# build: the spyre-comms build (USE_SPYRE_CCL=1) registers them all from
# spyre_distributed.cpp; the spyre_rt build (USE_SPYRE_CCL=0) registers the
# subset distributed_rt/spyre_rt_ccl.cpp implements. Registering a fake
# kernel for an operator that was not compiled in raises "operator spyre::...
# does not exist", which would break `import torch`. Each fake therefore
# registers on its own operator's presence — no build registers another
# build's set.

if torch._C._dispatch_has_kernel("spyre::broadcast_async"):

    @torch.library.register_fake("spyre::broadcast_async")
    def _(
        x: torch.Tensor, src_rank: int = 0, group_name: str = "default"
    ) -> torch.Tensor:
        """Fake implementation for shape inference during compilation.

        Broadcast preserves shape, dtype, and stride.
        """
        return torch.empty_strided(x.shape, x.stride(), dtype=x.dtype, device=x.device)

if torch._C._dispatch_has_kernel("spyre::all_reduce_async"):

    @torch.library.register_fake("spyre::all_reduce_async")
    def _(
        x: torch.Tensor, reduce_op: str = "sum", group_name: str = "default"
    ) -> torch.Tensor:
        """In-place op — returns the same tensor (mutated on device)."""

if torch._C._dispatch_has_kernel("spyre::wait_work"):

    @torch.library.register_fake("spyre::wait_work")
    def _(x: torch.Tensor) -> torch.Tensor:
        """Fake implementation — pass through the tensor."""
        return x

# Plan ops use CompositeImplicitAutograd (registered in C++ via combined
# m.def+impl), so they need no separate fake kernel here.

# ------------------------------------------------------------------
# Runtime run ops — what the collective kernels in ir.py emit. The
# *_async fakes above are legacy: nothing lowers to those ops any more;
# drop them together with their C++ schemas.
# ------------------------------------------------------------------

if torch._C._dispatch_has_kernel("spyre::broadcast_run"):

    @torch.library.register_fake("spyre::broadcast_run")
    def _(x: torch.Tensor, plan_handle: int, src_rank: int) -> torch.Tensor:
        return torch.empty_strided(x.shape, x.stride(), dtype=x.dtype, device=x.device)

if torch._C._dispatch_has_kernel("spyre::allreduce_run"):

    @torch.library.register_fake("spyre::allreduce_run")
    def _(x: torch.Tensor, plan_handle: int) -> torch.Tensor:
        return x

if torch._C._dispatch_has_kernel("spyre::allgather_run"):

    @torch.library.register_fake("spyre::allgather_run")
    def _(x: torch.Tensor, plan_handle: int, group_size: int) -> torch.Tensor:
        output_size = list(x.shape)
        output_size[0] *= group_size
        return torch.empty(output_size, dtype=x.dtype, device=x.device)

if torch._C._dispatch_has_kernel("spyre::alltoall_run"):

    @torch.library.register_fake("spyre::alltoall_run")
    def _(x: torch.Tensor, plan_handle: int, output_dim0: int) -> torch.Tensor:
        if output_dim0 == x.shape[0]:
            return torch.empty_strided(
                x.shape, x.stride(), dtype=x.dtype, device=x.device
            )
        output_size = list(x.shape)
        output_size[0] = output_dim0
        return torch.empty(output_size, dtype=x.dtype, device=x.device)

if torch._C._dispatch_has_kernel("spyre::reducescatter_run"):

    @torch.library.register_fake("spyre::reducescatter_run")
    def _(x: torch.Tensor, plan_handle: int, group_size: int) -> torch.Tensor:
        # x is the staged (A, group_size, B) buffer; see _reduce_scatter.
        return torch.empty((x.shape[0], x.shape[2]), dtype=x.dtype, device=x.device)

if torch._C._dispatch_has_kernel("spyre::all_gather_async"):

    @torch.library.register_fake("spyre::all_gather_async")
    def _(
        x: torch.Tensor, group_size: int = 1, group_name: str = "default"
    ) -> torch.Tensor:
        """Fake implementation for shape inference during compilation."""
        output_size = list(x.shape)
        output_size[0] *= group_size
        return torch.empty(output_size, dtype=x.dtype, device=x.device)


# The spyre_rt build's in-graph all-reduce (csrc/distributed_rt/spyre_rt_ccl.cpp),
# spyre-comms' AllReduce_PairwisePow2: per round, the exchange with the round's
# partner, then the partner's part read from the window, which the compiled
# graph adds itself. Only that build registers them.
if torch._C._dispatch_has_kernel("spyre::tp_part_run"):

    @torch.library.register_fake("spyre::tp_exchange_run")
    def _(acc: torch.Tensor, plan_handle: int, round: int) -> None:
        """In place: acc's message is sent; acc itself is unchanged."""

    @torch.library.register_fake("spyre::tp_part_run")
    def _(acc: torch.Tensor, plan_handle: int, round: int) -> torch.Tensor:
        return torch.empty_strided(
            acc.shape, acc.stride(), dtype=acc.dtype, device=acc.device
        )

    @torch.library.register_fake("spyre::tp_own_run")
    def _(acc: torch.Tensor, plan_handle: int) -> torch.Tensor:
        """A view of acc, as the schema declares (Tensor(a) -> Tensor(a))."""
        return acc.alias()
