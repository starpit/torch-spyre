/*
 * Copyright 2026 The Torch-Spyre Authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "job_plan.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "logging.h"
#include "spyre_allocator.h"
#include "spyre_composite_address.h"
#include "spyre_mem.h"
#include "spyre_pinned_allocator.h"
#include "spyre_stream.h"

namespace spyre {

namespace {
// The step's pipeline_barrier_ flag mapped onto the bridge enum.
inline spyre_rt::PipelineBarrier step_barrier(bool enabled) {
  return enabled ? spyre_rt::PipelineBarrier::Yes : spyre_rt::PipelineBarrier::No;
}

// Debug printing of a DeviceView. to_string is not in the bridge (the API's
// Display for DeviceView was cut with it), so the operator<< sites format
// the fields themselves — debug only, never on the launch path.
std::string view_to_string(const spyre_rt::DeviceView& view) {
  std::ostringstream os;
  os << "{region=" << view.region.raw << " offset=" << view.offset.raw
     << " size=" << view.size.raw << " domain=" << view.domain.raw << "}";
  return os.str();
}

struct CorrectionUploadCounters {
  std::atomic<uint64_t> launches{0};
  std::atomic<uint64_t> prefixed{0};
  std::atomic<uint64_t> bytes_full{0};
  std::atomic<uint64_t> bytes_sent{0};
};

CorrectionUploadCounters& correction_upload_counters() {
  static CorrectionUploadCounters counters;
  return counters;
}
}  // namespace

CorrectionUploadStats correction_upload_stats() {
  const CorrectionUploadCounters& counters = correction_upload_counters();
  CorrectionUploadStats stats;
  stats.launches = counters.launches.load();
  stats.prefixed = counters.prefixed.load();
  stats.bytes_full = counters.bytes_full.load();
  stats.bytes_sent = counters.bytes_sent.load();
  return stats;
}

void JobPlanStepH2D::construct(LaunchContext&,
                               const SpyreStream& stream) const {
  // The vendor's plain createDmaParams (no host capacity): the JobPlan owns
  // the pinned host buffer and outlives the in-flight DMA, and the buffer
  // provably matches the device allocation, so src_capacity is the device
  // size (the vendor validators check dma_size <= capacity only).
  stream.copyH2D(static_cast<const uint8_t*>(host_address_),
                 device_address_.size, device_address_, step_barrier(pipeline_barrier_));
}

void JobPlanStepH2D::write(std::ostream& os) const {
  os << "  H2D (Host-to-Device)\n";
  os << "    Host address: " << host_address_ << "\n";
  os << "    Device view: "
     << std::string(view_to_string(device_address_)) << "\n";
  os << "    Pipeline barrier: " << (pipeline_barrier_ ? "enabled" : "disabled")
     << "\n";
}

void JobPlanStepD2H::construct(LaunchContext& ctx,
                               const SpyreStream& stream) const {
  if (std::holds_alternative<spyre_rt::DeviceView>(device_address_)) {
    const auto& device_address =
        std::get<spyre_rt::DeviceView>(device_address_);
    stream.copyD2H(device_address, static_cast<uint8_t*>(host_address_),
                   spyre_rt::ByteSize{size_}, step_barrier(pipeline_barrier_));
  } else {
    const uint64_t device_ptr = std::get<Dmva>(device_address_).value;
    const spyre_rt::DecodedPointer decoded =
        spyre::GlobalRuntime::get()->decode_device_pointer(spyre_rt::DevicePointer{device_ptr});
    const uint32_t segment_id = decoded.segment.raw;
    const uint64_t segment_offset = decoded.offset.raw;
    TORCH_CHECK(segment_id < ctx.inputs_outputs.size(),
                "D2H tensor-segment lookup out of range: segment ", segment_id,
                " but only ", ctx.inputs_outputs.size(),
                " launch args were provided");
    const auto& tensor = ctx.inputs_outputs.at(segment_id);
    const auto& tensor_view = *get_composite_address(tensor);
    TORCH_CHECK(segment_offset + size_ <= tensor_view.size.raw,
                "D2H transfer out of bounds: offset ", segment_offset,
                " + size ", size_, " exceeds tensor allocation size ",
                tensor_view.size.raw);
    // Offset view over the tensor's allocation: the vendor's
    // LogicalAddress/Chunk arithmetic reduced to DeviceView arithmetic.
    spyre_rt::DeviceView offset_view{
        tensor_view.region,
        spyre_rt::ByteOffset{tensor_view.offset.raw + segment_offset},
        spyre_rt::ByteSize{size_}, tensor_view.domain};
    stream.copyD2H(offset_view, static_cast<uint8_t*>(host_address_),
                   spyre_rt::ByteSize{size_}, step_barrier(pipeline_barrier_));
  }
}

void JobPlanStepD2H::write(std::ostream& os) const {
  os << "  D2H (Device-to-Host)\n";
  if (std::holds_alternative<spyre_rt::DeviceView>(device_address_)) {
    os << "    Device view: "
       << std::string(view_to_string(
              std::get<spyre_rt::DeviceView>(device_address_)))
       << "\n";
  } else {
    os << "    Device dmva: " << std::get<Dmva>(device_address_).value << "\n";
  }
  os << "    Host address: " << host_address_ << "\n";
  os << "    Pipeline barrier: " << (pipeline_barrier_ ? "enabled" : "disabled")
     << "\n";
}

void JobPlanStepCompute::construct(LaunchContext& ctx,
                                   const SpyreStream& stream) const {
  // Reuse the launch context's buffer: a launch allocates nothing.
  auto& tensor_views = ctx.tensor_views;
  tensor_views.clear();
  if (bind_io_addresses_) {
    for (auto& tensor : ctx.inputs_outputs) {
      tensor_views.push_back(*get_composite_address(tensor));
    }
  }
  // The job's dynamic region view rides the launch: an empty view (no
  // region) leaves segment 6 unmapped. Every Compute step is Dev-role and
  // per-stream FIFO serializes them, so no two are ever live in the region
  // at once.
  stream.launchComputeStep(
      program_address_, ctx.dynamic_view,
      spyre_rt::BootstrapOffset{bootstrap_offset_},
      rust::Slice<const spyre_rt::DeviceView>(tensor_views.data(),
                                              tensor_views.size()),
      rust::Str(name_), step_barrier(pipeline_barrier_));
}

void JobPlanStepCompute::write(std::ostream& os) const {
  os << "  Device Compute\n";
  os << "    Name: " << (name_.empty() ? "(unnamed)" : name_) << "\n";
  os << "    Program view: "
     << std::string(view_to_string(program_address_)) << "\n";
  os << "    Bind I/O addresses: " << (bind_io_addresses_ ? "yes" : "no")
     << "\n";
  os << "    Pipeline barrier: " << (pipeline_barrier_ ? "enabled" : "disabled")
     << "\n";
}

std::vector<spyre_rt::HostComputeArg> JobPlanStepHostCompute::resolveSymbolicArgs(
    const std::vector<at::Tensor>& tensors,
    const std::vector<SymbolicArg>& symbolic_args) {
  std::vector<spyre_rt::HostComputeArg> resolved(symbolic_args.size());
  for (size_t i = 0; i < symbolic_args.size(); ++i) {
    const SymbolicArg& arg = symbolic_args[i];
    TORCH_CHECK(arg.tensor_id >= 0 &&
                    static_cast<size_t>(arg.tensor_id) < tensors.size(),
                "symbolic_args tensor_id out of range");
    switch (arg.kind) {
      case SymbolicArgKind::kAddress:
        resolved[i] =
            spyre_rt::host_compute_address(*get_composite_address(tensors[arg.tensor_id]));
        break;
#ifdef TORCH_SPYRE_FLEX
      case SymbolicArgKind::kShardAddress:
        // dim_index = core (= shard), value = expected per-shard bytes,
        // num_shards = expected shard count; all checked against the tensor.
        resolved[i] = spyre_rt::host_compute_value(
            static_cast<int64_t>(shard_device_address(tensors[arg.tensor_id],
                                                      arg.dim_index,
                                                      arg.num_shards,
                                                      arg.value)));
        break;
#else
      case SymbolicArgKind::kShardAddress:
        // Sharded host-compute args bottom out in device_address, which is
        // not in the spyre_rt bridge (sharded path only).
        TORCH_CHECK(false, "SymbolicArgKind::kShardAddress (sharded "
                           "host-compute args) is not ported to the spyre_rt "
                           "bridge");
        break;
#endif  // TORCH_SPYRE_FLEX
      case SymbolicArgKind::kDimension: {
        // A varying dimension behind a symbolic loop bound. The bundle
        // declares it as
        //   !sdscbundle.input_arg<index, granularity=G, max_value=M>
        // and the trip count is derived from it at dispatch, so the value
        // bound here is the ONLY place the runtime size enters the program.
        // Nothing in the program body is rewritten for it, which is the whole
        // point: an address or stride derived from this size would instead
        // have to be recomputed on every dispatch.
        //
        // size(), i.e. the LOGICAL size. Under a max-strided reservation the
        // allocation is deliberately larger, and it is the logical size that
        // varies per call and that the trip count must track.
        const at::Tensor& tensor = tensors[arg.tensor_id];
        TORCH_CHECK(arg.dim_index >= 0 && arg.dim_index < tensor.dim(),
                    "symbolic_args dim_index ", arg.dim_index,
                    " is out of range for the rank-", tensor.dim(),
                    " tensor at inputs_outputs[", arg.tensor_id, "]");
        const int64_t size = tensor.size(arg.dim_index);
        if (arg.granularity > 0 && arg.max_value > 0) {
          // The declaration's contract (#5179), the bundle's loop was built
          // for exactly it. The torch._check lines inside the trace and the
          // checks at the declaring transfer enforce it first; this is the
          // backstop for a path that reaches the launch without them. The
          // lower bound matters on its own: the backend clamps the trip count
          // only from above and its first slot always runs, so a size of 0
          // would pass a divisibility check alone and execute one tile.
          TORCH_CHECK(size >= arg.granularity && size <= arg.max_value &&
                          size % arg.granularity == 0,
                      "symbolic_args kDimension: size ", size,
                      " of inputs_outputs[", arg.tensor_id, "] along dim ",
                      arg.dim_index,
                      " is outside the declared contract, a positive multiple "
                      "of the granularity ",
                      arg.granularity, " up to the maximum ", arg.max_value);
        }
        resolved[i] = spyre_rt::host_compute_value(size);
        break;
      }
      default:
        TORCH_CHECK(false, "Unknown SymbolicArgKind value: ",
                    static_cast<int32_t>(arg.kind));
    }
  }
  return resolved;
}


bool JobPlanStepHostCompute::loopCorrectionPrefix(const LaunchContext& ctx,
                                                  size_t* bytes) const {
  // TODO(#3629): move the correction upload to the per-stream correction
  // arena once it lands, re-measure this cut there, and most likely drop it.
  if (!prefix_candidate_) {
    return false;
  }
  // The loop dimension's slot and maximum live on the SymbolicArg, which
  // arrives with the launch, so this lookup is the part of the gate that stays
  // on the launch path. Exactly one loop dimension argument. Loops nested over
  // that one dimension share it, and their copies are laid out per outer
  // iteration, so the first n copies hold every inner copy those iterations
  // run. Two different dimensions multiply the slots in an order this step
  // does not know, so they stay whole.
  //
  // A loop the backend keeps around the dimension's loops would put its own
  // trips outermost in this correction, and the first n copies would then be
  // the wrong ones. The metadata does not carry the loop levels, and which
  // loops the backend keeps is its own choice, so the compiler marks the
  // argument only when no loop at all encloses the dimension's loops
  // (outermost_loop), and an argument without the mark stays whole.
  int dimensions = 0;
  size_t slot = 0;
  int64_t count = 0;
  int64_t max_count = 0;
  for (size_t i = 0; i < ctx.symbolic_args.size(); ++i) {
    const SymbolicArg& arg = ctx.symbolic_args[i];
    if (arg.kind != SymbolicArgKind::kDimension) {
      continue;
    }
    ++dimensions;
    slot = i;
    if (!arg.outermost_loop) {
      return false;
    }
    if (arg.granularity <= 0 || arg.max_value <= 0 || arg.tensor_id < 0 ||
        static_cast<size_t>(arg.tensor_id) >= ctx.inputs_outputs.size()) {
      return false;
    }
    const at::Tensor& tensor = ctx.inputs_outputs[arg.tensor_id];
    if (arg.dim_index < 0 || arg.dim_index >= tensor.dim()) {
      return false;
    }
    // The trip count the device derives, MIN(DIV_CEIL(dim, G), N).
    // resolveSymbolicArgs has refused a size off the granularity for this
    // launch, so this equals dim / G. Using the device's own formula keeps the
    // two from drifting: an upload that rounded down while the device rounded
    // up would leave the last trip reading a copy this launch did not send.
    max_count = arg.max_value / arg.granularity;
    count = std::min(
        (tensor.size(arg.dim_index) + arg.granularity - 1) / arg.granularity,
        max_count);
  }
  if (dimensions != 1 || count <= 0 || max_count <= 0) {
    return false;
  }
  // This check carries the gate. The loop's own correction is the step whose
  // definitions read the loop dimension input, because the trip count
  // MIN(DIV_CEIL(dim, G), N) is derived from it, and a kernel's other
  // correction steps never read it. The layout checks below cannot stand
  // alone: at a maximum of 32 any blob whose body is a multiple of 4 KiB
  // divides into stick-aligned copies, a static correction included.
  if (slot >= reads_input_.size() || !reads_input_[slot]) {
    return false;
  }
  // One stick-aligned copy per candidate iteration behind the table, whose
  // own alignment was checked at construction. Any other layout stays whole.
  //
  // The bytes past copy n stay as an earlier launch left them, or as the
  // region was before the kernel's first launch. The device reads a fixed
  // window from each copy's start, and the entries past a copy's own flits go
  // to dummy addresses by construction, so those bytes never reach the
  // program. That is backend-internal: an explicit marker on the Hcm (slot
  // count and bytes per slot) would replace this inference. The backend-side
  // follow-up on this correction's launch cost is DeepTools issue 5016.
  const size_t copies = static_cast<size_t>(max_count);
  if (copies_bytes_ % copies != 0) {
    return false;
  }
  const size_t stride = copies_bytes_ / copies;
  if (stride == 0 || stride % kStickBytes != 0) {
    return false;
  }
  *bytes = address_table_bytes_ + static_cast<size_t>(count) * stride;
  return true;
}

void JobPlanStepHostCompute::construct(LaunchContext& ctx,
                                       const SpyreStream& stream) const {
  auto& args = ctx.host_compute_args;
  args.clear();
  bool symbolic = false;

  // Cases 1 and 2 need no address args, input_buffer_ and ishape_ carry
  // the distinction into the host-compute call directly.
  if (input_buffer_ == nullptr && !(ishape_.size() == 1 && ishape_[0] == 0)) {
    if (!ctx.symbolic_args.empty()) {
      // Case 3a: typed symbolic args — delegate to resolveSymbolicArgs.
      args = resolveSymbolicArgs(ctx.inputs_outputs, ctx.symbolic_args);
      symbolic = true;
    } else {
      // Case 3b: legacy: one Address arg per context tensor in order.
      for (const auto& tensor : ctx.inputs_outputs) {
        args.push_back(
            spyre_rt::host_compute_address(*get_composite_address(tensor)));
      }
    }
  }

  // Host compute runs inline on the caller (the vendor's
  // RuntimeStream::launchOperation(HostComputeParams*) resolves arguments
  // and calls deeptools::processComputeOnHostCommand[Fast] before
  // returning, Flex #1990): the bytes are ready before S_dev receives the
  // consuming compute, regardless of hazard tracking. The runtime owns the
  // produced Corrections and drops them at upload completion.
  spyre_rt::CorrectionsHandle corrections =
      stream.hostComputeStep(
          *handle_, spyre_rt::ByteSize{correction_size_},
          static_cast<const uint8_t*>(input_buffer_),
          rust::Slice<const spyre_rt::HostComputeArg>(args.data(),
                                                      args.size()));

  // Enforce that the produced correction size matches the expected device
  // allocation size.
  TORCH_DCHECK_EQ(spyre_rt::vendor([&](spyre_rt::Thrown& t) {
                    return GlobalRuntime::get()->corrections_size(t,
                                                                  corrections);
                  }).raw,
                  device_address_.size.raw);

  // A symbolic loop's correction holds one slot per candidate iteration and
  // the device reads slot k at iteration k only, so the upload stops after the
  // slots this launch runs. The host compute above still fills every slot.
  CorrectionUploadCounters& counters = correction_upload_counters();
  counters.launches++;
  counters.bytes_full += device_address_.size.raw;
  size_t upload_bytes = device_address_.size.raw;
  bool cut = symbolic && loopCorrectionPrefix(ctx, &upload_bytes) &&
             upload_bytes < device_address_.size.raw;
  if (cut) {
    // The vendor stages the prefix through the pinned allocator
    // (uploadPrefix); here the corrections already ride the runtime's pooled
    // pinned staging lease, so the cut is the destination alone: a
    // prefix-sized view of the one-chunk correction region. The upload step
    // sizes its DMA from the view it is given, so the transfer is the prefix.
    TORCH_CHECK(upload_bytes <= device_address_.size.raw,
                "correction prefix of ", upload_bytes,
                " bytes exceeds the device region (",
                device_address_.size.raw, " bytes)");
    const spyre_rt::DeviceView prefix{
        device_address_.region, device_address_.offset,
        spyre_rt::ByteSize{upload_bytes}, device_address_.domain};
    counters.bytes_sent += upload_bytes;
    counters.prefixed++;
    SPYRE_RUNTIME_DEBUG() << "correction upload prefix " << upload_bytes
                          << " of " << device_address_.size.raw << " bytes";
    stream.uploadCorrectionsStep(corrections, prefix,
                                 step_barrier(pipeline_barrier_));
    return;
  }
  counters.bytes_sent += upload_bytes;
  SPYRE_RUNTIME_DEBUG() << "correction upload whole " << upload_bytes
                        << " bytes";

#ifdef TORCH_SPYRE_FLEX
  // VF-only compound correction submission: PF's maxProgramCorrections() is 0
  // (the vendor base default, runtime_scheduler.hpp:141), so this branch is
  // unreachable on PF and the flex ProgramCorrection accumulation it needs is
  // not ported to spyre_rt. Fail loudly if a VF build ever reaches it rather
  // than silently dropping the batch.
  if (ctx.batch_program_corrections) {
    TORCH_CHECK(false,
                "batched program corrections (VF compound submission) are not "
                "ported to the spyre_rt runtime; PF never batches "
                "(maxProgramCorrections() == 0)");
  }
#endif

  stream.uploadCorrectionsStep(corrections, device_address_,
                               step_barrier(pipeline_barrier_));
}

void JobPlanStepHostCompute::write(std::ostream& os) const {
  os << "  Host Compute\n";
  os << "    Correction size: " << correction_size_ << " bytes\n";
  os << "    Device address: "
     << std::string(view_to_string(device_address_)) << "\n";
  os << "    Pipeline barrier: " << (pipeline_barrier_ ? "enabled" : "disabled")
     << "\n";
}

std::ostream& operator<<(std::ostream& os, const JobPlan& plan) {
  os << "============ JobPlan =============\n";
  os << "Total steps: " << plan.steps.size() << "\n";

  // Job allocation
  if (!plan.job_allocation.empty()) {
    os << "Job allocation: "
       << std::string(view_to_string(plan.job_allocation.front()->view()))
       << "\n";
  }
  for (size_t i = 0; i < plan.program_views.size(); ++i) {
    os << "Program " << i << ": "
       << std::string(view_to_string(plan.program_views[i])) << "\n";
  }

  // The dynamic region is allocated with the plan (PrepareKernel's
  // executeAllocate), so its view is printable here next to its size.
  if (plan.dynamic_allocation.has_value()) {
    os << "Dynamic region: "
       << std::string(view_to_string((*plan.dynamic_allocation)->view()))
       << "\n";
  }
  os << "Dynamic size: " << plan.dynamic_size << " bytes\n";

  // Expected input shapes
  if (!plan.expected_input_shapes.empty()) {
    os << "Expected input shapes (" << plan.expected_input_shapes.size()
       << " tensors):\n";
    for (size_t i = 0; i < plan.expected_input_shapes.size(); ++i) {
      os << "  Input " << i << ": [";
      for (size_t j = 0; j < plan.expected_input_shapes[i].size(); ++j) {
        if (j > 0) os << ", ";
        os << plan.expected_input_shapes[i][j];
      }
      os << "]\n";
    }
  }

  // Pinned buffers
  os << "Pinned buffers: " << plan.pinned_buffers.size() << "\n";
  for (size_t i = 0; i < plan.pinned_buffers.size(); ++i) {
    const auto& buf = plan.pinned_buffers[i];
    os << "  Buffer " << i << ": ptr=" << buf->data()
       << ", size=" << buf->size() << " bytes\n";
  }

  // Detailed step information
  os << "\nDetailed Steps:\n";
  for (size_t i = 0; i < plan.steps.size(); ++i) {
    os << "Step " << i << ": ";
    os << *plan.steps[i];
  }

  os << "==================================\n";
  return os;
}

StepKind classifyStep(const JobPlanStep& step) {
  if (dynamic_cast<const JobPlanStepHostCompute*>(&step)) {
    return StepKind::HostCompute;
  }
  if (dynamic_cast<const JobPlanStepH2D*>(&step)) {
    return StepKind::H2D;
  }
  if (dynamic_cast<const JobPlanStepD2H*>(&step)) {
    return StepKind::D2H;
  }
  if (dynamic_cast<const JobPlanStepCompute*>(&step)) {
    return StepKind::Compute;
  }
  return StepKind::Unknown;
}

const char* stepKindName(StepKind kind) {
  switch (kind) {
    case StepKind::HostCompute:
      return "HostCompute";
    case StepKind::H2D:
      return "H2D";
    case StepKind::D2H:
      return "D2H";
    case StepKind::Compute:
      return "Compute";
    case StepKind::Unknown:
    default:
      return "Unknown";
  }
}

StepKind stepKindFromName(const std::string& name) {
  if (name == "HostCompute") return StepKind::HostCompute;
  if (name == "H2D") return StepKind::H2D;
  if (name == "D2H") return StepKind::D2H;
  if (name == "Compute") return StepKind::Compute;
  if (name == "Unknown") return StepKind::Unknown;
  TORCH_CHECK(false, "Unknown StepKind name: ", name);
}

StreamRole streamRoleFromName(const std::string& name) {
  if (name == "Prep") return StreamRole::Prep;
  if (name == "Dev") return StreamRole::Dev;
  TORCH_CHECK(false, "Unknown StreamRole name: ", name, " (expected Prep/Dev)");
}

std::string checkJobPlanStepOrdering(const std::vector<StepKind>& kinds,
                                     const std::vector<StreamRole>& roles) {
  if (kinds.size() != roles.size()) {
    return "kinds/roles length mismatch";
  }

  // Gate: only validate plans built as HostCompute-led (the two-stream
  // correction triple). A plan without a HostCompute is legacy single-stream
  // and stays valid (backward-compat with the pre-overlap path: pure
  // ComputeOnDevice, standalone D2H, tensor .to() moves).
  bool has_host_compute = false;
  for (StepKind k : kinds) {
    if (k == StepKind::HostCompute) {
      has_host_compute = true;
    }
  }
  if (!has_host_compute) {
    return "";
  }

  // Project into the two per-stream subsequences, preserving plan order.
  std::vector<StepKind> prep;
  std::vector<StepKind> dev;
  for (size_t i = 0; i < kinds.size(); ++i) {
    if (roles[i] == StreamRole::Prep) {
      prep.push_back(kinds[i]);
    } else {
      dev.push_back(kinds[i]);
    }
  }

  auto name_at = [](const std::vector<StepKind>& seq, size_t i) {
    return std::string(i < seq.size() ? stepKindName(seq[i]) : "<end>");
  };

  // The contract is ordering-only, not an exact triple: prepare can emit longer
  // plans (e.g. HostCompute -> H2D -> Compute -> D2H), which project to
  // S_prep = [HostCompute, H2D] and S_dev = [Compute, D2H]. What must hold is
  // the leading-producer guarantee: prep produces (HostCompute -> H2D) before
  // dev consumes (Compute). On the HAZARD path torch-spyre emits no cross-
  // stream event steps; flex derives the RAW/WAR edges from these subsequences.

  // S_prep must BEGIN with HostCompute -> H2D and carry only {HostCompute, H2D}
  // (the persistent host-compute stream; see StreamRole in job_plan.h).
  {
    if (prep.size() < 2 || prep[0] != StepKind::HostCompute ||
        prep[1] != StepKind::H2D) {
      return "S_prep ordering violation: prep stream must begin with "
             "HostCompute -> H2D, got " +
             name_at(prep, 0) + " -> " + name_at(prep, 1);
    }
    for (size_t i = 2; i < prep.size(); ++i) {
      if (prep[i] != StepKind::HostCompute && prep[i] != StepKind::H2D) {
        return "S_prep ordering violation: " + name_at(prep, i) +
               " is not permitted on the prep stream (prep carries only "
               "HostCompute / H2D)";
      }
    }
  }

  // S_dev must BEGIN with Compute (leading-producer guarantee) and carry only
  // {Compute, D2H} (the device stream; see StreamRole in job_plan.h). No
  // HostCompute/H2D.
  {
    if (dev.empty() || dev[0] != StepKind::Compute) {
      return "S_dev ordering violation: device stream must begin with Compute, "
             "got " +
             name_at(dev, 0);
    }
    for (size_t i = 1; i < dev.size(); ++i) {
      if (dev[i] != StepKind::Compute && dev[i] != StepKind::D2H) {
        return "S_dev ordering violation: " + name_at(dev, i) +
               " is not permitted on the device stream (dev carries only "
               "Compute / D2H)";
      }
    }
  }

  return "";
}

}  // namespace spyre
