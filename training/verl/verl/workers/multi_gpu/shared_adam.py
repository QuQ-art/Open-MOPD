# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

"""Multi-rank AdamW with named FP32 masters/moments.

The owner updates shared CPU state. Each rank publishes into its own GPU
weights at a boundary where all readers of the old policy have finished.
"""
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext, suppress
from functools import partial

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from .cpu_state_store import CPUStateStore, distributed_tensor


@torch.no_grad()
def chunked_fp64_grad_norm(parameters, chunk_elements=1024 * 1024, *, include_fp32=True):
    """Read CPU gradients without changing them; at most 8 MiB FP64 scratch by default.

    Cast before squaring, accumulate each parameter and the global squared sum
    in FP64. FP32 inputs cannot overflow/underflow FP64 when squared.
    """
    if type(chunk_elements) is not int or chunk_elements <= 0:
        raise ValueError("norm chunk_elements must be a positive integer")
    total_squared = torch.zeros((), dtype=torch.float64, device="cpu")
    details = []
    for index, parameter in enumerate(parameters):
        grad = parameter.grad
        if grad is None:
            details.append(dict(parameter_index=index, present=False, shape=list(parameter.shape)))
            continue
        if grad.device.type != "cpu" or grad.dtype != torch.float32:
            raise ValueError("FP64 norm audit requires CPU FP32 master gradients")
        flat = grad.detach().view(-1)
        squared = torch.zeros((), dtype=torch.float64, device="cpu")
        for offset in range(0, flat.numel(), chunk_elements):
            scratch = flat[offset:offset + chunk_elements].to(torch.float64)
            squared.add_(scratch.square_().sum())
            del scratch
        total_squared.add_(squared)
        reference = squared.sqrt().item()
        item = dict(parameter_index=index, present=True, shape=list(grad.shape),
                    numel=grad.numel(), fp64_norm=reference)
        if include_fp32:
            fp32 = torch.linalg.vector_norm(grad, 2).item()
            item.update(fp32_norm=fp32,
                        relative_error=abs(fp32 - reference) / reference if reference else abs(fp32))
        details.append(item)
    return total_squared.sqrt(), details


class SharedCPUAdamW(torch.optim.Optimizer):
    _persistent_shared_cpu_state = True
    gradient_sync = "cpu_reduce"
    _backward_transport = None

    def __init__(self, optimizer, owner_rank, publisher, *, chunk_bytes=256 * 1024**2, reduce_mode=None,
                 fsdp_model=None, async_update=False, gradient_sync="cpu_reduce"):
        if gradient_sync not in ("cpu_reduce", "gpu_reduce"):
            raise ValueError("shared optimizer requires cpu_reduce or gpu_reduce")
        if type(chunk_bytes) is not int or chunk_bytes <= 0 or chunk_bytes % 4:
            raise ValueError("CPU reduce chunk_bytes must be a positive multiple of four")
        self.gradient_sync = gradient_sync
        self.reduce_mode = reduce_mode or os.environ.get("OPENMOPD_CPU_REDUCE_MODE", "async")
        self.measure_gradient_timing = os.environ.get("OPENMOPD_GRAD_TIMING", "0") == "1"
        self._backward_timings = []
        self.norm_audit = os.environ.get("OPENMOPD_GRAD_NORM_AUDIT", "0") == "1"
        self.norm_mode = os.environ.get("OPENMOPD_GRAD_NORM_MODE", "fp64")
        if self.norm_mode not in ("fp32", "fp64"):
            raise ValueError("CPU gradient norm mode must be fp32 or fp64")
        self.last_grad_norm_audit = None
        if self.reduce_mode not in ("serial", "double_buffer", "async"):
            raise ValueError("CPU reduce mode must be serial, double_buffer, or async")
        if optimizer.state:
            raise ValueError("SharedCPUAdamW must be constructed before the first update")
        super().__init__(optimizer.param_groups, optimizer.defaults)
        self.owner_rank = owner_rank
        self._owns_update = dist.get_rank() == owner_rank
        self.publisher = publisher
        self.async_update = async_update
        self.update_pending = False
        self._update_options = None
        self._update_future = None
        self._update_error = None
        self._update_executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="cpu-adamw")
            if async_update and self._owns_update else None
        )
        self.last_update_metrics = {}
        self.store = CPUStateStore.from_environment()
        self.pairs = []
        self.grad_buffers = []
        self.world_size = dist.get_world_size()
        self._prepared = False
        self.chunk_elements = chunk_bytes // 4
        self.workspaces = []
        self.staging = []
        self.copy_stream = None
        self.last_reduce_metrics = {}
        self._gpu_reduction = None
        if gradient_sync == "gpu_reduce":
            from .gpu_reduce import GPUGradientReduction

            parameters = (p for group in self.param_groups for p in group["params"])
            self._gpu_reduction = GPUGradientReduction(
                fsdp_model, self.store, owner_rank, self._owns_update, parameters, timing=self.measure_gradient_timing
            )
        else:
            self.workspace = distributed_tensor(self.store, "gradient/workspace", "rank_slots",
                                                (self.world_size, self.chunk_elements), torch.float32,
                                                owner_rank=owner_rank)
            self.workspaces.append(self.workspace)
        if self._gpu_reduction is None and self.reduce_mode != "serial":
            self.workspaces.append(distributed_tensor(
                self.store, "gradient/workspace", "rank_slots_1",
                (self.world_size, self.chunk_elements), torch.float32, owner_rank=owner_rank))
            self.staging = [torch.empty(self.chunk_elements, dtype=torch.float32, pin_memory=True) for _ in range(2)]
            devices = {p.device for group in self.param_groups for p in group["params"]}
            if len(devices) != 1 or next(iter(devices)).type != "cuda":
                raise ValueError("buffered CPU reduce requires parameters on one rank-local CUDA device")
            self.device = next(iter(devices))
            self.copy_stream = torch.cuda.Stream(device=self.device)
            self.copy_events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                                for _ in range(2)]
        groups = []
        for group_index, group in enumerate(self.param_groups):
            if group.get("amsgrad", False) or group.get("maximize", False):
                raise ValueError("shared CPU Adam supports ordinary AdamW only")
            masters = []
            for param_index, param in enumerate(group["params"]):
                name = f"group{group_index}/param{param_index}"
                def allocate(component, dtype, shape=param.shape, source=None):
                    return distributed_tensor(self.store, component, name, shape, dtype,
                                              source=source, owner_rank=owner_rank)
                host = allocate("student", param.dtype, source=param.detach())
                master = torch.nn.Parameter(allocate("optimizer/master", torch.float32, source=host),
                                            requires_grad=False)
                state = {
                    "step": allocate("optimizer/step", torch.float32, shape=()),
                    "exp_avg": allocate("optimizer/exp_avg", torch.float32),
                    "exp_avg_sq": allocate("optimizer/exp_avg_sq", torch.float32),
                    "cpu_master": master.detach(), "student": host,
                }
                self.state[param] = state
                self.pairs.append((param, master, host))
                masters.append(master)
                present = allocate("gradient/present", torch.bool, shape=(self.world_size,))
                reduced = (
                    allocate("gradient/reduced", torch.float32)
                    if self._gpu_reduction is None else self._gpu_reduction.reduced_grads[id(param)]
                )
                self.grad_buffers.append((present, reduced))
            groups.append(dict(params=masters, **self._options(group)))
        self.chunks = list(self._pack_chunks(range(len(self.pairs)))) if self._gpu_reduction is None else []
        self._backward_layers = []
        self._backward_chunks = []
        if (self._gpu_reduction is None and self.reduce_mode == "async" and isinstance(fsdp_model, FSDP)
                and os.environ.get("OPENMOPD_GRAD_D2H_OVERLAP", "1") == "1"):
            self._configure_backward_transport(fsdp_model)
        if self._gpu_reduction is not None and self._owns_update:
            print(f"GPU_REDUCE_WORKSPACE backend=fsdp_no_shard owner_rank={owner_rank} "
                  f"norm_mode={self.norm_mode} reduced_gradient_bytes={sum(p.numel() for p, _, _ in self.pairs)*4}",
                  flush=True)
        elif self._owns_update:
            print(f"CPU_REDUCE_WORKSPACE chunk_bytes_per_rank={chunk_bytes} "
                  f"workspace_bytes={sum(w.numel() * 4 for w in self.workspaces)} "
                  f"mode={self.reduce_mode} pinned_bytes_per_rank={sum(w.numel() * 4 for w in self.staging)} "
                  f"norm_mode={self.norm_mode} "
                  f"reduced_gradient_bytes={sum(p.numel() for p, _, _ in self.pairs) * 4} "
                  f"chunks={len(self.chunks)}", flush=True)
        self.grad_norm = distributed_tensor(self.store, "gradient", "norm", (), torch.float32,
                                            owner_rank=owner_rank)
        self.cpu_optimizer = torch.optim.AdamW(groups, foreach=False)
        for param, master, _ in self.pairs:
            self.cpu_optimizer.state[master] = {
                key: self.state[param][key] for key in ("step", "exp_avg", "exp_avg_sq")
            }

    @staticmethod
    def _options(group):
        return {key: group[key] for key in ("lr", "betas", "eps", "weight_decay") if key in group}

    def _pack_chunks(self, indices):
        segments, used = [], 0
        for index in indices:
            param = self.pairs[index][0]
            offset = 0
            while offset < param.numel():
                size = min(param.numel() - offset, self.chunk_elements - used)
                segments.append((index, offset, used, size))
                offset += size
                used += size
                if used == self.chunk_elements:
                    yield segments
                    segments, used = [], 0
        if segments:
            yield segments

    def _configure_backward_transport(self, model):
        remaining = {id(param): i for i, (param, _, _) in enumerate(self.pairs)}
        # Agree on a layer order across ranks. Reverse module order usually
        # follows backward. Keep each chunk within a layer's readiness event.
        for name, module in reversed(list(model.named_modules())):
            if not isinstance(module, FSDP) or module._handle is None:
                continue
            handle = module._handle
            if handle.uses_sharded_strategy or handle._offload_params:
                continue
            flat = handle.flat_param
            params = flat._params if handle._use_orig_params else [flat]
            indices = [remaining.pop(id(param)) for param in params if id(param) in remaining]
            if indices:
                self._add_backward_layer(name or "root", module, indices)
        if self._backward_layers:
            if remaining:
                self._add_backward_layer("remaining", None, list(remaining.values()))
            # These CPU workspace collectives can run concurrently with the
            # actor's CUDA work and use a separate collective sequence.
            self._gradient_group = dist.new_group(backend="gloo")
            self._gradient_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="grad-d2h")

    def _add_backward_layer(self, name, module, indices):
        layer_index = len(self._backward_layers)
        self._backward_layers.append((name, module, indices))
        self._backward_chunks.extend((layer_index, segments) for segments in self._pack_chunks(indices))

    @staticmethod
    def _reduce_metrics():
        return dict(d2h_s=0.0, d2h_wait_s=0.0, staging_copy_s=0.0, cpu_reduce_s=0.0, barrier_s=0.0)

    @contextmanager
    def time_backward(self):
        started = time.perf_counter()
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        yield
        end.record()
        self._backward_timings.append((begin, end, time.perf_counter() - started))

    @contextmanager
    def final_backward(self):
        """Arm the current FSDP leaf hooks for the final microbatch only."""
        if not self._backward_layers:
            yield
            return
        if self._backward_transport is not None:
            raise RuntimeError("previous gradient transport has not been consumed")
        readiness = [Future() for _ in self._backward_layers]
        finished = Future()
        hooks = []
        try:
            for (_, module, indices), ready in zip(self._backward_layers, readiness, strict=True):
                if module is None or module._sync_gradients or module._handle._has_optim_in_backward:
                    continue
                state = getattr(module._handle.flat_param, "_post_backward_hook_state", None)
                if state is not None and len(state) == 2:
                    # Forward already registered FSDP's AccumulateGrad hook.
                    # Our hook follows it and sees the restored gradient views.
                    hooks.append(state[0].register_hook(partial(self._capture_gradients, indices, ready)))
            self.last_reduce_metrics = self._reduce_metrics()
            self._backward_transport = self._gradient_executor.submit(self._reduce_during_backward, readiness, finished)
            succeeded = False
            try:
                yield
                self.last_reduce_metrics["backward_ready_layers"] = sum(ready.done() for ready in readiness)
                for (_, _, indices), ready in zip(self._backward_layers, readiness, strict=True):
                    if not ready.done():
                        # A layer may have accumulated a gradient in an earlier
                        # microbatch without running in the final one.
                        self._capture_gradients(indices, ready)
                succeeded = True
            finally:
                if not succeeded:
                    for (_, _, indices), ready in zip(self._backward_layers, readiness, strict=True):
                        if not ready.done():
                            ready.set_result((None, dict.fromkeys(indices)))
                finished.set_result(succeeded)
                if not succeeded:
                    with suppress(Exception):
                        self._wait_for_backward_transport()
        finally:
            for hook in hooks:
                hook.remove()

    def _capture_gradients(self, indices, ready, *unused):
        gradients = {}
        for index in indices:
            grad = self.pairs[index][0].grad
            gradients[index] = grad.detach() if grad is not None else None
        # In no_sync(), the gradient is produced on the AccumulateGrad stream.
        # FSDP's separate post-backward reduction stream is unused here.
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(self.device))
        ready.set_result((event, gradients))

    @torch.no_grad()
    def _reduce_during_backward(self, readiness, finished):
        with torch.cuda.device(self.device):
            self._buffered_reduce(dist.get_rank(), readiness=readiness)
        success = torch.tensor(int(finished.result()), device="cpu")
        dist.all_reduce(success, op=dist.ReduceOp.MIN, group=self._gradient_group)
        if not success.item():
            raise RuntimeError("discarded gradient transport because backward failed on a rank")

    def _wait_for_backward_transport(self):
        future, self._backward_transport = self._backward_transport, None
        if future is not None:
            future.result()

    @torch.no_grad()
    def clip_grad_norm_(self, max_norm):
        """Complete transport/reduction before global clipping and owner AdamW.

        CUDA events protect staging reads. Ready/consumed barriers protect shared
        workspace reads/reuse. Neither staging nor workspace enters checkpoints.
        """
        self._require_published_update()
        started = time.perf_counter()
        streamed = self._backward_transport is not None
        if not streamed and self._gpu_reduction is None:
            self.last_reduce_metrics = self._reduce_metrics()
        rank = dist.get_rank()
        for (param, _, _), (present, _) in zip(self.pairs, self.grad_buffers, strict=True):
            present[rank] = param.grad is not None
        if self._gpu_reduction is not None:
            self.last_reduce_metrics = self._gpu_reduction.finish()
        elif streamed:
            self._wait_for_backward_transport()
        elif self.reduce_mode == "serial":
            for segments in self.chunks:
                stamp = time.perf_counter()
                self._copy_chunk_to_cpu(segments, rank)
                self.last_reduce_metrics["d2h_s"] += time.perf_counter() - stamp
                self._transport_barrier()
                self._timed_reduce(segments, rank)
                self._transport_barrier()
        else:
            self._buffered_reduce(rank)
        self.last_reduce_metrics["transport_reduce_s"] = time.perf_counter() - started
        # Also synchronize presence flags for empty-parameter models.
        dist.barrier()
        if rank == self.owner_rank:
            for (_, master, _), (present, reduced) in zip(self.pairs, self.grad_buffers, strict=True):
                master.grad = reduced if present.any() else None
            masters = [master for _, master, _ in self.pairs]
            if self.norm_audit or self.norm_mode == "fp64":
                audit_started = time.perf_counter()
                reference, details = chunked_fp64_grad_norm(masters, include_fp32=self.norm_audit)
                audit_seconds = time.perf_counter() - audit_started
            if self.norm_mode == "fp32":
                # Explicit legacy mode for same-gradient diagnostics/regression.
                norm = torch.nn.utils.clip_grad_norm_(masters, max_norm)
                fp32_norm = norm
            else:
                if self.norm_audit:
                    fp32_norm = torch.nn.utils.get_total_norm([m.grad for m in masters if m.grad is not None])
                norm = reference
                if torch.isfinite(norm):
                    # Pass FP64 all the way to coefficient calculation; no
                    # full-size FP64 gradient or optimizer replica is created.
                    torch.nn.utils.clip_grads_with_norm_(masters, max_norm, norm)
            if self.norm_audit:
                actual, expected = fp32_norm.item(), reference.item()
                self.last_grad_norm_audit = dict(
                    published_version_before_update=self.publisher.version,
                    fp32_norm=actual, fp64_norm=expected,
                    relative_error=abs(actual - expected) / expected if expected else abs(actual),
                    relative_underestimate=(expected - actual) / expected if expected else 0.0,
                    grad_clip=float(max_norm),
                    fp32_clip_coefficient=(max_norm / (fp32_norm + 1e-6)).clamp(max=1).item(),
                    fp64_clip_coefficient=(max_norm / (reference + 1e-6)).clamp(max=1).item(),
                    applied_norm=self.norm_mode, audit_seconds=audit_seconds, parameters=details,
                )
                if self.norm_mode == "fp64" and torch.isfinite(norm):
                    post_started = time.perf_counter()
                    post, _ = chunked_fp64_grad_norm(masters, include_fp32=False)
                    target = norm * (max_norm / (norm + 1e-6)).clamp(max=1)
                    self.last_grad_norm_audit.update(
                        post_clip_fp64_norm=post.item(), expected_post_clip_norm=target.item(),
                        post_clip_relative_error=((post - target).abs() / target.clamp(min=1e-300)).item(),
                        post_clip_audit_seconds=time.perf_counter() - post_started,
                    )
            # Keep the existing FP32 reporting/finite-check interface. The
            # actual clipping coefficient above was computed using FP64 norm.
            self.grad_norm.copy_(norm)
        dist.barrier()
        self._prepared = True
        self.last_reduce_metrics["clip_total_s"] = time.perf_counter() - started
        if self._backward_timings:
            device_seconds = 0.0
            for begin, end, _ in self._backward_timings:
                end.synchronize()
                device_seconds += begin.elapsed_time(end) / 1000
            self.last_reduce_metrics["backward_device_s"] = device_seconds
            self.last_reduce_metrics["backward_wall_s"] = sum(wall for _, _, wall in self._backward_timings)
            self._backward_timings.clear()
        return self.grad_norm.clone()

    def _transport_barrier(self, group=None):
        stamp = time.perf_counter()
        dist.barrier(group=group)
        self.last_reduce_metrics["barrier_s"] += time.perf_counter() - stamp

    def _timed_reduce(self, segments, rank):
        if rank == self.owner_rank:
            stamp = time.perf_counter()
            self._reduce_chunk(segments)
            self.last_reduce_metrics["cpu_reduce_s"] += time.perf_counter() - stamp

    def _enqueue_chunk(self, segments, slot, *, event=None, gradients=None):
        """D2H only; gradients remain live and immutable until clip returns."""
        begin, done = self.copy_events[slot]
        with torch.cuda.stream(self.copy_stream):
            if event is not None:
                self.copy_stream.wait_event(event)
            begin.record(self.copy_stream)
            for index, offset, start, size in segments:
                grad = self.pairs[index][0].grad if gradients is None else gradients[index]
                destination = self.staging[slot][start:start + size]
                if grad is None:
                    destination.zero_()
                else:
                    destination.copy_(grad.detach().view(-1)[offset:offset + size],
                                      non_blocking=self.reduce_mode == "async")
            done.record(self.copy_stream)

    def _buffered_reduce(self, rank, *, readiness=None):
        if readiness is None:
            chunks = [(None, segments) for segments in self.chunks]
            group = None
            self.copy_stream.wait_stream(torch.cuda.current_stream(self.device))
        else:
            chunks = self._backward_chunks
            group = self._gradient_group

        def enqueue(index, wait):
            layer, segments = chunks[index]
            if layer is None:
                self._enqueue_chunk(segments, index % 2)
            else:
                ready = readiness[layer]
                if not wait and not ready.done():
                    return False
                event, gradients = ready.result()
                name = self._backward_layers[layer][0]
                with torch.cuda.nvtx.range(f"openmopd::io::d2h::actor_gradients::{name}"):
                    self._enqueue_chunk(segments, index % 2, event=event, gradients=gradients)
            return True

        try:
            queued = False
            for index, (_, segments) in enumerate(chunks):
                if not queued:
                    enqueue(index, wait=True)
                slot = index % 2
                begin, done = self.copy_events[slot]
                stamp = time.perf_counter()
                done.synchronize()  # CPU must not read staging before D2H completion.
                self.last_reduce_metrics["d2h_wait_s"] += time.perf_counter() - stamp
                self.last_reduce_metrics["d2h_s"] += begin.elapsed_time(done) / 1000
                self.workspace = self.workspaces[slot]
                used = segments[-1][2] + segments[-1][3]
                stamp = time.perf_counter()
                self.workspace[rank, :used].copy_(self.staging[slot][:used])
                self.last_reduce_metrics["staging_copy_s"] += time.perf_counter() - stamp
                # Previous iteration's consumed barrier freed the other slot.
                # Don't block the current reduction on a layer still in backward.
                if readiness is not None:
                    queued = index + 1 < len(chunks) and enqueue(index + 1, wait=False)
                self._transport_barrier(group)  # All ranks have published this chunk.
                if readiness is None:
                    queued = index + 1 < len(chunks) and enqueue(index + 1, wait=False)
                self._timed_reduce(segments, rank)
                self._transport_barrier(group)  # Owner has finished reading this workspace.
        finally:
            # Also drain on local exceptions: never allow pending writes into
            # staging after unwinding, zero_grad, or a subsequent optimizer call.
            self.copy_stream.synchronize()

    def _copy_chunk_to_cpu(self, segments, rank):
        """Blocking transport interface; workspace ownership is rank-local."""
        for index, offset, start, size in segments:
            grad = self.pairs[index][0].grad
            destination = self.workspace[rank, start:start + size]
            if grad is None:
                destination.zero_()
            else:
                # FSDP NO_SHARD gradients are contiguous; fail instead of making
                # an unbounded full-size contiguous copy for unsupported layouts.
                destination.copy_(grad.detach().view(-1)[offset:offset + size], non_blocking=False)

    def _reduce_chunk(self, segments):
        """Owner-only CPU mean directly into persistent reduced-gradient views."""
        for index, offset, start, size in segments:
            destination = self.grad_buffers[index][1].view(-1)[offset:offset + size]
            torch.sum(self.workspace[:, start:start + size], dim=0, out=destination)
            destination.div_(self.world_size)

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("SharedCPUAdamW does not support closures")
        self._require_published_update()
        if not self._prepared:
            self.clip_grad_norm_(float("inf"))
        if not torch.isfinite(self.grad_norm):
            self.zero_grad()
            return
        self.update_pending = True
        if self._owns_update:
            # The scheduler advances after step(); the deferred update must use
            # the options that accompanied these gradients.
            self._update_options = [
                {key: value.detach().clone() if torch.is_tensor(value) else value
                 for key, value in self._options(group).items()}
                for group in self.param_groups
            ]
        self._prepared = False
        if not self.async_update:
            self.publish()

    def _require_published_update(self):
        if self._update_error is not None:
            raise RuntimeError("shared CPU optimizer state is unusable") from self._update_error
        if self.update_pending:
            raise RuntimeError("publish the pending shared CPU update before reusing gradients or state")

    @property
    def version(self):
        return self.publisher.version

    def start(self):
        """Start the sealed update on the owner, without entering collectives."""
        if self._update_options is None or self._update_error is not None:
            return
        options, self._update_options = self._update_options, None
        try:
            if self.async_update:
                self._update_future = self._update_executor.submit(self._apply_cpu_update, options)
            else:
                self._apply_cpu_update(options)
        except Exception as error:
            self._update_error = error

    @torch.no_grad()
    def _apply_cpu_update(self, options):
        def nvtx(name):
            return torch.cuda.nvtx.range(name) if self.pairs and self.pairs[0][0].is_cuda else nullcontext()

        for target, saved in zip(self.cpu_optimizer.param_groups, options, strict=True):
            target.update(saved)
        start = time.perf_counter()
        with nvtx("openmopd::cpu::optimizer_update"):
            with nvtx("openmopd::cpu::adamw"):
                self.cpu_optimizer.step()
            cast_start = time.perf_counter()
            with nvtx("openmopd::cpu::weight_cast"):
                for _, master, host in self.pairs:
                    host.copy_(master)
                    master.grad = None
        end = time.perf_counter()
        self.last_update_metrics = dict(cpu_optimizer_s=end - start, cpu_adamw_s=cast_start - start,
                                        cpu_weight_cast_s=end - cast_start)

    def wait(self):
        """Drain owner CPU work. The owner reports any failure at publish()."""
        self.start()
        if self._update_future is not None:
            try:
                self._update_future.result()
            except Exception as error:
                self._update_error = error

    @torch.no_grad()
    def publish(self):
        """All ranks call on their main worker threads, after rollout/scoring."""
        pending = int(self.update_pending)
        wait_start = time.perf_counter()
        self.wait()
        device = self.pairs[0][0].device if self.pairs else self.grad_norm.device
        status = torch.tensor([self.version, -self.version, pending, -pending, int(self._update_error is not None)],
                              device=device, dtype=torch.int64)
        dist.all_reduce(status, op=dist.ReduceOp.MAX)
        version, neg_version, pending, neg_pending, failed = status.tolist()
        if failed or version != -neg_version or pending != -neg_pending:
            error = RuntimeError("shared CPU AdamW failed" if failed else "shared CPU update or policy version mismatch")
            if self._update_error is not None:
                raise error from self._update_error
            self._update_error = error
            raise error
        if pending:
            wait_end = time.perf_counter()
            if self.async_update and device.type == "cuda":
                # vLLM weight aliases and scoring can read on other streams.
                torch.cuda.synchronize(device)
            with torch.cuda.nvtx.range("openmopd::io::h2d::student_publish") if device.type == "cuda" else nullcontext():
                for param, _, host in self.pairs:
                    param.copy_(host)
            self.publisher.publish((param for param, _, _ in self.pairs), broadcast_parameters=False)
            self.update_pending = False
            self._update_future = None
            self.last_update_metrics["publish_wait_s"] = wait_end - wait_start
            self.last_update_metrics["publish_copy_s"] = time.perf_counter() - wait_end
        return self.version

    def flush(self):
        return self.publish()

    def abort(self):
        """Locally drain work already running and invalidate this training state."""
        self._update_options = None
        self.wait()
        if self._update_executor is not None:
            self._update_executor.shutdown(wait=True)
        self._update_future = None
        self.update_pending = False
        if self._update_error is None:
            self._update_error = RuntimeError("shared CPU optimizer was aborted")

    def zero_grad(self, set_to_none=True):
        self._wait_for_backward_transport()
        self._backward_timings.clear()
        if self._gpu_reduction is not None:
            self._gpu_reduction.reset()
        super().zero_grad(set_to_none=set_to_none)
        if not self.update_pending:
            for _, master, _ in self.pairs:
                master.grad = None
        self._prepared = False

    def state_dict(self):
        self._require_published_update()
        state = super().state_dict()
        state["published_version"] = self.publisher.version
        return state

    def load_state_dict(self, state_dict):
        self._require_published_update()
        # Never let Optimizer.load_state_dict replace named mappings or cast FP32
        # moments to BF16. Restore into existing shared views in-place.
        for group, saved in zip(self.param_groups, state_dict["param_groups"], strict=True):
            for param, index in zip(group["params"], saved["params"], strict=True):
                if dist.get_rank() == self.owner_rank:
                    for key, destination in self.state[param].items():
                        destination.copy_(state_dict["state"][index][key])
            group.update({key: value for key, value in saved.items() if key != "params"})
        dist.barrier()
        with torch.no_grad():
            for param, _, host in self.pairs:
                param.copy_(host)

        self.publisher.version = int(state_dict.get("published_version", max(
            (state["step"].item() for state in self.state.values()), default=0)))
        self.publisher.assert_version(param for param, _, _ in self.pairs)
