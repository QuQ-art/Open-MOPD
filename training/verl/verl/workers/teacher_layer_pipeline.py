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
"""One teacher's worth of CUDA slots, handed to the next teacher layer by layer.

Sequential mode copies the active teacher from shared CPU mappings before its
forward. Multi-GPU prefetch uses a bounded pinned staging pool and starts the
first teacher's copies during each student scoring cycle. The standalone
single-GPU teacher ring retains its cyclic handoff.

Frozen FSDP1 teachers execute in a fixed ring. After each FSDP wrapper returns,
its compute stream records the last use of that slot; a copy stream waits for
that event before overwriting it with the next teacher's pinned CPU shard.
FSDP's pre-unshard stream waits for the copy before exposing the slot as views.
The root slot (including tied embeddings/head) is released only at model exit.
"""

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial

import torch
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp._flat_param import HandleTrainingState
from torch.distributed.fsdp._runtime_utils import _lazy_init


@dataclass
class _Slot:
    tensor: torch.Tensor
    owner: int | None = None
    # Copy completion when assigned, previous GPU use when free.
    ready: torch.cuda.Event | None = None
    in_use: bool = False
    pending: object = None


class TeacherLayerPipeline:
    """Inference-only NO_SHARD with identical rank-local FSDP wrapping.

    sequential=True uses blocking copies directly from shared CPU mappings.
    With shared mmap shards, asynchronous mode stages into a bounded pinned
    buffer pair. Otherwise it retains the single-GPU pinned-shard prefetch ring.

    Each wrapper must execute exactly once per forward, under no_grad. Parameters
    must remain immutable and may only be used inside their owning wrapper (root
    parameters can be used throughout the model). Models must not return parameter
    aliases or launch parameter-consuming work on unsynchronized side streams.
    """

    def __init__(self, models: list[FSDP], names: list[str], max_mb: int, slot_tensors=None, *, sequential=False,
                 shared_staging_mb=128):
        if len(models) < 2 or len(models) != len(names) or len(set(names)) != len(names):
            raise ValueError("teacher layer pipeline requires at least two distinct named teachers")
        if max_mb <= 0:
            raise ValueError("teacher_layer_pipeline_max_mb must be positive")
        self.sequential = sequential
        self.modules = []
        shared_sources = []
        signature = None
        for model in models:
            if not isinstance(model, FSDP):
                raise ValueError("teacher layer pipeline requires FSDP1")
            _lazy_init(model, model)
            modules = {
                name: module
                for name, module in model.named_modules()
                if isinstance(module, FSDP) and module._handle is not None
            }
            if not modules or model.training:
                raise ValueError("teacher layer pipeline requires eval models with FSDP parameters")
            layout = []
            for name, module in modules.items():
                handle = module._handle
                source = handle.flat_param._local_shard
                shared = getattr(handle.flat_param, "_openmopd_shared_cpu", None)
                shared_sources.append(shared is not None)
                if (
                    (handle.world_size != 1 and not sequential and shared is None)
                    or handle.uses_sharded_strategy
                    or not handle._offload_params
                    or handle._use_orig_params
                    or handle._uses_param_mixed_precision
                    or module.forward_prefetch
                ):
                    raise ValueError(
                        "teacher layer pipeline requires CPU-offloaded NO_SHARD, orig_params=false, "
                        "no parameter mixed precision, and forward_prefetch=false"
                    )
                if (
                    source.device.type != "cpu"
                    or handle.flat_param.requires_grad
                    or (not sequential and shared is None and not source.is_pinned())
                    or handle.flat_param.device.type != "cpu"
                    or handle._training_state != HandleTrainingState.IDLE
                ):
                    raise ValueError("teacher layer pipeline requires idle CPU shards (pinned for asynchronous mode)")
                if shared is not None and shared.data_ptr() != source.data_ptr():
                    raise ValueError("teacher slot source must retain its shared CPU mapping")
                if "pre_unshard" in handle.__dict__:
                    raise ValueError("teacher layer pipeline cannot share a handle with another prefetcher")
                layout.append(
                    (
                        name,
                        handle.device,
                        source.dtype,
                        source.shape,
                        tuple(handle.flat_param._fqns),
                        tuple(handle.flat_param._shapes),
                    )
                )
            if signature is not None and layout != signature:
                raise ValueError("teacher layer pipeline requires identical FSDP parameter layouts and devices")
            signature = layout
            self.modules.append(modules)

        self.bytes = sum(m._handle.flat_param._local_shard.nbytes for m in self.modules[0].values())
        if self.bytes > max_mb * 1024 * 1024:
            raise ValueError(f"teacher slot pool is {self.bytes} bytes, above the {max_mb} MiB cap")
        self.names = names
        self.device = models[0].compute_device
        self.stream = None if sequential else torch.cuda.Stream(device=self.device)
        if any(shared_sources) and not all(shared_sources):
            raise ValueError("teacher pipeline cannot mix shared mmap and private CPU sources")
        self.shared_staging = not sequential and all(shared_sources)
        self.staging = []
        self.staging_events = []
        self.staging_index = 0
        self.staging_bytes = 0
        self.executor = None
        if self.shared_staging:
            if not isinstance(shared_staging_mb, int) or isinstance(shared_staging_mb, bool) or shared_staging_mb < 2:
                raise ValueError("teacher shared staging budget must be at least 2 MiB")
            capacity = (shared_staging_mb * 1024 * 1024 // 2 // 8) * 8
            self.staging = [torch.empty(capacity, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
            self.staging_events = [None, None]
            self.staging_bytes = 2 * capacity
            # The submit thread must not wait for a staging buffer: it must
            # continue launching the current teacher's GPU kernels.
            self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="teacher-h2d")
        self.slots = {
            name: _Slot(
                slot_tensors[name] if slot_tensors is not None
                else torch.empty_like(module._handle.flat_param._local_shard, device=self.device)
            )
            for name, module in self.modules[0].items()
        }
        # Respect the allocator history of storage allocated on the caller's stream.
        if self.stream is not None:
            self.stream.wait_stream(torch.cuda.current_stream(self.device))
        self.copy_counts = [0] * len(models)
        self.use_counts = [0] * len(models)
        self.expected = 0
        self.active = None
        self.seen = set()
        self.released = set()
        self.broken = False
        self.closed = False
        self.lock = threading.Lock()
        self.hooks = []
        self.originals = []
        for index, (model, modules) in enumerate(zip(models, self.modules, strict=True)):
            self.hooks.append(model.register_forward_pre_hook(partial(self._begin, index), prepend=True))
            for name, module in modules.items():
                handle = module._handle
                self.originals.append((handle, handle.pre_unshard))
                handle.pre_unshard = partial(self._acquire, index, name)
                self.hooks.append(module._fsdp_wrapped_module.register_forward_pre_hook(
                    partial(self._forward_enter, index, name)))
                self.hooks.append(module._fsdp_wrapped_module.register_forward_hook(
                    self._forward_exit, always_call=True))
                self.hooks.append(module.register_forward_hook(partial(self._release, index, name)))
            # Register after the root slot's release hook. Runs even if forward failed.
            self.hooks.append(model.register_forward_hook(partial(self._finish, index), always_call=True))

    def _check_live(self):
        if self.closed or self.broken:
            raise RuntimeError("teacher layer pipeline is closed or failed; discard the failed models")

    def _forward_enter(self, index, name, module, args):
        torch.cuda.nvtx.range_push(f"openmopd::compute::teacher_layer_forward::{self.names[index]}::{name or 'root'}")

    def _forward_exit(self, module, args, output):
        torch.cuda.nvtx.range_pop()

    def _stage(self, index, name, last_use=None):
        slot = self.slots[name]
        if slot.in_use:
            raise RuntimeError(f"attempt to overwrite an active teacher slot: {name}")
        flat = self.modules[index][name]._handle.flat_param
        source = flat._local_shard
        if hasattr(flat, "_openmopd_shared_cpu"):
            from verl.workers.multi_gpu.teacher_store import SharedTeacherStore

            source = SharedTeacherStore.h2d_source(flat)
        slot.owner = index
        self.copy_counts[index] += 1
        if self.executor is not None:
            slot.pending = self.executor.submit(self._stage_shared, index, name, source, last_use)
            return
        label = name or "root"
        if self.sequential:
            with torch.cuda.nvtx.range(f"openmopd::io::h2d::teacher_layer_prefetch::{self.names[index]}::{label}"):
                if last_use is not None:
                    last_use.synchronize()
                slot.tensor.copy_(source, non_blocking=False)
                slot.ready = torch.cuda.Event()
                slot.ready.record(torch.cuda.current_stream(self.device))
            return
        with (
            torch.cuda.stream(self.stream),
            torch.cuda.nvtx.range(f"openmopd::io::h2d::teacher_layer_prefetch::{self.names[index]}::{label}"),
        ):
            if last_use is not None:
                self.stream.wait_event(last_use)
            slot.tensor.copy_(source, non_blocking=True)
            slot.tensor.record_stream(self.stream)
            slot.ready = torch.cuda.Event()
            slot.ready.record(self.stream)

    def _stage_shared(self, index, name, source, last_use):
        """Stage mmap chunks through two pinned buffers; each reuse waits for DMA."""
        slot = self.slots[name]
        label = name or "root"
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream), torch.cuda.nvtx.range(
            f"openmopd::io::h2d::teacher_layer_prefetch::{self.names[index]}::{label}"
        ):
            if last_use is not None:
                self.stream.wait_event(last_use)
            src = source.view(-1)
            dst = slot.tensor.view(-1)
            chunk_elements = self.staging[0].numel() // source.element_size()
            for start in range(0, src.numel(), chunk_elements):
                staging_index = self.staging_index
                self.staging_index = (staging_index + 1) % len(self.staging)
                done = self.staging_events[staging_index]
                if done is not None:
                    with torch.cuda.nvtx.range("openmopd::wait::teacher_staging_reuse"):
                        done.synchronize()
                count = min(chunk_elements, src.numel() - start)
                staging = self.staging[staging_index][:count * source.element_size()].view(source.dtype)
                with torch.cuda.nvtx.range("openmopd::io::cpu::teacher_mmap_to_pinned"):
                    staging.copy_(src[start:start + count])
                dst[start:start + count].copy_(staging, non_blocking=True)
                done = torch.cuda.Event()
                done.record(self.stream)
                self.staging_events[staging_index] = done
            slot.tensor.record_stream(self.stream)
            ready = torch.cuda.Event()
            ready.record(self.stream)
            return ready

    def prefetch_first(self):
        """Queue the first teacher's missing copies from the student scoring hook."""
        self._check_live()
        if self.sequential:
            return  # No copying during student scoring.
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("cannot prime teacher slots during a teacher forward")
        try:
            if self.expected != 0:
                raise RuntimeError("previous teacher scoring cycle has not completed")
            self._prime()
        finally:
            self.lock.release()

    def _prime(self):
        for name, slot in self.slots.items():
            if slot.owner is None:
                self._stage(0, name, slot.ready)

    def _begin(self, index, module, args):
        self._check_live()
        if torch.is_grad_enabled() or module.training:
            raise RuntimeError("teacher layer pipeline only supports eval forwards under no_grad")
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("teacher layer pipeline does not support concurrent or reentrant teachers")
        try:
            if index != self.expected:
                raise RuntimeError(f"expected teacher {self.names[self.expected]}, got {self.names[index]}")
            if self.sequential:
                for name in self.slots:
                    self._stage(index, name, self.slots[name].ready)
            elif index == 0:
                # Also support teacher-only scoring with no student callback.
                self._prime()
            self.active = (index, threading.get_ident())
            self.seen = set()
            self.released = set()
            torch.cuda.nvtx.range_push(f"openmopd::compute::teacher_layer_model_forward::{self.names[index]}")
        except BaseException:
            self.lock.release()
            raise

    def _acquire(self, index, name):
        self._check_live()
        if self.active != (index, threading.get_ident()) or name in self.seen:
            raise RuntimeError("teacher layers must execute exactly once within their model forward")
        slot = self.slots[name]
        if slot.pending is not None:
            with torch.cuda.nvtx.range("openmopd::wait::teacher_stage_submission"):
                slot.ready = slot.pending.result()
            slot.pending = None
        if slot.in_use or slot.owner != index or slot.ready is None:
            raise RuntimeError(f"teacher slot not staged for {self.names[index]}: {name}")
        stream = torch.cuda.current_stream(self.device)
        stream.wait_event(slot.ready)
        slot.tensor.record_stream(stream)
        self.modules[index][name]._handle.flat_param.data = slot.tensor
        slot.in_use = True
        self.seen.add(name)
        self.use_counts[index] += 1
        # FSDP now makes its unshard stream wait for this pre-unshard stream.
        return True

    def _release(self, index, name, module, args, output):
        handle = module._handle
        if handle._training_state != HandleTrainingState.IDLE or handle.flat_param.device.type != "cpu":
            raise RuntimeError("teacher slot released before FSDP reshard completed")
        slot = self.slots[name]
        if not slot.in_use or slot.owner != index:
            raise RuntimeError("teacher slot released without acquisition")
        # Python's forward has returned, but its CUDA kernels may still read weights.
        compute = torch.cuda.current_stream(self.device)
        slot.tensor.record_stream(compute)
        last_use = torch.cuda.Event()
        last_use.record(compute)
        handle._use_unsharded_views(as_params=False)
        slot.in_use = False
        self.released.add(name)
        # Shared mmap prefetch starts a new cycle during Student logprob. Keep
        # the last-use fence until that callback submits the next Math copy.
        if self.sequential or (self.shared_staging and index == len(self.names) - 1):
            slot.ready = last_use
            slot.owner = None
        else:
            self._stage((index + 1) % len(self.names), name, last_use)

    def _finish(self, index, module, args, output):
        if self.active != (index, threading.get_ident()):
            return  # The pre-hook rejected this invocation before it acquired the ring.
        try:
            if output is None:
                self.broken = True  # Do not mask the original forward exception.
            elif self.released != set(self.slots):
                self.broken = True
                raise RuntimeError("teacher forward skipped FSDP layers; fixed layer execution is required")
            else:
                self.expected = (index + 1) % len(self.names)
        finally:
            torch.cuda.nvtx.range_pop()
            self.active = None
            self.lock.release()

    def close(self):
        """Drain CUDA work before restoring ordinary FSDP; failed models must be discarded."""
        if self.closed:
            return
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("cannot close teacher slots during a teacher forward")
        try:
            if self.executor is not None:
                self.executor.shutdown(wait=True)
                for slot in self.slots.values():
                    if slot.pending is not None:
                        slot.pending.result()
            torch.cuda.synchronize(self.device)
            for hook in self.hooks:
                hook.remove()
            for handle, _ in self.originals:
                del handle.pre_unshard
            self.closed = True
            self.slots.clear()
            self.staging.clear()
        finally:
            self.lock.release()
