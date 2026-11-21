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

"""FSDP NO_SHARD gradient reduction for the shared CPU optimizer."""

from dataclasses import dataclass

import torch
from torch.distributed.algorithms._comm_hooks.default_hooks import DefaultState, allreduce_hook
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from .cpu_state_store import distributed_tensor


@dataclass
class _HandleReduction:
    handle: object
    state: DefaultState
    parameters: tuple
    destination: torch.Tensor | None
    reduced: bool = False


class GPUGradientReduction:
    """Keep FSDP's gradient averaging and copy its FP32 result only on the owner."""

    def __init__(self, model, store, owner_rank, owns_update, parameters, *, timing):
        if not isinstance(model, FSDP):
            raise ValueError("gpu_reduce requires an FSDP1 model")
        self.timing = timing
        self.handles = []
        self.reduced_grads = {}
        self.events = []
        self.copy_events = []
        self.copy_done = torch.cuda.Event() if owns_update else None
        self.copied = False
        states = []
        for name, module in model.named_modules():
            if not isinstance(module, FSDP) or module._handle is None:
                continue
            handle = module._handle
            if handle.uses_sharded_strategy or handle._offload_params or handle._reduce_dtype != torch.float32:
                raise ValueError("gpu_reduce requires NO_SHARD, resident GPU parameters and FP32 gradient reduction")
            flat = handle.flat_param
            if not flat.is_cuda:
                raise ValueError("gpu_reduce requires CUDA parameters")
            shared = distributed_tensor(
                store, "gradient/gpu_reduced", name or "root", flat.shape, torch.float32, owner_rank=owner_rank
            )
            params = tuple(flat._params) if handle._use_orig_params else (flat,)
            views = handle._get_unflat_views(shared) if handle._use_orig_params else (shared,)
            for param, view in zip(params, views, strict=True):
                self.reduced_grads[id(param)] = view
            state = _HandleReduction(handle, DefaultState(module.process_group), params, shared if owns_update else None)
            self.handles.append(state)
            states.append((module, state))
        if not self.handles or any(id(param) not in self.reduced_grads for param in parameters):
            raise ValueError("gpu_reduce requires every optimizer parameter to be managed by FSDP")

        model.register_comm_hook(None, self._reduce)
        # FSDP registers one hook over the tree. Give each handle its own
        # destination, since flattened gradients can have identical sizes.
        for module, state in states:
            module._comm_hook_state = state

    @torch.no_grad()
    def _reduce(self, state, grad):
        if grad.dtype != torch.float32:
            raise RuntimeError("FSDP did not supply an FP32 GPU gradient for all-reduce")
        if self.timing:
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
        allreduce_hook(state.state, grad)
        if self.timing:
            end.record()
            self.events.append((begin, end))
        if state.destination is not None:
            if self.timing:
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record()
            # FSDP casts back to the parameter dtype after this hook. Capture
            # the FP32 mean here without keeping FP32 gradients live on every GPU.
            state.destination.copy_(grad, non_blocking=True)
            self.copy_done.record()
            self.copied = True
            if self.timing:
                end.record()
                self.copy_events.append((begin, end))
        state.reduced = True

    def finish(self):
        for state in self.handles:
            if state.reduced or not any(param.grad is not None for param in state.parameters):
                continue
            # A handle may have accumulated a gradient in an earlier
            # microbatch under no_sync and then been unused in the final one.
            grad = state.handle.flat_param.grad.detach()
            fp32_grad = grad.to(dtype=torch.float32)
            self._reduce(state, fp32_grad)
            if grad.dtype != fp32_grad.dtype:
                grad.copy_(fp32_grad)

        self.wait_for_copy()
        if self.timing:
            return {
                "all_reduce_s": self._elapsed_seconds(self.events),
                "owner_d2h_s": self._elapsed_seconds(self.copy_events),
            }
        return {}

    @staticmethod
    def _elapsed_seconds(events):
        seconds = 0.0
        for begin, end in events:
            end.synchronize()
            seconds += begin.elapsed_time(end) / 1000
        return seconds

    def wait_for_copy(self):
        if self.copied:
            self.copy_done.synchronize()
            self.copied = False

    def reset(self):
        self.wait_for_copy()
        self.events.clear()
        self.copy_events.clear()
        for state in self.handles:
            state.reduced = False
