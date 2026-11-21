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

"""Shared-memory acceptance: python this_file.py [--ray | --gpu]."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from verl.workers.multi_gpu.cpu_state_store import CPUStateStore, ENV_NAME


def child_mutate(root, namespace, descriptor):
    import torch
    store = CPUStateStore(namespace, root)
    tensor = store.attach(descriptor)
    tensor.add_(3)
    assert tensor.dtype == torch.float32


class SharedMemoryTests(unittest.TestCase):
    def test_spawn_maps_same_writable_storage(self):
        import multiprocessing
        import torch
        with tempfile.TemporaryDirectory() as root:
            owner = CPUStateStore('spawn-test', root, owner=True)
            tensor, desc = owner.allocate('student', 'weight', (2, 3), torch.float32, fill=2)
            process = multiprocessing.get_context('spawn').Process(target=child_mutate, args=(root, owner.namespace, desc))
            process.start()
            process.join(30)
            if process.is_alive():
                process.kill()
                process.join()
                self.fail('shared memory child timed out')
            self.assertEqual(process.exitcode, 0)
            torch.testing.assert_close(tensor, torch.full_like(tensor, 5))
            self.assertEqual(owner.inventory(), [desc])
            self.assertEqual(desc['model'], 'student')
            with self.assertRaises(ValueError):
                owner.allocate('student', 'weight', (4,), torch.float32)
            with self.assertRaises(PermissionError):
                CPUStateStore(owner.namespace, root).unlink()
            owner.unlink()
            # Unlinking the name does not invalidate existing live mappings.
            torch.testing.assert_close(tensor, torch.full_like(tensor, 5))


def ray_test():
    import ray
    import torch

    @ray.remote(num_cpus=1)
    class Reader:
        def __init__(self, descriptor):
            self.store = CPUStateStore(descriptor['namespace'], descriptor['root'])
            self.tensor = self.store.attach(descriptor)
            self.descriptor = descriptor

        def write(self, index, value):
            self.tensor[index] = value
            return os.getpid()

        def read(self):
            return {'pid': os.getpid(), 'values': self.tensor.tolist(),
                    'inode': os.stat(self.store.path / self.descriptor['key']).st_ino}

    with tempfile.TemporaryDirectory() as root:
        owner = CPUStateStore('ray-test', root, owner=True)
        tensor, descriptor = owner.allocate('student', 'ray-weight', (4,), torch.float32)
        ray.init(num_cpus=4, include_dashboard=False, runtime_env={"env_vars": {
            "PYTHONPATH": str(Path(__file__).resolve().parents[2]) + os.pathsep + str(Path(__file__).parent),
        }})
        try:
            workers = [Reader.remote(descriptor) for _ in range(4)]
            ray.get([worker.write.remote(index, index + 10) for index, worker in enumerate(workers)], timeout=60)
            results = ray.get([worker.read.remote() for worker in workers], timeout=60)
            assert len({result['pid'] for result in results}) == 4
            assert len({result['inode'] for result in results}) == 1
            assert all(result['values'] == [10, 11, 12, 13] for result in results)
            assert tensor.tolist() == [10, 11, 12, 13]
            print('RAY_SHARED_CPU_PASS ' + json.dumps(results), flush=True)
        finally:
            ray.shutdown()
            owner.unlink()


def gpu_worker():
    import copy
    import datetime
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import patch
    import torch
    import torch.distributed as dist
    from torch import nn
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, CPUOffload
    from verl.workers.multi_gpu import MultiGPUGradientSync, MultiGPUWeightPublisher
    from verl.workers.multi_gpu.shared_adam import SharedCPUAdamW
    from verl.workers.multi_gpu.teacher_store import SharedTeacherStore
    from verl.workers.actor.dp_actor import DataParallelPPOActor

    device = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    dist.init_process_group('nccl', timeout=datetime.timedelta(seconds=60))
    rank = dist.get_rank()
    assert dist.get_world_size() == 4
    try:
        def make_model():
            return nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 2))

        def owner_load():
            assert rank == 0, 'non-owner must not load checkpoints'
            torch.manual_seed(4321)
            return make_model()

        student_store = SharedTeacherStore('student')
        student = student_store.load_model(owner_load, make_model)
        reference = make_model()
        reference.load_state_dict(student.state_dict())
        actor = FSDP(student, device_id=device, use_orig_params=True,
                     sharding_strategy=MultiGPUGradientSync.sharding_strategy(), sync_module_states=True)
        student_store.finish_initialization()
        gpu_reduce = '--gpu-reduce' in sys.argv
        gradient_sync = 'gpu_reduce' if gpu_reduce else 'cpu_reduce'
        optimizer = SharedCPUAdamW(torch.optim.AdamW(actor.parameters(), lr=0.01), 1,
                                   MultiGPUWeightPublisher(1), chunk_bytes=28, fsdp_model=actor if gpu_reduce else None,
                                   gradient_sync=gradient_sync)
        reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=0.01, foreach=False)
        learner = SimpleNamespace(config=SimpleNamespace(grad_clip=0.1), actor_module=actor,
                                  actor_optimizer=optimizer)
        data = torch.arange(12, dtype=torch.float32).reshape(4, 3) / 12
        if gpu_reduce:
            assert not optimizer.workspaces and not optimizer.staging
            assert (optimizer._gpu_reduction.copy_done is not None) == (rank == optimizer.owner_rank)
        else:
            assert len(optimizer.chunks) > 1
            assert any(len(chunk) > 1 for chunk in optimizer.chunks), 'must pack across parameter boundaries'
            assert optimizer.workspace.numel() * optimizer.workspace.element_size() == 4 * 28
            assert not any(item['model'] == 'gradient/rank_slots' for item in optimizer.store.inventory())
            expected_slots = 1 if optimizer.reduce_mode == 'serial' else 2
            assert len(optimizer.workspaces) == expected_slots
            assert all(buffer.is_pinned() for buffer in optimizer.staging)
            assert sum(buffer.nbytes for buffer in optimizer.staging) == (0 if expected_slots == 1 else 56)

        def backward_context():
            return nullcontext() if gpu_reduce else actor.no_sync()

        step_reports = []
        for expected_step in (1, 2):
            with backward_context():
                actor(data[rank:rank + 1].cuda()).square().mean().backward()
            reference(data).square().mean().backward()
            if gpu_reduce:
                for actual, target in zip(student.parameters(), reference.parameters(), strict=True):
                    replicas = [torch.empty_like(actual.grad) for _ in range(4)]
                    dist.all_gather(replicas, actual.grad)
                    for replica in replicas:
                        torch.testing.assert_close(replica, actual.grad, atol=0, rtol=0)
                    torch.testing.assert_close(actual.grad.cpu(), target.grad, atol=2e-6, rtol=2e-5)
            else:
                # FSDP leaves rank-local gradients untouched before CPU reduction.
                local = make_model()
                local.load_state_dict(reference.state_dict())
                local(data[rank:rank + 1]).square().mean().backward()
                for actual, target in zip(student.parameters(), local.parameters(), strict=True):
                    torch.testing.assert_close(actual.grad.cpu(), target.grad, atol=2e-6, rtol=2e-5)
            gpu_means = []
            if not gpu_reduce:
                for parameter in student.parameters():
                    mean = parameter.grad.detach().clone()
                    dist.all_reduce(mean)
                    gpu_means.append(mean.cpu() / dist.get_world_size())
            raw_reduce = optimizer._reduce_chunk
            def checked_reduce(segments):
                assert not gpu_reduce, 'GPU gradients were reduced on the CPU again'
                raw_reduce(segments)
                for index, offset, _, size in segments:
                    actual = optimizer.grad_buffers[index][1].view(-1)[offset:offset + size]
                    expected = gpu_means[index].view(-1)[offset:offset + size]
                    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
            with patch.object(optimizer, '_reduce_chunk', side_effect=checked_reduce), \
                    patch.object(optimizer.cpu_optimizer, 'step', wraps=optimizer.cpu_optimizer.step) as step, \
                    patch.object(dist, 'broadcast', side_effect=AssertionError('GPU parameter broadcast')):
                norm = DataParallelPPOActor._optimizer_step(learner)
            calls = torch.tensor([step.call_count], device=device)
            dist.all_reduce(calls)
            assert calls.item() == 1, 'AdamW executed more or less than once across four ranks'
            reference_norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), 0.1)
            torch.testing.assert_close(norm.cpu(), reference_norm, atol=2e-6, rtol=2e-5)
            for (_, reduced), target in zip(optimizer.grad_buffers, reference.parameters(), strict=True):
                torch.testing.assert_close(reduced, target.grad, atol=2e-6, rtol=2e-5)
            reference_optimizer.step()
            for actual, target in zip(student.parameters(), reference.parameters(), strict=True):
                torch.testing.assert_close(actual.cpu(), target, atol=2e-6, rtol=2e-5)
                state = optimizer.state[actual]
                expected_state = reference_optimizer.state[target]
                assert state['step'].item() == expected_step
                torch.testing.assert_close(state['cpu_master'], target.detach(), atol=2e-6, rtol=2e-5)
                for key in ('exp_avg', 'exp_avg_sq'):
                    torch.testing.assert_close(state[key], expected_state[key], atol=2e-6, rtol=2e-5)
                replicas = [torch.empty_like(actual) for _ in range(4)]
                dist.all_gather(replicas, actual.detach())
                for replica in replicas:
                    torch.testing.assert_close(replica, actual, atol=0, rtol=0)
            assert optimizer.publisher.version == expected_step
            step_reports.append({'step': expected_step, 'adamw_calls_across_ranks': calls.item(),
                                 'grad_norm': norm.item(), 'policy_version': optimizer.publisher.version})
            optimizer.zero_grad()
            reference_optimizer.zero_grad()
        # A single bad rank must poison the REDUCED gradient and make all ranks
        # skip through the production clipping/finite-check path.
        skipped = []
        for bad_value in (float('nan'), float('inf')):
            parameters_before = [p.detach().clone() for p in student.parameters()]
            state_before = copy.deepcopy(optimizer.state_dict())
            version_before = optimizer.publisher.version
            with backward_context():
                output = actor(data[rank:rank + 1].cuda())
                if rank == 3 and (gpu_reduce or bad_value != float('inf')):
                    def poison(gradient):
                        gradient = gradient.clone()
                        gradient.reshape(-1)[0] = bad_value
                        return gradient
                    output.register_hook(poison)
                output.square().mean().backward()
            if rank == 3 and bad_value == float('inf') and not gpu_reduce:
                list(student.parameters())[-1].grad.view(-1)[-1] = bad_value  # last chunk
            with patch.object(optimizer.cpu_optimizer, 'step', wraps=optimizer.cpu_optimizer.step) as step, \
                    patch.object(dist, 'broadcast', side_effect=AssertionError('GPU parameter broadcast')):
                norm = DataParallelPPOActor._optimizer_step(learner)
            finite = torch.isfinite(norm).to(dtype=torch.int32).reshape(1)
            finite = finite.to(device)
            dist.all_reduce(finite)
            assert finite.item() == 0, 'ranks disagree about skipping nonfinite gradients'
            assert step.call_count == 0
            assert optimizer.publisher.version == version_before
            for actual, before in zip(student.parameters(), parameters_before, strict=True):
                torch.testing.assert_close(actual, before, atol=0, rtol=0)
            for index, state in optimizer.state_dict()['state'].items():
                for key, value in state.items():
                    torch.testing.assert_close(value, state_before['state'][index][key], atol=0, rtol=0)
            assert all(p.grad is None for p in student.parameters())
            skipped.append('nan' if bad_value != bad_value else 'inf')
        # Non-owner writable mapping test on a moment, then restore it.
        state = next(iter(optimizer.state.values()))
        before = state['exp_avg'].clone()
        dist.barrier()
        if rank == 3:
            state['exp_avg'].add_(1)
        dist.barrier()
        torch.testing.assert_close(state['exp_avg'], before + 1)
        dist.barrier()  # All readers finish before the writer restores shared bytes.
        if rank == 3:
            state['exp_avg'].copy_(before)
        dist.barrier()
        # Restore checkpoint by copying into mappings, never replacing them.
        checkpoint = copy.deepcopy(optimizer.state_dict())
        pointers = [value.data_ptr() for item in optimizer.state.values() for value in item.values()]
        dist.barrier()  # Each rank must finish taking its checkpoint snapshot.
        if rank == 1:
            state['exp_avg'].add_(10)
        dist.barrier()
        optimizer.publisher.version = 999
        optimizer.load_state_dict(checkpoint)
        assert optimizer.publisher.version == checkpoint['published_version']
        torch.testing.assert_close(state['exp_avg'], before)
        assert pointers == [value.data_ptr() for item in optimizer.state.values() for value in item.values()]

        # Continue after restore to verify both moments and publication state.
        with backward_context():
            actor(data[rank:rank + 1].cuda()).square().mean().backward()
        reference(data).square().mean().backward()
        DataParallelPPOActor._optimizer_step(learner)
        torch.nn.utils.clip_grad_norm_(reference.parameters(), 0.1)
        reference_optimizer.step()
        for actual, target in zip(student.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(actual.cpu(), target, atol=2e-6, rtol=2e-5)
            for key in ('step', 'exp_avg', 'exp_avg_sq'):
                torch.testing.assert_close(optimizer.state[actual][key], reference_optimizer.state[target][key],
                                           atol=2e-6, rtol=2e-5)
        assert optimizer.publisher.version == 3
        optimizer.zero_grad()

        # Delayed producer on a non-default stream, mixed rank-local absence,
        # and one globally absent parameter exercise event and zero-fill reuse.
        if not gpu_reduce:
            producer = torch.cuda.Stream(device=device)
            producer.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(producer):
                torch.cuda._sleep(2_000_000)
                for index, parameter in enumerate(student.parameters()):
                    if index == 1 or (index == 0 and rank == 3):
                        parameter.grad = None
                    else:
                        parameter.grad = torch.full_like(parameter, rank + 1)
                norm = optimizer.clip_grad_norm_(float('inf'))
            expected_squared = 0.0
            for index, ((parameter, master, _), (_, reduced)) in enumerate(zip(
                    optimizer.pairs, optimizer.grad_buffers, strict=True)):
                value = 0.0 if index == 1 else (1.5 if index == 0 else 2.5)
                expected_squared += value * value * parameter.numel()
                torch.testing.assert_close(reduced, torch.full_like(reduced, value), atol=0, rtol=0)
                if rank == optimizer.owner_rank:
                    assert (master.grad is None) == (index == 1)
            torch.testing.assert_close(norm, torch.tensor(expected_squared).sqrt(), atol=2e-6, rtol=2e-5)
            optimizer.zero_grad()

        teachers = []
        for index in range(3):
            store = SharedTeacherStore(f'teacher/{index}')
            model = store.load_model(owner_load, make_model)
            teacher = FSDP(model, device_id=device, use_orig_params=False,
                           sharding_strategy=MultiGPUGradientSync.sharding_strategy(), sync_module_states=True,
                           cpu_offload=CPUOffload(offload_params=False))
            teacher.requires_grad_(False)
            store.bind_fsdp(teacher)
            flat = teacher._handle.flat_param
            assert flat._local_shard.data_ptr() == flat._openmopd_shared_cpu.data_ptr()
            with torch.no_grad():
                first = teacher(data.cuda()).clone()
            torch.cuda.synchronize()
            dist.barrier()
            if rank == 0:
                flat._openmopd_shared_cpu.add_(0.1)
            dist.barrier()
            with torch.no_grad():
                second = teacher(data.cuda())
            assert not torch.equal(first, second), 'H2D did not read shared teacher weights'
            assert flat._local_shard.data_ptr() == flat._openmopd_shared_cpu.data_ptr()
            outputs = [torch.empty_like(second) for _ in range(4)]
            dist.all_gather(outputs, second)
            for output in outputs:
                torch.testing.assert_close(second, output, atol=0, rtol=0)
            teachers.append(teacher)
        inventory = optimizer.store.inventory()
        assert not any(item['model'].endswith('/init') for item in inventory)
        models = sorted({item['model'] for item in inventory})
        dist.barrier()
        if rank == 0:
            print('GPU_SHARED_CPU_PASS ' + json.dumps({'models': models, 'allocations': len(inventory),
                  'bytes': sum(item['nbytes'] for item in inventory), 'ranks': 4,
                  'gradient_sync': gradient_sync, 'rank_gradients_bitwise_equal': gpu_reduce,
                  'teacher_h2d_shared': True, 'adam_reference_pass': True,
                  'steps': step_reports, 'nonfinite_skipped_all_ranks': skipped,
                  'student_replicas_bitwise_equal': True,
                  'master_and_moments_match_reference': True}), flush=True)
    finally:
        dist.destroy_process_group()


def gradient_overlap_worker():
    import datetime
    import threading
    from unittest.mock import patch

    import torch
    import torch.distributed as dist
    from torch import nn
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    from verl import DataProto
    from verl.workers.actor.dp_actor import DataParallelPPOActor
    from verl.workers.config.actor import FSDPActorConfig
    from verl.workers.multi_gpu import MultiGPUGradientSync, MultiGPUWeightPublisher
    from verl.workers.multi_gpu.shared_adam import SharedCPUAdamW

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    dist.init_process_group("cpu:gloo,cuda:nccl", timeout=datetime.timedelta(seconds=60))
    rank = dist.get_rank()
    try:
        def wrap(module):
            return FSDP(module.to(device=device, dtype=torch.bfloat16), device_id=device, use_orig_params=True,
                        sharding_strategy=MultiGPUGradientSync.sharding_strategy(), sync_module_states=True)

        class Student(nn.Module):
            def __init__(self):
                super().__init__()
                self.first = wrap(nn.Linear(3, 8))
                self.optional = wrap(nn.Linear(8, 8))
                self.last = wrap(nn.Linear(8, 2))

            def forward(self, x, use_optional):
                hidden = self.first(x).tanh()
                if use_optional:
                    hidden = hidden + self.optional(hidden)
                return self.last(hidden)

        torch.manual_seed(2718)
        actor = wrap(Student())
        optimizer = SharedCPUAdamW(torch.optim.AdamW(actor.parameters(), lr=0.02), 1, MultiGPUWeightPublisher(1),
                                   chunk_bytes=28, reduce_mode="async", fsdp_model=actor)
        params = list(actor.parameters())
        masters = [nn.Parameter(p.detach().float().cpu()) for p in params]
        reference = torch.optim.AdamW(masters, lr=0.02, foreach=False)
        last_indices = optimizer._backward_layers[0][2]
        assert optimizer._backward_layers[0][1] is actor.module.last
        assert sum(buffer.nbytes for buffer in optimizer.staging) == 56
        base = torch.tensor([[0.25, 0.75, -0.5]], device=device, dtype=torch.bfloat16)
        first, second = base + 0.125 * rank, base * (rank + 1) - 1.25

        for step in (1, 2):
            with actor.no_sync():
                actor(first, use_optional=True).float().square().mean().backward()
                actor(second, use_optional=False).float().square().mean().backward()
            expected = [p.grad.clone() for p in params]
            optimizer.zero_grad()

            copied = threading.Event()
            enqueue = optimizer._enqueue_chunk
            capture = optimizer._capture_gradients

            def observe_copy(segments, slot, **kwargs):
                enqueue(segments, slot, **kwargs)
                if not copied.is_set():
                    optimizer.copy_events[slot][1].synchronize()
                    copied.set()

            def observe_ready(indices, ready, *args):
                capture(indices, ready, *args)
                if indices == last_indices:
                    # The first D2H must complete even while this autograd hook
                    # is still on the stack, before backward can return.
                    assert copied.wait(timeout=20), "D2H did not run during the final backward"

            with patch.object(optimizer, "_enqueue_chunk", new=observe_copy), \
                    patch.object(optimizer, "_capture_gradients", new=observe_ready):
                with actor.no_sync():
                    actor(first, use_optional=True).float().square().mean().backward()
                    assert not copied.is_set()
                    loss = actor(second, use_optional=False).float().square().mean()
                    with optimizer.final_backward():
                        loss.backward()
                assert copied.is_set()
                for parameter, grad in zip(params, expected, strict=True):
                    torch.testing.assert_close(parameter.grad, grad, atol=0, rtol=0)
                for master, grad in zip(masters, expected, strict=True):
                    mean = grad.float()
                    dist.all_reduce(mean)
                    master.grad = mean.cpu() / dist.get_world_size()
                norm = optimizer.clip_grad_norm_(0.15)
            reference_norm = torch.linalg.vector_norm(torch.cat([p.grad.reshape(-1) for p in masters]).double())
            torch.nn.utils.clip_grads_with_norm_(masters, 0.15, reference_norm)
            torch.testing.assert_close(norm, reference_norm.float(), atol=0, rtol=0)
            assert optimizer.last_reduce_metrics["backward_ready_layers"] == 2
            for (_, reduced), master in zip(optimizer.grad_buffers, masters, strict=True):
                torch.testing.assert_close(reduced, master.grad, atol=0, rtol=0)
            optimizer.step()
            reference.step()
            for parameter, master in zip(params, masters, strict=True):
                torch.testing.assert_close(parameter.cpu(), master.to(parameter.dtype), atol=0, rtol=0)
                for key in ("step", "exp_avg", "exp_avg_sq"):
                    torch.testing.assert_close(optimizer.state[parameter][key], reference.state[master][key],
                                               atol=0, rtol=0)
            assert optimizer.publisher.version == step
            optimizer.zero_grad()

        try:
            with actor.no_sync():
                loss = actor(first, use_optional=False).float().square().mean()
                with optimizer.final_backward():
                    loss.backward()
                    if rank == 0:
                        raise RuntimeError("injected backward failure")
            optimizer.clip_grad_norm_(0.15)
        except RuntimeError as exc:
            assert str(exc) == ("injected backward failure" if rank == 0
                                else "discarded gradient transport because backward failed on a rank")
        else:
            raise AssertionError("failed backward left usable reduced gradients")
        optimizer.zero_grad()
        assert optimizer.publisher.version == 2

        microbatch_count = 0

        class ToyActor(DataParallelPPOActor):
            def _forward_micro_batch(self, inputs, temperature, calculate_entropy=False):
                nonlocal microbatch_count
                microbatch_count += 1
                logits = self.actor_module(inputs["input_ids"], use_optional=microbatch_count == 1)
                log_probs = logits.float().log_softmax(dim=-1).gather(1, inputs["responses"])
                return None, log_probs, None, None

        config = FSDPActorConfig(ppo_mini_batch_size=2, ppo_micro_batch_size_per_gpu=1,
                                 use_torch_compile=False, use_kl_loss=False, grad_clip=0.15)
        learner = ToyActor(config, actor, optimizer, global_token_mean=True)
        batch = DataProto.from_dict(
            tensors=dict(input_ids=torch.cat((first, second)), responses=torch.tensor([[0], [1]], device=device),
                         response_mask=torch.ones((2, 1), device=device, dtype=torch.long),
                         attention_mask=torch.ones((2, 3), device=device, dtype=torch.long),
                         position_ids=torch.arange(3, device=device).expand(2, -1),
                         old_log_probs=torch.zeros((2, 1), device=device),
                         advantages=torch.ones((2, 1), device=device)),
            meta_info={"temperature": 1.0},
        )
        with patch.object(optimizer, "final_backward", wraps=optimizer.final_backward) as arm:
            learner.update_policy(batch)
        arm.assert_called_once()
        assert microbatch_count == 2 and optimizer.last_reduce_metrics["backward_ready_layers"] == 2
        assert optimizer.publisher.version == 3
        if rank == 0:
            print("GPU_GRAD_D2H_OVERLAP_PASS", flush=True)
    finally:
        dist.destroy_process_group()


def rollout_worker():
    """Exercise real worker weight publication and vLLM generation on four ranks."""
    import datetime
    import inspect
    from contextlib import nullcontext
    from types import MethodType, SimpleNamespace

    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision
    from transformers import AutoModelForCausalLM

    from verl import DataProto
    from verl.workers.actor.dp_actor import DataParallelPPOActor
    from verl.workers.config import HFModelConfig, RolloutConfig
    from verl.workers.fsdp_workers import ActorRolloutRefWorker
    from verl.workers.multi_gpu import MultiGPUGradientSync, MultiGPUWeightPublisher
    from verl.workers.multi_gpu.shared_adam import SharedCPUAdamW
    from verl.workers.multi_gpu.teacher_store import SharedTeacherStore
    from verl.workers.rollout.vllm_rollout.vllm_rollout_spmd import vLLMRollout

    device = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    dist.init_process_group('nccl', timeout=datetime.timedelta(seconds=180))
    rank = dist.get_rank()
    assert dist.get_world_size() == 4
    try:
        model_config = HFModelConfig(path=os.environ['OPENMOPD_TEST_MODEL'],
                                     override_config={'attn_implementation': 'eager'})
        store = SharedTeacherStore('student')
        student = store.load_model(
            lambda: AutoModelForCausalLM.from_pretrained(model_config.local_path, torch_dtype=torch.bfloat16),
            lambda: AutoModelForCausalLM.from_config(model_config.hf_config, torch_dtype=torch.bfloat16),
        )
        gpu_reduce = '--gpu-reduce' in sys.argv
        mixed_precision = MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32) if gpu_reduce else None
        actor = FSDP(student, device_id=device, use_orig_params=True, mixed_precision=mixed_precision,
                     sharding_strategy=MultiGPUGradientSync.sharding_strategy(), sync_module_states=True)
        store.finish_initialization()
        optimizer_async = '--optimizer-async' in sys.argv
        optimizer = SharedCPUAdamW(torch.optim.AdamW(actor.parameters(), lr=0.05), 1,
                                   MultiGPUWeightPublisher(1), async_update=optimizer_async,
                                   fsdp_model=actor if gpu_reduce else None,
                                   gradient_sync='gpu_reduce' if gpu_reduce else 'cpu_reduce')
        config = RolloutConfig(
            name='vllm', dtype='bfloat16', prompt_length=3, response_length=2, max_model_len=16,
            tensor_model_parallel_size=1, data_parallel_size=1, pipeline_model_parallel_size=1,
            max_num_seqs=1, max_num_batched_tokens=16, enforce_eager=True, free_cache_engine=False,
            enable_chunked_prefill=False, enable_prefix_caching=False, gpu_memory_utilization=0.1,
            load_format='dummy', temperature=0, ignore_eos=True, verify_weight_sync=not gpu_reduce,
            share_weights=gpu_reduce,
            multi_gpu={'enable': True, 'cpu_state_mode': 'shared'},
            engine_kwargs={'vllm': {'kv_cache_memory_bytes': 16 * 1024 * 1024}},
        )
        mesh = init_device_mesh('cuda', (4, 1, 1), mesh_dim_names=('dp', 'tp', 'pp'))
        rollout_kwargs = (
            {'actor_parameters': dict(student.named_parameters(remove_duplicate=False))} if gpu_reduce else {}
        )
        rollout = vLLMRollout(config, model_config, mesh, **rollout_kwargs)
        # Bypass Ray scheduling and expensive production model construction only;
        # use the actual worker rollout_mode/generate_sequences/trainer_mode bodies.
        worker = SimpleNamespace(
            config=SimpleNamespace(rollout=config), rollout=rollout,
            actor_module_fsdp=actor, actor_optimizer=optimizer, _is_actor=True, _is_rollout=True,
            _multi_gpu=True, _multi_gpu_async_adam=optimizer_async,
            _share_rollout_weights=gpu_reduce, _is_offload_param=False,
            base_sync_done=True, _rollout_weight_sync_count=0,
            generation_config=model_config.generation_config, gen_random_states=torch.cuda.get_rng_state(),
        )
        for name in ('_uses_cpu_adam', '_synchronous_cpu_adam', '_assert_published_policy', 'rollout_mode', 'trainer_mode'):
            setattr(worker, name, MethodType(getattr(ActorRolloutRefWorker, name), worker))
        worker.flush_pipeline = MethodType(inspect.unwrap(ActorRolloutRefWorker.flush_pipeline), worker)
        if optimizer_async:
            rollout.pipeline_start_optimizer = optimizer.start
        generate = inspect.unwrap(ActorRolloutRefWorker.generate_sequences)
        prompt = torch.tensor([[4, 5, 6]], device=device)
        fixed_prompts = None
        if '--mopd' in sys.argv:
            import numpy as np
            from unittest.mock import patch
            from verl.single_controller.base.worker_group import WorkerGroup
            from verl.single_controller.base.decorator import dispatch_nd_compute_dataproto

            class Group(WorkerGroup):
                world_size = 4

                def __init__(self):
                    pass

            global_prompts = torch.arange(4, 16).reshape(4, 3)
            global_batch = DataProto.from_dict(tensors={
                'input_ids': global_prompts, 'attention_mask': torch.ones_like(global_prompts),
                'position_ids': torch.arange(3).expand(4, -1),
            }, non_tensors={'domain': np.array(['math', 'code', 'if', 'math'], dtype=object),
                            'sample_id': np.arange(4)})
            # Use production DP splitting; substitute only Ray object transport.
            with patch('verl.utils.ray_utils.parallel_put', side_effect=lambda values, **kwargs: values):
                args, _ = dispatch_nd_compute_dataproto(list(range(4)), 4, Group(), global_batch)
            fixed_prompts = args[0][rank]
            prompt = fixed_prompts.batch['input_ids'].to(device)

        def run_rollout(validate=False):
            import copy
            prompts = copy.deepcopy(fixed_prompts) if fixed_prompts is not None else DataProto.from_dict(tensors={
                'input_ids': prompt.clone(), 'attention_mask': torch.ones_like(prompt),
                'position_ids': torch.arange(3, device=device).unsqueeze(0),
            })
            if validate:
                prompts.meta_info.update(validate=True, do_sample=False)
            result = generate(worker, prompts)
            # Trainer retains original prompt metadata when unioning generated trajectories.
            if fixed_prompts is not None:
                result.non_tensor_batch.update(copy.deepcopy(fixed_prompts.non_tensor_batch))
            return result

        before = run_rollout()
        assert before.meta_info['rollout_policy_version'] == 0
        old_weights = {name: value.detach().clone() for name, value in rollout._get_model().named_parameters()}
        if '--mopd' in sys.argv:
            from test_mopd_closed_loop import run_mopd_step
            run_mopd_step(actor, optimizer, before, model_config, device)
        else:
            def backward():
                logits = actor(prompt).logits
                # Different per-rank targets ensure this is a real distributed update.
                torch.nn.functional.cross_entropy(logits[:, -1].float(),
                                                 torch.tensor([7 + rank], device=device)).backward()

            expected_reduced = []
            if gpu_reduce:
                with actor.no_sync():
                    backward()
                for param in student.parameters():
                    local = param.grad.float()
                    gradients = [torch.empty_like(local) for _ in range(4)]
                    dist.all_gather(gradients, local)
                    expected_reduced.append(torch.stack(gradients).double().mean(0).float().cpu())
                optimizer.zero_grad()
            with nullcontext() if gpu_reduce else actor.no_sync():
                backward()
            learner = SimpleNamespace(config=SimpleNamespace(grad_clip=1.0), actor_module=actor,
                                      actor_optimizer=optimizer)
            norm = DataParallelPPOActor._optimizer_step(learner)
            assert torch.isfinite(norm)
            if gpu_reduce:
                squared = sum(expected.double().square().sum() for expected in expected_reduced)
                coefficient = min(1.0, (squared.sqrt().item() + 1e-6) ** -1)
                torch.testing.assert_close(norm, squared.sqrt().float(), atol=2e-6, rtol=2e-5)
                for (_, reduced), expected in zip(optimizer.grad_buffers, expected_reduced, strict=True):
                    torch.testing.assert_close(reduced, expected * coefficient, atol=2e-6, rtol=2e-5)
            expected_step = int(not optimizer_async)
            assert all(state['step'].item() == expected_step for state in optimizer.state.values())
        if optimizer_async:
            old_rollout = run_rollout()
            assert old_rollout.meta_info['rollout_policy_version'] == 0
            torch.testing.assert_close(old_rollout.batch['responses'], before.batch['responses'], rtol=0, atol=0)
            for name, value in rollout._get_model().named_parameters():
                torch.testing.assert_close(value, old_weights[name], rtol=0, atol=0)
        after = run_rollout(validate=optimizer_async)
        assert after.meta_info['rollout_policy_version'] == optimizer.publisher.version == 1
        assert all(state['step'].item() == 1 for state in optimizer.state.values())
        new_weights = dict(rollout._get_model().named_parameters())
        assert any(not torch.equal(old, new_weights[name]) for name, old in old_weights.items())
        # Check every runtime weight, including fused QKV and gate/up projections.
        source = dict(student.named_parameters())
        packed = {'qkv_proj': ('q_proj', 'k_proj', 'v_proj'), 'gate_up_proj': ('gate_proj', 'up_proj')}
        for name, actual in new_weights.items():
            expected = source.get(name)
            if expected is None:
                for fused, originals in packed.items():
                    if fused in name:
                        expected = torch.cat([source[name.replace(fused, original)] for original in originals])
                        break
            assert expected is not None, f'unchecked vLLM parameter: {name}'
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        # Independently decode with the newly updated HF student.
        actor.eval()
        with torch.no_grad():
            expected = prompt.clone()
            for _ in range(2):
                token = actor(expected).logits[:, -1].argmax(-1, keepdim=True)
                expected = torch.cat((expected, token), dim=-1)
        torch.testing.assert_close(after.batch['responses'].to(device), expected[:, 3:], atol=0, rtol=0)
        for parameter in student.parameters():
            replicas = [torch.empty_like(parameter) for _ in range(4)]
            dist.all_gather(replicas, parameter.detach())
            for replica in replicas:
                torch.testing.assert_close(replica, replicas[0], atol=0, rtol=0)
        if rank == 0:
            print('GPU_ROLLOUT_PASS ' + json.dumps({
                'ranks': 4, 'versions': [before.meta_info['rollout_policy_version'],
                                       after.meta_info['rollout_policy_version']],
                'real_vllm': True, 'all_runtime_weights_match_student': True,
                'gradient_sync': optimizer.gradient_sync, 'shared_vllm_weights': gpu_reduce,
                'next_tokens_match_updated_hf': True, 'adam_step': 1,
                'validation_flushed_pending_adam': optimizer_async,
                'before_tokens': before.batch['responses'].tolist(),
                'after_tokens': after.batch['responses'].tolist(),
            }), flush=True)
    finally:
        dist.destroy_process_group()


def create_rollout_fixture(path, *, gpu_reduce=False):
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    if gpu_reduce:
        from transformers import SmolLM3Config as ModelConfig, SmolLM3ForCausalLM as Model
    else:
        from transformers import Qwen2Config as ModelConfig, Qwen2ForCausalLM as Model

    torch.manual_seed(4321)
    config = ModelConfig(vocab_size=64, hidden_size=128, intermediate_size=256,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                         max_position_embeddings=32, bos_token_id=1, eos_token_id=2, pad_token_id=0,
                         tie_word_embeddings=False, attention_dropout=0.0)
    Model(config).to(dtype=torch.bfloat16).save_pretrained(path)
    vocab = {'[PAD]': 0, '[BOS]': 1, '[EOS]': 2, '[UNK]': 3,
             **{f'token{i}': i for i in range(4, 64)}}
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(vocab, unk_token='[UNK]')),
                                       pad_token='[PAD]', bos_token='[BOS]', eos_token='[EOS]', unk_token='[UNK]')
    tokenizer.save_pretrained(path)


def async_optimizer_worker():
    import datetime
    import threading
    from unittest.mock import patch

    import torch
    import torch.distributed as dist
    from torch import nn
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    from verl.workers.multi_gpu import MultiGPUGradientSync, MultiGPUWeightPublisher
    from verl.workers.multi_gpu.shared_adam import SharedCPUAdamW

    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    dist.init_process_group('cpu:gloo,cuda:nccl', timeout=datetime.timedelta(seconds=60))
    rank, owner = dist.get_rank(), 1
    original_namespace = os.environ[ENV_NAME]

    def run_updates(async_update):
        torch.manual_seed(151)
        student = nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 4))
        actor = FSDP(student.to(device=device, dtype=torch.bfloat16), device_id=device, use_orig_params=True,
                     sharding_strategy=MultiGPUGradientSync.sharding_strategy(), sync_module_states=True)
        params = list(actor.parameters())
        optimizer = SharedCPUAdamW(torch.optim.AdamW(params, lr=0.02), owner, MultiGPUWeightPublisher(owner),
                                   chunk_bytes=128, fsdp_model=actor, async_update=async_update)
        inputs = (torch.arange(8, device=device, dtype=torch.bfloat16) - rank) / 8
        updates, calls = [], []
        for version in range(1, 4):
            before = [param.detach().clone() for param in params]
            with torch.no_grad():
                old_scores = actor(inputs).clone()
            with actor.no_sync():
                actor(inputs).float().square().mean().backward()
                loss = actor(inputs * version).float().square().mean()
                with optimizer.final_backward():
                    loss.backward()
            norm = optimizer.clip_grad_norm_(0.2)
            gradients = [param.grad.clone() for param in params]
            reduced = [grad.clone() for _, grad in optimizer.grad_buffers]
            entered, release = threading.Event(), threading.Event()
            native_step = optimizer.cpu_optimizer.step

            def observe_step():
                assert rank == owner
                assert (threading.current_thread() is not threading.main_thread()) == async_update
                calls.append(version)
                if async_update and version < 3:
                    entered.set()
                    assert release.wait(15), 'owner did not overlap the old-policy score'
                native_step()

            with patch.object(optimizer.cpu_optimizer, 'step', new=observe_step):
                optimizer.step()
                optimizer.zero_grad()
                optimizer.param_groups[0]['lr'] *= 0.5
                if async_update:
                    assert optimizer.version == version - 1 and optimizer.update_pending
                    with unittest.TestCase().assertRaisesRegex(RuntimeError, 'publish the pending'):
                        optimizer.state_dict()
                    if version < 3:
                        optimizer.start()
                        optimizer.start()  # Repeated rollout calls cannot enqueue a second update.
                        if rank == owner:
                            assert entered.wait(15)
                        try:
                            with torch.no_grad():
                                torch.testing.assert_close(actor(inputs), old_scores, rtol=0, atol=0)
                        finally:
                            release.set()
                        optimizer.wait()
                        dist.barrier()
                        assert all(state['step'].item() == version for state in optimizer.state.values())
                        for param, old in zip(params, before, strict=True):
                            torch.testing.assert_close(param, old, rtol=0, atol=0)
                    # The final update is sealed but never started by rollout.
                    assert optimizer.flush() == version
            assert optimizer.version == version and not optimizer.update_pending
            assert optimizer.state_dict()['published_version'] == version
            assert all(state['step'].item() == version for state in optimizer.state.values())
            for param in params:
                replicas = [torch.empty_like(param) for _ in range(dist.get_world_size())]
                dist.all_gather(replicas, param.detach())
                for replica in replicas:
                    torch.testing.assert_close(replica, param, rtol=0, atol=0)
            updates.append([norm, *gradients, *reduced, *(p.detach().clone() for p in params),
                            *(tensor.clone() for state in optimizer.state.values() for tensor in state.values())])
        assert calls == ([1, 2, 3] if rank == owner else [])

        if async_update:
            # Skip a nonfinite update collectively, then inject a partial owner failure.
            for param in params:
                param.grad = torch.full_like(param, float('nan'))
            optimizer.step()
            assert optimizer.flush() == 3
            for param in params:
                param.grad = torch.ones_like(param)
            optimizer.step()
            native_step = optimizer.cpu_optimizer.step

            def fail_after_updating_cpu():
                native_step()
                raise RuntimeError('injected AdamW failure')

            before = [param.detach().clone() for param in params]
            with patch.object(optimizer.cpu_optimizer, 'step', new=fail_after_updating_cpu):
                optimizer.start()
                with unittest.TestCase().assertRaisesRegex(RuntimeError, 'shared CPU AdamW failed'):
                    optimizer.flush()
            assert optimizer.version == 3
            for param, old in zip(params, before, strict=True):
                torch.testing.assert_close(param, old, rtol=0, atol=0)
            optimizer.abort()
            with unittest.TestCase().assertRaisesRegex(RuntimeError, 'optimizer state is unusable'):
                optimizer.state_dict()
        return updates

    second_store = None
    try:
        synchronous = run_updates(async_update=False)
        second_store = CPUStateStore.create() if rank == 0 else None
        namespace = [second_store.namespace if second_store is not None else None]
        dist.broadcast_object_list(namespace, src=0)
        os.environ[ENV_NAME] = namespace[0]
        asynchronous = run_updates(async_update=True)
        for sync_step, async_step in zip(synchronous, asynchronous, strict=True):
            for before, after in zip(sync_step, async_step, strict=True):
                torch.testing.assert_close(before, after, rtol=0, atol=0)
        dist.barrier()
        if rank == 0:
            print('ASYNC_OPTIMIZER_PASS ranks=4 owner=1 steps=3 bitwise_equal=true', flush=True)
    finally:
        os.environ[ENV_NAME] = original_namespace
        if second_store is not None:
            second_store.unlink()
        dist.destroy_process_group()


def gpu_test():
    import signal
    owner = CPUStateStore.create()
    env = dict(os.environ, **{ENV_NAME: owner.namespace}, OMP_NUM_THREADS='1', TORCH_NCCL_ASYNC_ERROR_HANDLING='1')
    fixture = tempfile.TemporaryDirectory(prefix='openmopd-rollout-') if '--rollout' in sys.argv else None
    try:
        if fixture is not None:
            create_rollout_fixture(fixture.name, gpu_reduce='--gpu-reduce' in sys.argv)
            env['OPENMOPD_TEST_MODEL'] = fixture.name
            env['VLLM_ENABLE_V1_MULTIPROCESSING'] = '0'
        worker_flag = '--rollout-worker' if fixture is not None else '--gpu-worker'
        if '--grad-overlap' in sys.argv:
            worker_flag = '--grad-overlap-worker'
        if '--optimizer-async' in sys.argv and fixture is None:
            worker_flag = '--optimizer-async-worker'
        extra_flags = [flag for flag in ('--mopd', '--optimizer-async', '--gpu-reduce') if flag in sys.argv]
        process = subprocess.Popen([sys.executable, '-m', 'torch.distributed.run', '--standalone',
                                    '--nproc_per_node=4', __file__, worker_flag, *extra_flags], env=env,
                                   start_new_session=True)
        try:
            result = process.wait(timeout=600 if fixture is not None else 180)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise AssertionError('shared CPU GPU test timed out') from None
        assert result == 0, f'GPU worker failed: {result}'
    finally:
        owner.unlink()
        if fixture is not None:
            fixture.cleanup()


if __name__ == '__main__':
    if '--ray' in sys.argv:
        ray_test()
    elif '--gpu-worker' in sys.argv:
        gpu_worker()
    elif '--grad-overlap-worker' in sys.argv:
        gradient_overlap_worker()
    elif '--optimizer-async-worker' in sys.argv:
        async_optimizer_worker()
    elif '--rollout-worker' in sys.argv:
        rollout_worker()
    elif '--gpu' in sys.argv:
        gpu_test()
    else:
        unittest.main()
