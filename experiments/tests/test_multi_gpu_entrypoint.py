"""CPU-only acceptance tests, runnable with unittest without training dependencies."""
import importlib.util
import os
from pathlib import Path
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[2]
VALIDATOR = ROOT / 'training/verl/verl/workers/config/multi_gpu.py'
spec = importlib.util.spec_from_file_location('multi_gpu_config', VALIDATOR)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class MultiGPUEntrypointTests(unittest.TestCase):
    def launch(self, *overrides, **env):
        environment = dict(os.environ)
        environment.pop('CUDA_VISIBLE_DEVICES', None)
        environment.update(env)
        return subprocess.run(['bash', str(ROOT / 'r2.sh'), '--dry-run', *overrides],
                              env=environment, capture_output=True, text=True)

    def test_single_gpu_preserves_defaults(self):
        result = self.launch()
        self.assertEqual(result.returncode, 0, result.stderr)
        for option in ('multi_gpu.enable=false', 'share_weights=true',
                       'student_teacher_pipeline=true', 'pipeline_overlap=true'):
            self.assertIn(option, result.stdout)

    def test_multi_gpu_defaults(self):
        for count in ('2', '4'):
            result = self.launch(OPENMOPD_N_GPUS_PER_NODE=count)
            self.assertEqual(result.returncode, 0, result.stderr)
            for option in ('multi_gpu.enable=true', 'multi_gpu.gradient_sync=cpu_reduce', 'share_weights=false',
                           'student_teacher_pipeline=false', 'pipeline_overlap=false', 'multi_gpu.optimizer_async=false'):
                self.assertIn(option, result.stdout)

    def test_async_optimizer_requires_shared_mt_opd_with_one_update(self):
        env = dict(OPENMOPD_N_GPUS_PER_NODE='4', MULTI_GPU_OPTIMIZER_ASYNC='true')
        result = self.launch(**env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('multi_gpu.optimizer_async=true', result.stdout)
        for option, message in (
            ('actor_rollout_ref.rollout.multi_gpu.cpu_state_mode=separate', 'requires shared CPU state'),
            ('actor_rollout_ref.actor.ppo_epochs=2', 'requires one optimizer mini-batch'),
            ('+actor_rollout_ref.rollout.top_k_strategy=union', 'requires MT-OPD'),
            ('actor_rollout_ref.rollout.multi_gpu.verify_policy_version=false', 'requires version verification'),
        ):
            with self.subTest(override=option):
                overrides = [option]
                if option.endswith('=separate'):
                    overrides.append('actor_rollout_ref.rollout.multi_gpu.gradient_sync=auto_all_reduce')
                result = self.launch(*overrides, **env)
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn(message, result.stderr)

    def test_gpu_reduce_retains_shared_async_optimizer_and_teacher_prefetch(self):
        env = dict(OPENMOPD_N_GPUS_PER_NODE='4', MULTI_GPU_GRADIENT_SYNC='gpu_reduce',
                   MULTI_GPU_OPTIMIZER_ASYNC='true', SHARE_STUDENT_WEIGHTS='true',
                   TEACHER_LAYER_PIPELINE='true', TEACHER_LAYER_PIPELINE_MODE='prefetch')
        result = self.launch(**env)
        self.assertEqual(result.returncode, 0, result.stderr)
        for option in ('multi_gpu.gradient_sync=gpu_reduce', 'multi_gpu.cpu_state_mode=shared',
                       'multi_gpu.optimizer_async=true', 'share_weights=true', 'teacher_layer_pipeline_mode=prefetch'):
            self.assertIn(option, result.stdout)
        result = self.launch('actor_rollout_ref.rollout.multi_gpu.cpu_state_mode=separate', **env)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn('requires gradient_sync=auto_all_reduce', result.stderr)

    def test_topology_override_selects_multi_defaults(self):
        result = self.launch('trainer.n_gpus_per_node=2')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('multi_gpu.enable=true', result.stdout)

    def test_invalid_final_overrides(self):
        cases = {
            'actor_rollout_ref.rollout.multi_gpu.mode=sharded_dp': 'only mode=replicated_dp',
            'actor_rollout_ref.rollout.multi_gpu.mode=pipeline_parallel': 'only mode=replicated_dp',
            'actor_rollout_ref.rollout.multi_gpu.optimizer_owner_rank=2': 'optimizer_owner_rank',
            'actor_rollout_ref.rollout.multi_gpu.optimizer_owner_rank=-1': 'optimizer_owner_rank',
            'actor_rollout_ref.rollout.multi_gpu.synchronous_update=false': 'synchronous_update',
            'actor_rollout_ref.rollout.multi_gpu.gradient_sync=none': 'gradient_sync',
            'actor_rollout_ref.rollout.multi_gpu.gradient_sync=auto_all_reduce': 'requires gradient_sync=cpu_reduce',
            'actor_rollout_ref.rollout.multi_gpu.cpu_state_mode=invalid': 'cpu_state_mode',
            'actor_rollout_ref.rollout.pipeline_overlap=true': 'pipeline_overlap',
            'actor_rollout_ref.rollout.tensor_model_parallel_size=2': 'tensor_model_parallel_size',
            'data.train_batch_size=3': 'divisible',
            'data.token_batching.enabled=true': 'token_batching.enabled',
            'trainer.nnodes=2': 'one node',
        }
        for override, message in cases.items():
            with self.subTest(override=override):
                result = self.launch(override, OPENMOPD_N_GPUS_PER_NODE='2')
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)
                self.assertNotIn('-m verl.trainer.main_ppo', result.stdout)

    def test_sequential_teacher_slots(self):
        result = self.launch('actor_rollout_ref.rollout.teacher_layer_pipeline=true',
                             OPENMOPD_N_GPUS_PER_NODE='4')
        self.assertEqual(result.returncode, 0, result.stderr)
        for override, message in (
            ('actor_rollout_ref.rollout.teacher_param_prefetch=true', 'teacher_param_prefetch'),
            ('actor_rollout_ref.rollout.teacher_forward_overlap=true', 'teacher_forward_overlap'),
            ('reward_model.use_dynamic_bsz=true', 'fixed micro-batches'),
        ):
            result = self.launch('actor_rollout_ref.rollout.teacher_layer_pipeline=true', override,
                                 OPENMOPD_N_GPUS_PER_NODE='4')
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(message, result.stderr)

    def test_teacher_slot_prefetch_configuration(self):
        result = self.launch(OPENMOPD_N_GPUS_PER_NODE='4', TEACHER_LAYER_PIPELINE='true',
                             TEACHER_LAYER_PIPELINE_MODE='prefetch', TEACHER_LAYER_PIPELINE_STAGING_MB='128')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('teacher_layer_pipeline_mode=prefetch', result.stdout)
        for options, message in (
            (('actor_rollout_ref.rollout.teacher_layer_pipeline_mode=invalid',), 'mode must be'),
            (('actor_rollout_ref.rollout.teacher_layer_pipeline_staging_mb=1',), 'staging_mb'),
            (('actor_rollout_ref.rollout.teacher_layer_pipeline=false',), 'requires teacher_layer_pipeline'),
        ):
            result = self.launch(*options, OPENMOPD_N_GPUS_PER_NODE='4', TEACHER_LAYER_PIPELINE='true',
                                 TEACHER_LAYER_PIPELINE_MODE='prefetch')
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(message, result.stderr)

    def test_visibility(self):
        result = self.launch(OPENMOPD_N_GPUS_PER_NODE='2', CUDA_VISIBLE_DEVICES='0')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('CUDA_VISIBLE_DEVICES', result.stderr)

    def test_requires_multiple_gpus(self):
        result = self.launch(MULTI_GPU_ENABLED='true')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('greater than 1', result.stderr)

    def test_separate_states_and_nonzero_owner(self):
        result = self.launch(OPENMOPD_N_GPUS_PER_NODE='2', MULTI_GPU_CPU_STATE_MODE='separate',
                             MULTI_GPU_OPTIMIZER_OWNER_RANK='1')
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_final_override_can_repair_environment(self):
        result = self.launch('actor_rollout_ref.rollout.share_weights=false',
                             OPENMOPD_N_GPUS_PER_NODE='2', SHARE_STUDENT_WEIGHTS='true')
        self.assertEqual(result.returncode, 0, result.stderr)


class MultiGPUComponentTests(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest('torch is unavailable in this interpreter')
        self.torch = torch
        import sys
        sys.path.insert(0, str(ROOT / 'training/verl'))
        import verl.workers.multi_gpu as components
        self.components = components

    def test_owner_only_allocates_state_and_publishes(self):
        from unittest.mock import patch
        m = self.components
        for rank in (0, 1):
            parameter = self.torch.nn.Parameter(self.torch.ones(2))
            base = self.torch.optim.AdamW([parameter], lr=0.1)
            with patch.object(m.dist, 'get_rank', return_value=rank), \
                    patch.object(m.dist, 'broadcast') as broadcast, \
                    patch.object(m.dist, 'all_reduce'):
                optimizer = m.MultiGPUOptimizer(base, m.MultiGPUStateStore('shared', 1), m.MultiGPUWeightPublisher(1))
                parameter.grad = self.torch.ones_like(parameter)
                optimizer.step()
                self.assertEqual(bool(base.state), rank == 1)
                self.assertEqual(optimizer.publisher.version, 1)
                broadcast.assert_called_once()
                self.assertEqual(broadcast.call_args.kwargs['src'], 1)
                optimizer.zero_grad()
                self.assertIsNone(parameter.grad)

    def test_policy_version_mismatch_is_rejected(self):
        from unittest.mock import patch
        m = self.components
        parameter = self.torch.nn.Parameter(self.torch.ones(2))
        def mismatch(version, **kwargs):
            version[0] += 1
        with patch.object(m.dist, 'broadcast'), patch.object(m.dist, 'all_reduce', side_effect=mismatch):
            with self.assertRaisesRegex(RuntimeError, 'policy version mismatch'):
                m.MultiGPUWeightPublisher(0).publish([parameter])

    def test_separate_state_is_allocated_on_each_rank(self):
        from unittest.mock import patch
        m = self.components
        with patch.object(m.dist, 'get_rank', return_value=1):
            self.assertTrue(m.MultiGPUStateStore('separate', 0).owns_state)


if __name__ == '__main__':
    unittest.main()
