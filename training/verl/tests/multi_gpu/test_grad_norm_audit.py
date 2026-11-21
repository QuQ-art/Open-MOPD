# Copyright 2026 Open-MOPD contributors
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
"""Bounded FP64 reference and read-only audit of real SharedCPUAdamW clipping."""
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
from verl.workers.multi_gpu.shared_adam import SharedCPUAdamW, chunked_fp64_grad_norm


class NormAuditTests(unittest.TestCase):
    def test_accumulation_stays_on_cpu(self):
        grad = torch.tensor([3., 4.])
        with torch.device('meta'):
            norm, _ = chunked_fp64_grad_norm([SimpleNamespace(grad=grad)])
        self.assertEqual(norm.device.type, 'cpu')
        self.assertEqual(norm.item(), 5.)

    def test_reference_and_unchanged_gradients(self):
        torch.manual_seed(92)
        values = [torch.randn(10003), torch.randn(213, 7), torch.empty(0)]
        saved = [g.clone() for g in values]
        params = [SimpleNamespace(grad=g, shape=g.shape) for g in values]
        params.append(SimpleNamespace(grad=None, shape=(3,)))
        actual, details = chunked_fp64_grad_norm(params, chunk_elements=73)
        reference = torch.linalg.vector_norm(torch.cat([g.double().flatten() for g in values]))
        torch.testing.assert_close(actual, reference, atol=1e-12, rtol=1e-12)
        for value, old in zip(values, saved, strict=True):
            self.assertTrue(torch.equal(value, old))
        self.assertFalse(details[-1]['present'])

    def test_cast_before_square_and_nonfinite(self):
        for values in ([1e30, -1e30, 1e-30], [float('nan')], [float('inf')]):
            grad = torch.tensor(values)
            norm, _ = chunked_fp64_grad_norm([SimpleNamespace(grad=grad)], chunk_elements=2)
            torch.testing.assert_close(norm, torch.linalg.vector_norm(grad.double()), equal_nan=True)
        norm, _ = chunked_fp64_grad_norm([SimpleNamespace(grad=torch.tensor([1e-30]))])
        self.assertGreater(norm.item(), 0)
        with self.assertRaises(ValueError):
            chunked_fp64_grad_norm([], chunk_elements=0)

    def test_audit_preserves_clipping_and_adamw_update(self):
        self._check_update('fp32')

    def test_fp64_clipping_and_adamw_match_independent_reference(self):
        self._check_update('fp64')

    def _check_update(self, mode):
        torch.manual_seed(41)
        source = torch.nn.Parameter(torch.randn(1003))
        reference = torch.nn.Parameter(source.detach().clone())
        grad = torch.randn_like(source) * 3
        source.grad = grad.clone()
        reference.grad = grad.clone()

        def allocate(store, component, name, shape, dtype, *, source=None, owner_rank=0):
            if source is None:
                return torch.zeros(shape, dtype=dtype)
            return source.detach().to(dtype, copy=True)

        expected_optimizer = torch.optim.AdamW([reference], lr=.01, foreach=False)
        if mode == 'fp32':
            expected_norm = torch.nn.utils.clip_grad_norm_([reference], .1)
        else:
            reference_norm64 = torch.linalg.vector_norm(grad.double())
            coefficient = (.1 / (reference_norm64 + 1e-6)).clamp(max=1)
            reference.grad = (grad.double() * coefficient).float()
            expected_norm = reference_norm64.float()
        module = 'verl.workers.multi_gpu.shared_adam'
        with (
            patch.dict(os.environ, OPENMOPD_GRAD_NORM_AUDIT='1', OPENMOPD_GRAD_NORM_MODE=mode),
            patch(f'{module}.CPUStateStore.from_environment'),
            patch(f'{module}.distributed_tensor', side_effect=allocate),
            patch('torch.distributed.get_rank', return_value=0),
            patch('torch.distributed.get_world_size', return_value=1),
            patch('torch.distributed.barrier'),
            patch('torch.distributed.all_reduce'),
        ):
            publisher = SimpleNamespace(version=3, publish=Mock())
            optimizer = SharedCPUAdamW(torch.optim.AdamW([source], lr=.01), 0, publisher,
                                       chunk_bytes=4096, reduce_mode='serial')
            # Transport is tested by the four-rank suite; inject its reduced buffer here.
            optimizer.chunks.clear()
            optimizer.grad_buffers[0][1].copy_(grad)
            _, master, _ = optimizer.pairs[0]
            actual_norm = optimizer.clip_grad_norm_(.1)
            if mode == 'fp32':
                self.assertTrue(torch.equal(master.grad, reference.grad))
                self.assertTrue(torch.equal(actual_norm, expected_norm))
            else:
                torch.testing.assert_close(master.grad, reference.grad, atol=1e-9, rtol=2e-7)
                torch.testing.assert_close(actual_norm, expected_norm, atol=0, rtol=1e-7)
            audit = optimizer.last_grad_norm_audit
            self.assertEqual(audit['applied_norm'], mode)
            self.assertAlmostEqual(audit['fp64_norm'], torch.linalg.vector_norm(grad.double()).item(), places=10)
            if mode == 'fp64':
                self.assertLess(audit['post_clip_relative_error'], 2e-7)
            optimizer.step()
        expected_optimizer.step()
        if mode == 'fp32':
            self.assertTrue(torch.equal(source, reference))
        else:
            torch.testing.assert_close(source, reference, atol=2e-7, rtol=1e-6)
        for key in ('step', 'exp_avg', 'exp_avg_sq'):
            actual, expected = optimizer.cpu_optimizer.state[master][key], expected_optimizer.state[reference][key]
            if mode == 'fp32':
                self.assertTrue(torch.equal(actual, expected))
            else:
                torch.testing.assert_close(actual, expected, atol=1e-9, rtol=3e-7)

    @unittest.skipUnless(os.getenv('RUN_LARGE_NORM') == '1', 'explicit CPU stress run only')
    def test_billion_element_reference(self):
        count = 3075098624
        # A stride-zero view avoids a second persistent full-size CPU allocation.
        grad = torch.ones(1).expand(count)
        actual, _ = chunked_fp64_grad_norm([SimpleNamespace(grad=grad)])
        self.assertAlmostEqual(actual.item() / math.sqrt(count), 1.0, places=12)


if __name__ == '__main__':
    torch.set_num_threads(8)
    unittest.main()
