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

"""Paired transport/reduce benchmark; identical BF16 gradients, no backward changes."""
import argparse
import datetime
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch
import torch.distributed as dist
from verl.workers.multi_gpu import MultiGPUWeightPublisher
from verl.workers.multi_gpu.shared_adam import SharedCPUAdamW

parser = argparse.ArgumentParser()
parser.add_argument('--output', required=True)
parser.add_argument('--elements', type=int, default=3075098624)
parser.add_argument('--rounds', type=int, default=3)
parser.add_argument('--patterned-gradients', action='store_true')
args = parser.parse_args()
device = int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(device)
torch.set_num_threads(8)
dist.init_process_group('nccl', timeout=datetime.timedelta(seconds=600))
rank = dist.get_rank()
try:
    parameter = torch.nn.Parameter(torch.zeros(args.elements, device=device, dtype=torch.bfloat16))
    parameter.grad = torch.full_like(parameter, rank + 1)
    # A nonconstant period crosses every workspace boundary, so stale chunks or
    # premature slot reuse cannot pass merely because every chunk equals 2.5.
    block_size = 251 * 65536
    if args.patterned_gradients:
        period = ((torch.arange(251, device=device) + 17 * rank) % 251 - 125).float() / 128
        tile = period.to(torch.bfloat16).repeat(65536)
        for offset in range(0, args.elements, block_size):
            size = min(block_size, args.elements - offset)
            parameter.grad[offset:offset + size].copy_(tile[:size])
        del tile, period
        expected_period = torch.stack([
            ((torch.arange(251) + 17 * r) % 251 - 125).float() / 128 for r in range(dist.get_world_size())
        ]).mean(0)
        expected_tile = expected_period.repeat(65536) if rank == 0 else None
        cycles, tail = divmod(args.elements, 251)
        reference_norm = (expected_period.double().square().sum() * cycles +
                          expected_period[:tail].double().square().sum()).sqrt().item()
    opt = SharedCPUAdamW(torch.optim.AdamW([parameter]), 0, MultiGPUWeightPublisher(0), reduce_mode='async')
    modes = ['serial', 'double_buffer', 'async']
    records = []
    # Warm every mode, then rotate order to reduce systematic warm-cache/order bias.
    for round_id in range(-1, args.rounds):
        order = modes if round_id < 0 else modes[round_id % 3:] + modes[:round_id % 3]
        for mode in order:
            opt.reduce_mode = mode
            opt.workspace = opt.workspaces[0]
            dist.barrier()
            torch.cuda.synchronize()
            start = time.perf_counter()
            norm = opt.clip_grad_norm_(float('inf'))
            elapsed = time.perf_counter() - start
            assert torch.isfinite(norm)
            if args.patterned_gradients:
                if rank == 0:
                    for offset in range(0, args.elements, block_size):
                        size = min(block_size, args.elements - offset)
                        assert torch.equal(opt.grad_buffers[0][1][offset:offset + size], expected_tile[:size])
            else:
                for offset in range(0, args.elements, 1024 * 1024):
                    torch.testing.assert_close(opt.grad_buffers[0][1][offset:offset + 1024 * 1024],
                                               torch.full_like(opt.grad_buffers[0][1][offset:offset + 1024 * 1024], 2.5),
                                               atol=0, rtol=0)
            entry = dict(round=round_id, mode=mode, rank=rank, elapsed_s=elapsed, **opt.last_reduce_metrics)
            if args.patterned_gradients:
                entry.update(gradient_matches_exact_reference=True, norm=float(norm), fp64_reference_norm=reference_norm)
                entry['norm_mode'] = opt.norm_mode
                if opt.norm_mode == 'fp64':
                    torch.testing.assert_close(norm.double(), torch.tensor(reference_norm, dtype=torch.float64),
                                               rtol=1e-6, atol=0)
            entries = [None] * dist.get_world_size()
            dist.all_gather_object(entries, entry)
            if rank == 0:
                records.extend(entries)
                print(json.dumps(entries), flush=True)
    if rank == 0:
        Path(args.output).write_text(json.dumps(dict(elements=args.elements, chunk_bytes=256 * 1024**2,
            patterned_gradients=args.patterned_gradients,
            shared_workspace_bytes=sum(w.nbytes for w in opt.workspaces),
            pinned_bytes_per_rank=sum(w.nbytes for w in opt.staging), records=records), indent=2))
finally:
    dist.destroy_process_group()
