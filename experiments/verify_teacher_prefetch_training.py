# Copyright 2026 Open-MOPD contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied.
"""Validate per-rank slot lifetimes and production checkpoint state after the study."""
import argparse
import json
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--legacy-cross-step-prefetch', action='store_true',
                        help='check runs where IF submitted Math H2D for the following step')
    args = parser.parse_args()
    root = args.root.resolve()
    checks, interference = {}, {}
    cases = [('prefetch_train', [1, 2, 3], False), ('prefetch_resume', [4, 5], False),
             ('sequential_train', [1, 2, 3], True)]
    for label, versions, sequential in cases:
        run = json.loads((root / 'reports' / (label + '_metrics.json')).read_text())
        interference[label] = run.get('external_gpu_interference', [])
        checks[label + '/completed'] = run['exit_code'] == 0 and [r['step'] for r in run['metrics']] == versions
        for rank in range(4):
            path = root / 'profiles' / label / f'rank_{rank}.jsonl'
            records = [json.loads(line) for line in path.read_text().splitlines() if line]
            checks[f'{label}/rank_{rank}_versions'] = [r['version'] for r in records] == versions
            slots = [r['teacher_slots'] for r in records]
            checks[f'{label}/rank_{rank}_slot_addresses'] = bool(slots) and all(
                s['pointers'] == slots[0]['pointers'] and len(s['pointers']) == 37 and
                s['bytes'] == slots[0]['bytes'] and s['sequential'] == sequential for s in slots)
            extra_math = int(args.legacy_cross_step_prefetch and not sequential)
            expected = [[37 * (step + extra_math), 37 * step, 37 * step]
                        for step in range(1, len(versions) + 1)]
            checks[f'{label}/rank_{rank}_teacher_cycles'] = [s['copy_counts'] for s in slots] == expected
    torch.set_num_threads(8)
    for step in (3, 5):
        folder = root / 'checkpoints/prefetch_train' / f'global_step_{step}/actor'
        models = sorted(folder.glob('model_world_size_4_rank_*.pt'))
        optimizers = list(folder.glob('optim_world_size_4_rank_*.pt'))
        checks[f'checkpoint_{step}/files'] = len(models) == 4 and len(optimizers) == 1
        if len(models) != 4 or len(optimizers) != 1:
            continue
        state = torch.load(optimizers[0], mmap=True, map_location='cpu', weights_only=False)
        reference = torch.load(models[0], mmap=True, map_location='cpu', weights_only=False)
        checks[f'checkpoint_{step}/optimizer_version'] = (
            state['published_version'] == step and all(float(item['step']) == step for item in state['state'].values()))
        for rank, model in enumerate(models[1:], start=1):
            replica = torch.load(model, mmap=True, map_location='cpu', weights_only=False)
            checks[f'checkpoint_{step}/rank_{rank}_student_equal'] = (
                reference.keys() == replica.keys() and all(torch.equal(reference[k], replica[k]) for k in reference))
            del replica
        ids = [index for group in state['param_groups'] for index in group['params']]
        names = list(reference)
        # MixSFT ties lm_head to the embedding; its state_dict has one extra alias.
        layout_ok = len(names) == len(ids) + 1 and names[-1] == 'lm_head.weight'
        host_ok, master_ok = layout_ok, layout_ok
        if layout_ok:
            for name, index in zip(names[:-1], ids, strict=True):
                saved = state['state'][index]
                host, master = saved['student'], saved['cpu_master']
                host_ok &= host.shape == reference[name].shape and torch.equal(reference[name], host)
                for offset in range(0, master.numel(), 1024 * 1024):
                    master_ok &= torch.equal(master.view(-1)[offset:offset + 1024 * 1024].to(host.dtype),
                                             host.view(-1)[offset:offset + 1024 * 1024])
            host_ok &= torch.equal(reference['lm_head.weight'], reference['model.embed_tokens.weight'])
        checks[f'checkpoint_{step}/student_matches_shared_cpu'] = bool(host_ok)
        checks[f'checkpoint_{step}/student_matches_master'] = bool(master_ok)
    report = {'passed': all(checks.values()), 'checks': checks, 'external_gpu_interference': interference}
    output = root / 'reports/training_correctness.json'
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
