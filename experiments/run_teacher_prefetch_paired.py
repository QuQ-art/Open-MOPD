# Copyright 2026 Open-MOPD contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied.
"""Paired fixed-input unprofiled scoring, then paired four-rank Nsight traces."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def read_replay(root, label):
    path = root / 'profiles' / (label + '_teacher_replay') / 'teacher_replay.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    if [row['step'] for row in rows] != [2, 3]:
        raise ValueError(f'{path}: expected warm steps 2,3')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True, help='saved post_advantage batch directory')
    parser.add_argument('--with-student', action='store_true',
                        help='include Student logprob in each replay and trace comparison')
    args = parser.parse_args()
    root = args.output.resolve()
    source = args.source.resolve()
    repo = Path(__file__).resolve().parents[1]
    root.mkdir(parents=True, exist_ok=False)
    (root / 'reports').mkdir()
    (root / 'logs').mkdir()
    records = []
    python = sys.executable
    common = [python, str(repo / 'experiments/run_phase4_continuous.py'), '--output', str(root),
              '--phase', 'train', '--kv-mib', '2048', '--entropy-chunk-size', '256',
              '--gpu-memory-utilization', '0.3', '--share-weights', '--teacher-slots',
              '--teacher-staging-mib', '128', '--reduce-mode', 'async', '--no-checkpoint',
              '--teacher-replay-dir', str(source)]
    if args.with_student:
        common.append('--teacher-replay-with-student')
    env = dict(os.environ, OPENMOPD_NVTX_PATH='/mnt/nvme1/mopd/users/zst/.local/teacher_prefetch_profile',
               OPENMOPD_TEACHER_REPLAY_DIR=str(source),
               OPENMOPD_TEACHER_REPLAY_WITH_STUDENT='1' if args.with_student else '0',
               OPENMOPD_GPU_IDLE_SECONDS=os.environ.get('OPENMOPD_GPU_IDLE_SECONDS', '180'))
    commands = []
    for mode in ('sequential', 'prefetch'):
        label = 'paired_' + mode
        commands.append((label, common + ['--label', label, '--teacher-mode', mode]))
    for mode in ('sequential', 'prefetch'):
        label = 'nsys_' + mode + '_paired'
        commands.append((label, ['bash', str(repo / 'scripts/local/profile_multi_gpu_teacher.sh'),
                                 str(root), mode, 'paired']))
    for label, command in commands:
        print('Starting ' + label + ': ' + repr(command), flush=True)
        with (root / 'logs' / (label + '_driver.log')).open('w') as log:
            result = subprocess.run(command, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT)
        record = {'label': label, 'command': command, 'exit_code': result.returncode}
        records.append(record)
        (root / 'reports' / 'sequence.json').write_text(json.dumps(records, indent=2) + '\n')
        if result.returncode:
            raise SystemExit(result.returncode)
        metrics = json.loads((root / 'reports' / (label + '_metrics.json')).read_text())
        if metrics['exit_code'] or [item['step'] for item in metrics['metrics']] != [1, 2, 3]:
            raise RuntimeError(f'{label}: missing steps or run failure')
        if metrics['external_gpu_interference']:
            print(f'{label}: external GPU activity recorded; timing may be affected', flush=True)
        rows = read_replay(root, label)
        if label != 'paired_sequential':
            reference = read_replay(root, 'paired_sequential')
            if [x['input_sha256'] for x in rows] != [x['input_sha256'] for x in reference]:
                raise RuntimeError(f'{label}: replay inputs do not match paired baseline')
        print('Completed ' + label, flush=True)
    subprocess.run([python, str(repo / 'experiments/summarize_teacher_prefetch_paired.py'), str(root)],
                   cwd=repo, check=True)
    print('Paired runs, traces, and analysis completed', flush=True)


if __name__ == '__main__':
    main()
