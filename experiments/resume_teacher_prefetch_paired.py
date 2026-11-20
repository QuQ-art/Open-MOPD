# Copyright 2026 Open-MOPD contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied.
"""Resume paired teacher scoring after an interrupted experiment without overwriting it."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def replay(root, label):
    path = root / 'profiles' / (label + '_teacher_replay') / 'teacher_replay.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    if [item['step'] for item in rows] != [2, 3]:
        raise ValueError(f'{path}: expected steps 2 and 3')
    return rows


def check_run(root, label, reference):
    data = json.loads((root / 'reports' / (label + '_metrics.json')).read_text())
    if data['exit_code'] or [x['step'] for x in data['metrics']] != [1, 2, 3]:
        raise ValueError(f'{label}: run did not finish all steps')
    if data['external_gpu_interference']:
        print(f"{label}: external GPU activity recorded; timing may be affected", flush=True)
    rows = replay(root, label)
    if [x['input_sha256'] for x in rows] != [x['input_sha256'] for x in reference]:
        raise ValueError(f'{label}: replay input hashes do not match the sequential baseline')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--prefetch-label', default='paired_prefetch_retry1')
    parser.add_argument('--profile-tag', default='paired')
    args = parser.parse_args()
    root = args.output.resolve()
    source = args.source.resolve()
    repo = Path(__file__).resolve().parents[1]
    baseline = replay(root, 'paired_sequential')
    check_run(root, 'paired_sequential', baseline)
    env = dict(os.environ, OPENMOPD_NVTX_PATH=os.environ.get(
        'OPENMOPD_NVTX_PATH', '/mnt/nvme1/mopd/users/zst/.local/teacher_prefetch_profile'),
        OPENMOPD_TEACHER_REPLAY_DIR=str(source),
        OPENMOPD_GPU_IDLE_SECONDS=os.environ.get('OPENMOPD_GPU_IDLE_SECONDS', '180'))
    unprofiled = [sys.executable, str(repo / 'experiments/run_phase4_continuous.py'), '--output', str(root),
                  '--label', args.prefetch_label, '--phase', 'train', '--kv-mib', '2048',
                  '--entropy-chunk-size', '256', '--gpu-memory-utilization', '0.3', '--share-weights',
                  '--teacher-slots', '--teacher-staging-mib', '128', '--teacher-mode', 'prefetch',
                  '--reduce-mode', 'async', '--no-checkpoint', '--teacher-replay-dir', str(source)]
    runs = [(args.prefetch_label, unprofiled)]
    for mode in ('sequential', 'prefetch'):
        label = 'nsys_' + mode + '_' + args.profile_tag
        runs.append((label, ['bash', str(repo / 'scripts/local/profile_multi_gpu_teacher.sh'),
                             str(root), mode, args.profile_tag]))
    results = []
    sequence = root / 'reports' / f'resume_{args.prefetch_label}_{args.profile_tag}.json'
    if sequence.exists():
        raise FileExistsError(sequence)
    for label, command in runs:
        metrics_path = root / 'reports' / (label + '_metrics.json')
        overlap_path = root / 'reports' / (label + '_nsys') / 'overlap.json'
        if metrics_path.exists():
            check_run(root, label, baseline)
            if label.startswith('nsys_') and not overlap_path.exists():
                raise FileExistsError(f'{label}: incomplete previous trace; use a new profile tag')
            result = 0
            skipped = True
        else:
            driver_log = root / 'logs' / (label + '_resume_driver.log')
            if driver_log.exists():
                raise FileExistsError(driver_log)
            print(f'Starting {label}: {command!r}', flush=True)
            with driver_log.open('w') as log:
                result = subprocess.run(command, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            skipped = False
        results.append({'label': label, 'command': command, 'exit_code': result, 'reused': skipped})
        sequence.write_text(json.dumps(results, indent=2) + '\n')
        if result:
            raise SystemExit(result)
        check_run(root, label, baseline)
        if label.startswith('nsys_'):
            traces = json.loads(overlap_path.read_text())
            if len(traces) != 4 or {t['rank'] for t in traces} != set(range(4)):
                raise ValueError(f'{label}: missing rank traces')
        print(f'Completed {label}', flush=True)
    print('Paired scoring and all four-rank traces completed.', flush=True)


if __name__ == '__main__':
    main()
