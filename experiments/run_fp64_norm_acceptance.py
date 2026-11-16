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
"""GPU-gated numerical regressions followed by formal FP64-clipped training."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

parser = argparse.ArgumentParser()
parser.add_argument('--output', required=True)
parser.add_argument('--skip-transport-tests', action='store_true')
parser.add_argument('--closed-loop-label', default='fp64_closed_loop')
parser.add_argument('--sequence-label', default='fp64_sequence')
args = parser.parse_args()
root = Path(args.output).resolve()
(root / 'reports').mkdir(parents=True, exist_ok=True)
sequence_path = root / 'reports' / f'{args.sequence_label}.json'
if sequence_path.exists():
    raise FileExistsError(sequence_path)
repo = Path(__file__).resolve().parents[1]
commands = [
    [sys.executable, str(repo / 'experiments/run_cpu_reduce_async.py'), '--patterned-gradients', '--rounds', '1',
     '--output', str(root / 'fp64_validation')],
    [sys.executable, str(repo / 'experiments/run_cpu_reduce_async.py'), '--closed-loop-only',
     '--output', str(root / args.closed_loop_label)],
    [sys.executable, str(repo / 'experiments/run_phase4_continuous.py'), '--output', str(root / 'production'),
     '--label', 'fp64_train', '--phase', 'train', '--checkpoint-label', 'fp64_train',
     '--kv-mib', '2048', '--entropy-chunk-size', '256', '--gpu-memory-utilization', '0.3',
     '--share-weights', '--teacher-slots', '--reduce-mode', 'async', '--grad-norm-audit',
     '--grad-norm-mode', 'fp64'],
]
results = []
if args.skip_transport_tests:
    commands = commands[1:]
for command in commands:
    result = subprocess.run(command, cwd=repo, env=dict(os.environ, OPENMOPD_GRAD_NORM_MODE='fp64', RAY_DEDUP_LOGS='0'))
    results.append(dict(command=command, exit_code=result.returncode))
    sequence_path.write_text(json.dumps(results, indent=2) + '\n')
    if result.returncode:
        raise SystemExit(result.returncode)
