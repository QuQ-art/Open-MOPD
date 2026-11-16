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
"""Three async steps, two resumed steps, then serial replay from the same checkpoint."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

parser = argparse.ArgumentParser()
parser.add_argument('--output', required=True)
args = parser.parse_args()
root = Path(args.output).resolve()
repo = Path(__file__).resolve().parents[1]
root.mkdir(parents=True, exist_ok=True)
common = [sys.executable, str(repo / 'experiments/run_phase4_continuous.py'),
          '--output', str(root), '--kv-mib', '2048', '--entropy-chunk-size', '256',
          '--gpu-memory-utilization', '0.3', '--share-weights', '--teacher-slots']
runs = [
    ['--label', 'async_train', '--phase', 'train', '--checkpoint-label', 'async_train', '--reduce-mode', 'async'],
    ['--label', 'async_resume', '--phase', 'resume', '--checkpoint-label', 'async_train', '--reduce-mode', 'async'],
    ['--label', 'serial_resume', '--phase', 'resume', '--checkpoint-label', 'serial_replay', '--reduce-mode', 'serial',
     '--resume-from', str(root / 'checkpoints/async_train/global_step_3')],
]
results = []
for options in runs:
    command = common + options
    result = subprocess.run(command, cwd=repo, env=dict(os.environ, RAY_DEDUP_LOGS='0'))
    results.append(dict(command=command, exit_code=result.returncode))
    (root / 'sequence.json').write_text(json.dumps(results, indent=2) + '\n')
    if result.returncode:
        raise SystemExit(result.returncode)
