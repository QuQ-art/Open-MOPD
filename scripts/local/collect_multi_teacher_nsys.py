#!/usr/bin/env python3
# Copyright 2026 Open-MOPD contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied.
"""Export all four worker traces, fail if a rank is missing, and analyze GPU overlap."""
import argparse
import json
import re
import sqlite3
import subprocess
import time
from pathlib import Path

from analyze_teacher_prefetch import analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='experiment root used by run_phase4_continuous.py')
    parser.add_argument('label')
    parser.add_argument('--nsys', default='nsys')
    parser.add_argument('--replay-only', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    trace_dir = root / 'profiles' / (args.label + '_nsys')
    output = root / 'reports' / (args.label + '_nsys')
    output.mkdir(parents=True, exist_ok=False)
    log = (root / 'logs' / (args.label + '.log')).read_text(errors='replace')
    rank_pids = {int(rank): int(pid) for rank, pid in re.findall(
        r'Teacher layer pipeline: rank=(\d+) pid=(\d+)', log)}
    if set(rank_pids) != set(range(4)) or len(set(rank_pids.values())) != 4:
        raise RuntimeError(f'expected four distinct rank/PID records; got {rank_pids}')
    reports = []
    commands = []
    for rank, pid in sorted(rank_pids.items()):
        source = trace_dir / f'worker_{pid}.nsys-rep'
        database = trace_dir / f'rank_{rank}.sqlite'
        export = [args.nsys, 'export', '--type', 'sqlite', '--force-overwrite=true', '--quiet=true',
                  '--output', str(database), str(source)]
        stats = [args.nsys, 'stats', '--force-export=true',
                 '--report', 'nvtx_pushpop_sum,cuda_gpu_mem_time_sum,cuda_gpu_mem_size_sum,cuda_gpu_sum,cuda_api_sum',
                 '--format', 'csv', '--output', str(output / f'rank_{rank}_stats'), str(source)]
        commands.extend((export, stats))
        deadline = time.monotonic() + 300
        last_error = 'report not yet present'
        while time.monotonic() < deadline:
            if not source.is_file() or not source.stat().st_size:
                time.sleep(2)
                continue
            before = (source.stat().st_size, source.stat().st_mtime_ns)
            result = subprocess.run(export, text=True, capture_output=True)
            after = (source.stat().st_size, source.stat().st_mtime_ns)
            if result.returncode or before != after:
                last_error = result.stderr or 'report changed during export'
                time.sleep(2)
                continue
            try:
                report = analyze(database, replay_only=args.replay_only)
                if {step['step'] for step in report['steps']} != {'2', '3'}:
                    raise ValueError('capture does not yet contain both requested steps')
                break
            except (ValueError, OSError, sqlite3.Error) as error:
                last_error = str(error)
                time.sleep(2)
        else:
            raise RuntimeError(f'rank {rank}: no complete report {source}: {last_error}')
        subprocess.run(stats, check=True)
        report.update(rank=rank, pid=pid, nsys_report=str(source))
        reports.append(report)
        (output / f'rank_{rank}_overlap.json').write_text(json.dumps(report, indent=2) + '\n')
    (output / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    (output / 'overlap.json').write_text(json.dumps(reports, indent=2) + '\n')
    print(json.dumps({'rank_pids': rank_pids, 'output': str(output)}, indent=2))


if __name__ == '__main__':
    main()
