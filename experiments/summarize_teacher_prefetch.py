# Copyright 2026 Open-MOPD contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied.
"""Summarize unprofiled timing, all-rank traces, and input equality evidence."""
import argparse
import json
import statistics
from pathlib import Path

import torch
from verl.protocol import DataProto


def load(path):
    return json.loads(path.read_text())


def inputs(path):
    batch = DataProto.load_from_disk(str(path))
    return {key: batch.batch[key].cpu().contiguous() for key in
            ('input_ids', 'attention_mask', 'position_ids', 'responses') if key in batch.batch}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--sequential-profile-label', default='nsys_sequential')
    parser.add_argument('--prefetch-profile-label', default='nsys_prefetch')
    args = parser.parse_args()
    root = args.root.resolve()
    profile_labels = {'sequential': args.sequential_profile_label, 'prefetch': args.prefetch_profile_label}
    results = {'training': {}, 'traces': {}, 'profile_input_equality': {}, 'profile_labels': profile_labels}
    for mode in ('sequential', 'prefetch'):
        label = mode + '_train'
        metrics_path = root / 'reports' / (label + '_metrics.json')
        if metrics_path.exists():
            metrics = load(metrics_path)
            rows = []
            for record in metrics['metrics']:
                data = record['data']
                timings = [data.get('timing_s/' + key) for key in
                           ('compute_rm_score', 'compute_mt_rm_1_score', 'compute_mt_rm_2_score')]
                rows.append({'step': record['step'], 'teacher_scoring_seconds': sum(timings) if all(
                    x is not None for x in timings) else None,
                    'teacher_components_seconds': timings, 'update_actor_seconds': data.get('timing_s/update_actor'),
                    'step_seconds': data.get('timing_s/step')})
            samples = root / 'profiles' / (label + '_gpu.jsonl')
            peaks = {}
            if samples.exists():
                for line in samples.read_text().splitlines():
                    sample = json.loads(line)
                    for index, used, _, _ in sample.get('gpus', []):
                        peaks[str(index)] = max(peaks.get(str(index), 0), used)
            results['training'][mode] = {'exit_code': metrics['exit_code'], 'steps': rows,
                                         'gpu_sampled_peak_mib': peaks,
                                         'external_gpu_interference': metrics['external_gpu_interference']}
        traces = root / 'reports' / (profile_labels[mode] + '_nsys') / 'overlap.json'
        if traces.exists():
            results['traces'][mode] = load(traces)
    for step in (2, 3):
        left = root / 'profiles' / (profile_labels['sequential'] + '_nsys') / 'batches/post_advantage' / f'{step}.pkl'
        right = root / 'profiles' / (profile_labels['prefetch'] + '_nsys') / 'batches/post_advantage' / f'{step}.pkl'
        if left.exists() and right.exists():
            a, b = inputs(left), inputs(right)
            keys = sorted(set(a) | set(b))
            checks = {key: key in a and key in b and torch.equal(a[key], b[key]) for key in keys}
            results['profile_input_equality'][str(step)] = checks
    output = root / 'reports/teacher_prefetch_summary.json'
    output.write_text(json.dumps(results, indent=2) + '\n')
    lines = ['# Teacher slot prefetch comparison', '',
             'Unprofiled wall times include scoring and postprocessing. GPU peaks below are 2-second '
             'device samples, not instantaneous allocator peaks. These are separate stochastic training runs; '
             'do not assume their generated inputs match unless independently verified.', '']
    for mode, report in results['training'].items():
        lines += [f'## {mode}: unprofiled', '', f"- Exit code: {report['exit_code']}",
                  f"- Sampled GPU peak MiB by GPU: {report['gpu_sampled_peak_mib']}",
                  '| Step | Teacher scoring s | update_actor s | step s |', '|---:|---:|---:|---:|']
        for row in report['steps']:
            lines.append(f"| {row['step']} | {row['teacher_scoring_seconds']} | "
                         f"{row['update_actor_seconds']} | {row['step_seconds']} |")
        lines.append('')
    if len(results['training']) == 2:
        for mode in ('sequential', 'prefetch'):
            values = [x['teacher_scoring_seconds'] for x in results['training'][mode]['steps']
                      if x['step'] in (2, 3) and x['teacher_scoring_seconds'] is not None]
            if values:
                lines.append(f'- {mode} warm-step teacher scoring mean: {statistics.mean(values):.4f} s')
    lines += ['', '## Profiled input equality', '', json.dumps(results['profile_input_equality'], indent=2),
              '', '## Per-rank CUDA overlap', '',
              'Overlap is the intersection of actual GPU memcpy and GPU kernel intervals, attributed by '
              'issuing thread and NVTX/CUDA API correlation.', '']
    for mode, reports in results['traces'].items():
        lines += [f'### {mode}', '', '| Rank | Step | Code H2D ∩ Math ms (%) | IF H2D ∩ Code ms (%) |',
                  '|---:|---:|---:|---:|']
        for report in reports:
            for step in report['steps']:
                c = step['comparisons']
                a = c['Code_H2D_intersect_Math_forward']
                b = c['IF_H2D_intersect_Code_forward']
                lines.append(f"| {report['rank']} | {step['step']} | {a['overlap_ms']:.3f} "
                             f"({a['h2d_overlap_percent']}) | {b['overlap_ms']:.3f} "
                             f"({b['h2d_overlap_percent']}) |")
        lines.append('')
    lines += ['CPU staging-copy and submission/reuse wait durations are separate measurements in each '
              'rank JSON; they are not GPU wait times. See the Nsight SQLite and stats for CUDA events.']
    (root / 'reports/teacher_prefetch_summary.md').write_text('\n'.join(lines) + '\n')
    print(output)


if __name__ == '__main__':
    main()
