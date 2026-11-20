#!/usr/bin/env python3
# Copyright 2026 Open-MOPD contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied.
"""Analyze teacher DMA/kernel intersections from one rank's Nsight SQLite export."""
import argparse
import bisect
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

from analyze_nsys_memory import clip, duration_ns, intersection_ns, ms


def analyze(database, replay_only=False):
    connection = sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        nvtx = list(connection.execute(
            "SELECT e.start,e.end,e.globalTid,coalesce(e.text,s.value) name FROM NVTX_EVENTS e "
            "LEFT JOIN StringIds s ON e.textId=s.id WHERE e.end IS NOT NULL "
            "AND coalesce(e.text,s.value) LIKE 'openmopd::%' ORDER BY e.start"))
        apis = list(connection.execute(
            "SELECT r.start,r.end,r.globalTid,r.correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
            "ORDER BY r.start"))
        runtime_columns = {row[1] for row in connection.execute('PRAGMA table_info(CUPTI_ACTIVITY_KIND_RUNTIME)')}
        sync_apis = []
        if 'nameId' in runtime_columns:
            sync_apis = list(connection.execute(
                "SELECT r.start,r.end,r.correlationId,s.value name FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
                "JOIN StringIds s ON r.nameId=s.id WHERE s.value LIKE 'cudaEventSynchronize%' "
                "OR s.value LIKE 'cudaStreamSynchronize%'"))
        if connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' "
                              "AND name='CUPTI_ACTIVITY_KIND_DRIVER'").fetchone():
            apis.extend(connection.execute(
                "SELECT start,end,globalTid,correlationId FROM CUPTI_ACTIVITY_KIND_DRIVER ORDER BY start"))
        kernels = list(connection.execute(
            "SELECT start,end,correlationId,contextId,streamId FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"))
        copies = list(connection.execute(
            "SELECT start,end,correlationId,contextId,streamId,copyKind,bytes "
            "FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=1 ORDER BY start"))
    finally:
        connection.close()
    steps = [r for r in nvtx if r['name'].startswith('openmopd::step::')]
    if not steps:
        raise ValueError(f'{database}: no step markers')

    # Classify CUDA runtime calls using the issuing thread AND the enclosing
    # NVTX range. Correlate to actual GPU activities, never CPU range overlap.
    markers = defaultdict(list)
    for r in nvtx:
        name = r['name']
        layer = None
        if name.startswith('openmopd::io::h2d::teacher_layer_prefetch::'):
            kind = 'copy'
            tail, layer = name.removeprefix('openmopd::io::h2d::teacher_layer_prefetch::').split('::', 1)
        elif name.startswith('openmopd::compute::teacher_layer_model_forward::'):
            kind = 'kernel'
            tail = name.removeprefix('openmopd::compute::teacher_layer_model_forward::').split('::')[0]
        elif name == 'openmopd::compute::student_log_prob':
            kind = 'kernel'
            tail = 'Student'
        else:
            continue
        teacher = tail.rsplit('-', 1)[-1]
        if teacher not in ('Math', 'Code', 'IF', 'Student'):
            continue
        markers[(r['globalTid'], kind)].append((r['start'], r['end'], teacher, layer))
    starts = {key: [r[0] for r in values] for key, values in markers.items()}
    owned = {'copy': {}, 'kernel': {}}
    for api in apis:
        for kind in ('copy', 'kernel'):
            key = (api['globalTid'], kind)
            if key not in markers:
                continue
            at = bisect.bisect_right(starts[key], api['start']) - 1
            if at >= 0:
                start, end, teacher, layer = markers[key][at]
                if start <= api['start'] <= api['end'] <= end:
                    owned[kind][api['correlationId']] = (teacher, layer, api['start'])
    activities = {'copy': defaultdict(list), 'kernel': defaultdict(list)}
    layer_copies = defaultdict(list)
    for kind, rows in (('copy', copies), ('kernel', kernels)):
        for row in rows:
            owner = owned[kind].get(row['correlationId'])
            if owner:
                teacher, layer, _ = owner
                activities[kind][teacher].append(row)
                if kind == 'copy':
                    layer_copies[(teacher, layer)].append(row)
    if not all(activities[k][t] for k in activities for t in ('Math', 'Code', 'IF')):
        raise ValueError(f'{database}: missing teacher-attributed CUDA memcpy or kernel events')

    def summarize_step(step, cpu_bounds, *, require_teachers=False, require_student=False):
        bounds = (step['start'], step['end'])

        def belongs(kind, row):
            origin = owned[kind].get(row['correlationId'])
            return bool(origin and cpu_bounds[0] <= origin[2] <= cpu_bounds[1])

        per = {}
        for kind in activities:
            for teacher, rows in activities[kind].items():
                per[(kind, teacher)] = [x for r in rows if belongs(kind, r)
                                        if (x := clip((r['start'], r['end']), bounds))]
        if require_teachers and not all(per.get((kind, teacher)) for kind, teacher in
                                        (('copy', 'Code'), ('copy', 'IF'), ('kernel', 'Math'), ('kernel', 'Code'))):
            raise ValueError(f'{database}: replay GPU activities are incomplete in step {step["name"]}')
        if require_student and not all(per.get(key) for key in (('copy', 'Math'), ('kernel', 'Student'))):
            raise ValueError(f'{database}: missing Math H2D or Student kernels in step {step["name"]}')
        comparisons = {}
        per_layer = []
        for source, forward in (('Code', 'Math'), ('IF', 'Code'), ('Math', 'Student')):
            h2d = per.get(('copy', source), [])
            compute = per.get(('kernel', forward), [])
            total = duration_ns(h2d)
            overlap = intersection_ns(h2d, compute)
            comparisons[f'{source}_H2D_intersect_{forward}_forward'] = {
                'h2d_ms': ms(total), 'forward_kernel_ms': ms(duration_ns(compute)),
                'overlap_ms': ms(overlap), 'h2d_overlap_percent': 100 * overlap / total if total else None,
            }
            for (teacher, layer), rows in layer_copies.items():
                if teacher != source:
                    continue
                intervals = [x for r in rows if belongs('copy', r)
                             if (x := clip((r['start'], r['end']), bounds))]
                layer_ns = duration_ns(intervals)
                if not layer_ns:
                    continue
                overlap_ns = intersection_ns(intervals, compute)
                per_layer.append({'teacher': source, 'layer': layer, 'previous_forward': forward,
                                  'h2d_ms': ms(layer_ns), 'overlap_ms': ms(overlap_ns),
                                  'h2d_overlap_percent': 100 * overlap_ns / layer_ns})
        waits = {}
        for tag in ('teacher_stage_submission', 'teacher_staging_reuse'):
            ranges = [x for r in nvtx if r['name'] == 'openmopd::wait::' + tag
                      if (x := clip((r['start'], r['end']), cpu_bounds))]
            waits[tag + '_cpu_ms'] = ms(duration_ns(ranges))
        for teacher in ('Math', 'Code', 'IF'):
            ranges = [x for api in sync_apis if owned['copy'].get(api['correlationId'], (None,))[0] == teacher
                      if (x := clip((api['start'], api['end']), cpu_bounds))]
            waits[teacher + '_copy_cuda_sync_api_cpu_ms'] = ms(duration_ns(ranges))
        cpu_copies = [x for r in nvtx if r['name'] == 'openmopd::io::cpu::teacher_mmap_to_pinned'
                      if (x := clip((r['start'], r['end']), cpu_bounds))]
        teachers = {}
        for teacher in ('Math', 'Code', 'IF'):
            teacher_copies = [r for r in activities['copy'][teacher] if belongs('copy', r)
                              and clip((r['start'], r['end']), bounds)]
            teacher_kernels = [r for r in activities['kernel'][teacher] if belongs('kernel', r)
                               and clip((r['start'], r['end']), bounds)]
            scoring = [x for r in nvtx if r['name'] == 'openmopd::compute::teacher_forward::' + teacher
                       if (x := clip((r['start'], r['end']), cpu_bounds))]
            teachers[teacher] = {
                'scoring_cpu_ms': ms(duration_ns(scoring)),
                'h2d_gpu_ms': ms(duration_ns(per.get(('copy', teacher), []))),
                'kernel_gpu_ms': ms(duration_ns(per.get(('kernel', teacher), []))),
                'h2d_count': len(teacher_copies), 'kernel_count': len(teacher_kernels),
                'h2d_streams': sorted({r['streamId'] for r in teacher_copies}),
                'kernel_streams': sorted({r['streamId'] for r in teacher_kernels}),
                'contexts': sorted({r['contextId'] for r in teacher_copies + teacher_kernels}),
            }
        return {'step': step['name'].split('::')[-1], 'comparisons': comparisons, 'waits': waits,
                'mmap_to_pinned_cpu_ms': ms(duration_ns(cpu_copies)), 'teachers': teachers,
                'per_layer': per_layer}

    result, live = [], []
    for step in steps:
        bounds = (step['start'], step['end'])
        if not replay_only:
            result.append(summarize_step(step, bounds))
            continue
        replay = [r for r in nvtx if r['name'].startswith('openmopd::profile::teacher_replay::')
                  and bounds[0] <= r['start'] <= r['end'] <= bounds[1]]
        names = [r['name'].rsplit('::', 1)[-1] for r in replay]
        with_student = names == ['Student', 'Math', 'Code', 'IF']
        if not with_student and names != ['Math', 'Code', 'IF']:
            raise ValueError(f'{database}: incomplete replay score ranges in step {step["name"]}: {names}')
        # With Student replay, the entire fixed-input cycle follows live
        # scoring. Separate the two by CUDA launch time in the worker.
        result.append(summarize_step(step, (replay[0]['start'], replay[-1]['end']),
                                     require_teachers=True, require_student=with_student))
        if with_student:
            live.append(summarize_step(step, (bounds[0], replay[0]['start']), require_student=True))
    return {'database': str(database), 'replay_only': replay_only, 'steps': result, 'live_steps': live,
            'event_counts': {kind: {t: len(rows) for t, rows in teachers.items()}
                             for kind, teachers in activities.items()},
            'method': 'CUDA runtime/driver and NVTX thread correlation, then GPU memcpy/kernel intersection'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('database', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--replay-only', action='store_true')
    args = parser.parse_args()
    report = json.dumps(analyze(args.database, replay_only=args.replay_only), indent=2) + '\n'
    if args.output:
        args.output.write_text(report)
    else:
        print(report, end='')


if __name__ == '__main__':
    main()
