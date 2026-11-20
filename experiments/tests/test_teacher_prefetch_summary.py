# Copyright 2026 Open-MOPD contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied.
"""Check reporting of paired traces, same inputs, and external GPU activity."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.summarize_teacher_prefetch_paired import main


class PairedSummaryTests(unittest.TestCase):
    def test_separate_trace_tags_and_recorded_interference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reports = root / 'reports'
            profiles = root / 'profiles'
            reports.mkdir()
            profiles.mkdir()
            rows = [{'step': step, 'source': f'/source/{step}.pkl',
                     'input_sha256': {'ids': str(step)}, 'total_seconds': 2.0}
                    for step in (2, 3)]
            replay = ''.join(json.dumps(row) + '\n' for row in rows)
            comparison = {'h2d_ms': 3.0, 'overlap_ms': 1.0, 'h2d_overlap_percent': 33.3}
            step = {'step': '2', 'comparisons': {'Code_H2D_intersect_Math_forward': comparison,
                                                 'IF_H2D_intersect_Code_forward': comparison},
                    'waits': {'teacher_stage_submission_cpu_ms': 1.0, 'teacher_staging_reuse_cpu_ms': 2.0},
                    'mmap_to_pinned_cpu_ms': 3.0,
                    'teachers': {name: {'h2d_gpu_ms': 4.0} for name in ('Math', 'Code', 'IF')}}
            traces = [{'rank': rank, 'steps': [step]} for rank in range(4)]
            for mode, tag in (('sequential', 'base'), ('prefetch', 'retry')):
                label = 'paired_' + mode
                trace_label = 'nsys_' + mode + '_' + tag
                for name in (label, trace_label):
                    metrics = {'exit_code': 0, 'external_gpu_interference':
                               [{'pids': [42]}] if trace_label == name and mode == 'prefetch' else []}
                    (reports / (name + '_metrics.json')).write_text(json.dumps(metrics))
                    replay_dir = profiles / (name + '_teacher_replay')
                    replay_dir.mkdir()
                    (replay_dir / 'teacher_replay.jsonl').write_text(replay)
                (profiles / (label + '_gpu.jsonl')).write_text(
                    json.dumps({'gpus': [[rank, 100] for rank in range(4)]}) + '\n')
                trace_dir = reports / (trace_label + '_nsys')
                trace_dir.mkdir()
                (trace_dir / 'overlap.json').write_text(json.dumps(traces))
            argv = ['summary', str(root), '--sequential-profile-tag', 'base', '--prefetch-profile-tag', 'retry']
            with patch('sys.argv', argv):
                main()
            summary = json.loads((reports / 'paired_summary.json').read_text())
            text = (reports / 'paired_summary.md').read_text()
            self.assertTrue(summary['input_hashes_equal'])
            self.assertEqual(summary['external_gpu_interference']['nsys_prefetch_retry'][0]['pids'], [42])
            self.assertIn('外部 GPU 活动', text)
            self.assertIn('4.00/4.00/4.00', text)
            self.assertIn('--source /source', text)

            for row in rows:
                row.update(student_scoring_seconds=0.5, teacher_scoring_seconds=[0.5] * 3)
            for path in profiles.glob('*/teacher_replay.jsonl'):
                path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            for trace in reports.glob('*_nsys/overlap.json'):
                math = {**comparison, 'overlap_ms': 1.0 if 'prefetch' in trace.parent.name else 0.0}
                comparisons = {**step['comparisons'], 'Math_H2D_intersect_Student_forward': math}
                measured = [{**step, 'step': s, 'comparisons': comparisons} for s in ('2', '3')]
                trace.write_text(json.dumps([dict(rank=rank, steps=measured, live_steps=measured)
                                             for rank in range(4)]))
            with patch('sys.argv', argv):
                main()
            summary = json.loads((reports / 'paired_summary.json').read_text())
            text = (reports / 'paired_summary.md').read_text()
            self.assertEqual(summary['math_h2d_student_overlap']['steps']['prefetch'], {'nonzero': 8, 'total': 8})
            self.assertEqual(summary['math_h2d_student_overlap']['live_steps']['sequential'],
                             {'nonzero': 0, 'total': 8})
            self.assertIn('0.5000 / 0.5000 | 1.5000 / 1.5000', text)
            self.assertIn('--source /source --with-student', text)


if __name__ == '__main__':
    unittest.main()
