# Copyright 2026 Open-MOPD contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied.
"""Check the Nsight analyzer against known GPU intervals and thread ownership."""
import importlib.util
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

scripts = Path(__file__).resolve().parents[2] / 'scripts/local'
sys.path.insert(0, str(scripts))
spec = importlib.util.spec_from_file_location('teacher_analysis', scripts / 'analyze_teacher_prefetch.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class AnalysisTests(unittest.TestCase):
    def test_gpu_intersection_not_cpu_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / 'trace.sqlite'
            connection = sqlite3.connect(database)
            connection.executescript('''
                CREATE TABLE StringIds(id INTEGER, value TEXT);
                CREATE TABLE NVTX_EVENTS(start INTEGER, end INTEGER, globalTid INTEGER, text TEXT, textId INTEGER);
                CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INTEGER, end INTEGER, globalTid INTEGER, correlationId INTEGER);
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER, end INTEGER, correlationId INTEGER, contextId INTEGER, streamId INTEGER);
                CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start INTEGER, end INTEGER, correlationId INTEGER, contextId INTEGER, streamId INTEGER, copyKind INTEGER, bytes INTEGER);
            ''')
            nvtx = [(0, 1000, 1, 'openmopd::step::2', None)]
            apis, kernels, copies = [], [], []
            # CPU ranges overlap, but only selected GPU intervals do.
            for index, teacher in enumerate(('Math', 'Code', 'IF')):
                nvtx.extend([(10, 100, 1, f'openmopd::compute::teacher_layer_model_forward::rm-{teacher}', None),
                             (10, 100, 2, f'openmopd::io::h2d::teacher_layer_prefetch::rm-{teacher}::layer', None)])
                apis.extend([(20 + index, 21 + index, 1, index + 1),
                             (20 + index, 21 + index, 2, index + 11)])
                kernels.append((200 + 200 * index, 300 + 200 * index, index + 1, 1, 1))
                copies.append(((100, 250, 450)[index], (150, 350, 550)[index], index + 11, 1, 2, 1, 100))
            # Ranges for each teacher are intentionally distinct on each
            # thread in a real trace; construct non-overlapping CPU intervals.
            nvtx = nvtx[:1]
            apis = []
            for index, teacher in enumerate(('Math', 'Code', 'IF')):
                start = 10 + index * 100
                nvtx.extend([(start - 1, start + 91, 1, f'openmopd::profile::teacher_replay::{teacher}', None),
                             (start, start + 90, 1, f'openmopd::compute::teacher_layer_model_forward::rm-{teacher}', None),
                             (start, start + 90, 2, f'openmopd::io::h2d::teacher_layer_prefetch::rm-{teacher}::layer', None)])
                apis.extend([(start + 10, start + 11, 1, index + 1),
                             (start + 10, start + 11, 2, index + 11)])
            connection.executemany('INSERT INTO NVTX_EVENTS VALUES (?,?,?,?,?)', nvtx)
            connection.executemany('INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,?)', apis)
            connection.executemany('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?)', kernels)
            connection.executemany('INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?,?,?,?,?,?,?)', copies)
            connection.commit()
            connection.close()
            result = module.analyze(database)['steps'][0]['comparisons']
            self.assertEqual(result['Code_H2D_intersect_Math_forward']['h2d_overlap_percent'], 50)
            self.assertEqual(result['IF_H2D_intersect_Code_forward']['h2d_overlap_percent'], 50)
            replay = module.analyze(database, replay_only=True)['steps'][0]['comparisons']
            self.assertEqual(replay['Code_H2D_intersect_Math_forward']['h2d_overlap_percent'], 50)
            self.assertEqual(replay['IF_H2D_intersect_Code_forward']['h2d_overlap_percent'], 50)

            nvtx = [(1000, 3000, 1, 'openmopd::step::3', None)]
            apis, kernels, copies = [], [], []
            for offset, is_replay in ((1000, False), (2000, True)):
                nvtx.append((offset + 11, offset + 70, 1, 'openmopd::compute::student_log_prob', None))
                if is_replay:
                    nvtx.append((offset + 10, offset + 80, 1, 'openmopd::profile::teacher_replay::Student', None))
                apis.append((offset + 15, offset + 16, 1, offset))
                kernels.append((offset + 100, offset + 300, offset, 1, 1))
                for i, teacher in enumerate(('Math', 'Code', 'IF')):
                    cpu = offset + 100 * (i + 1)
                    if is_replay:
                        nvtx.append((cpu, cpu + 90, 1, f'openmopd::profile::teacher_replay::{teacher}', None))
                    nvtx.append((cpu + 1, cpu + 80, 1,
                                 f'openmopd::compute::teacher_layer_model_forward::rm-{teacher}', None))
                    # Math's H2D is submitted during Student scoring in both windows.
                    submit = cpu - 80 if i == 0 else cpu - 40
                    nvtx.append((submit, submit + 5, 2,
                                 f'openmopd::io::h2d::teacher_layer_prefetch::rm-{teacher}::layer', None))
                    apis.extend([(cpu + 5, cpu + 6, 1, offset + 1 + i),
                                 (submit + 1, submit + 2, 2, offset + 11 + i)])
                    gpu = offset + 350 + i * 100
                    kernels.append((gpu, gpu + 50, offset + 1 + i, 1, 1))
                    first = offset + (310 if is_replay else 250)
                    copies.append((first if i == 0 else gpu - 75, gpu, offset + 11 + i, 1, 2, 1, 100))
            with sqlite3.connect(database) as connection:
                connection.executemany('INSERT INTO NVTX_EVENTS VALUES (?,?,?,?,?)', nvtx)
                connection.executemany('INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,?)', apis)
                connection.executemany('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?)', kernels)
                connection.executemany('INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?,?,?,?,?,?,?)', copies)
            observed = module.analyze(database, replay_only=True)
            key = 'Math_H2D_intersect_Student_forward'
            self.assertEqual(observed['steps'][1]['comparisons'][key]['overlap_ms'], 0.0)
            self.assertEqual(observed['live_steps'][0]['comparisons'][key]['overlap_ms'], 50 / 1e6)


if __name__ == '__main__':
    unittest.main()
