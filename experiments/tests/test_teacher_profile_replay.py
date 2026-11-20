# Copyright 2026 Open-MOPD contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied.
"""The optional teacher replay uses saved input and discards scores."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from verl.protocol import DataProto
from verl.trainer.ppo.teacher_profile_replay import run_teacher_profile_replay


class ReplayTests(unittest.TestCase):
    def test_only_scores_fixed_input_without_mutating_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tensors = {k: torch.arange(12).reshape(4, 3).clone() for k in
                       ('input_ids', 'attention_mask', 'position_ids', 'responses', 'response_mask',
                        'old_log_probs', 'student_top_k_ids', 'student_top_k_log_probs')}
            batch = DataProto.from_dict(tensors=tensors, meta_info={'global_steps': 2})
            batch.save_to_disk(str(root / '2.pkl'))
            seen = []
            class Worker:
                def compute_log_prob(self, data):
                    self.assert_replay(data)
                    seen.append('student')
                    return DataProto.from_dict(tensors={'student_top_k_ids': torch.zeros_like(tensors['input_ids'])})

                def compute_rm_score(self, data):
                    self.assert_replay(data)
                    assert torch.equal(data.batch['student_top_k_ids'], tensors['student_top_k_ids'])
                    seen.append('teacher')
                    return object()
                def assert_replay(self, data):
                    assert data.meta_info['_openmopd_teacher_profile_replay']
                    assert torch.equal(data.batch['input_ids'], tensors['input_ids'])
            trainer = SimpleNamespace(global_steps=2, use_mt_opd=True, use_rm=True,
                                      actor_rollout_wg=Worker(),
                                      rm_wg=Worker(), mt_rm_wgs=[Worker(), Worker()],
                                      config=SimpleNamespace(actor_rollout_ref=SimpleNamespace(
                                          rollout={'teacher_layer_pipeline': True})))
            env = {'OPENMOPD_TEACHER_REPLAY_DIR': str(root),
                   'OPENMOPD_TEACHER_REPLAY_REPORT_DIR': str(root / 'report'),
                   'OPENMOPD_TEACHER_REPLAY_WITH_STUDENT': '0'}
            with patch.dict(os.environ, env):
                run_teacher_profile_replay(trainer)
            self.assertEqual(seen, ['teacher'] * 3)
            self.assertEqual(list(batch.batch.keys()), list(tensors))
            record = json.loads((root / 'report/teacher_replay.jsonl').read_text())
            self.assertEqual(record['step'], 2)
            self.assertEqual(len(record['teacher_scoring_seconds']), 3)
            self.assertIn('outputs discarded', record['semantics'])
            self.assertEqual(len(record['input_sha256']), 8)
            self.assertIsNone(record['student_scoring_seconds'])

            seen.clear()
            with patch.dict(os.environ, {**env, 'OPENMOPD_TEACHER_REPLAY_WITH_STUDENT': '1'}):
                run_teacher_profile_replay(trainer)
            self.assertEqual(seen, ['student'] + ['teacher'] * 3)
            last = json.loads((root / 'report/teacher_replay.jsonl').read_text().splitlines()[-1])
            self.assertEqual(last['input_sha256'], record['input_sha256'])
            self.assertGreater(last['student_scoring_seconds'], 0.0)
            self.assertAlmostEqual(last['total_seconds'],
                                   last['student_scoring_seconds'] + sum(last['teacher_scoring_seconds']))


if __name__ == '__main__':
    unittest.main()
