# Copyright 2026 Open-MOPD contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied.
"""Opt-in, scoring-only replay for paired student and teacher measurements.

The replay uses a previously saved production batch as immutable scoring input.
Its outputs are discarded and never replace rollout, reward, or training data.
"""
import hashlib
import json
import os
import time
from pathlib import Path

from verl.protocol import DataProto


_REPLAY_KEYS = ('input_ids', 'attention_mask', 'position_ids', 'responses', 'response_mask',
                'old_log_probs', 'student_top_k_ids', 'student_top_k_log_probs')


def run_teacher_profile_replay(trainer):
    directory = os.environ.get('OPENMOPD_TEACHER_REPLAY_DIR')
    if not directory or trainer.global_steps not in (2, 3):
        return
    if (not trainer.use_mt_opd or not trainer.use_rm or len(trainer.mt_rm_wgs) != 2 or
            not trainer.config.actor_rollout_ref.rollout.get('teacher_layer_pipeline', False)):
        raise ValueError('teacher profile replay requires three colocated MT-OPD teachers and layer slots')
    source = Path(directory) / f'{trainer.global_steps}.pkl'
    cached = DataProto.load_from_disk(str(source))
    missing = [name for name in _REPLAY_KEYS if name not in cached.batch]
    if missing or len(cached) != 4:
        raise ValueError(f'teacher profile replay requires four complete scoring samples, missing={missing}')
    tensors = {name: cached.batch[name] for name in _REPLAY_KEYS}
    hashes = {name: hashlib.sha256(tensors[name].contiguous().numpy().tobytes()).hexdigest()
              for name in _REPLAY_KEYS}
    metadata = dict(cached.meta_info, _openmopd_teacher_profile_replay=True, is_plot=False)
    replay = DataProto.from_dict(tensors=tensors, meta_info=metadata)
    timings = []
    wall_start = time.time()
    student_seconds = None
    if os.environ.get('OPENMOPD_TEACHER_REPLAY_WITH_STUDENT') == '1':
        start = time.perf_counter()
        # This RPC triggers the same Math prefetch as live Student logprob.
        # Teachers still receive the saved top-k inputs in both modes.
        trainer.actor_rollout_wg.compute_log_prob(replay)
        student_seconds = time.perf_counter() - start
    for worker in [trainer.rm_wg, *trainer.mt_rm_wgs]:
        start = time.perf_counter()
        result = worker.compute_rm_score(replay)
        timings.append(time.perf_counter() - start)
        del result
    wall_end = time.time()
    report_dir = Path(os.environ['OPENMOPD_TEACHER_REPLAY_REPORT_DIR'])
    report_dir.mkdir(parents=True, exist_ok=True)
    record = {'step': trainer.global_steps, 'source': str(source), 'input_sha256': hashes,
              'student_scoring_seconds': student_seconds, 'teacher_scoring_seconds': timings,
              'total_seconds': sum(timings) + (student_seconds or 0.0),
              'wall_start_timestamp': wall_start, 'wall_end_timestamp': wall_end,
              'semantics': 'extra scoring only; outputs discarded; live training batch unchanged'}
    with (report_dir / 'teacher_replay.jsonl').open('a') as output:
        output.write(json.dumps(record) + '\n')
    print('TEACHER_PROFILE_REPLAY ' + json.dumps(record), flush=True)
