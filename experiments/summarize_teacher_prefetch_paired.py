# Copyright 2026 Open-MOPD contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied.
"""Summarize paired teacher replay runs and per-rank GPU timeline evidence."""
import argparse
import json
import statistics
import sys
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def format_overlap(value):
    if not value:
        return 'N/A'
    percent = value['h2d_overlap_percent']
    suffix = f' ({percent:.2f}%)' if percent is not None else ''
    return f"{value['overlap_ms']:.2f}{suffix}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--sequential-label', default='paired_sequential')
    parser.add_argument('--prefetch-label', default='paired_prefetch')
    parser.add_argument('--profile-tag', default='paired')
    parser.add_argument('--sequential-profile-tag')
    parser.add_argument('--prefetch-profile-tag')
    args = parser.parse_args()
    root = args.root.resolve()
    modes = ('sequential', 'prefetch')
    labels = {'sequential': args.sequential_label, 'prefetch': args.prefetch_label}
    scores, profile_scores, traces, memory, interference = {}, {}, {}, {}, {}
    for mode in modes:
        label = labels[mode]
        metrics = read(root / 'reports' / (label + '_metrics.json'))
        if metrics['exit_code']:
            raise ValueError(f'{label}: failed run')
        interference[label] = metrics.get('external_gpu_interference', [])
        score_path = root / 'profiles' / (label + '_teacher_replay') / 'teacher_replay.jsonl'
        scores[mode] = [json.loads(row) for row in score_path.read_text().splitlines() if row]
        if [row['step'] for row in scores[mode]] != [2, 3]:
            raise ValueError(f'{label}: missing replay timing')
        samples = [json.loads(row) for row in (root / 'profiles' / (label + '_gpu.jsonl')).read_text().splitlines()]
        memory[mode] = {str(rank): max((gpu[1] for row in samples for gpu in row.get('gpus', [])
                                        if gpu[0] == rank), default=0) for rank in range(4)}
        tag = (args.sequential_profile_tag if mode == 'sequential' else args.prefetch_profile_tag) or args.profile_tag
        profile_label = 'nsys_' + mode + '_' + tag
        profile_metrics = read(root / 'reports' / (profile_label + '_metrics.json'))
        if profile_metrics['exit_code']:
            raise ValueError(f'{profile_label}: failed run')
        interference[profile_label] = profile_metrics.get('external_gpu_interference', [])
        traces[mode] = read(root / 'reports' / (profile_label + '_nsys') / 'overlap.json')
        if len(traces[mode]) != 4 or {r['rank'] for r in traces[mode]} != set(range(4)):
            raise ValueError(f'{mode}: missing rank trace')
        profile_score = root / 'profiles' / (profile_label + '_teacher_replay') / 'teacher_replay.jsonl'
        profiled = [json.loads(row) for row in profile_score.read_text().splitlines() if row]
        profile_scores[mode] = profiled
        if [r['input_sha256'] for r in profiled] != [r['input_sha256'] for r in scores[mode]]:
            raise ValueError(f'{mode}: profiled inputs differ from unprofiled replay')
    same = [r['input_sha256'] for r in scores['sequential']] == [r['input_sha256'] for r in scores['prefetch']]
    if not same:
        raise ValueError('sequential and prefetch replay inputs differ')
    student_settings = {row.get('student_scoring_seconds') is not None
                        for run in (scores, profile_scores) for rows in run.values() for row in rows}
    if len(student_settings) != 1:
        raise ValueError('replay runs disagree on including Student logprob')
    with_student = student_settings.pop()
    scopes = [('固定输入', 'steps')]
    if with_student:
        scopes.append(('真实训练', 'live_steps'))
    math_overlap = {}
    for scope, field in scopes if with_student else ():
        math_overlap[field] = {}
        for mode in modes:
            overlap = []
            for rank in traces[mode]:
                rows = rank.get(field, [])
                if [row['step'] for row in rows] != ['2', '3']:
                    raise ValueError(f'{mode} rank {rank["rank"]}: missing {scope} steps 2 and 3')
                overlap.extend(row['comparisons']['Math_H2D_intersect_Student_forward']['overlap_ms'] for row in rows)
            math_overlap[field][mode] = {'nonzero': sum(ms > 0 for ms in overlap), 'total': len(overlap)}
    means = {mode: statistics.mean(row['total_seconds'] for row in scores[mode]) for mode in modes}
    report = {'input_hashes_equal': same, 'unprofiled_scores': scores, 'sampled_gpu_peak_mib': memory,
              'external_gpu_interference': interference, 'replay_with_student': with_student,
              'math_h2d_student_overlap': math_overlap,
              'mean_seconds': means, 'mean_speedup_percent': 100 * (means['sequential'] - means['prefetch']) /
              means['sequential'], 'traces': traces,
              'method': 'Saved four-sample scoring replay; results discarded; live training unchanged.'}
    (root / 'reports' / 'paired_summary.json').write_text(json.dumps(report, indent=2) + '\n')
    lines = ['# 同输入 Teacher Prefetch 对照', '',
             '两种模式在正式四卡训练中额外评分同一份已保存的真实 rollout；评分输出被丢弃，'
             '真实训练的 batch、奖励和更新仍按原路径执行。八个 Teacher 输入张量的 SHA-256 均相同。']
    if with_student:
        lines += ['每个固定输入回放先执行 Student logprob，再执行 Math、Code、IF。'
                  'Student 使用各运行当前步的权重，并读取同样的 token 和 mask。'
                  'Teacher 使用保存的 top-k 和 logprob 张量。']
    lines += ['', '## 不采集 Nsight 的评分耗时', '']
    if with_student:
        lines += ['| Step | Student（s，顺序／Prefetch） | 三 Teacher（s，顺序／Prefetch） | '
                  '顺序合计（s） | Prefetch 合计（s） | 差异 |',
                  '|---:|---:|---:|---:|---:|---:|']
    else:
        lines += ['| Step | 顺序（s） | Prefetch（s） | 差异 |', '|---:|---:|---:|---:|']
    for a, b in zip(scores['sequential'], scores['prefetch'], strict=True):
        stages = ''
        if with_student:
            stages = (f"{a['student_scoring_seconds']:.4f} / {b['student_scoring_seconds']:.4f} | "
                      f"{sum(a['teacher_scoring_seconds']):.4f} / {sum(b['teacher_scoring_seconds']):.4f} | ")
        lines.append(f"| {a['step']} | {stages}{a['total_seconds']:.4f} | {b['total_seconds']:.4f} | "
                     f"{100*(a['total_seconds'] - b['total_seconds'])/a['total_seconds']:.2f}% |")
    lines += ['', f"两步平均：顺序 {means['sequential']:.4f} s，prefetch {means['prefetch']:.4f} s，"
              f"变化 {report['mean_speedup_percent']:.2f}%。仅两个评分样本，不能视作稳定吞吐结论。", '',
              f"设备显存峰值（2 秒采样、MiB）：顺序 {memory['sequential']}；prefetch {memory['prefetch']}。"
              '测量覆盖完整训练，其他实际 rollout 仍可能不同，采样也可能漏掉瞬时峰值。',
              'prefetch 固定额外 pinned staging 为每 rank 128 MiB（4 rank 共 512 MiB）。', '',
              '## CUDA 时间线', '',
              '按 CUDA API 的线程、correlation ID 和 NVTX 归属 memcpy 与 kernel；'
              '以下为 GPU 区间求交，而非 CPU NVTX 区间重叠。', '',
              '| 输入 | 模式 | Rank | Step | Math/Code/IF GPU H2D（ms） | Math H2D ∩ Student ms (% H2D) | '
              'Code H2D ∩ Math ms (% H2D) | '
              'IF H2D ∩ Code ms (% H2D) | mmap→pinned CPU ms | 提交等待 CPU ms | '
              'staging 复用等待 CPU ms |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    affected = [name for name, events in interference.items() if events]
    if affected:
        lines.insert(4, '外部 GPU 活动记录存在于：' + ', '.join(affected) +
                     '。相关运行未被自动中断，其耗时与重叠比例可能受资源竞争影响。')
        lines.insert(5, '')
    for scope, field in scopes:
        for mode in modes:
            for rank in sorted(traces[mode], key=lambda value: value['rank']):
                for step in rank[field]:
                    c = step['comparisons']
                    waits = step['waits']
                    h2d = '/'.join(f"{step['teachers'][teacher]['h2d_gpu_ms']:.2f}"
                                   for teacher in ('Math', 'Code', 'IF'))
                    lines.append(f"| {scope} | {mode} | {rank['rank']} | {step['step']} | {h2d} | "
                                 f"{format_overlap(c.get('Math_H2D_intersect_Student_forward'))} | "
                                 f"{format_overlap(c['Code_H2D_intersect_Math_forward'])} | "
                                 f"{format_overlap(c['IF_H2D_intersect_Code_forward'])} | "
                                 f"{step['mmap_to_pinned_cpu_ms']:.2f} | "
                                 f"{waits['teacher_stage_submission_cpu_ms']:.2f} | "
                                 f"{waits['teacher_staging_reuse_cpu_ms']:.2f} |")
    if with_student:
        lines += ['', 'Math H2D 与 Student kernel 有实际重叠的 rank/step 数：']
        for scope, field in scopes:
            a, b = (math_overlap[field][mode] for mode in modes)
            lines.append(f"- {scope}：Sequential {a['nonzero']}/{a['total']}，"
                         f"Prefetch {b['nonzero']}/{b['total']}。")
    lines += ['', '各 Teacher H2D 和 kernel 总时间、stream/context、逐层明细和 CUDA 同步 API 等待'
              '保存在每个 rank 的 overlap.json 与 Nsight CSV 中。CPU 等待和 GPU 时间可能并行，'
              '不应直接相加。', '',
              '复现：选择一个不存在的实验目录，运行下面的完整命令；它会顺序执行两次无采集训练、'
              '两次 Nsight 采集并生成此报告。可通过 OPENMOPD_GPU_IDLE_SECONDS 调整启动前连续空闲'
              '时长（最少 60 秒）。运行中的外部 GPU 活动默认记录并继续。', '', '```bash',
              'OPENMOPD_GPU_IDLE_SECONDS=60 OPENMOPD_EXTERNAL_GPU_POLICY=continue \\',
              f'  {sys.executable} {Path(__file__).resolve().parents[1]}/experiments/run_teacher_prefetch_paired.py \\',
              '  --output /mnt/sda1/zst/RONDO/experiments/NEW_PAIRED_RUN \\',
              f"  --source {Path(scores['sequential'][0]['source']).parent}" + (
                  ' --with-student' if with_student else ''), '```', '',
              '原始逐项命令及参数见 reports/sequence.json 和 reports/nsys_*_reproduce.sh。']
    (root / 'reports' / 'paired_summary.md').write_text('\n'.join(lines) + '\n')
    print(root / 'reports' / 'paired_summary.md')


if __name__ == '__main__':
    main()
