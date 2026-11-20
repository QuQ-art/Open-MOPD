# Copyright 2026 Open-MOPD contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied.
"""Write a truthful study report, including incomplete or interrupted comparisons."""
import argparse
import json
import statistics
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--paired-dir', default='paired_retry4')
    parser.add_argument('--prefetch-label', default='paired_prefetch_retry2')
    args = parser.parse_args()
    root = args.root.resolve()
    paired = root / args.paired_dir
    checks = read(root / 'reports/training_correctness.json')
    fixtures = {name: read(root / name / 'reports/metrics.json') for name in ('fixture', 'production_teachers')}
    traces = {mode: read(root / 'reports' / label / 'overlap.json') for mode, label in
              (('sequential', 'nsys_sequential_nsys'), ('prefetch', 'nsys_prefetch_retry1_nsys'))}
    seq = read(root / 'reports/sequential_train_metrics.json')
    pref = read(root / 'reports/prefetch_train_metrics.json')
    saved = root / 'reports/teacher_prefetch_summary.json'
    initial = read(saved) if saved.exists() else {}
    paired_summary = paired / 'reports/paired_summary.json'
    completed_pair = read(paired_summary) if paired_summary.exists() else None
    paired_timing = None
    timing_files = [paired / 'profiles/paired_sequential_teacher_replay/teacher_replay.jsonl',
                    paired / 'profiles' / (args.prefetch_label + '_teacher_replay') / 'teacher_replay.jsonl']
    timing_labels = ('paired_sequential', args.prefetch_label)
    timing_metrics = [paired / 'reports' / (label + '_metrics.json') for label in timing_labels]
    if all(path.exists() for path in [*timing_files, *timing_metrics]):
        timing_runs = [[json.loads(line) for line in path.read_text().splitlines() if line] for path in timing_files]
        runs = [read(path) for path in timing_metrics]
        if (all(not run['exit_code'] and not run['external_gpu_interference'] for run in runs) and
                all([row['step'] for row in rows] == [2, 3] for rows in timing_runs) and
                [row['input_sha256'] for row in timing_runs[0]] ==
                [row['input_sha256'] for row in timing_runs[1]]):
            means = [statistics.mean(row['total_seconds'] for row in rows) for rows in timing_runs]
            peaks = {}
            for label in timing_labels:
                gpu_path = paired / 'profiles' / (label + '_gpu.jsonl')
                if gpu_path.exists():
                    samples = [json.loads(row) for row in gpu_path.read_text().splitlines() if row]
                    peaks[label] = [max((gpu[1] for row in samples for gpu in row.get('gpus', [])
                                         if gpu[0] == rank), default=0) for rank in range(4)]
            paired_timing = {'sequential': timing_runs[0], 'prefetch': timing_runs[1], 'mean_seconds': means,
                             'sampled_gpu_peak_mib': peaks,
                             'speedup_percent': 100 * (means[0] - means[1]) / means[0]}
    results = {'production_correctness': checks, 'small_and_production_fixtures_pass':
               {k: v['passed'] for k, v in fixtures.items()},
               'independent_training': {'sequential': seq, 'prefetch': pref},
               'initial_trace': traces, 'initial_trace_input_equality': initial.get('profile_input_equality'),
               'paired_summary': completed_pair, 'paired_timing': paired_timing,
               'paired_state': 'complete' if completed_pair else 'timing_only' if paired_timing else 'pending'}
    (root / 'reports/metrics.json').write_text(json.dumps(results, indent=2) + '\n')
    lines = ['# 多卡 Teacher Parameter Prefetch 验收', '',
             '当前代码基于 feat/multi-gpu-dp 的 27ba3e6。默认 sequential；'
             'TEACHER_LAYER_PIPELINE_MODE=prefetch 可显式启用。', '',
             '## 设计', '',
             '四个 rank 各保留 37 个固定 GPU 参数 slot（6,150,197,248 字节/卡）。'
             '三位 Teacher 保留各自共享 mmap CPU 权重。prefetch 使用每卡总计 128 MiB 的两块 pinned staging，'
             '后台线程执行 mmap→staging 并在单独 CUDA stream 提交 H2D。GPU 覆盖等待 slot 的 last-use event；'
             'staging 重用等待各自 DMA event；FSDP pre-unshard 等待提交和 slot-ready event。'
             'root/tied 参数在模型退出时释放。教师 forward 顺序不变。', '',
             '## 正确性', '',
             '- 四卡小模型和正式 Math、Code、IF（8 token 输入）各两轮：顺序及 prefetch 的 logits '
             '与原 FSDP 逐位一致，slot 地址稳定。小模型延迟 kernel 压力检查通过；'
             '正式模型的 4096 token 全量 logits 未逐位比较。',
             '- MOPD + 真正 vLLM 闭环通过，包含 domain、teacher signal、CPU reduce、FP64 clipping、'
             'AdamW 单次更新、四卡 Student 和 vLLM 更新后权重比较。',
             '- 正式 prefetch 训练 3 步及从 step 3 恢复到 step 5 完成；53 项逐 rank、'
             'slot、optimizer 状态和 checkpoint 学生副本逐位检查全部通过。',
             '- 原配置为 MixSFT、Math/Code/IF、rl_prompt_mix/train.parquet、4 GPU、TP=1、'
             'global batch=4、response=4096、KV=2048 MiB、async CPU reduce。', '',
             '## 原始 CUDA 时间线', '',
             '下表通过同线程 NVTX 与 CUDA API correlation ID 将实际 GPU Memcpy 和 kernel 归属给 Teacher，'
             '然后求 GPU 区间交集。两组完整训练的 step 2、3 实际输入不完全相同，'
             '因此可证明各自是否发生重叠，但不能作为严格同输入耗时对照。', '',
             '| 模式 | Rank | Step | Code H2D ∩ Math（ms / H2D%） | IF H2D ∩ Code（ms / H2D%） |',
             '|---|---:|---:|---:|---:|']
    for mode in ('sequential', 'prefetch'):
        for rank in sorted(traces[mode], key=lambda v: v['rank']):
            for step in rank['steps']:
                a = step['comparisons']['Code_H2D_intersect_Math_forward']
                b = step['comparisons']['IF_H2D_intersect_Code_forward']
                lines.append(f"| {mode} | {rank['rank']} | {step['step']} | "
                             f"{a['overlap_ms']:.2f} / {a['h2d_overlap_percent']:.2f}% | "
                             f"{b['overlap_ms']:.2f} / {b['h2d_overlap_percent']:.2f}% |")
    lines += ['', '原始 prefetch trace 在这两个 step 的 Math H2D ∩ Student kernel 为 0；'
              '不宣称已观察到首位 Teacher 与 Student Scoring 重叠。各 rank 的 H2D、kernel、'
              'CPU staging 复制和等待时间见 reports/nsys_*_nsys/rank_*_overlap.json；'
              '同时保留 CUDA/NVTX CSV 和 SQLite。', '', '## 性能', '']
    if completed_pair:
        affected = [name for name, events in completed_pair['external_gpu_interference'].items() if events]
        lines += [f"严格同输入、不采集 Nsight 的 Teacher 评分，两步平均 sequential "
                  f"{completed_pair['mean_seconds']['sequential']:.3f} 秒，prefetch "
                  f"{completed_pair['mean_seconds']['prefetch']:.3f} 秒，变化 "
                  f"{completed_pair['mean_speedup_percent']:.2f}%。仅两次评分，且两组运行相隔数日，"
                  f"不应视为稳定吞吐结论。具体逐步数据及八个输入哈希见 "
                  f"{args.paired_dir}/reports/paired_summary.md。"]
        if affected:
            lines += ['有外部 GPU 活动的运行：' + ', '.join(affected) + '；相应耗时可能受资源竞争影响。']
    elif paired_timing:
        means = paired_timing['mean_seconds']
        lines += [f"严格同输入、不采集 Nsight 的 Teacher 评分，八项输入哈希两步均相同："
                  f"sequential 平均 {means[0]:.3f} 秒，prefetch 平均 {means[1]:.3f} 秒，"
                  f"变化 {paired_timing['speedup_percent']:.2f}%。仅两次评分，且两组运行相隔数日，"
                  '不应视为稳定吞吐结论。严格同输入的 prefetch trace 仍待完成。']
    else:
        p = paired / 'profiles/paired_prefetch_teacher_replay/teacher_replay.jsonl'
        s = paired / 'profiles/paired_sequential_teacher_replay/teacher_replay.jsonl'
        if p.exists() and s.exists():
            pre = [json.loads(x) for x in p.read_text().splitlines() if x]
            serial = [json.loads(x) for x in s.read_text().splitlines() if x]
            if pre and serial and pre[0]['input_sha256'] == serial[0]['input_sha256']:
                lines += [f"已完成的同输入 step 2：sequential {serial[0]['total_seconds']:.3f} 秒，"
                          f"prefetch {pre[0]['total_seconds']:.3f} 秒；该轮之后遭外部 GPU 作业中断，"
                          '目前只有单步证据，完整两步对照和同输入 trace 尚未完成。']
        else:
            lines += ['严格同输入的完整两步对照和对应 trace 尚未完成。']
    if paired_timing and len(paired_timing['sampled_gpu_peak_mib']) == 2:
        peaks = paired_timing['sampled_gpu_peak_mib']
        lines += ['', '两次完整训练按 2 秒采样的 GPU 显存峰值（MiB，rank 0–3）：'
                  f"sequential {peaks['paired_sequential']}；prefetch {peaks[args.prefetch_label]}。"
                  '这是完整训练的设备级采样峰值，其他实时 rollout 可以不同，且可能漏掉瞬时峰值。'
                  'prefetch 额外 pinned staging 为每 rank 128 MiB。']
    lines += ['', '最初独立训练的预热 step 2、3 平均评分分别为 5.619 秒和 4.011 秒；'
              '由于输入/生成长度存在差异，这只是观察值。完整训练的 GPU 使用量每 2 秒采样，'
              '并不保证捕获瞬时峰值。', '', '## 中断和限制', '',
              '- 初次 prefetch profiling 因 TMPDIR 过长导致 Unix socket 创建失败；已改为指向实验目录的短链接，'
              '重试得到四个有效 trace。',
              '- 首次同输入额外评分放在 Student Scoring 前时 OOM；移动到 Student Scoring 后完成 step 2，'
              '未修改正式模型配置。',
              '- 旧策略在检测到外部 GPU 作业后中止过本实验；新策略在空闲后启动，运行期间若有外部作业'
              '则继续并记录，相关性能可能受资源竞争影响。',
              '- 初始两组 trace 输入不同；严格同输入对照采用独立的固定真实 batch 重放。', '',
              '## 路径与复现', '',
              '- 顺序 trace：profiles/nsys_sequential_nsys/worker_<pid>.nsys-rep 和 rank_<rank>.sqlite。',
              '- prefetch trace：profiles/nsys_prefetch_retry1_nsys/worker_<pid>.nsys-rep 和 rank_<rank>.sqlite。',
              '- rank 到 PID 的映射、统计和逐层分析：reports/nsys_sequential_nsys/ 与 '
              'reports/nsys_prefetch_retry1_nsys/。',
              '- 完整训练日志和 checkpoint：logs/、checkpoints/；原始逐步结果：reports/*_metrics.json。',
              '- 两组现有性能与 trace 摘要：reports/teacher_prefetch_summary.md。',
              f'- 严格同输入补充实验：{args.paired_dir}/；任务命令与环境记录在其中 reports/ 和 logs/。',
              '- 复现脚本：experiments/run_phase4_continuous.py、experiments/resume_teacher_prefetch_paired.py、'
              'scripts/local/profile_multi_gpu_teacher.sh、scripts/local/analyze_teacher_prefetch.py。', '']
    lines += ['| Rank | 顺序 .nsys-rep | Prefetch .nsys-rep |', '|---:|---|---|']
    for rank in range(4):
        sequential = next(item for item in traces['sequential'] if item['rank'] == rank)
        prefetch = next(item for item in traces['prefetch'] if item['rank'] == rank)
        left = Path(sequential['nsys_report']).relative_to(root)
        right = Path(prefetch['nsys_report']).relative_to(root)
        lines.append(f'| {rank} | {left} | {right} |')
    if completed_pair:
        lines += ['', '严格同输入重放的四卡 trace：', '',
                  '| Rank | 顺序 .nsys-rep | Prefetch .nsys-rep |', '|---:|---|---|']
        for rank in range(4):
            sequential = next(item for item in completed_pair['traces']['sequential'] if item['rank'] == rank)
            prefetch = next(item for item in completed_pair['traces']['prefetch'] if item['rank'] == rank)
            left = Path(sequential['nsys_report']).relative_to(root)
            right = Path(prefetch['nsys_report']).relative_to(root)
            lines.append(f'| {rank} | {left} | {right} |')
    lines += ['', '设备报告 GPU 0/1 为 24564 MiB，GPU 2/3 为 49140 MiB；'
              '正式训练对每卡设置约 24 GiB 的预算。', '']
    (root / 'reports/summary.md').write_text('\n'.join(lines))
    print(root / 'reports/summary.md')


if __name__ == '__main__':
    main()
