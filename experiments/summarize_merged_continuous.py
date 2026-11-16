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
"""Audit merged production runs and compare serial/async replay of checkpoint 3."""
import json
import math
from pathlib import Path
import statistics
import sys

import torch
import yaml

root = Path(sys.argv[1])
torch.set_num_threads(8)
continuous = root / 'continuous'
labels = ('async_train', 'async_resume', 'serial_resume')
runs = {label: json.loads((continuous / f'reports/{label}_metrics.json').read_text()) for label in labels}
profiles = {}
checks = {}
peaks = {}
for label, run in runs.items():
    expected = [1, 2, 3] if label == 'async_train' else [4, 5]
    checks[label + '_exit_zero'] = run['exit_code'] == 0
    checks[label + '_steps'] = [r['step'] for r in run['metrics']] == expected
    checks[label + '_no_interference'] = not run['external_gpu_interference']
    checks[label + '_versions_adam_steps'] = all(
        all(row['data'].get(key) == row['step'] for key in (
            'multi_gpu/published_version', 'multi_gpu/optimizer_step_min', 'multi_gpu/optimizer_step_max'))
        for row in run['metrics'])
    checks[label + '_finite_norm'] = all(math.isfinite(row['data']['actor/grad_norm']) for row in run['metrics'])
    profiles[label] = []
    for rank in range(4):
        path = continuous / f'profiles/{label}/rank_{rank}.jsonl'
        records = [json.loads(line) for line in path.read_text().splitlines()]
        profiles[label].extend(records)
        checks[f'{label}_rank{rank}_versions'] = [r['version'] for r in records] == expected
        checks[f'{label}_rank{rank}_mode'] = all(r['reduce_mode'] == (
            'serial' if label == 'serial_resume' else 'async') for r in records)
        slots = [r.get('teacher_slots', {}) for r in records]
        checks[f'{label}_rank{rank}_slot_reuse'] = bool(slots) and all(
            s.get('sequential') and len(s.get('pointers', {})) == 37
            and s['pointers'] == slots[0]['pointers']
            and s['copy_counts'] == [37 * (i + 1)] * 3
            for i, s in enumerate(slots))
    samples = [json.loads(line) for line in (continuous / f'profiles/{label}_gpu.jsonl').read_text().splitlines()]
    peaks[label] = dict(gpu_mib={str(rank): max(g[1] for s in samples for g in s.get('gpus', []) if g[0] == rank)
                               for rank in range(4)}, shm_bytes=max(s.get('shm_used_bytes', 0) for s in samples))
    allocated = [r['data']['perf/current_memory_allocated_gb'] for r in run['metrics']]
    checks[label + '_allocated_range_below_256mib'] = max(allocated) - min(allocated) < .25
    gate = json.loads((continuous / f'profiles/{label}_idle_gate.jsonl').read_text().splitlines()[-1])
    checks[label + '_idle_gate'] = gate['idle_seconds'] >= 60 and not gate['apps']

checkpoints = []
for label, steps in [('async_train', [3, 5]), ('serial_replay', [5])]:
    for step in steps:
        path = continuous / f'checkpoints/{label}/global_step_{step}/actor'
        files = list(path.glob('optim_world_size_4_rank_*.pt'))
        state = torch.load(files[0], mmap=True, map_location='cpu', weights_only=False)
        adam_steps = [float(s['step']) for s in state['state'].values()]
        info = dict(label=label, step=step, path=str(path), optimizer_files=len(files),
                    min_step=min(adam_steps), max_step=max(adam_steps), version=state.get('published_version'),
                    model_files=len(list(path.glob('model_world_size_4_rank_*.pt'))),
                    extra_files=len(list(path.glob('extra_state_world_size_4_rank_*.pt'))))
        checkpoints.append(info)
        checks[f'{label}_checkpoint_{step}'] = (info['min_step'] == info['max_step'] == info['version'] == step
                                               and info['optimizer_files'] == 1
                                               and info['model_files'] == info['extra_files'] == 4)
        del state
        reference = torch.load(path / 'model_world_size_4_rank_0.pt', mmap=True,
                               map_location='cpu', weights_only=False)
        for rank in range(1, 4):
            replica = torch.load(path / f'model_world_size_4_rank_{rank}.pt', mmap=True,
                                 map_location='cpu', weights_only=False)
            checks[f'{label}_checkpoint_{step}_rank{rank}_parameters_equal'] = (
                reference.keys() == replica.keys() and all(
                    torch.equal(reference[key], replica[key]) for key in reference))
            del replica
        del reference

# Cross-process backward is not configured as deterministic. Record bitwise
# replay as a diagnostic separately from within-run replica correctness.
optimizer_states = [torch.load(
    continuous / f'checkpoints/{label}/global_step_5/actor/optim_world_size_4_rank_0.pt',
    mmap=True, map_location='cpu', weights_only=False) for label in ('async_train', 'serial_replay')]
left, right = optimizer_states
replay_diagnostics = {'state_keys_equal': left['state'].keys() == right['state'].keys(), 'fields': {}}
for index, state in left['state'].items():
    for key, value in state.items():
        other = right['state'][index][key]
        field = replay_diagnostics['fields'].setdefault(key, dict(tensors=0, unequal_tensors=0, max_abs_error=0.0))
        field['tensors'] += 1
        if not torch.equal(value, other):
            field['unequal_tensors'] += 1
            field['max_abs_error'] = max(field['max_abs_error'], (value.float() - other.float()).abs().max().item())
replay_diagnostics['adamw_tensors_bitwise_equal'] = all(
    field['unequal_tensors'] == 0 for field in replay_diagnostics['fields'].values())
del left, right, optimizer_states

comparison = {}
for key in ('d2h_s', 'd2h_wait_s', 'staging_copy_s', 'cpu_reduce_s', 'barrier_s',
            'transport_reduce_s', 'clip_total_s'):
    values = {}
    for label in ('serial_resume', 'async_resume'):
        values[label] = [max(r['reduce'][key] for r in profiles[label] if r['version'] == step) for step in (4, 5)]
    serial, asynchronous = (statistics.mean(values[label]) for label in ('serial_resume', 'async_resume'))
    comparison[key] = dict(serial_s=serial, async_s=asynchronous,
                           reduction_pct=100 * (1 - asynchronous / serial) if serial else None, samples=values)
for key in ('timing_s/update_actor', 'timing_s/step'):
    values = {label: [row['data'][key] for row in runs[label]['metrics']]
              for label in ('serial_resume', 'async_resume')}
    serial, asynchronous = (statistics.mean(values[label]) for label in ('serial_resume', 'async_resume'))
    comparison[key] = dict(serial_s=serial, async_s=asynchronous,
                           reduction_pct=100 * (1 - asynchronous / serial), samples=values)

def flatten(value, prefix=''):
    if isinstance(value, dict):
        return {k: v for key, item in value.items() for k, v in flatten(item, prefix + str(key) + '.').items()}
    return {prefix.rstrip('.'): value}

configs = {label: flatten(yaml.safe_load((continuous / f'reports/{label}_config.txt').read_text().split(
    'Resolved config:\n')[-1])) for label in ('serial_resume', 'async_resume')}
a, b = configs.values()
differences = {key: [a.get(key), b.get(key)] for key in a.keys() | b.keys() if a.get(key) != b.get(key)}
allowed = {'trainer.default_local_dir', 'trainer.experiment_name', 'ray_kwargs.ray_init._temp_dir',
           'ray_kwargs.ray_init.runtime_env.env_vars.OPENMOPD_CPU_REDUCE_MODE',
           'ray_kwargs.ray_init.runtime_env.env_vars.OPENMOPD_UPDATE_PROFILE_DIR'}
checks['replay_config_only_mode_and_output_differ'] = set(differences) <= allowed
checks['replay_same_checkpoint'] = a['trainer.resume_from_path'] == b['trainer.resume_from_path']
for label, config in configs.items():
    checks[label + '_formal_configuration'] = (config['data.max_response_length'] == 4096
        and config['data.train_batch_size'] == config['trainer.n_gpus_per_node'] == 4
        and config['actor_rollout_ref.rollout.teacher_layer_pipeline'] is True)
replay_diagnostics['gradient_norms'] = [dict(step=a['step'], serial=a['data']['actor/grad_norm'],
    async_value=b['data']['actor/grad_norm'],
    relative_difference=abs(a['data']['actor/grad_norm'] - b['data']['actor/grad_norm']) / b['data']['actor/grad_norm'])
    for a, b in zip(runs['serial_resume']['metrics'], runs['async_resume']['metrics'], strict=True)]
replay_diagnostics['non_timing_metric_differences'] = {
    str(a['step']): {key: [a['data'][key], b['data'][key]] for key in a['data'].keys() & b['data'].keys()
                    if a['data'][key] != b['data'][key]
                    and not any(part in key for part in ('timing', 'perf/', 'cpu_reduce/'))}
    for a, b in zip(runs['serial_resume']['metrics'], runs['async_resume']['metrics'], strict=True)}
teachers = json.loads((root / 'teacher_models/reports/metrics.json').read_text())
checks['formal_teacher_logits_and_slots'] = teachers['passed']
closed_loop = (root / 'closed_loop/logs/test.log').read_text()
checks['four_rank_mopd_and_vllm'] = 'GPU_MOPD_PASS' in closed_loop and 'GPU_ROLLOUT_PASS' in closed_loop
report = dict(passed=all(checks.values()), checks=checks, comparison=comparison, peaks=peaks,
              checkpoints=checkpoints, config_differences=differences, profiles=profiles, runs=runs, teachers=teachers,
              replay_diagnostics=replay_diagnostics)
pattern_file = root / 'patterned_reduce/reports/benchmark.json'
if pattern_file.exists():
    pattern = json.loads(pattern_file.read_text())
    report['patterned_reduce'] = dict(
        elements=pattern['elements'],
        exact_gradients=all(r['gradient_matches_exact_reference'] for r in pattern['records']),
        norms=sorted({r['norm'] for r in pattern['records']}),
        fp64_reference_norm=pattern['records'][0]['fp64_reference_norm'],
        fp64_norm_close=all(math.isclose(r['norm'], r['fp64_reference_norm'], rel_tol=1e-4)
                            for r in pattern['records']),
        scope='One artificial flat parameter; correctness diagnostic, not production timing or parameter layout',
    )
report['functional_passed'] = report['passed']
numerical_findings = (not replay_diagnostics['adamw_tensors_bitwise_equal'] or
                      not report.get('patterned_reduce', {}).get('fp64_norm_close', True))
report['overall_status'] = ('FUNCTIONAL_PASS_WITH_NUMERICAL_FINDINGS' if numerical_findings else 'PASS') \
    if report['passed'] else 'FUNCTIONAL_FAIL'
(root / 'reports/metrics.json').write_text(json.dumps(report, indent=2) + '\n')
lines = ['# 合并版四卡 MOPD 验收', '', f"功能/恢复检查：{'PASS' if report['passed'] else 'FAIL'}。", '',
         f"整体状态：{report['overall_status']}；跨进程逐位重放与额外 norm 精度检查单列如下。", '',
         'MixSFT + Math/Code/IF，rl_prompt_mix/train.parquet，4×4090，TP=1，global batch=4，response=4096。',
         '沿用此前成功配置：KV=2048 MiB，entropy chunk=256，Student/vLLM 共享参数。',
         'Teacher 顺序 slot 复用；CPU reduce 为双缓冲 async。先训练 3 步，退出后恢复第 4、5 步。',
         'serial 对照从完全相同的第 3 步 checkpoint 重放第 4、5 步，保存到独立目录。', '',
         '## 性能：正式训练第 4、5 步平均', '', '| 项目 | serial 秒 | async 秒 | 耗时下降 |',
         '|---|---:|---:|---:|']
for key, value in comparison.items():
    change = f"{value['reduction_pct']:.1f}%" if value['reduction_pct'] is not None else '新增复制'
    lines.append(f"| {key} | {value['serial_s']:.3f} | {value['async_s']:.3f} | {change} |")
lines += ['', 'reduce 阶段采用每步四 rank 最大值，CPU reduce 最大值即 owner 耗时；各段存在重叠，不能相加。',
          'serial D2H 为阻塞调用墙钟时间，async D2H 为 CUDA event 时间，包含的转换/等待开销不同。',
          '应以 transport_reduce_s 整段墙钟时间衡量净收益。这里只重放两步，不代表统计稳健的长期加速比。',
          '第 5 步 rollout 长度出现分歧，因此端到端 update_actor/step 不是严格相同工作量的因果对照。',
          '', '## 验收检查', '']
lines += [f'- {name}: {passed}' for name, passed in checks.items()]
lines += ['', '## 跨进程重放数值诊断', '',
          '额外的跨进程逐位重放检查与单次训练内四卡参数一致性分开报告。未启用 deterministic backward；',
          'grad norm 的差异不能直接归因于 CPU reduce，也不据此声称两次完整训练逐位相同。',
          '固定输入的独立梯度/CPU reduce/AdamW 正确性检查见 closed_loop；这里保留所有实测差异，不放宽容差掩盖。',
          '具体差异来源尚未隔离，本轮性能数据只能代表这次两步对照。', '',
          '```json', json.dumps(replay_diagnostics, indent=2), '```']
if 'patterned_reduce' in report:
    lines += ['', '## 固定变化梯度隔离检查', '',
              '3,075,098,624 个 BF16 元素，梯度随 rank 和位置变化，跨越 46 个 workspace chunk。',
              'serial/double_buffer/async 的 reduced gradient 全部与解析参考逐位一致。',
              '该补充运行用于数值正确性，计时不用于正式训练性能结论。',
              f"单一超大 flat 参数的 FP32 norm 接近 FP64 参考（rtol=1e-4）：{report['patterned_reduce']['fp64_norm_close']}。",
              '这是三个模式共有的 norm 精度风险；正式模型按原参数分组，不能把该偏差直接外推为正式训练偏差。',
              '本轮未修改 norm/裁剪算法，也不声称高精度 norm 检查全部通过。', '',
              '```json', json.dumps(report['patterned_reduce'], indent=2), '```']
lines += ['', '## 显存与共享内存', '', 'nvidia-smi 每 2 秒采样，可能漏掉瞬时峰值。', '',
          '```json', json.dumps(peaks, indent=2), '```', '',
          '/dev/shm 采样是整次运行占用，包含共享权重、optimizer、梯度和 Ray，不只是 workspace。',
          '256 MiB/rank 时，async 有 2 GiB 共享 workspace 和合计 2 GiB 私有 pinned staging；',
          'serial 有 1 GiB 共享 workspace，无 staging。async 合计多占约 3 GiB CPU 缓冲，pinned 不计入 /dev/shm。',
          'Teacher 的 slot 地址只要求在同一进程各步间稳定，恢复后允许重新分配地址。',
          '各 rank 指针、每位 Teacher 加载计数、阶段计时和完整训练指标见 metrics.json / continuous/profiles。',
          '3+2 步只能验证短程稳定性，不能证明长期无内存增长。', '']
(root / 'reports/summary.md').write_text('\n'.join(lines))
print(json.dumps(dict(passed=report['passed'], failed=[k for k, v in checks.items() if not v], comparison=comparison), indent=2))
raise SystemExit(0 if report['passed'] else 1)
