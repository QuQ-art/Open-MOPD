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
"""Summarize pre-clipping comparisons on the same formal-model gradients."""
import json
import math
from pathlib import Path
import sys

root = Path(sys.argv[1])
label = sys.argv[2] if len(sys.argv) > 2 else 'audit_train'
criteria = json.loads((root / 'reports/criteria.json').read_text())
run = json.loads((root / f'production/reports/{label}_metrics.json').read_text())
profiles = [json.loads(line) for path in (root / f'production/profiles/{label}').glob('rank_*.jsonl')
            for line in path.read_text().splitlines()]
records = sorted((r for r in profiles if 'grad_norm_audit' in r), key=lambda r: r['version'])
rows = []
checks = {'exit_zero': run['exit_code'] == 0, 'no_external_interference': not run['external_gpu_interference'],
          'one_owner_audit_per_step': [r['version'] for r in records] == [r['step'] for r in run['metrics']]}
for record in records:
    audit = record['grad_norm_audit']
    params = [p for p in audit['parameters'] if p['present']]
    reconstructed = math.sqrt(math.fsum(p['fp64_norm'] ** 2 for p in params))
    checks[f"step_{record['version']}_global_matches_parameter_references"] = math.isclose(
        reconstructed, audit['fp64_norm'], rel_tol=1e-12)
    checks[f"step_{record['version']}_finite_reference"] = math.isfinite(audit['fp64_norm'])
    if audit['applied_norm'] == 'fp64':
        checks[f"step_{record['version']}_actual_clipping_matches_reference"] = (
            audit['post_clip_relative_error'] <= criteria['fp64_post_clip_relative_error_tolerance'])
        metrics = next(r['data'] for r in run['metrics'] if r['step'] == record['version'])
        checks[f"step_{record['version']}_reported_norm_is_fp64_result"] = math.isclose(
            metrics['actor/grad_norm'], audit['fp64_norm'], rel_tol=1e-7)
        checks[f"step_{record['version']}_published_and_updated_once"] = all(
            metrics[key] == record['version'] for key in (
                'multi_gpu/published_version', 'multi_gpu/optimizer_step_min', 'multi_gpu/optimizer_step_max'))
    rows.append(dict(step=record['version'], rank=record['rank'],
                     **{k: v for k, v in audit.items() if k != 'parameters'},
                     fp32_parameter_norms_combined_in_fp64=math.sqrt(math.fsum(p['fp32_norm'] ** 2 for p in params)),
                     parameter_count=len(params), total_elements=sum(p['numel'] for p in params),
                     worst_parameters=sorted(params, key=lambda p: p['relative_error'], reverse=True)[:10]))
maximum = max(row['relative_underestimate'] for row in rows)
needs_fp64 = maximum > criteria['global_relative_underestimate_threshold']
checkpoint_checks = {}
if '--verify-checkpoint' in sys.argv:
    import torch

    torch.set_num_threads(8)
    step = rows[-1]['step']
    folder = root / 'production/checkpoints' / run['options']['checkpoint_label'] / f'global_step_{step}/actor'
    optimizer_files = list(folder.glob('optim_world_size_4_rank_*.pt'))
    checkpoint_checks['one_optimizer_file'] = len(optimizer_files) == 1
    checkpoint_checks['four_model_and_extra_files'] = (
        len(list(folder.glob('model_world_size_4_rank_*.pt'))) ==
        len(list(folder.glob('extra_state_world_size_4_rank_*.pt'))) == 4)
    state = torch.load(optimizer_files[0], mmap=True, map_location='cpu', weights_only=False)
    checkpoint_checks['optimizer_steps_and_version'] = (
        state['published_version'] == step and all(float(s['step']) == step for s in state['state'].values()))
    reference = torch.load(folder / 'model_world_size_4_rank_0.pt', mmap=True, map_location='cpu', weights_only=False)
    for rank in (1, 2, 3):
        replica = torch.load(folder / f'model_world_size_4_rank_{rank}.pt', mmap=True,
                             map_location='cpu', weights_only=False)
        checkpoint_checks[f'rank_{rank}_student_bitwise_equal'] = (
            reference.keys() == replica.keys() and all(torch.equal(reference[key], replica[key]) for key in reference))
        del replica
    ids = [index for group in state['param_groups'] for index in group['params']]
    host_matches, master_matches = True, True
    for parameter in records[-1]['grad_norm_audit']['parameters']:
        index = parameter['parameter_index']
        saved = state['state'][ids[index]]
        name = parameter['name'].replace('_fsdp_wrapped_module.', '')
        host_matches &= name in reference and torch.equal(reference[name], saved['student'])
        master, host = saved['cpu_master'].view(-1), saved['student'].view(-1)
        for offset in range(0, master.numel(), 1048576):
            master_matches &= torch.equal(master[offset:offset + 1048576].to(host.dtype),
                                          host[offset:offset + 1048576])
    checkpoint_checks['gpu_student_matches_cpu_shared_student'] = host_matches
    checkpoint_checks['cpu_student_matches_rounded_fp32_master'] = master_matches
    checks.update({'checkpoint/' + key: value for key, value in checkpoint_checks.items()})
report = dict(checks=checks, passed=all(checks.values()), criteria=criteria, rows=rows,
              needs_fp64_clipping=needs_fp64, max_relative_underestimate=maximum,
              checkpoint_checks=checkpoint_checks,
              full_per_parameter_profiles=str(root / f'production/profiles/{label}'))
(root / f'reports/{label}_norms.json').write_text(json.dumps(report, indent=2) + '\n')
lines = ['# 正式模型裁剪前范数审计', '',
         'MixSFT + Math/Code/IF；4 GPU；global batch=4；response=4096；async CPU reduce；顺序 Teacher slots。',
         '同一步、同一份 CPU reduced gradients，在实际裁剪之前逐参数计算 FP64 参考。',
         'FP64 先转换再平方，按 1,048,576 个元素分块；临时 FP64 buffer 最大 8 MiB。', '',
         '| Step | FP32 norm | FP64 norm | 相对低估 | FP32 clip 系数 | FP64 clip 系数 | 实际路径 |',
         '|---|---:|---:|---:|---:|---:|---|']
for row in rows:
    lines.append(f"| {row['step']} | {row['fp32_norm']:.12g} | {row['fp64_norm']:.12g} | "
                 f"{row['relative_underestimate']:.6g} | {row['fp32_clip_coefficient']:.12g} | "
                 f"{row['fp64_clip_coefficient']:.12g} | {row['applied_norm']} |")
if any(row['applied_norm'] == 'fp64' for row in rows):
    lines += ['', '| Step | 裁剪后 FP64 norm | 预期 norm（含 epsilon） | 相对误差 |',
              '|---|---:|---:|---:|']
    for row in rows:
        if row['applied_norm'] == 'fp64':
            lines.append(f"| {row['step']} | {row['post_clip_fp64_norm']:.12g} | "
                         f"{row['expected_post_clip_norm']:.12g} | {row['post_clip_relative_error']:.6g} |")
lines += ['', f"预先记录的相对低估阈值：{criteria['global_relative_underestimate_threshold']}。",
          f"按 FP32 反事实比较，是否超过切换阈值：{needs_fp64}。", '',
          '各参数名称、shape、numel、两种 norm 及相对误差完整保存在 production/profiles 对应 rank JSONL。',
          '审计耗时会计入本次 update_actor；本次不是性能基准。', '', '## 检查', '']
lines += [f'- {key}: {value}' for key, value in checks.items()]
(root / f'reports/{label}_summary.md').write_text('\n'.join(lines) + '\n')
print(json.dumps(dict(passed=report['passed'], needs_fp64_clipping=needs_fp64,
                     max_relative_underestimate=maximum, rows=rows), indent=2))
raise SystemExit(0 if report['passed'] else 1)
