"""Production 4096-token continuous/resume acceptance with sampled GPU memory."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import shutil
import psutil
import threading
import time
from zoneinfo import ZoneInfo

from gpu_interference import observe

parser = argparse.ArgumentParser()
parser.add_argument('--output')
parser.add_argument('--label', default='train4096')
parser.add_argument('--phase', choices=['train', 'resume'], default='train')
parser.add_argument('--total-steps', type=int, help='override the final global training step')
parser.add_argument('--checkpoint-label', default='train4096')
parser.add_argument('--resume-from')
parser.add_argument('--kv-mib', type=int, help='KV cache in MiB (default: 1024 for CUDA Graph, 4096 for eager)')
parser.add_argument('--remove-padding', action='store_true')
parser.add_argument('--entropy-chunk-size', type=int, default=0)
parser.add_argument('--gpu-memory-utilization', type=float, default=0.5)
parser.add_argument('--eager', action='store_true', help='use eager vLLM for comparison with the default CUDA Graph rollout')
parser.add_argument('--share-weights', action='store_true')
parser.add_argument('--teacher-slots', action='store_true')
parser.add_argument('--teacher-mode', choices=['sequential', 'prefetch'], default='sequential')
parser.add_argument('--teacher-staging-mib', type=int, default=128)
parser.add_argument('--nsys', action='store_true')
parser.add_argument('--teacher-replay-dir', help='score fixed saved batches for measurement; discard outputs')
parser.add_argument('--teacher-replay-with-student', action='store_true',
                    help='run Student logprob before the fixed Teacher scoring calls')
parser.add_argument('--no-checkpoint', action='store_true', help='disable checkpoint writes for measurement runs')
parser.add_argument('--dry-run', action='store_true', help='resolve the launch configuration without using GPUs')
parser.add_argument('--idle-seconds', type=int, default=int(os.environ.get('OPENMOPD_GPU_IDLE_SECONDS', '60')))
parser.add_argument('--external-gpu-policy', choices=['continue', 'interrupt'],
                    default=os.environ.get('OPENMOPD_EXTERNAL_GPU_POLICY', 'continue'),
                    help='continue and record external GPU use, or interrupt this experiment')
parser.add_argument('--reduce-mode', choices=['serial', 'double_buffer', 'async'])
parser.add_argument('--optimizer-async', action='store_true')
parser.add_argument('--seed', type=int)
parser.add_argument('--grad-norm-audit', action='store_true')
parser.add_argument('--grad-norm-mode', choices=['fp32', 'fp64'])
args = parser.parse_args()
if args.kv_mib is None:
    args.kv_mib = 4096 if args.eager else 1024
if args.idle_seconds < 60:
    parser.error('--idle-seconds must be at least 60')
if args.total_steps is not None and args.total_steps < 1:
    parser.error('--total-steps must be positive')
if args.teacher_replay_with_student and not args.teacher_replay_dir:
    parser.error('--teacher-replay-with-student requires --teacher-replay-dir')
repo = Path(__file__).resolve().parents[1]
root = Path(args.output) if args.output else Path('/mnt/sda1/zst/RONDO/experiments') / (
    'phase4_continuous_' + datetime.datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S'))
for folder in ['logs', 'reports', 'profiles', 'checkpoints']:
    (root / folder).mkdir(parents=True, exist_ok=True)
print(root, flush=True)
label = args.label
log_path = root / f'logs/{label}.log'
if log_path.exists():
    raise FileExistsError(log_path)
ray_dir = root / f'logs/ray_{label}'
ray_dir.mkdir()
ray_link = Path('/tmp') / f'p4c_{os.getpid()}'
ray_link.symlink_to(ray_dir, target_is_directory=True)
checkpoint = root / 'checkpoints' / args.checkpoint_label
metrics_path = root / f'reports/{label}.jsonl'
total_steps = args.total_steps or (3 if args.phase == 'train' else 5)
env = dict(os.environ, OPENMOPD_PYTHON='/home/zst/miniconda3/envs/open_mopd/bin/python',
    OPENMOPD_MODEL_ROOT='/home/xxf/Distill/models', OPENMOPD_N_GPUS_PER_NODE='4',
    OPENMOPD_TRAIN_BATCH_SIZE='4', OPENMOPD_NUM_STEPS=str(total_steps),
    OPENMOPD_KV_CACHE_MB=str(args.kv_mib), OPENMOPD_MAX_NUM_SEQS='1',
    OPENMOPD_VAL_BEFORE_TRAIN='false', ENFORCE_EAGER='true' if args.eager else 'false', STEP_MEMORY_ENABLED='false',
    CUDA_VISIBLE_DEVICES='0,1,2,3', VERL_FILE_LOGGER_PATH=str(metrics_path),
    HYDRA_FULL_ERROR='1', OMP_NUM_THREADS='8', TOKENIZERS_PARALLELISM='false', RAY_DEDUP_LOGS='0')
overrides = ['+ray_kwargs.ray_init._temp_dir=' + str(ray_link),
    'actor_rollout_ref.rollout.gpu_memory_utilization=' + str(args.gpu_memory_utilization),
    'data.max_response_length=4096', 'actor_rollout_ref.rollout.max_model_len=5120',
    'actor_rollout_ref.rollout.max_num_batched_tokens=5120',
    'trainer.save_freq=' + ('-1' if args.no_checkpoint else '3'), 'trainer.test_freq=0',
    'trainer.resume_mode=' + ('disable' if args.phase == 'train' else 'resume_path'),
    'trainer.default_local_dir=' + str(checkpoint), 'trainer.experiment_name=' + root.name + '_' + label,
    'trainer.logger=[console,file]', 'global_profiler.save_path=' + str(root / 'profiles'),
    'hydra.run.dir=' + str(root / f'logs/hydra_{label}')]
if args.share_weights:
    env['SHARE_STUDENT_WEIGHTS'] = 'true'
if args.teacher_slots:
    env['TEACHER_LAYER_PIPELINE'] = 'true'
env['TEACHER_LAYER_PIPELINE_MODE'] = args.teacher_mode
env['TEACHER_LAYER_PIPELINE_STAGING_MB'] = str(args.teacher_staging_mib)
if args.teacher_replay_dir:
    if not args.teacher_slots:
        parser.error('--teacher-replay-dir requires --teacher-slots')
    replay_dir = str(Path(args.teacher_replay_dir).resolve())
    replay_reports = str(root / 'profiles' / (label + '_teacher_replay'))
    overrides += ['data.seed=2026',
                  '+ray_kwargs.ray_init.runtime_env.env_vars.OPENMOPD_TEACHER_REPLAY_DIR=' + replay_dir,
                  '+ray_kwargs.ray_init.runtime_env.env_vars.OPENMOPD_TEACHER_REPLAY_REPORT_DIR=' + replay_reports,
                  '+ray_kwargs.ray_init.runtime_env.env_vars.OPENMOPD_TEACHER_REPLAY_WITH_STUDENT='
                  + ('"1"' if args.teacher_replay_with_student else '"0"')]
if args.nsys:
    trace_dir = root / 'profiles' / (label + '_nsys')
    trace_dir.mkdir(parents=True)
    trace_tmp = trace_dir / 'tmp'
    trace_tmp.mkdir()
    # multiprocessing creates AF_UNIX sockets below TMPDIR; the real output
    # directory can exceed the socket path limit. The short link still places
    # every temporary byte on the requested experiment filesystem.
    trace_tmp_link = Path('/tmp') / f'p4n_{os.getpid()}'
    trace_tmp_link.symlink_to(trace_tmp, target_is_directory=True)
    env['TMPDIR'] = str(trace_tmp_link)
    overrides += ['+ray_kwargs.ray_init.runtime_env.env_vars.TMPDIR=' + str(trace_tmp_link)]
    nvtx_path = os.environ.get('OPENMOPD_NVTX_PATH')
    if nvtx_path:
        pythonpath = os.pathsep.join(filter(None, (str(repo / 'training/verl'), nvtx_path,
                                                   env.get('PYTHONPATH', ''))))
        env['PYTHONPATH'] = pythonpath
        overrides += ['+ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH=' + pythonpath]
    overrides += [
        'global_profiler.tool=nsys', 'global_profiler.steps=[2,3]',
        'global_profiler.profile_continuous_steps=true', 'actor_rollout_ref.actor.profiler.enable=true',
        'actor_rollout_ref.actor.profiler.all_ranks=true',
        'trainer.data_proto_dump.enable=true',
        'trainer.data_proto_dump.dir=' + str(trace_dir / 'batches'),
        'trainer.data_proto_dump.fail_on_error=true',
        'global_profiler.global_tool_config.nsys.discrete=false',
        'global_profiler.global_tool_config.nsys.worker_nsight_options.capture-range-end=repeat-shutdown:1',
        'global_profiler.global_tool_config.nsys.worker_nsight_options.kill=none',
        '+global_profiler.global_tool_config.nsys.worker_nsight_options.o=' + str(trace_dir / 'worker_%p'),
        '+global_profiler.global_tool_config.nsys.controller_nsight_options.o=' + str(trace_dir / 'controller_%p'),
        '++global_profiler.global_tool_config.nsys.worker_nsight_options.sample=none',
        '++global_profiler.global_tool_config.nsys.worker_nsight_options.cpuctxsw=none',
        '++global_profiler.global_tool_config.nsys.controller_nsight_options.sample=none',
        '++global_profiler.global_tool_config.nsys.controller_nsight_options.cpuctxsw=none',
    ]
if args.reduce_mode:
    env['OPENMOPD_CPU_REDUCE_MODE'] = args.reduce_mode
    overrides += ['+ray_kwargs.ray_init.runtime_env.env_vars.OPENMOPD_CPU_REDUCE_MODE=' + args.reduce_mode]
if args.optimizer_async:
    overrides += ['actor_rollout_ref.rollout.multi_gpu.optimizer_async=true']
if args.seed is not None:
    overrides += ['data.seed=' + str(args.seed)]
if args.grad_norm_audit:
    overrides += ["+ray_kwargs.ray_init.runtime_env.env_vars.OPENMOPD_GRAD_NORM_AUDIT='1'"]
if args.grad_norm_mode:
    overrides += ['+ray_kwargs.ray_init.runtime_env.env_vars.OPENMOPD_GRAD_NORM_MODE=' + args.grad_norm_mode]
overrides += ['+ray_kwargs.ray_init.runtime_env.env_vars.OPENMOPD_UPDATE_PROFILE_DIR=' +
              str(root / 'profiles' / label)]
if args.phase == 'resume':
    overrides += ['trainer.resume_from_path=' + str(args.resume_from or checkpoint / 'global_step_3')]
if args.entropy_chunk_size:
    overrides += ['actor_rollout_ref.actor.entropy_from_logits_with_chunking=true',
                  '+actor_rollout_ref.actor.entropy_chunk_size=' + str(args.entropy_chunk_size),
                  'actor_rollout_ref.actor.use_torch_compile=false']
if args.remove_padding:
    overrides += ['actor_rollout_ref.model.use_remove_padding=true', 'reward_model.model.use_remove_padding=true']
base = ['bash', str(repo / 'r2.sh')]
with (root / f'reports/{label}_config.txt').open('w') as fp:
    fp.write(json.dumps(vars(args), indent=2) + '\n'); fp.flush()
    subprocess.run(base + ['--dry-run'] + overrides, env=env, cwd=repo, stdout=fp, stderr=subprocess.STDOUT, check=True)
    fp.write('\nResolved config:\n'); fp.flush()
    subprocess.run(base + overrides + ['--cfg', 'job', '--resolve'], env=env, cwd=repo,
                   stdout=fp, stderr=subprocess.STDOUT, check=True)
if args.dry_run:
    print(f'Resolved configuration: {root / "reports" / (label + "_config.txt")}', flush=True)
    raise SystemExit(0)
# Do not overlap another user's GPU job. Require a stable idle window immediately before launch.
idle_since = None
with (root / f'profiles/{label}_idle_gate.jsonl').open('w') as idle_log:
    while True:
        apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid',
                                        '--format=csv,noheader,nounits'], text=True).strip()
        raw = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu',
                                       '--format=csv,noheader,nounits'], text=True)
        readings = [[int(x.strip()) for x in line.split(',')] for line in raw.strip().splitlines()]
        idle = not apps and len(readings) == 4 and all(mem < 256 and util < 5 for mem, util in readings)
        idle_since = (idle_since if idle_since is not None else time.monotonic()) if idle else None
        elapsed = time.monotonic() - idle_since if idle_since is not None else 0
        idle_log.write(json.dumps({'timestamp':time.time(), 'apps':apps, 'gpus':readings,
                                   'idle_seconds':elapsed}) + '\n'); idle_log.flush()
        print(f'GPU idle gate: idle={idle}, stable_seconds={elapsed:.0f}', flush=True)
        if elapsed >= args.idle_seconds:
            break
        time.sleep(10)
stop = threading.Event()
process = None
interference = []

def monitor():
    known_ours = {os.getpid()}
    previous_foreign = ()
    interrupt_sent = False
    with (root / f'profiles/{label}_gpu.jsonl').open('w') as fp:
        while not stop.is_set():
            try:
                raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,memory.total,utilization.gpu',
                    '--format=csv,noheader,nounits'], text=True, timeout=10)
                apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid',
                                                '--format=csv,noheader,nounits'], text=True, timeout=10)
                known_ours.update(p.pid for p in psutil.Process().children(recursive=True))
                ours = known_ours
                foreign = sorted({int(pid.strip()) for pid in apps.splitlines() if pid.strip().isdigit()} - ours)
                previous_foreign, interrupt_sent = observe(
                    foreign, previous_foreign, process, args.external_gpu_policy, interference, interrupt_sent)
                row = {'timestamp':time.time(), 'shm_used_bytes':shutil.disk_usage('/dev/shm').used,
                       'foreign_pids':foreign, 'gpus':[[int(x.strip()) for x in line.split(',')]
                       for line in raw.strip().splitlines()]}
                fp.write(json.dumps(row) + '\n'); fp.flush()
            except Exception as error:
                fp.write(json.dumps({'timestamp':time.time(), 'error':str(error)}) + '\n'); fp.flush()
            stop.wait(2)
thread = threading.Thread(target=monitor, daemon=True)
thread.start()
start = time.time()
try:
    with log_path.open('w') as fp:
        process = subprocess.Popen(base + overrides, env=env, cwd=repo, stdout=fp, stderr=subprocess.STDOUT)
        (root / f'reports/{label}_process.json').write_text(json.dumps({'pid':process.pid, 'args':vars(args)}))
        code = process.wait()
finally:
    stop.set(); thread.join(timeout=15)
rows = [json.loads(line) for line in metrics_path.read_text().splitlines() if line] if metrics_path.exists() else []
report = {'exit_code':code, 'elapsed_seconds':time.time()-start, 'options':vars(args), 'metrics':rows, 'external_gpu_interference':interference}
(root / f'reports/{label}_metrics.json').write_text(json.dumps(report, indent=2))
print(json.dumps({'exit_code':code, 'steps':[r['step'] for r in rows], 'root':str(root)}), flush=True)
raise SystemExit(code)
