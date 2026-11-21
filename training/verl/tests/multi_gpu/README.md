# Shared CPU state acceptance

Enable `rollout.multi_gpu.enable=true`, `mode=replicated_dp`,
`cpu_state_mode=shared`, with one node and FSDP1. Actor parameter offload must
be disabled; teacher parameter offload must be enabled. Single-GPU CPUAdamPipeline
is unchanged. The multi-GPU path uses synchronous SharedCPUAdamW with FP32 masters
and moments, and a single optimizer writer (`optimizer_owner_rank`).

The driver creates a unique `/dev/shm/openmopd-<namespace>` directory and passes
its namespace through Ray runtime environments. Each tensor has a named mmap
and JSON metadata (model, tensor name, dtype, shape, byte offset and length).
RPC/collectives carry descriptors only. The driver unlinks the namespace after
the training task returns, including failures. Existing mappings remain valid
until their last tensor reference is released. A forcibly killed driver can
leave a namespace behind; only remove it after its workers have stopped.

Only rank zero loads each checkpoint; other ranks create meta model skeletons.
Initialization staging is released after FSDP consumes it. Student host weights,
FP32 masters, Adam moments/steps and the three teacher flat weights persist in
the shared namespace. GPU replicas and temporary checkpoint-loading/GPU flattening
buffers still exist. FSDP teachers initialize on GPU, then bind their actual CPU
`flat_param._local_shard` to shared storage; no per-rank CPU-offload pinned replica
is retained or allocated during lazy init. Shared mappings are pageable: calling
`pin_memory()` would create a private copy and must not be used on these sources.
This implementation intentionally favors correct shared ownership over asynchronous
pinned H2D performance. Teacher inference remains under `torch.no_grad()`.

Run from the repository root with the training environment's Python:

```bash
python training/verl/tests/multi_gpu/test_shared_cpu_state.py
python training/verl/tests/multi_gpu/test_shared_cpu_state.py --ray
python training/verl/tests/multi_gpu/test_shared_cpu_state.py --gpu
python training/verl/tests/multi_gpu/test_shared_cpu_state.py --gpu --rollout
python training/verl/tests/multi_gpu/test_student_dp.py
python training/verl/tests/multi_gpu/test_student_dp.py --normalization
```

The CPU test uses an independent spawned process. The Ray test checks four
independent actor PIDs, the same backing inode, and cross-process writes. The GPU
test uses real four-rank NCCL/FSDP, compares two shared AdamW steps with a reference,
checks pre-clipping reduced gradients, FP32 masters and moments, exactly one
underlying AdamW call across all ranks per update, and step counters 0 -> 1 -> 2.
It calls the production actor's gradient clipping/finite-check/update method and
requires bitwise-identical student replicas. Injecting NaN or Inf on rank 3
before backward must make every rank skip, without modifying parameters, shared
optimizer state, or the policy version. It also
checks non-owner moment writes and checkpoint restore without rebinding, and proves
that all three teachers' next H2D reads changed shared weights. It also verifies
that no initialization allocations remain. These are small-model component tests,
not a full production-checkpoint OPD training run. Numerical comparisons use the
predeclared `atol=2e-6`, `rtol=2e-5`; replica equality uses zero tolerance.

`--gpu --rollout` creates a temporary local one-layer Qwen2 checkpoint/tokenizer
and runs four real BF16 vLLM engines with TP=1. It uses the production worker
rollout-mode, generation and trainer-mode method bodies, bypassing only Ray
dispatch/profiling wrappers and full worker initialization. After one shared CPU
AdamW update it checks rollout version 0 -> 1, every vLLM runtime weight against
the new HF student (including packed projections), and greedy output tokens
against the updated HF model. Runtime weights and tokens require exact equality.
The parent timeout for this optional integration test is 600 seconds.

In replicated-DP mode, `token-mean` counts valid tokens across the complete
optimizer mini-batch using one NCCL all-reduce. Every micro-batch computes a
masked loss sum and backpropagates `world_size * local_loss_sum / global_tokens`;
there is no additional division by the number of accumulated micro-batches.
Policy format filtering uses its effective token count, while entropy and KL
use the response-mask token count. Domain and importance weights modify the
numerator only and are not included in the token counts. Zero-token
ranks contribute zero gradients. Sequence-mean objectives, including GSPO, and
the single-GPU pipeline retain their existing normalization.

`--normalization` exercises the production actor's `update_policy` method with
only the toy model's log-prob extraction substituted. It compares reduced
gradients against an independent single-process CPU FP64 global-batch formula.
Cases cover unequal valid token counts `[1, 2, 4, 6]`, a zero-token rank, entirely
masked batches, fixed/dynamic micro-batch accumulation, a whole local mini-batch,
entropy/KL terms, top-k policy losses, and policy format filtering. Accumulation
cases have rank token counts `[7, 6, 5, 7]`. Tests also assert one token-count
all-reduce per optimizer mini-batch and unchanged sequence-mean behavior. The
predeclared tolerances remain `atol=2e-6`, `rtol=2e-5`.

Four-sample, one-step three-teacher MOPD integration acceptance:

```bash
python training/verl/tests/multi_gpu/test_shared_cpu_state.py --gpu --rollout --mopd
```

This extends the real four-engine vLLM test. Four fixed prompts with domains
`[math, code, if, math]` pass through the production DP dispatcher (only Ray
object transport is substituted). Each rank generates a distinct response.
The test uses three different deterministic, local Qwen2 teachers, owner-loaded
into shared CPU mappings, and calls `RewardModelWorker._compute_rm_score`
sequentially. Each scorer checks that FSDP's actual H2D source still references
its shared mapping both before and after scoring; precomputed/overlapped logits
are rejected on this path. The existing trainer's sequential teacher ordering
is retained, with all multi-GPU overlap switches disabled by preflight.

For every teacher and rank, an independent unwrapped single-GPU forward on the
same tokens provides the reference (`atol=2e-6`, `rtol=2e-5`). Domain routing,
`compute_distillation_reward`, `compute_token_reward_direct_advantage`, and
`DataParallelPPOActor.update_policy` use their production implementations.
The signal is checked against `(teacher_logp - student_logp) * softmax(student_logp)`.
The actor receives the local mini-batch size 1, corresponding to configured
global mini-batch size 4, with one micro-batch and one epoch.

Before CPU reduction, each rank's finite local gradients must match an independent
unwrapped-model backward of the on-policy loss `-sum(A * log(pi))`, using the
global token denominator (`atol=2e-5`, `rtol=2e-2` for BF16 backward). At least
one parameter must have different gradients across ranks. The test gathers those
local gradients for verification only and calculates their mean independently
in FP64. Inside the owner's CPU clipping call, the named rank buffers must match
the captured gradients exactly and the unclipped shared gradient must match that
mean (`atol=2e-7`, `rtol=2e-5`). The fixture uses `grad_clip=1e-4` and requires
clipping to be active; clipped gradients, norm, Adam moments and FP32 masters are
checked against a CPU reference. Local GPU gradients must remain unchanged, and
GPU parameter broadcast during the update fails the test.
The underlying CPU AdamW must run exactly once globally, every state step
must become 1, and the new Student parameters must change and match bitwise on
all four GPUs. The subsequent real vLLM weight publication and generation are
also checked against the new Student. Successful runs print `GPU_MOPD_PASS`
followed by `GPU_ROLLOUT_PASS`; the parent enforces a 600-second timeout.
This is a small-model integration acceptance, not a full Ray trainer launch or
a run with the production teacher checkpoints; full worker initialization and
Ray RPC wrappers are bypassed, but scoring, actor update, FSDP/NCCL, shared Adam,
and vLLM generation execute on real GPUs.

## Shared Adam CPU gradient reduction

Shared mode requires `multi_gpu.gradient_sync=cpu_reduce` (the r2.sh default).
All forward/backward micro-batches run under FSDP `no_sync()`. Each rank writes
its local accumulated gradients to its own fixed-capacity 256 MiB FP32 named
shared CPU workspace using blocking D2H. Parameters are packed across chunk
boundaries; each chunk has a ready barrier and a consumed barrier before reuse. After a barrier the owner averages all rank buffers, computes the
global norm and clips on CPU, then performs one AdamW update. Missing gradients
contribute zero; parameters absent on every rank skip AdamW/weight decay.
Nonfinite reduced norms cause all ranks to skip the update and publication.
Each rank copies updated shared Student weights H2D; no GPU parameter broadcast
is performed. Scalar version checks, token counts and barriers still use the
existing process group. Separate-state mode continues to use FSDP all-reduce.

The shared-state GPU test uses 28-byte rank workspaces to force parameter splits,
packed chunks and a short final chunk. It compares chunks against GPU all-reduce,
checks last-chunk Inf skipping and a further update after checkpoint restore.
It checks local gradients before reduction, CPU reduced
and clipped gradients against a global-batch reference, nonfinite skipping,
owner-only AdamW, and fails if parameter broadcast is called during updates.
Rank workspaces require `world_size * 256 MiB`, plus one full FP32 reduced-gradient
buffer (`parameter_count * 4` bytes). Global norm/clipping happens only after all
chunks complete; no partial Adam updates are allowed. They are transient workspace, excluded from
optimizer checkpoints; masters/moments remain shared and restored in place.

### Double Buffering and Async CPU Reduce

`SharedCPUAdamW(..., reduce_mode=...)` supports `serial`, `double_buffer`, and `async`.
The mode can also be set via `OPENMOPD_CPU_REDUCE_MODE` on all ranks; the default is `async`.

- `serial` retains blocking D2H transfers into a single mmap workspace.
- `double_buffer` uses two private pinned staging buffers and two shared workspaces, with blocking D2H transfers.
- `async` overlaps D2H of the next chunk with the owner's CPU reduction of the current chunk using a dedicated CUDA stream.

With `async` on the shared-state FSDP1 actor, gradient transfers start during the last microbatch's backward pass.
Each FSDP AccumulateGrad hook signals that its layer's accumulated gradient is ready on the CUDA stream.
Layers skipped by the last microbatch are submitted after backward so gradients accumulated earlier are still included.
The same two pinned buffers and shared workspaces are reused. A separate CPU process group orders workspace publication and reduction.
Activation offload with reentrant checkpointing uses the post-backward path.
Set `OPENMOPD_GRAD_D2H_OVERLAP=0` on all ranks for the previous post-backward async path.

The CPU waits for the D2H completion event before reading the staging buffer and copying the valid region into the current shared workspace.
A ready barrier ensures all ranks have published their data, while a consumed barrier prevents slot reuse until the owner finishes reduction.
Global gradient norm computation, clipping, and AdamW updates occur after all chunks have been reduced.

Run `python training/verl/tests/multi_gpu/test_shared_cpu_state.py --gpu --grad-overlap` for the four-rank BF16 regression.
It checks two-microbatch accumulation, a layer used only in the first microbatch, D2H completion during backward,
CPU gradient/AdamW parity, and recovery after a rank discards its backward.

With 256 MiB per rank, shared workspace usage increases from 1 GiB to 2 GiB, with an additional 2 GiB of pinned staging buffers across four ranks.
The full reduced-gradient buffer remains unchanged, and temporary buffers are excluded from checkpoints.

`last_reduce_metrics` records D2H time, completion wait time, staging-to-shared memory copy time, owner reduction time, barrier time,
and total time including gradient norm computation and clipping. With backward overlap, `transport_reduce_s` is the exposed
post-backward wait and `backward_ready_layers` counts layers captured by the backward hook.

Run `experiments/run_cpu_reduce_async.py --output /mnt/sda1/zst/RONDO/experiments/<run>` to wait until all four GPUs have been idle for 60 seconds, 
validate the three modes, and run a paired performance benchmark using the production Student parameter count.

`experiments/summarize_cpu_reduce_async.py <run>` generates the report. This microbenchmark excludes rollout, backward, 
and AdamW updates and does not replace end-to-end training throughput validation.

### Async shared CPU optimizer

Set `MULTI_GPU_OPTIMIZER_ASYNC=true` with `r2.sh` to enable
`actor_rollout_ref.rollout.multi_gpu.optimizer_async`. The default is synchronous
AdamW. Async updates require shared CPU state and MT-OPD with `only_stu`,
`token_reward_direct`, and one optimizer update per rollout batch.

An update retains the fully reduced, clipped FP32 gradients and the optimizer
options for that batch. Only the owner starts AdamW at the next vLLM generation.
Student rollout and scoring use the same published GPU policy. At learner entry,
all ranks wait for the owner and publish the new policy before starting any
forward or backward. The learner is at most one version ahead of scoring and
refreshes the OPD signal on the cached teacher support when they differ.
Checkpoint, validation and final training boundaries publish any pending update.

```bash
python training/verl/tests/multi_gpu/test_shared_cpu_state.py --gpu --optimizer-async
python training/verl/tests/multi_gpu/test_shared_cpu_state.py --gpu --rollout --optimizer-async
```

The first test checks bitwise gradient, AdamW, and parameter parity, owner-only
updates, and collective failure handling. The second uses four vLLM engines to
check that generation can use the old weights while the optimizer runs and that
validation reads the new weights after publication.

### Compare GPU and CPU gradient reduction

Set `MULTI_GPU_GRADIENT_SYNC=gpu_reduce` with `r2.sh` and keep
`MULTI_GPU_CPU_STATE_MODE=shared`. The default is `cpu_reduce`.
GPU reduction uses the FSDP NO_SHARD all-reduce averaging hook in FP32.
Only the optimizer owner copies the result to the shared CPU gradient buffers.
Both modes use the same CPU clipping, AdamW, weight publication and policy versions.

Run these four-rank checks with the training environment's Python.

```bash
python training/verl/tests/multi_gpu/test_shared_cpu_state.py --gpu --gpu-reduce
python training/verl/tests/multi_gpu/test_shared_cpu_state.py --gpu --gpu-reduce --rollout --optimizer-async
```

Forward `OPENMOPD_GRAD_TIMING=1` through the Ray runtime environment to record
backward wall time and CUDA stream intervals. The GPU all-reduce timer includes
FSDP's normalization, and owner D2H is measured on the same stream.
These intervals can overlap with backward. Use step wall time for throughput.
The existing `OPENMOPD_UPDATE_PROFILE_DIR` records per-rank phase counters and
owner CPU AdamW time in JSONL.

### Sequential Teacher GPU slots

Enable `actor_rollout_ref.rollout.teacher_layer_pipeline=true` (or
`TEACHER_LAYER_PIPELINE=true` with `r2.sh`) with shared CPU state and replicated DP.
Keep `student_teacher_pipeline`, `teacher_forward_overlap`, `teacher_param_prefetch`
and `pipeline_overlap` false. Teacher FSDP must be NO_SHARD, SP=1, frozen,
CPU-offloaded, with identical layouts, fixed single micro-batches, and no parameter
mixed precision or forward prefetch. The existing single-GPU asynchronous mode is unchanged.

Each rank owns one teacher-sized set of GPU flat-parameter slots. Math, Code, IF
copy their distinct shared mmap shards into those same addresses immediately
before their own forward. Copies block; no pinned replica or next-teacher prefetch
is created. Slot reuse waits for the previous GPU use, including root/tied weights.
Shared CPU source pointers are checked before copying. Closing restores ordinary FSDP.

Run `experiments/run_teacher_slots.py --output /mnt/sda1/zst/RONDO/experiments/<run>`
using the training Python environment. Add `--model-root /home/xxf/Distill/models`
for actual Math/Code/IF weights, or `--closed-loop` for the tiny MOPD training
acceptance. The driver waits for all four GPUs to be idle for 60 seconds and saves
logs/config/metrics in the output directory. The logits test compares two full
teacher cycles bitwise with original FSDP, checks slot addresses and mmap sources,
and checks ordinary forward after close. It measures PyTorch allocated and reserved
peaks after model initialization (eight tokens per rank); these are teacher-only
measurements, not full 4096-token training peaks. A persistent slot pool need not
reduce peak allocated memory against an original path that already offloads and
releases every teacher after forward; allocator-reserved memory may change separately.

### Merged production acceptance and serial replay

`experiments/run_merged_continuous.py --output /mnt/sda1/zst/RONDO/experiments/<run>/continuous`
runs three async steps, restores checkpoint 3 in a new process for steps 4 and 5,
then replays those same two steps with serial CPU reduce from the same checkpoint.
The serial replay saves into a separate checkpoint directory. Every launch waits
for four idle GPUs. Configuration remains response=4096, global batch=4, TP=1,
KV=2048 MiB, entropy chunk=256, shared Student/vLLM parameters and sequential Teacher slots.

For the complete report, first run the closed-loop and production Teacher tests
into `<run>/closed_loop` and `<run>/teacher_models`, then run
`experiments/summarize_merged_continuous.py <run>`.
`OPENMOPD_UPDATE_PROFILE_DIR` enables per-rank JSONL records from real actor updates:
reduce stages, policy version, Teacher copy counts and slot addresses. These are
observations only; backward and the reduction algorithm are unchanged.
Compare the wall-clock `transport_reduce_s` for net benefit. Serial D2H uses
blocking-call wall time, async D2H uses CUDA events, and overlapping stage times
must not be added. Two replay steps are a short acceptance comparison, not a
statistically robust throughput benchmark.

For a nonconstant full-size reduction diagnostic, add `--patterned-gradients --rounds 1`
to `experiments/run_cpu_reduce_async.py --benchmark-only --output <run>/patterned_reduce`.
The exact BF16 pattern varies by rank and position across all workspace boundaries;
the owner verifies every reduced FP32 element against its analytic mean.
The artificial single-parameter layout also records FP32 norm versus an FP64 analytic
reference. A correct reduced vector does not imply an accurate FP32 norm on this
extreme layout; inspect this diagnostic separately from production parameter groups.
The merged summary distinguishes functional/checkpoint checks from cross-process
bitwise replay and this additional norm-precision diagnostic.

### FP64 gradient norm and pre-clipping audit

SharedCPUAdamW now computes the L2 norm in bounded FP64 chunks before clipping.
Each FP32 gradient is converted before squaring; squared sums and the clipping
coefficient stay FP64. Only an 8 MiB temporary buffer is needed. The existing
shared FP32 scalar remains the reporting/finite-check interface; it is not used
to compute the new clipping coefficient. Nonfinite norms still skip AdamW and publication.
This changes only the multi-GPU shared optimizer, not the single-GPU CPUAdamPipeline.

Set `OPENMOPD_GRAD_NORM_AUDIT=1` and `OPENMOPD_UPDATE_PROFILE_DIR=<path>` to record
owner-side per-parameter FP32/FP64 norms before clipping. The audit also records
both clipping coefficients and, in FP64 mode, an independent post-clipping norm.
`OPENMOPD_GRAD_NORM_MODE=fp32` retains the legacy calculation for explicit comparison;
the default is `fp64`. Forward these variables through the Ray runtime environment.
`run_phase4_continuous.py --grad-norm-audit --grad-norm-mode fp64` does this explicitly.

Run `test_grad_norm_audit.py` for CPU reference/AdamW tests; `RUN_LARGE_NORM=1`
adds a billion-element norm check without allocating a full input copy.
`experiments/run_fp64_norm_acceptance.py --output <run>` runs the four-rank
transport/optimizer/resume tests, the patterned full-size regression, the MOPD
closed loop, and three formal-model steps with pre/post-clipping diagnostics.
All GPU launches retain the stable-idle gate.

### Multi-GPU teacher parameter prefetch

With shared CPU teachers and `teacher_layer_pipeline=true`, select
`teacher_layer_pipeline_mode=sequential` (default) or `prefetch`. With `r2.sh`,
set `TEACHER_LAYER_PIPELINE=true TEACHER_LAYER_PIPELINE_MODE=prefetch`.
`TEACHER_LAYER_PIPELINE_STAGING_MB` is the total pinned capacity per rank,
not per buffer; the default 128 MiB is split into two 64 MiB buffers. Values
below 2 MiB and combinations with the other teacher overlap modes are rejected.
Single-GPU behavior is unchanged.

For prefetch, a rank-local worker thread copies mmap weight chunks into the
bounded pinned buffers and queues H2D on a dedicated CUDA stream. Each slot's
copy stream waits for its previous teacher's last-use event; each pinned buffer
is reused only after its previous H2D event completes. FSDP pre-unshard waits
for submission and then makes its stream wait for the slot-ready event. The
root slot remains protected through model exit. Each teacher is still forwarded
in Math, Code, IF order; this does not run simultaneous Teacher forwards.
IF releases each slot with its last-use event. The next Student logprob
forward queues Math H2D at its first linear layer, using those events as
overwrite fences. This happens on every scoring cycle. A teacher-only call
queues Math at forward entry. CUDA memcpy and kernel intervals determine the
actual overlap.

The four-rank slot test compares sequential and prefetch logits bitwise against
ordinary FSDP, verifies slot addresses, forces delayed CUDA work, and checks
mmap sources. Run it with `experiments/run_teacher_slots.py` as described above;
`--model-root /home/xxf/Distill/models` uses the actual Teacher checkpoints.
The `--closed-loop` option exercises prefetch in the MOPD/vLLM fixture. Output
locations must be outside the repository on the designated experiment volume.

For full training without profiler, use `experiments/run_phase4_continuous.py`
with `--teacher-slots --teacher-mode sequential` or `--teacher-mode prefetch`.
Add `--kv-mib 2048 --entropy-chunk-size 256 --gpu-memory-utilization 0.3
--share-weights --reduce-mode async` for the current formal setup. The runner
waits until all four GPUs have been idle for 60 seconds. Its `--phase resume`
restores the step-3 checkpoint and continues to step 5.

`scripts/local/profile_multi_gpu_teacher.sh <experiment-dir> sequential|prefetch`
profiles steps 2 and 3 of the same formal configuration, generates rank-specific
Nsight reports/SQLite, and invokes `collect_multi_teacher_nsys.py`. Its analyzer
attributes CUDA runtime launches using issuing thread and NVTX range, then
intersects the actual GPU H2D and forward kernel intervals per rank. CPU NVTX
wait/copy times are reported separately and must not be interpreted as GPU
wait or overlap. Profiling fixes the data seed to 2026 and saves batches for
checking actual input equality; a fixed seed alone does not prove equality.
The launcher accepts `OPENMOPD_NVTX_PATH` when the Python `nvtx` package is in
an isolated directory. Use unprofiled runs for performance comparisons.

For strict same-input comparisons, `experiments/run_teacher_prefetch_paired.py
--output <new-dir> --source <saved-post-advantage-dir>` adds a scoring-only replay
at warm steps 2 and 3. It scores the same saved production batch in each mode,
records hashes of all eight input tensors and RPC wall times, discards the
replay outputs, and continues the normal live training batch. Replay follows
the live Math, Code, and IF scoring cycle so live Math consumes the copies
submitted during Student logprob. The launcher then collects
and analyzes separate four-rank Nsight traces in both modes. The normal scoring,
reward, backward, optimizer and weight-publication paths are not replaced.
Add `--with-student` to include Student logprob before the three Teacher calls
in each fixed-input replay. This exercises the new Math H2D trigger. The
report then measures the live and replay CUDA windows separately.
This extra scoring uses GPU memory and may not fit if the live run has little
headroom; an OOM in this measurement is not a production training pass.
`experiments/summarize_teacher_prefetch_paired.py <new-dir>` compares the
unprofiled timings and the actual GPU intervals after checking the input hashes.
Each run waits for four idle GPUs before launch. If another GPU process appears
after launch, the default is to continue and record its PID and sampled times;
performance measured during contention must be interpreted accordingly. Set
`OPENMOPD_EXTERNAL_GPU_POLICY=interrupt` only to opt into interrupting this
experiment on contention; it never terminates the other process.
