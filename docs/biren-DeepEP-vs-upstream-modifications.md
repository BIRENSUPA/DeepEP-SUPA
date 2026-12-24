# DeepEP-SUPA Modifications Relative to Upstream DeepSeek DeepEP

Baseline: upstream [DeepEP](https://github.com/deepseek-ai/DeepEP) commit `b57e5e2`
(2025-12-05).

This document covers changes to the test scripts in `tests/` and the dispatch and combine
kernels in `csrc/kernels/`. The kernel changes target memory throughput, synchronization
cost, and register pressure. Simple renames during the SUPA port are omitted.

## Terminology and upstream identifiers

- **TMA** — Tensor Memory Accelerator.
- **TLM** — Thread Local Memory, the per-thread spill area on BR2XX.
- **CU** — Compute Unit on BR2XX. Upstream code uses **SM** (Streaming Multiprocessor)
  in identifiers such as `num_sms`.
- **BLink** — Biren Link, the BR2XX intranode interconnect.
- **IBGDA** — InfiniBand GPUDirect Async.
- **UE8M0** — unsigned 8-bit exponent (E8M0) scale format.
- **LogFMT** — logarithmic format used for 10-bit compression in combine (LogFMT-10).
- **BF16** — bfloat16. **FP8** — 8-bit floating point.
- **NVL** — upstream shorthand for NVLink. Identifiers such as `kNumNVLPeers`,
  `NUM_MAX_NVL_PEERS`, and `num_nvl_bytes` retain this spelling for compatibility.
- **P2P** — peer-to-peer. **RDMA** — remote direct memory access.

---

## 1. Test Script Modifications

### 1.1 New arguments in `tests/test_intranode.py`

| Argument | Type / default | Purpose |
| --- | --- | --- |
| `--num-sms` | int, 24 | Configure the CU count (previously fixed at 24) |
| `--topk-route-mode` | int, 0 | Select the routing mode (only `0` is supported) |
| `--bench-mode` | str, `bench` | Select the tuning timer |
| `--enable-tuning` | flag | Tune BLink chunk sizes for dispatch and combine |
| `--chunk-size` | int, 8 | Set the BLink chunk size (previously fixed at 8) |
| `--test-fp8-tuning` | flag | Tune with FP8 (`x_e4m3`) instead of BF16 |
| `--warm-up-repeat` | int, 50 | Bench warm-up / measurement iterations (upstream fixed at 50) |
| `--perf-case-name` | str, `None` | Case label for perf-data dumps |
| `--dump-perf` | flag | Save tuning results to `$HOME/perf_data.json` |

With `--bench-mode bench`, the test times the whole call using SUPA events through the
`torch.cuda.Event` compatibility API. With `--bench-mode bench_kineto`, it reports separate
latencies for `cached_notify_dispatch`, `dispatch`, `cached_notify_combine`, and `combine`.

The tuning sweeps test fewer BLink chunk sizes and shift toward larger values.
Dispatch changes from `range(4, 33, 2)` to `range(30, 49, 2)`, and combine changes from
`range(1, 17)` to `range(10, 17)`. Both sweeps also benchmark the default configuration.

### 1.2 New arguments in `tests/test_internode.py`

| Argument | Type / default | Purpose |
| --- | --- | --- |
| `--enable-tuning` | flag | Enable `bench_kineto` tuning runs |
| `--warm-up-repeat` | int, 50 | Bench warm-up / measurement iterations |
| `--num-sms` | int, 24 | Configure the CU count (previously fixed at 24) |

Cooperative launches require `num_sms` to be no larger than the available CUs per GPU.

### 1.3 New arguments in `tests/test_low_latency.py`

| Argument | Type / default | Purpose |
| --- | --- | --- |
| `--warm-up-repeat` | int, 50 | Bench warm-up / measurement iterations |

The overlap test runs a general matrix multiplication (GEMM) on two 8192 × 8192 matrices
before invoking each receive hook.
For separate dispatch and combine profiling, the test sets both `barrier_comm_profiling`
and `suppress_kineto_output` to `False` in `bench_kineto`.

### 1.4 Supporting changes in `tests/utils.py`

- `bench()` warm-up/test counts are now overridable via `set_bench_iters()` — the mechanism
  behind `--warm-up-repeat` in spawned child processes.
- `bench_kineto` prefers namespaced kernel names such as `::dispatch` to avoid matching
  `notify_dispatch`. It falls back to the bare name when necessary.
- The UE8M0 decoder unpacks four `uint8` exponents from each `int32`, matching the kernel layout.

### 1.5 New environment variables

| Variable | Consumer | Purpose |
| --- | --- | --- |
| `BENCH_WARM_UP_REPEAT` | `tests/test_deep_ep.py` | Bench iteration count on the pytest path |

---

## 2. Dispatch / Combine Kernel Modifications

### 2.1 Intranode dispatch / combine (`csrc/kernels/intranode.su`)

- **`fence.dst` release path**. With `DEEPEP_DISPATCH_FENCE_DST` or `DEEPEP_COMBINE_FENCE_DST`
  enabled, the sender writes the tail to a rotating slot with a relaxed store, then calls
  `fence_remote`. This helper issues a GPU-scope release fence and a remote atomic increment.
  Each P2P path increments the same counter once. The receiver waits for the counter to reach
  the expected round and be a multiple of `DEEPEP_FENCE_DST_NUM_PORTS`. Local targets use a
  GPU-scope release store. With the corresponding option disabled, the sender uses
  `st_release_sys_global`.
- **head-mirror** (sender queue-space check, dispatch + combine): the sender's remote BLink
  load of the head index becomes a local read of a mirrored slot that the receiver writes
  remotely — one remote operation per round instead of two.
- **Bulk stores and 512 Byte alignment**. The sender and receiver use the warp-level burst
  store `st_bulk_na_global` in place of `st_na_global` at the `UNROLLED_WARP_COPY` call sites.
  The buffer data region starts on a 512 Byte boundary as required by the burst store.
- **TLM-spill elimination** (copy loops, pointer loads): the `UNROLLED_WARP_COPY` tail
  load/store is merged into a single loop with `{}` value initialization; generic pointer loads
  use explicit global-address-space casts and `__builtin_assume` so the compiler keeps values
  in registers instead of spilling to TLM.
- **Combine accumulation**. The `kHasBias0` and `kHasBias1` template parameters eliminate
  runtime `nullptr` checks and let both bias modes share the same code. The kernel computes
  per-rank load pointers before the reduction loop and keeps them in registers to avoid
  shared memory and TLM accesses inside the loop.
- **TMA copy adaptation**. The whole warp issues TMA instructions using a separate barrier
  per warp. Upstream selects one lane with `elect_one_sync()`. The combine output also
  uses a deeper, double-buffered TMA store pipeline.
- **2/4/8 GPUs per node**: the fixed 8-rank BLink domain is template-parameterized
  (2/4/8), with buffer sizing and layout derived from the actual `ranks_per_node`
  (Python: `Buffer(..., num_ranks_per_node=N)`).
- **`notify_dispatch` thread count** grows from the upstream fixed 128 to a warp
  multiple (≤ 768) when `num_experts_per_rank` exceeds 128, so trailing experts' counters are
  written.
- **Host validation and timeout checks**. The host uses `EP_HOST_ASSERT` to check the
  expert count per rank and the per-warp TMA buffer size before launch. The dispatch kernel
  retains a device-side assertion for the TMA copy. The dispatch and combine loops omit
  timeout checks and diagnostic `printf` calls to reduce TLM pressure and avoid false alarms
  on slow platforms.

### 2.2 Internode dispatch / combine (`csrc/kernels/internode.su`)

- **2/4/8 BLink-domain parameterization**: `kNumNVLPeers` is promoted from the hardcoded
  `NUM_MAX_NVL_PEERS` (= 8) to a template parameter; symmetric-buffer dimensions, warp
  partitioning, and shared-memory sizing all instantiate per topology — smaller resource
  footprint on nodes with two or four GPUs.
- **Topology-dependent forwarder warp count**: the combine forwarder warp count becomes a
  topology-dependent runtime value (previously fixed at 24), respecting the hardware limit on
  concurrent `mbarrier.wait` instructions per CU.
- **Message layout**: `topk_idx` is packed as `topk_idx_t` (8 Byte, `TOPK_IDX_BITS=64`) instead of
  upstream's 4 Byte `int`.
- **TLM-spill elimination**: runtime-incremented array indices (`topk_ranks[n++] = i`) in
  the RDMA sender are rewritten as compile-time slot enumeration, letting the compiler promote
  the arrays into registers; the same rewrite is applied to `combine_token`'s rank/slot arrays
  and the metadata copy loops.
- **TMA copies**. Each warp issues TMA instructions collectively and uses its own barrier
  for BLink forwarding, RDMA reception, BLink transmission, and combine reduction.
- **Channel polling and RDMA loads**. The kernel checks bounds when polling channel tails.
  The RDMA receiver loads the hidden vector and scales together in one aligned TMA transfer.
  It skips scale handling for BF16 (`num_scales == 0`).

### 2.3 Internode low-latency dispatch / combine (`csrc/kernels/internode_ll.su`)

- **512 Byte message alignment**: each dispatch message is padded to 512 Byte multiples (header +
  aligned payload), so every per-token destination address is naturally 512 Byte-aligned — the
  prerequisite for the bulk store burst; the combine per-token slot is aligned the same way.
- **Bulk store**: the store side of the copy loops is replaced by `st_bulk_na_global` warp-level
  burst stores (the load side is unchanged).
- **Register pressure**. The kernel reduces the copy loop’s unroll factor from 8 to 4
  and stores the expert-count histogram in shared memory to avoid TLM spills.
- **TMA in the dispatch Receive phase**. Each warp copies data from `rdma_recv_x` to
  `packed_recv_x` in chunks of up to 4096 Byte. Its staging buffer stays the same size as
  `hidden` changes. The Send phase retains bulk stores. In a two-rank benchmark with
  128 tokens and `hidden = 7168`, TMA reduced the lower of the two ranks’ mean dispatch
  times by 13.54% compared with the unrolled copy.
- **Combine send/receive TMA pipeline**: send and receive data paths run as multi-stage TMA
  pipelines with 512 Byte-aligned per-warp regions; mbarrier addresses rotate through registers
  instead of being re-read from shared memory.
- **`kAssumeP2P` specialization**. When all peers are P2P-reachable, the compiler omits
  the IBGDA RDMA fallback from the combine kernel to reduce code size and register use.
- **LogFMT encoding optimization**: scalar 4 Byte shared-memory reads are replaced by 16 Byte vector
  reads with in-register packing, shortening the packed-value live range and removing the
  spills caused by the scalar form.
- **Miscellaneous**. The kernel disables `printf` to reduce TLM pressure. Separate constants
  specify the public buffer alignment (`NUM_BUFFER_ALIGNMENT_BYTES`, 128 Byte) and the internal
  low-latency alignment (`NUM_LL_BUFFER_ALIGNMENT_BYTES`, 512 Byte).

---

## 3. Compile-Time Switch Overview (Build Side)

The Python build reads environment variables. CMake uses `-DNAME=value`. A dash indicates
that the build system has no corresponding option.

| Setting | `setup.py` default | CMake default | Effect |
| --- | --- | --- | --- |
| `BRSHMEM_DIR` | Required | Required if BRSHMEM is enabled | Points to the BRSHMEM root containing `include/` and `lib/`. |
| `DISABLE_BRSHMEM` | Automatic | `OFF` | Omits internode and low-latency kernels and BRSHMEM linkage. |
| `DISABLE_SM90_FEATURES` | `0` | `OFF` | Disables TMA features. Requires BRSHMEM to be disabled. The name is retained for upstream compatibility. |
| `DEEPEP_DISPATCH_FENCE_DST` | `0` | `ON` | Enables the intranode dispatch `fence.dst` release path. |
| `DEEPEP_COMBINE_FENCE_DST` | `0` | `ON` | Enables the intranode combine `fence.dst` release path. |
| `DEEPEP_FENCE_DST_NUM_PORTS` | `8` | `8` | Expected counter increment per remote release, one per P2P path. |
| `DEEPEP_ENABLE_LOG` | `0` | — | Builds runtime logging support. |
| `DEEPEP_ENABLE_COVERAGE` | `0` | — | Enables coverage instrumentation in the Python build. |
| `ENABLE_COVERAGE` | — | Off (unset) | Enables coverage instrumentation in CMake. |

`setup.py` exits if `BRSHMEM_DIR` is unset. If the specified path does not exist, it warns
and disables BRSHMEM automatically. CMake accepts `-DDISABLE_BRSHMEM=ON` for intranode-only builds.

`DISABLE_AGGRESSIVE_PTX_INSTRS` is a preprocessor macro in `csrc/kernels/utils.suh`.
It is undefined by default. Neither build script exposes it as a configuration option.
