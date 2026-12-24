# DeepEP-SUPA

DeepEP-SUPA is a BR2XX-native adaptation of
[DeepEP](https://github.com/deepseek-ai/DeepEP), the
open-source communication library maintained by DeepSeek. It retains the upstream design —
high-throughput and low-latency expert-parallel (EP) all-to-all GPU kernels for MoE dispatch and
combine, including FP8 dispatch — and re-targets every communication kernel to Biren BR2XX GPUs:
the CUDA device sources are ported to the SUPA/MIRA toolchain (`csrc/kernels/*.su`), the NVSHMEM
backend is replaced by BRSHMEM, and the kernels carry BR2XX-specific performance work (TMA-based
bulk copies, `fence.dst`-based release paths, TLM-spill elimination, BLink-domain parameterization
for 2/4/8 GPUs per node). Host and Python APIs follow the upstream interface of the adapted
baseline (commit `b57e5e2`).

## News

- **BR2XX adaptation**
  - Same API and kernel set as the adapted upstream baseline: intranode (BLink domain) and
    internode (BLink + RDMA hybrid) high-throughput kernels, low-latency kernels with P2P and RDMA paths, and
    the layout/notify host-side kernels
  - Device code ported to the SUPA/MIRA toolchain
  - BRSHMEM replaces NVSHMEM as the symmetric-memory and RDMA (IBGDA) backend

## Quick start

### Requirements

- Linux
- Python 3.10 or later
- Biren BR2XX GPUs
- A BIRENSUPA SDK release that supports your BR2XX GPU, Linux distribution, and driver
  and includes `supa` and `brcc`. Check the software stack section of the
  [Biren Developer Community](https://developers.birentech.com/) for available releases.
- A `torch_supa` build compatible with the SDK and your PyTorch version. For example,
  `torch_supa-1.0.0.21200+br2xx-cp310-cp310-linux_x86_64.whl` targets PyTorch 2.12.0
  and CPython 3.10 on Linux x86-64.
- BLink (Biren Link, the BR2XX interconnect) for intranode communication
- RDMA network for internode communication

The SUPA toolchain builds the host C++ extension and device kernels together.
DeepEP-SUPA skips upstream bandwidth detection.

### Installation

Internode and low-latency modes require BRSHMEM. Ask your SDK provider for a compatible
BRSHMEM package if your installation lacks the headers or libraries listed below.

1. Activate the SDK environment as described in its installation guide. If `torch_supa`
   does not detect the toolchain root, set `BIREN_HOME` to that directory.

2. Replace the example path with the BRSHMEM root containing `include/` and `lib/`.

   ```bash
   export BRSHMEM_DIR=/path/to/brshmem
   ls -d "$BRSHMEM_DIR/include" "$BRSHMEM_DIR/lib/libbrshmem_device.a" \
         "$BRSHMEM_DIR"/lib/libbrshmem_host.so*
   ```

3. Install into the current Python environment or build a wheel.

   ```bash
   # Install into the current Python environment
   python setup.py install

   # Or build a wheel only
   python setup.py bdist_wheel
   ```

You can now import `deep_ep` in Python. See [build settings](#build-and-dependency-discovery)
for BRSHMEM requirements and optional optimizations.

### Development and tests

1. Build with the SDK environment and `BRSHMEM_DIR` set as above.

   ```bash
   python setup.py build
   ```

2. Run the test cases.

   ```bash
   python tests/test_intranode.py
   python tests/test_internode.py    # multi-node: launch on each node with a shared, MASTER_ADDR/MASTER_PORT, WORLD_SIZE = number of nodes
   python tests/test_low_latency.py
   ```

The test scripts require NumPy and spawn local GPU workers. You may modify the `init_dist`
function in [tests/utils.py](tests/utils.py) according to your own cluster settings.
Performance-oriented tests are opt-in via per-script flags (`--enable-tuning`, `--bench-mode`,
`--warm-up-repeat`, ...).

## Interfaces and examples

Only Python interfaces are intended for framework users; C++ interfaces are not open to
framework users by default.

### Buffer initialization

High-throughput (intranode/internode) and low-latency EP operations are managed through a single
`Buffer` object. Unlike the upstream V2 `EPBuffer`, the buffer is sized explicitly: pass the
intranode (BLink) and RDMA buffer byte counts derived from the `get_*_config` / size-hint helpers,
and set the number of compute units (CUs) with `Buffer.set_num_sms`. The API retains the upstream
SM (streaming multiprocessor) naming.

Create and reuse a buffer for each EP group. All ranks must agree on the buffer sizes. The example
below manages one EP group; finish outstanding operations before replacing its buffer.

```python
import torch
import torch.distributed as dist
from typing import List, Optional, Tuple, Union

from deep_ep import Buffer, EventOverlap

# Communication buffer (will allocate at runtime)
_buffer: Optional[Buffer] = None

# Set the number of CUs to use for communication kernels
# NOTES: this is a static variable
Buffer.set_num_sms(20)


def get_buffer(group: dist.ProcessGroup, hidden_bytes: int,
               num_ranks_per_node: Optional[int] = None) -> Buffer:
    global _buffer
    # NOTES: you may also replace `get_*_config` with your auto-tuned results from the tests
    num_nvl_bytes, num_rdma_bytes = 0, 0
    for config in (Buffer.get_dispatch_config(group.size()), Buffer.get_combine_config(group.size())):
        num_nvl_bytes = max(config.get_nvl_buffer_size_hint(hidden_bytes, group.size(), num_ranks_per_node), num_nvl_bytes)
        num_rdma_bytes = max(config.get_rdma_buffer_size_hint(hidden_bytes, group.size(), num_ranks_per_node), num_rdma_bytes)

    # Allocate a buffer if not existed or not enough buffer size
    if _buffer is None or _buffer.group != group or _buffer.num_nvl_bytes < num_nvl_bytes or _buffer.num_rdma_bytes < num_rdma_bytes:
        _buffer = Buffer(group, num_nvl_bytes, num_rdma_bytes, num_ranks_per_node=num_ranks_per_node)
    return _buffer
```

### Example use in model training or inference prefilling

The normal kernels can be used in model training or the inference prefilling phase (without the
backward part) as shown in the example below.

```python
import torch

from deep_ep import Buffer, EventOverlap


def dispatch_forward(x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
                     topk_idx: torch.Tensor, topk_weights: torch.Tensor,
                     num_experts: int,
                     previous_event: Optional[EventOverlap] = None) -> \
        Tuple[Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor], torch.Tensor, torch.Tensor, List, Tuple, EventOverlap]:
    # NOTES: an optional `previous_event` means an event captured that you want to make it a
    # dependency of the dispatch kernel; useful with communication-computation overlap.
    global _buffer

    # Calculate layout before actual dispatch
    num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert, is_token_in_rank, previous_event = \
        _buffer.get_dispatch_layout(topk_idx, num_experts,
                                     previous_event=previous_event, async_finish=True,
                                     allocate_on_comm_stream=previous_event is not None)
    # Do MoE dispatch
    # NOTES: the CPU will wait for the GPU's received-count signal, so this is not compatible
    # with graph capture unless you specify `num_worst_tokens` (intranode only)
    recv_x, recv_topk_idx, recv_topk_weights, num_recv_tokens_per_expert_list, handle, event = \
        _buffer.dispatch(x, topk_idx=topk_idx, topk_weights=topk_weights,
                         num_tokens_per_rank=num_tokens_per_rank,
                         num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
                         is_token_in_rank=is_token_in_rank,
                         num_tokens_per_expert=num_tokens_per_expert,
                         previous_event=previous_event, async_finish=True,
                         allocate_on_comm_stream=True)
    return recv_x, recv_topk_idx, recv_topk_weights, num_recv_tokens_per_expert_list, handle, event


def dispatch_backward(grad_recv_x: torch.Tensor, grad_recv_topk_weights: torch.Tensor,
                       handle: Tuple) -> Tuple[torch.Tensor, torch.Tensor, EventOverlap]:
    global _buffer

    # The backward process of MoE dispatch is actually a combine
    combined_grad_x, combined_grad_recv_topk_weights, _event = \
        _buffer.combine(grad_recv_x, handle, topk_weights=grad_recv_topk_weights, async_finish=True)

    return combined_grad_x, combined_grad_recv_topk_weights, _event


def combine_forward(x: torch.Tensor, handle: Tuple,
                    previous_event: Optional[EventOverlap] = None) -> Tuple[torch.Tensor, EventOverlap]:
    global _buffer

    # Do MoE combine; a bias tensor (e.g. shared-expert output or residual) may be supplied
    combined_x, _, event = _buffer.combine(x, handle, async_finish=True, previous_event=previous_event,
                                           allocate_on_comm_stream=previous_event is not None)
    return combined_x, event


def combine_backward(grad_combined_x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
                     handle: Tuple,
                     previous_event: Optional[EventOverlap] = None) -> \
        Tuple[Union[Tuple[torch.Tensor, torch.Tensor], torch.Tensor], EventOverlap]:
    global _buffer

    # The backward process of MoE combine is actually a dispatch
    grad_x, _, _, _, _, event = _buffer.dispatch(grad_combined_x, handle=handle, async_finish=True,
                                                 previous_event=previous_event,
                                                 allocate_on_comm_stream=previous_event is not None)
    return grad_x, event
```

For communication-computation overlap, launch communication first and wait on the returned event
at the point where the expert computation needs its results.

The forward `handle` returned by dispatch must be kept for the corresponding combine call.
Cached dispatch replays the saved expanded layout without another receive-count CPU
synchronization.

### Example use in inference decoding

The low-latency kernels can be used in the inference decoding phase as shown in the example below.

```python
import torch
import torch.distributed as dist
from typing import Tuple, Optional

from deep_ep import Buffer

# Communication buffer (will allocate at runtime)
# NOTES: there is no CU count setting for the low-latency kernels
_buffer: Optional[Buffer] = None


# You may call this function at the framework initialization
def get_buffer(group: dist.ProcessGroup, num_max_dispatch_tokens_per_rank: int, hidden: int, num_experts: int) -> Buffer:
    # NOTES: the low-latency mode will consume much more space than the normal mode
    # So we recommend that `num_max_dispatch_tokens_per_rank` (the actual batch size in the decoding engine) should be less than 256
    global _buffer
    num_rdma_bytes = Buffer.get_low_latency_rdma_size_hint(num_max_dispatch_tokens_per_rank, hidden, group.size(), num_experts)

    # Allocate a buffer if not existed or not enough buffer size
    if _buffer is None or _buffer.group != group or not _buffer.low_latency_mode or _buffer.num_rdma_bytes < num_rdma_bytes:
        # NOTES: for the best performance, the QP number **must** be equal to the number of the local experts
        assert num_experts % group.size() == 0
        _buffer = Buffer(group, 0, num_rdma_bytes, low_latency_mode=True, num_qps_per_rank=num_experts // group.size())
    return _buffer


def low_latency_dispatch(hidden_states: torch.Tensor, topk_idx: torch.Tensor,
                         num_max_dispatch_tokens_per_rank: int, num_experts: int):
    global _buffer

    # Do MoE dispatch, compatible with graph capture (but you may restore some buffer status once you replay)
    recv_hidden_states, recv_expert_count, handle, event, hook = \
        _buffer.low_latency_dispatch(hidden_states, topk_idx, num_max_dispatch_tokens_per_rank, num_experts,
                                     async_finish=False, return_recv_hook=True)

    # NOTES: the actual tensor will not be received until you call `hook()`,
    # it is useful for double-batch overlapping, but **without occupying any CUs**
    # If you don't want to overlap, please set `return_recv_hook=False`
    return recv_hidden_states, recv_expert_count, handle, event, hook


def low_latency_combine(hidden_states: torch.Tensor,
                        topk_idx: torch.Tensor, topk_weights: torch.Tensor, handle: Tuple):
    global _buffer

    # Do MoE combine, compatible with graph capture (but you may restore some buffer status once you replay)
    combined_hidden_states, event_overlap, hook = \
        _buffer.low_latency_combine(hidden_states, topk_idx, topk_weights, handle,
                                    async_finish=False, return_recv_hook=True)

    # NOTES: the same behavior as described in the dispatch kernel
    return combined_hidden_states, event_overlap, hook
```

The receive hook lets RDMA transfers proceed in the background while the GPU computes
on another microbatch.

### Environment variables

Set runtime variables before importing `deep_ep` and creating buffers. Apply build settings
before compiling the extension.

#### Runtime and networking

| Variable | Default | Effect |
| --- | --- | --- |
| `BRSHMEM_DISABLE_P2P` | Set by `deep_ep` | Whether to disable P2P (BLink) paths; `deep_ep` sets it according to the buffer configuration. |
| `BRSHMEM_IBGDA_NUM_RC_PER_PE` | Set by `deep_ep` | Number of IBGDA RC QPs per PE; `deep_ep` sets it to `num_qps_per_rank`. |
| `BRSHMEM_QP_DEPTH` | `1024` | QP depth. |
| `BRSHMEM_DISABLE_MNNVL` | Set by `deep_ep` | Disables multi-node BLink detection when `Buffer` sets it to `1` (the default with `allow_mnnvl=False`). |

#### Build and dependency discovery

Use environment variables for `setup.py` and `-DNAME=value` for CMake. A dash indicates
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

See the [kernel modifications](docs/biren-DeepEP-vs-upstream-modifications.md#21-intranode-dispatch--combine-csrckernelsintranodesu)
for details on the remote release counter.

#### Test

| Variable | Default | Effect |
| --- | --- | --- |
| `BENCH_WARM_UP_REPEAT` | `50` | Warm-up/repeat iteration count for the pytest-driven bench path. |

## Network configurations

DeepEP-SUPA is fully tested with InfiniBand networks. However, it is theoretically compatible with
RDMA over Converged Ethernet (RoCE) as well. DeepEP-SUPA uses the BRSHMEM IBGDA transport over the
same class of fabrics; the fabric-side considerations below apply unchanged.

### Traffic isolation

Traffic isolation is supported by InfiniBand through Virtual Lanes (VL). To prevent interference
between different types of traffic, we recommend segregating workloads across different virtual
lanes as follows:

- workloads using normal kernels
- workloads using low-latency kernels
- other workloads

### Adaptive routing

Adaptive routing is an advanced routing feature provided by InfiniBand switches that can evenly
distribute traffic across multiple paths. Even though adaptive routing introduces additional
latency, we still recommend enabling it under all network load conditions.

### Congestion control

For maximum-bandwidth workloads, we recommend disabling congestion control after validating the
fabric configuration. If congestion is unavoidable, place those workloads on lower-priority virtual
lanes.

### PCI atomic mode

If the hardware supports it, we recommend using the following command to set `PCI_ATOMIC_MODE`
on the NIC to improve RDMA atomic operation performance:

```bash
# Replace mlx5_0 with the target NIC
sudo mlxconfig -y -d mlx5_0 set PCI_ATOMIC_MODE=4
```

## Known limitations

- **`get_dispatch_layout` does not validate `topk_idx` values.** The kernel silently ignores any
  index outside the valid range `[0, num_experts)` (the same path used by the documented `-1`
  "no selection" sentinel). If a token's `topk_idx` contains out-of-range values (e.g. all
  entries `>= num_experts`), that token is not counted toward any expert/rank —
  `num_tokens_per_expert`, `num_tokens_per_rank`, and `is_token_in_rank` will be zero for it, and
  it will not be dispatched. This is left as a caller-side contract because validating a
  GPU-resident `topk_idx` tensor would require either a host sync (breaking the async pipeline)
  or an extra reduction kernel, both unacceptable on this latency-sensitive path. Callers must
  ensure every `topk_idx` entry is either `-1` or in `[0, num_experts)`.
- **Low-latency buffer sizing must stay below 4 GiB per allocation.** BRSHMEM asserts
  `size < BRSHMEMI_DMA_BUF_MAX_LENGTH` (4 GiB) on every symmetric-heap registration, and the
  low-latency buffer is registered as a single allocation. Very large
  `num_max_dispatch_tokens_per_rank` / `hidden` combinations hit this limit regardless of QP
  depth or CU count. Use `Buffer.get_low_latency_rdma_size_hint` to check before allocating.

## License

This code repository is released under the MIT License, except for codes that reference BRSHMEM
and the third-party components listed in the Third Party Open Source Software Notice.
