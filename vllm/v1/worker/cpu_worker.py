# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Must be imported firstly
import vllm.v1.worker.cpu.shm  # noqa # isort: skip

import math
import os
import sys

import psutil
import torch

from vllm import envs
from vllm.config import CompilationMode, VllmConfig
from vllm.logger import init_logger
from vllm.platforms import CpuArchEnum, current_platform
from vllm.utils.cpu_resource_utils import (
    get_allowed_cpu_list,
    get_memory_node_info,
    get_rss_and_peak,
    get_worker_memory_nodes,
    reset_peak_rss,
)
from vllm.utils.mem_utils import format_gib
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.worker.cpu.model_runner import CPUModelRunner
from vllm.v1.worker.extensible_kv_cache import (
    KV_CACHE_MARGIN_FLOOR_BYTES,
    KV_CACHE_MARGIN_FRACTION,
)
from vllm.v1.worker.gpu_worker import Worker, init_worker_distributed_environment
from vllm.v1.worker.worker_base import CompilationTimes

logger = init_logger(__name__)


def _fit_kv_cache(available_memory: int, margin: int, released: int) -> int:
    """KV cache bytes that fit in available_memory with margin and released
    kept free; its page tables take another 8 bytes per 4 KiB page."""
    return (available_memory - margin - released) * 512 // 513


class CPUWorker(Worker):
    def __init__(
        self,
        vllm_config: VllmConfig,
        local_rank: int,
        rank: int,
        distributed_init_method: str,
        is_driver_worker: bool = False,
    ):
        # TODO: use numactl for process setup
        # TODO: optimize for `interleaved` policy
        # Bind memory node
        allowed_memory_nodes = get_worker_memory_nodes(
            vllm_config.parallel_config.assigned_physical_gpu_ids
        )
        allowed_cpu_list = get_allowed_cpu_list()
        cpu_core = allowed_cpu_list[0]

        # TODO: some CI hosts are not correctly set, change to assertion
        # after fix
        if cpu_core.numa_node not in allowed_memory_nodes:
            logger.warning(
                "Node %s is not in available memory nodes %s.",
                cpu_core.numa_node,
                allowed_memory_nodes,
            )

        # On s390x, numa_node may be a synthetic book ID that doesn't
        # correspond to a real memory node. Fall back to first visible node.
        if cpu_core.numa_node in allowed_memory_nodes:
            memory_node = cpu_core.numa_node
        else:
            logger.warning(
                "CPU group key %s is not a valid memory node. "
                "Falling back to memory node %s.",
                cpu_core.numa_node,
                allowed_memory_nodes[0],
            )
            memory_node = allowed_memory_nodes[0]

        torch.ops._C.init_cpu_memory_env([memory_node])

        # Deprecated: without it, the KV cache is sized from measured memory.
        memory_fraction = vllm_config.cache_config.gpu_memory_utilization
        self.requested_cpu_memory = None
        if memory_fraction is not None:
            memory_status = get_memory_node_info(memory_node)
            self.requested_cpu_memory = math.ceil(
                memory_status.total_memory * memory_fraction
            )

        super().__init__(
            vllm_config,
            local_rank,
            rank,
            distributed_init_method,
            is_driver_worker=is_driver_worker,
        )

        self.parallel_config.disable_custom_all_reduce = True

    def init_device(self):
        self.device = torch.device("cpu")

        # Check whether critical libraries are loaded
        def check_preloaded_libs(name: str) -> bool:
            ld_preload_list = os.environ.get("LD_PRELOAD", "")
            if name not in ld_preload_list:
                logger.warning(
                    "%s is not found in LD_PRELOAD. "
                    "For best performance, please follow the section "
                    "`set LD_PRELOAD` in "
                    "https://docs.vllm.ai/en/latest/getting_started/installation/cpu/ "
                    "to setup required pre-loaded libraries.",
                    name,
                )
                return False
            return True

        if sys.platform.startswith("linux"):
            check_preloaded_libs("libtcmalloc")
            if current_platform.get_cpu_architecture() == CpuArchEnum.X86:
                iomp_loaded = check_preloaded_libs("libiomp")
                if not iomp_loaded and self.vllm_config.speculative_config is not None:
                    logger.warning(
                        "Speculative decoding on CPU without Intel OpenMP in "
                        "LD_PRELOAD will cause significant performance loss. "
                        "Please follow the section `set LD_PRELOAD` in "
                        "https://docs.vllm.ai/en/latest/getting_started/"
                        "installation/cpu/ "
                        "to setup libiomp5.",
                    )

        def skip_set_num_threads(x: int):
            logger.warning(
                "CPU backend doesn't allow to use "
                "`torch.set_num_threads` after the thread binding, skip it."
            )

        torch.set_num_threads = skip_set_num_threads

        init_method = self.distributed_init_method
        os.environ["VLLM_DIST_IDENT"] = (
            os.path.basename(init_method.removeprefix("file://"))
            if init_method.startswith("file://")
            else init_method.split(":")[-1]
        )
        # Initialize the distributed environment.
        init_worker_distributed_environment(
            self.vllm_config,
            self.rank,
            self.distributed_init_method,
            self.local_rank,
            current_platform.dist_backend,
        )

        # Set random seed.
        set_random_seed(self.model_config.seed)

        # Construct the model runner
        if current_platform.uses_standalone_cpu_model_runner():
            from vllm.v1.worker.cpu.standalone_model_runner import (
                StandaloneCPUModelRunner,
            )

            self.model_runner: CPUModelRunner = StandaloneCPUModelRunner(  # type: ignore
                self.vllm_config, self.device
            )
        else:
            self.model_runner = CPUModelRunner(self.vllm_config, self.device)

    def sleep(self, level: int = 1) -> None:
        logger.warning("sleep mode is not supported on CPU, ignore it.")
        pass

    def wake_up(self, tags: list[str] | None = None) -> None:
        logger.warning("sleep mode is not supported on CPU, ignore it.")
        pass

    def discard(self, tags: tuple[str, ...]) -> None:
        raise RuntimeError("Selective discard is not supported on CPU.")

    def _should_warm_up_model(self) -> bool:
        # VLLM_CPU_CI_ENV always skips warmup to save CI time.
        if envs.VLLM_CPU_CI_ENV:
            return False
        # With eager (CompilationMode.NONE) execution and an explicit KV
        # cache size, warmup serves no purpose: there's no compiled graph to
        # prewarm, and the auto KV-cache-size calc below -- which relies on
        # a warmup forward pass having already bumped RSS to a realistic
        # steady-state value -- is bypassed whenever the size is explicit.
        return not (
            self.compilation_config.mode == CompilationMode.NONE
            and self.cache_config.kv_cache_memory_bytes is not None
        )

    def determine_available_memory(self) -> int:
        rss_before_warmup = None
        if self._should_warm_up_model():
            if reset_peak_rss() and (usage := get_rss_and_peak()) is not None:
                rss_before_warmup = usage[0]
            self.model_runner.warming_up_model()

        allowed_cpu_list = get_allowed_cpu_list()
        numa_node = allowed_cpu_list[0].numa_node

        # All of this instance's workers on the host share a cgroup limit, so
        # this worker may only use its part of it.
        local_workers = int(os.environ.get("VLLM_CPU_LOCAL_WORKERS", 0)) or (
            self.parallel_config.local_world_size
            * max(self.parallel_config.data_parallel_size_local, 1)
        )
        memory_status = get_memory_node_info(numa_node, cgroup_share=local_workers)
        available_memory = memory_status.available_memory
        total_memory = memory_status.total_memory
        explicit_kv_cache_size = self.cache_config.kv_cache_memory_bytes

        if explicit_kv_cache_size is not None:
            if explicit_kv_cache_size > available_memory:
                raise ValueError(
                    f"Available memory on node {numa_node} "
                    f"({format_gib(available_memory)}/"
                    f"{format_gib(total_memory)} GiB) on kv cache"
                    f" allocation is less than requested memory for kv "
                    f"({format_gib(explicit_kv_cache_size)} GiB). "
                    "Decrease --kv-cache-memory-bytes, VLLM_CPU_KVCACHE_SPACE, "
                    "or reduce CPU memory used by other processes."
                )
            logger.info(
                "Explicitly set (%s/%s) GiB for KV cache on node %d.",
                format_gib(explicit_kv_cache_size),
                format_gib(total_memory),
                numa_node,
            )
            return explicit_kv_cache_size

        margin, released, working_set = self._activation_headroom(rss_before_warmup)
        consumed_memory = psutil.Process(os.getpid()).memory_info().rss
        if self.requested_cpu_memory is None:
            kv_cache_size = _fit_kv_cache(available_memory, margin, released)
            msg = (
                f"Auto set ({format_gib(kv_cache_size)}/"
                f"{format_gib(total_memory)}) GiB for KV cache on node "
                f"{numa_node}: {format_gib(available_memory)} GiB "
                f"available after warmup, keeping {format_gib(margin)} GiB margin "
                f"(warmup working set {format_gib(working_set)} GiB) and "
                f"{format_gib(released)} GiB released by warmup free. "
                f"{format_gib(consumed_memory)} GiB memory was consumed by non-kv "
                "usages."
            )
        else:
            kv_cache_size = int(self.requested_cpu_memory - consumed_memory)
            if kv_cache_size <= 0:
                # The worker's own footprint already fills its reservation, so
                # freeing memory elsewhere cannot help: only a larger
                # reservation or an explicit KV cache size can.
                in_use = math.ceil(consumed_memory / total_memory * 100)
                raise ValueError(
                    f"The worker already uses {format_gib(consumed_memory)} GiB "
                    "(model weights and runtime), more than the "
                    f"{format_gib(self.requested_cpu_memory)} GiB of CPU memory "
                    f"reserved for it on node {numa_node}, leaving none "
                    "for the KV cache. On the CPU backend, the "
                    "`--gpu-memory-utilization` flag controls the fraction of CPU "
                    "memory reserved (despite its name). To resolve: increase "
                    f"`--gpu-memory-utilization` to more than {in_use / 100:.2f}, "
                    "or set the KV cache size explicitly with "
                    "`--kv-cache-memory-bytes` or VLLM_CPU_KVCACHE_SPACE."
                )
            msg = (
                f"Auto set ({format_gib(kv_cache_size)}/"
                f"{format_gib(total_memory)}) GiB for KV cache "
                f"on node {numa_node}, with "
                f"{format_gib(self.requested_cpu_memory)} GiB requested memory"
                f" for the worker. {format_gib(consumed_memory)} GiB"
                f" memory was consumed by non-kv usages."
            )

        # Whatever the sizing expected, the KV cache must fit in what the node
        # (or this worker's part of a cgroup limit) can actually hold now, with
        # room left for activations.
        fitting_size = _fit_kv_cache(available_memory, margin, released)
        if 0 < fitting_size < kv_cache_size:
            logger.warning(
                "Reducing the KV cache on node %d from %s GiB to %s GiB: only "
                "%s GiB is available there, of which %s GiB is kept free for "
                "activations. Reduce CPU memory used by other processes for a "
                "larger KV cache.",
                numa_node,
                format_gib(kv_cache_size),
                format_gib(fitting_size),
                format_gib(available_memory),
                format_gib(margin + released),
            )
        kv_cache_size = min(kv_cache_size, fitting_size)
        if kv_cache_size <= 0:
            raise ValueError(
                f"Available memory on node {numa_node} "
                f"({format_gib(available_memory)}/{format_gib(total_memory)} GiB, "
                "or this worker's share of a cgroup limit) after loading the "
                "model leaves none for the KV cache once "
                f"{format_gib(margin + released)} GiB is kept free for "
                "activations. Reduce CPU memory used by other processes, "
                "lower `--max-num-batched-tokens`, or set the KV cache size "
                "explicitly with `--kv-cache-memory-bytes`."
            )

        logger.info(msg)

        return kv_cache_size

    @staticmethod
    def _activation_headroom(rss_before_warmup: int | None) -> tuple[int, int, int]:
        """Return the (margin, released, working set) to keep free beside the
        KV cache, in bytes: a margin scaled by the warmup's working set, and
        what warmup handed back to the OS, which the next prefill faults in
        again. Without a measured warmup, only the margin floor is kept."""
        working_set = released = 0
        if rss_before_warmup is not None and (usage := get_rss_and_peak()):
            rss, peak = usage
            working_set = max(peak - rss_before_warmup, 0)
            released = max(peak - rss, 0)
        margin = max(
            KV_CACHE_MARGIN_FLOOR_BYTES, int(working_set * KV_CACHE_MARGIN_FRACTION)
        )
        return margin, released, working_set

    def compile_or_warm_up_model(self) -> CompilationTimes:
        # Note: the model has been compiled in determine_available_memory(),
        # Only compile here for models without kv cache
        if len(self.model_runner.kv_caches) == 0 and self._should_warm_up_model():
            self.model_runner.warming_up_model()
        # profile_run skips the scheduler-driven kernels, so without this
        # their Triton JIT lands in the first request's TTFT.
        if self.vllm_config.kernel_config.enable_jit_warmup:
            if current_platform.uses_standalone_cpu_model_runner():
                from vllm.v1.worker.cpu.warmup import warmup_kernels
            else:
                from vllm.v1.worker.gpu.warmup import warmup_kernels

            # CPU does not run kernel_warmup(), whose GPU-specific autotuning
            # does not apply, so the registry is driven directly.
            self.model_runner.jit_warmup_registry.warmup()  # type: ignore[attr-defined]
            warmup_kernels(
                self.model_runner,
                self.execute_model,
                self.sample_tokens,
            )
        # Reset the seed to ensure that the random state is not affected by
        # the model initialization and profiling.
        set_random_seed(
            self.model_config.seed, self.parallel_config.data_parallel_index
        )
        return CompilationTimes(
            language_model=self.compilation_config.compilation_time,
            encoder=self.compilation_config.encoder_compilation_time,
        )
