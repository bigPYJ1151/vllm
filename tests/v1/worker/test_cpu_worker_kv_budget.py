# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The CPU worker's automatic KV cache sizing must report the right cause.

A worker whose own footprint exceeds its reservation and a node that is short
of free memory need opposite remedies, so they get separate errors. Without a
reservation (`--gpu-memory-utilization` unset), the KV cache takes the node
memory left after warmup, less a margin for activations.
"""

import os
from types import SimpleNamespace

import pytest

from vllm.platforms import current_platform
from vllm.utils.cpu_resource_utils import MemoryNodeInfo, get_rss_and_peak

# Importing the CPU worker patches torch and the GPU buffer utilities for the
# whole process (vllm/v1/worker/cpu/shm.py), so the import is deferred into
# the tests and they run only on the CPU platform.
pytestmark = pytest.mark.skipif(
    not current_platform.is_cpu(), reason="CPU worker test; needs the CPU platform"
)

GiB = 1 << 30


def _worker(
    monkeypatch,
    *,
    reserved=None,
    rss=0,
    total=8 * GiB,
    available=4 * GiB,
    rss_samples=None,
    local_world_size=1,
    explicit=None,
    restricted=False,
):
    """rss_samples: (rss, peak) before and after warmup; None means warmup is
    skipped, and an empty list means the peak cannot be measured."""
    import vllm.v1.worker.cpu_worker as cpu_worker_mod
    from vllm.v1.worker.cpu_worker import CPUWorker

    worker = CPUWorker.__new__(CPUWorker)
    worker.requested_cpu_memory = reserved
    worker.cache_config = SimpleNamespace(kv_cache_memory_bytes=explicit)
    worker.parallel_config = SimpleNamespace(
        local_world_size=local_world_size, data_parallel_size_local=1
    )
    worker.model_runner = SimpleNamespace(warming_up_model=lambda: None)
    monkeypatch.setattr(
        CPUWorker, "_should_warm_up_model", lambda self: rss_samples is not None
    )
    samples = iter(rss_samples or [])
    monkeypatch.setattr(cpu_worker_mod, "reset_peak_rss", lambda: bool(rss_samples))
    monkeypatch.setattr(cpu_worker_mod, "get_rss_and_peak", lambda: next(samples))
    monkeypatch.setattr(
        cpu_worker_mod,
        "get_allowed_cpu_list",
        lambda: [SimpleNamespace(numa_node=0)],
    )
    # The cgroup share only applies under a container memory limit.
    monkeypatch.setattr(
        cpu_worker_mod,
        "get_memory_node_info",
        lambda node, cgroup_share=1: MemoryNodeInfo(
            total_memory=total,
            available_memory=available // cgroup_share if restricted else available,
        ),
    )
    process = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=rss))
    monkeypatch.setattr(cpu_worker_mod.psutil, "Process", lambda pid: process)
    return worker


def _margin(working_set):
    from vllm.v1.worker.extensible_kv_cache import (
        KV_CACHE_MARGIN_FLOOR_BYTES,
        KV_CACHE_MARGIN_FRACTION,
    )

    return max(KV_CACHE_MARGIN_FLOOR_BYTES, int(working_set * KV_CACHE_MARGIN_FRACTION))


def _kv(available, working_set, released=0):
    # Less the margin and released pages, then the KV cache's page tables.
    return (available - _margin(working_set) - released) * 512 // 513


def test_footprint_above_reservation_asks_for_a_larger_reservation(monkeypatch):
    # 0.76 GiB already in use against a 0.16 GiB reservation (2% of 8 GiB).
    worker = _worker(monkeypatch, reserved=int(0.16 * GiB), rss=int(0.76 * GiB))
    with pytest.raises(ValueError) as exc:
        worker.determine_available_memory()
    msg = str(exc.value)
    assert "increase `--gpu-memory-utilization` to more than 0.10" in msg
    assert "--kv-cache-memory-bytes" in msg
    # Neither the misleading remedy nor a negative KV size.
    assert "other processes" not in msg
    assert "-0." not in msg


def test_short_node_memory_still_asks_to_free_memory(monkeypatch):
    worker = _worker(monkeypatch, reserved=6 * GiB, rss=1 * GiB, available=2 * GiB)
    with pytest.raises(ValueError, match="Reduce CPU memory used by other processes"):
        worker.determine_available_memory()


def test_budget_that_fits_sizes_the_kv_cache(monkeypatch):
    worker = _worker(monkeypatch, reserved=3 * GiB, rss=1 * GiB, available=8 * GiB)
    assert worker.determine_available_memory() == 2 * GiB


def test_resident_warmup_buffers_still_scale_the_margin(monkeypatch):
    # With TCMALLOC_RELEASE_RATE=0 warmup's 4 GiB stays resident: nothing was
    # released, but the margin still follows the working set.
    worker = _worker(
        monkeypatch,
        available=32 * GiB,
        rss_samples=[(2 * GiB, 2 * GiB), (6 * GiB, 6 * GiB)],
    )
    assert worker.determine_available_memory() == _kv(32 * GiB, 4 * GiB)


def test_pages_released_by_warmup_are_kept_free(monkeypatch):
    worker = _worker(
        monkeypatch,
        available=32 * GiB,
        rss_samples=[(2 * GiB, 2 * GiB), (3 * GiB, 6 * GiB)],
    )
    expected = _kv(32 * GiB, 4 * GiB, released=3 * GiB)
    assert worker.determine_available_memory() == expected


@pytest.mark.parametrize("rss_samples", [None, []], ids=["no-warmup", "no-peak"])
def test_unmeasured_warmup_keeps_only_the_margin_floor(monkeypatch, rss_samples):
    worker = _worker(monkeypatch, available=32 * GiB, rss_samples=rss_samples)
    assert worker.determine_available_memory() == _kv(32 * GiB, 0)


def test_node_without_room_asks_for_an_explicit_size(monkeypatch):
    worker = _worker(monkeypatch, available=_margin(0), rss_samples=None)
    with pytest.raises(ValueError) as exc:
        worker.determine_available_memory()
    msg = str(exc.value)
    assert "--kv-cache-memory-bytes" in msg
    assert "gpu-memory-utilization" not in msg


def test_get_rss_and_peak_parses_proc_status(tmp_path):
    status = tmp_path / "status"
    status.write_text("Name:\tpython\nVmHWM:\t  2048 kB\nVmRSS:\t  1024 kB\n")
    assert get_rss_and_peak(str(status)) == (1024 * 1024, 2048 * 1024)
    status.write_text("Name:\tpython\n")
    assert get_rss_and_peak(str(status)) is None


@pytest.mark.parametrize("utilization", [0.5, None])
def test_gpu_memory_utilization_is_deprecated_on_cpu(caplog_vllm, utilization):
    from vllm.config import CacheConfig, VllmConfig
    from vllm.logger import _print_warning_once

    _print_warning_once.cache_clear()
    VllmConfig(cache_config=CacheConfig(gpu_memory_utilization=utilization))
    deprecated = "--gpu-memory-utilization is deprecated" in caplog_vllm.text
    assert deprecated == (utilization is not None)


def test_tcmalloc_release_rate_defaults_to_zero(monkeypatch):
    from vllm.config import VllmConfig

    monkeypatch.delenv("TCMALLOC_RELEASE_RATE", raising=False)
    VllmConfig()
    assert os.environ["TCMALLOC_RELEASE_RATE"] == "0"

    monkeypatch.setenv("TCMALLOC_RELEASE_RATE", "1")
    VllmConfig()
    assert os.environ["TCMALLOC_RELEASE_RATE"] == "1"


def test_workers_sharing_a_cgroup_split_its_headroom(monkeypatch):
    # Every TP rank allocates the smallest rank's KV cache, so each may only
    # take its share of a cgroup limit they all live under.
    worker = _worker(
        monkeypatch,
        available=32 * GiB,
        rss_samples=None,
        local_world_size=2,
        restricted=True,
    )
    assert worker.determine_available_memory() == _kv(16 * GiB, 0)


def test_workers_without_a_cgroup_limit_keep_their_whole_node(monkeypatch):
    # Without a container memory limit, each rank sizes from its own node.
    worker = _worker(
        monkeypatch, available=32 * GiB, rss_samples=None, local_world_size=2
    )
    assert worker.determine_available_memory() == _kv(32 * GiB, 0)


def test_dp_engines_reconfigured_as_dp1_still_split_the_cgroup(monkeypatch):
    # Non-MoE DP engines see DP=1 in their config; the platform records the
    # instance's local worker count for them before they are started.
    monkeypatch.setenv("VLLM_CPU_LOCAL_WORKERS", "2")
    worker = _worker(monkeypatch, available=32 * GiB, rss_samples=None, restricted=True)
    assert worker.determine_available_memory() == _kv(16 * GiB, 0)


def test_reservation_beyond_node_memory_is_clamped_with_a_warning(
    monkeypatch, caplog_vllm
):
    # A 5 GiB reservation-based size on a node with only 6 GiB available
    # shrinks to what fits beside the activation margin.
    worker = _worker(monkeypatch, reserved=6 * GiB, rss=1 * GiB, available=6 * GiB)
    assert worker.determine_available_memory() == _kv(6 * GiB, 0)
    assert "Reducing the KV cache on node 0" in caplog_vllm.text


def test_reservation_is_clamped_to_the_workers_share_of_a_cgroup(monkeypatch):
    # TP ranks under one cgroup limit must not each claim all of its headroom.
    worker = _worker(
        monkeypatch,
        reserved=20 * GiB,
        rss=1 * GiB,
        available=16 * GiB,
        local_world_size=2,
        restricted=True,
    )
    assert worker.determine_available_memory() == _kv(8 * GiB, 0)


def test_explicit_size_beyond_node_memory_is_an_error(monkeypatch):
    worker = _worker(monkeypatch, available=4 * GiB, explicit=6 * GiB)
    with pytest.raises(ValueError, match="Decrease --kv-cache-memory-bytes"):
        worker.determine_available_memory()


def test_explicit_size_beyond_the_workers_cgroup_share_is_an_error(monkeypatch):
    # 6 GiB fits the cgroup's 8 GiB headroom, but not twice for two TP ranks.
    worker = _worker(
        monkeypatch,
        available=8 * GiB,
        explicit=6 * GiB,
        local_world_size=2,
        restricted=True,
    )
    with pytest.raises(ValueError, match="Decrease --kv-cache-memory-bytes"):
        worker.determine_available_memory()


def test_explicit_size_that_fits_is_used_as_is(monkeypatch):
    worker = _worker(monkeypatch, available=4 * GiB, explicit=3 * GiB)
    assert worker.determine_available_memory() == 3 * GiB
