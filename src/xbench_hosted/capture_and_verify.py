"""Capture per-rank KV pool and PyTorch allocator samples."""

import functools
import json
import os
from pathlib import Path
import time


def install_pool_capture():
    from sglang.srt.managers.scheduler import Scheduler

    original = Scheduler.process_input_requests
    directory = Path(os.environ["XBENCH_SMOKE_CAPTURE"]) / "pools"

    @functools.wraps(original)
    def observed(scheduler, requests):
        result = original(scheduler, requests)
        now = time.monotonic()
        if now >= getattr(scheduler, "_xbench_next_pool_sample", 0):
            scheduler._xbench_next_pool_sample = now + 1
            capture_pool(directory)
        return result

    Scheduler.process_input_requests = observed


def capture_pool(directory):
    from kvcached.integration.sglang import interfaces
    from kvcached import observability
    from sglang.srt.distributed import get_tensor_model_parallel_rank
    import torch

    pid = os.getpid()
    record = dict(pid=pid, model=os.environ["XBENCH_SMOKE_MODEL"],
                  wall_time_ns=time.time_ns(), monotonic_seconds=time.perf_counter())
    try:
        device = torch.cuda.current_device()
        record.update(
            gpu_uuid=str(torch.cuda.get_device_properties(device).uuid),
            tp_rank=get_tensor_model_parallel_rank(),
            runtime=interfaces.observability_snapshot_dict(),
            pools=interfaces.kv_cache_pool_snapshot_dicts(),
            operations=observability.get_registered_kv_cache_pool_operation_snapshot_dicts(integration="sglang"),
        )
    except Exception as error:
        record["error"] = str(error)
    try:
        record["torch_allocator"] = {
            "allocated_bytes": torch.cuda.memory_allocated(),
            "reserved_bytes": torch.cuda.memory_reserved(),
        }
    except Exception as error:
        record["torch_allocator_error"] = str(error)
    with (directory / f"{pid}.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
