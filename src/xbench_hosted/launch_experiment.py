#!/usr/bin/env python3
"""Supervise one hosted five-GPU experiment attempt."""

import argparse
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import signal
import subprocess
from threading import Event, Thread
import time
import uuid
from urllib.request import ProxyHandler, Request, build_opener

from launch_sglang import check_internal_ports, service_command


def write_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def mps_command(environment, command):
    return subprocess.run(
        ["nvidia-cuda-mps-control"], input=command + "\n", capture_output=True,
        text=True, env=environment, timeout=5,
    )


def mps_pids(environment, command):
    result = mps_command(environment, command)
    if result.returncode:
        raise RuntimeError(f"MPS {command}: {result.stderr.strip()}")
    return {int(line.split()[0]) for line in result.stdout.splitlines()
            if re.fullmatch(r"\d+", line.strip())}


def wait_for(predicate, processes, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if any(process.poll() is not None for process in processes):
            raise RuntimeError("a model process exited")
        result = predicate()
        if result:
            return result
        time.sleep(0.2)
    raise TimeoutError(f"timed out after {timeout} seconds")


def fetch(base, route, body=None, timeout=1.0):
    opener = build_opener(ProxyHandler({}))
    request = Request(base + route, headers={"Content-Type": "application/json"},
                      data=None if body is None else json.dumps(body).encode())
    with opener.open(request, timeout=timeout) as stream:
        return stream.read()


def sample_endpoint(capture, sample_id, model, url):
    label = model.split("/")[-1]
    record = {}
    for name, route, suffix in (("metrics", "/metrics", "prom"), ("loads", "/v1/loads", "json")):
        try:
            body = fetch(url, route)
            filename = f"{sample_id}-{label}.{name}.{suffix}"
            (capture / filename).write_bytes(body)
            record[name] = filename
        except (OSError, ValueError) as error:
            record[f"{name}_error"] = str(error)
    return model, record


def sample_until_stopped(capture, devices, endpoints, stopped):
    with ThreadPoolExecutor(max_workers=4) as executor, (capture / "samples.jsonl").open("a") as output:
        while not stopped.is_set():
            start = time.monotonic()
            sample_id = time.time_ns()
            pending = [executor.submit(sample_endpoint, capture, sample_id, model, url)
                       for model, url in endpoints.items()]
            record = {"wall_time_ns": sample_id, "monotonic_seconds": start}
            try:
                record["gpu"] = gpu_query(devices)
            except (OSError, subprocess.SubprocessError) as error:
                record["gpu_error"] = str(error)
            try:
                record["gpu_process_memory"] = gpu_process_memory(devices)
            except (OSError, subprocess.SubprocessError) as error:
                record["gpu_process_memory_error"] = str(error)
            record["services"] = dict(task.result() for task in pending)
            output.write(json.dumps(record) + "\n")
            output.flush()
            stopped.wait(max(0.0, start + 1 - time.monotonic()))


def gpu_query(devices):
    return subprocess.check_output(
        ["nvidia-smi", "-i", ",".join(devices),
         "--query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu,utilization.memory,clocks.sm,power.draw,memory.reserved",
         "--format=csv,noheader,nounits"], text=True, timeout=3,
    )


def gpu_process_memory(devices):
    return subprocess.check_output(
        ["nvidia-smi", "-i", ",".join(devices),
         "--query-compute-apps=gpu_uuid,pid,used_gpu_memory", "--format=csv,noheader,nounits"],
        text=True, timeout=3,
    )


def rank_records(capture, commands):
    records = {}
    expected = {
        (command["argv"][command["argv"].index("--served-model-name") + 1], rank, gpu)
        for command in commands
        for rank, gpu in enumerate(command["environment"]["CUDA_VISIBLE_DEVICES"].split(","))
    }
    for file in (capture / "pools").glob("*.jsonl"):
        try:
            with file.open() as stream:
                for line in stream:
                    row = json.loads(line)
                    if row.get("pools") and row.get("operations"):
                        break
                else:
                    continue
        except (OSError, StopIteration, ValueError):
            continue
        key = (row["model"], row.get("tp_rank"), "GPU-" + row.get("gpu_uuid", "").removeprefix("GPU-"))
        if row.get("pools") and row.get("operations"):
            records[key] = row["pid"]
    return records if records.keys() == expected else None


def archive_server_info(endpoints, launch, commands):
    loads = {}
    gc_frozen = []
    for command in commands:
        argv = command["argv"]
        model = argv[argv.index("--served-model-name") + 1]
        url = endpoints[model]
        fetch(url, "/freeze_gc", body={}, timeout=15.0)
        gc_frozen.append(model)
        info = json.loads(fetch(url, "/server_info", timeout=10.0))
        for field in ("max_req_input_len", "max_total_num_tokens", "page_size"):
            if not isinstance(info.get(field), int):
                raise ValueError(f"{model}: missing /server_info field {field}")
        name = model.split("/")[-1]
        write_json(launch / f"{name}.server-info.json", info)
        loads[model] = json.loads(fetch(url, "/v1/loads", timeout=10.0))
        replicas = argv[argv.index("--dp") + 1]
        rows = loads[model].get("loads", []) if isinstance(loads[model], dict) else loads[model]
        if int(replicas) > 1 and {row.get("dp_rank") for row in rows} != set(range(int(replicas))):
            raise ValueError(f"{model}: expected {replicas} identifiable DP queues")
    write_json(launch / "initial-loads.json", loads)
    write_json(launch / "gc-freeze.json", gc_frozen)


def select_ports(commands, launch):
    checks = []
    for offset in (0, 100, 200, 300, 400):
        candidate = deepcopy(commands)
        for record in candidate:
            argv = record["argv"]
            index = argv.index("--nccl-port") + 1
            argv[index] = str(int(argv[index]) + offset)
            if "--dist-init-addr" in argv:
                index = argv.index("--dist-init-addr") + 1
                host, port = argv[index].rsplit(":", 1)
                argv[index] = f"{host}:{int(port) + offset}"
        try:
            check_internal_ports(candidate)
        except SystemExit as error:
            checks.append({"offset": offset, "error": str(error)})
        else:
            checks.append({"offset": offset, "loopback_verified": True})
            write_json(launch / "internal-ports.json", checks)
            return candidate
    write_json(launch / "internal-ports.json", checks)
    raise RuntimeError("no internal port range passed loopback verification")


def run(settings, bindings):
    devices = os.environ["THINKING_GPU_ORDER"].split(",")
    leased = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(devices) != 5 or len(set(devices)) != 5 or set(devices) != set(leased):
        raise ValueError(f"expected the configured five-GPU lease, got {leased}")
    endpoints = dict(binding.split("@", 1) for binding in bindings)
    models = settings["models"]
    launch = Path("launch").resolve()
    capture = Path("capture").resolve()
    capture.mkdir()
    (capture / "pools").mkdir()
    stopped = Event()
    sampler = Thread(target=sample_until_stopped, args=(capture, devices, endpoints, stopped), daemon=True)
    tag = uuid.uuid4().hex[:16]
    pipe = Path(f"/tmp/kvcached-mps-{os.getuid()}-{tag}")
    pipe.mkdir(mode=0o700)
    mps_log = launch / "mps"
    mps_log.mkdir()
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith("CUDA_MPS_")}
    environment.update(
        CUDA_VISIBLE_DEVICES=",".join(devices), CUDA_MPS_PIPE_DIRECTORY=str(pipe),
        CUDA_MPS_LOG_DIRECTORY=str(mps_log),
    )
    os.environ["CUDA_VISIBLE_DEVICES"] = environment["CUDA_VISIBLE_DEVICES"]
    commands = []
    for model in models:
        model_id = model["model_id"]
        record = service_command(model, f"{model_id}@{endpoints[model_id]}", capture=capture)
        record["environment"].update({
            "KVCACHED_IPC_NAME": f"thinking_{tag}_{model_id.split('/')[-1]}",
            "CUDA_MPS_PIPE_DIRECTORY": str(pipe), "CUDA_MPS_LOG_DIRECTORY": str(mps_log),
            **settings["kvcached"],
        })
        commands.append(record)
    write_json(launch / "domain.json", {"devices": devices, "mps": settings["mps"],
                                      "pipe": str(pipe), "mps_log": str(mps_log)})
    (launch / "before-gpu.csv").write_text(gpu_query(devices))
    commands = select_ports(commands, launch)
    write_json(launch / "commands.json", {"commands": commands})
    processes = []
    daemon_started = False
    try:
        sampler.start()
        if settings["mps"]:
            daemon_started = True
            subprocess.run(["nvidia-cuda-mps-control", "-d"], env=environment, check=True, timeout=10)
            start = mps_command(environment, f"start_server -uid {os.getuid()}")
            (mps_log / "start-command.log").write_text(start.stdout + start.stderr)
            if start.returncode or "error" in start.stdout.lower():
                raise RuntimeError("MPS server start command failed")
            server_pids = wait_for(lambda: mps_pids(environment, "get_server_list"), processes, 20)
        else:
            server_pids = set()

        for model, command in zip(models, commands, strict=True):
            model_id = model["model_id"]
            processes.append(subprocess.Popen(command["argv"], env=environment | command["environment"]))

            def ready():
                try:
                    return bool(json.loads(fetch(endpoints[model_id], "/v1/models")).get("data"))
                except (OSError, ValueError):
                    return False

            wait_for(ready, processes, 1800)
        ranks = wait_for(lambda: rank_records(capture, commands), processes, 30)
        archive_server_info(endpoints, launch, commands)
        clients = set()
        if daemon_started:
            def attached():
                pids = set().union(*(mps_pids(environment, f"get_client_list {pid}") for pid in server_pids))
                return pids if set(ranks.values()) <= pids else None

            clients = wait_for(attached, processes, 20)
        elif (pipe / "control").exists():
            raise RuntimeError("MPS off attempt found a controller in its private directory")
        write_json(launch / "ready.json", {
            "mps": settings["mps"], "server_pids": sorted(server_pids), "client_pids": sorted(clients),
            "ranks": [{"model": model, "tp_rank": rank, "gpu_uuid": gpu, "pid": pid}
                      for (model, rank, gpu), pid in sorted(ranks.items())],
        })
        wait_for(lambda: False, processes, float("inf"))
    finally:
        stopped.set()
        for process in processes:
            if process.poll() is None:
                process.terminate()
        if daemon_started:
            result = mps_command(environment, "quit")
            (mps_log / "quit-command.log").write_text(result.stdout + result.stderr)
        if sampler.ident:
            sampler.join(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("requirements", "start"))
    parser.add_argument("--settings", required=True, type=Path)
    parser.add_argument("--model", action="append", default=[])
    args = parser.parse_args()
    settings = json.loads(args.settings.read_text())
    if args.action == "requirements":
        print(json.dumps({"device_count": 5, "listeners": [[model["model_id"]] for model in settings["models"]]}))
        return

    def terminate(*_):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGINT, terminate)
    run(settings, args.model)


if __name__ == "__main__":
    main()
