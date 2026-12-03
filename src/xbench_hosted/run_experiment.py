#!/usr/bin/env python3
"""Run the formal hosted batch one attempt at a time."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import platform
from pathlib import Path
import re
import subprocess
import stat
import sys
import time
import tomllib

from launch_experiment import mps_command, write_json


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def gpu_processes(devices):
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True, timeout=5,
    )
    return {(gpu.strip(), int(pid)) for gpu, pid in csv.reader(output.splitlines()) if gpu.strip() in devices}


def mps_daemon_alive(pipe):
    pid_file = pipe / "nvidia-cuda-mps-control.pid"
    if not pid_file.exists():
        return False
    pid = int(pid_file.read_text().strip())
    if pid <= 1:
        raise ValueError(f"invalid MPS controller PID in {pid_file}")
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        return False
    return state != "Z"


def cleanup(attempt, devices):
    domain_files = list(attempt.glob("bench-runs/*/cases/*/repetition-*.attempt-*/launch/domain.json"))
    if len(domain_files) > 1:
        raise RuntimeError("expected only one launch domain per call")
    pipe = None
    environment = None
    if domain_files:
        domain = json.loads(domain_files[0].read_text())
        pipe = Path(domain["pipe"])
        if pipe.parent != Path("/tmp") or not re.fullmatch(
            rf"kvcached-mps-{os.getuid()}-[0-9a-f]{{16}}", pipe.name
        ) or (pipe.exists() and (pipe.is_symlink() or pipe.stat().st_uid != os.getuid())):
            raise ValueError(f"unexpected private MPS directory: {pipe}")
        if domain["mps"]:
            environment = os.environ | {"CUDA_MPS_PIPE_DIRECTORY": str(pipe),
                                        "CUDA_MPS_LOG_DIRECTORY": domain["mps_log"]}

    deadline = time.monotonic() + 20
    while True:
        daemon_alive = pipe is not None and mps_daemon_alive(pipe)
        if daemon_alive and environment:
            result = mps_command(environment, "quit")
            with (attempt / "mps-fallback.log").open("a") as stream:
                stream.write(result.stdout + result.stderr)
        remaining = gpu_processes(devices)
        if not daemon_alive and not remaining:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError(f"hosted resources remain: gpu_processes={sorted(remaining)}, mps_daemon={daemon_alive}")
        time.sleep(0.5)

    stale = []
    if pipe is not None and pipe.exists():
        for name, expected in (("control", stat.S_ISSOCK), ("control_privileged", stat.S_ISSOCK),
                               ("nvidia-cuda-mps-control.pid", stat.S_ISREG)):
            artifact = pipe / name
            try:
                info = artifact.lstat()
            except FileNotFoundError:
                continue
            if not expected(info.st_mode) or info.st_uid != os.getuid():
                raise ValueError(f"unexpected MPS control artifact: {artifact}")
            artifact.unlink()
            stale.append(name)
        if not any(pipe.iterdir()):
            pipe.rmdir()
    write_json(attempt / "cleanup.json", {
        "gpu_processes": [], "private_mps_controller": False, "stale_control_files_removed": stale,
    })


def verify_attempt(attempt, mps):
    runs = list(attempt.glob("bench-runs/*/cases/*/repetition-*.attempt-*"))
    if len(runs) != 1:
        raise ValueError("expected one xbench repetition")
    run = runs[0]
    ready = json.loads((run / "launch/ready.json").read_text())
    pids = {row["pid"] for row in ready["ranks"]}
    if len(pids) != 10 or ready["mps"] != mps or (mps and not pids <= set(ready["client_pids"])):
        raise ValueError("rank or MPS evidence does not match the case")
    warmup = list(read_rows(run / "warmup/requests.jsonl"))
    measured = list(read_rows(run / "requests.jsonl"))
    if len(warmup) != 6 or any(row["outcome"] != "success" for row in warmup) or not measured:
        raise ValueError("expected six successful warmup requests and measurement records")

    bodies = {row["rid"]: row for row in read_rows(run / "request-bodies.jsonl")}
    expected = {row["request_id"]: row for row in (*warmup, *measured)}
    if bodies.keys() != expected.keys():
        raise ValueError("request body evidence does not match request records")
    for row in (*warmup, *measured):
        body = bodies[row["request_id"]]
        if body["max_tokens"] != row["max_new_tokens"] or len(body["prompt"]) == 0:
            raise ValueError(f"{row['request_id']}: invalid body evidence")
    finished = {}
    with (run / "logs/server.log").open(encoding="utf-8") as stream:
        for line in stream:
            if '"event": "request.finished"' in line:
                start = line.find('{"timestamp"')
                if start >= 0:
                    event = json.JSONDecoder().raw_decode(line[start:])[0]
                    if event.get("rid") in expected:
                        rid = event["rid"]
                        if rid in finished:
                            raise ValueError(f"{rid}: multiple SGLang finish events")
                        finished[rid] = event
    for rid, row in expected.items():
        if row["outcome"] != "success":
            continue
        output = finished.get(rid, {}).get("out", {})
        if not isinstance(output.get("text"), str) or len(output.get("output_ids", [])) != row["completion_tokens"]:
            raise ValueError(f"{rid}: missing or inconsistent SGLang output")
    samples = list(read_rows(run / "capture/samples.jsonl"))
    if not any("gpu" in sample for sample in samples):
        raise ValueError("no GPU samples")
    models = {row["model"] for row in ready["ranks"]}
    for model in models:
        if not any({"metrics", "loads"} <= sample["services"].get(model, {}).keys() for sample in samples):
            raise ValueError(f"{model}: no matching metrics and queue samples")
    return {"mps": mps, "ranks": len(pids), "warmup": len(warmup), "measurement": len(measured),
            "success": sum(row["outcome"] == "success" for row in measured), "xbench_run": str(run)}


def run_batch(root, catalog, out, devices, resume=False):
    cases = tomllib.loads(catalog.read_text())["serving_cases"]
    if len(cases) != 24:
        raise ValueError("unexpected catalog size")
    env = os.environ | {
        "CUDA_VISIBLE_DEVICES": ",".join(devices), "THINKING_GPU_ORDER": ",".join(devices),
        "THINKING_XBENCH_PYTHON": sys.executable, "HF_HUB_OFFLINE": "1",
    }
    manifest = {
        "catalog": str(catalog), "devices": devices, "cases": list(cases), "host": platform.node(),
        "catalog_sha256": hashlib.sha256(catalog.read_bytes()).hexdigest(),
    }
    if resume:
        if json.loads((out / "batch.json").read_text()) != manifest:
            raise ValueError("resume must use the original catalog and five-GPU mapping")
    else:
        out.mkdir(parents=True, exist_ok=False)
        write_json(out / "batch.json", manifest)
        (out / "gpu-topology.txt").write_text(subprocess.check_output(
            ["nvidia-smi", "topo", "-m"], text=True, timeout=10,
        ))
        (out / "host.txt").write_text(subprocess.check_output(
            ["lscpu"], text=True, timeout=10,
        ) + f"driver_cpu_affinity={sorted(os.sched_getaffinity(0))}\n")
    expected_digests = {}
    for pair in json.loads((root / "formal-pairs.json").read_text()):
        for case_id in pair["cases"].values():
            expected_digests[case_id] = {
                "trace_sha256": pair["trace_sha256"],
                "prompt_sha256": pair["prompts_sha256"],
                "warmup_sha256": pair["warmup_sha256"],
            }
    if expected_digests.keys() != cases.keys():
        raise ValueError("workload digests do not cover the formal catalog")
    accepted = []
    missing = []
    for case_id, case in cases.items():
        label = "mps-on" if case["launch_settings"]["mps"] else "mps-off"
        directory = out / case_id
        previous = sorted(directory.glob("attempt-*"))
        invalid = 0
        valid = False
        for attempt in previous:
            receipt = attempt / "result.json"
            if not receipt.is_file():
                cleanup(attempt, devices)
                write_json(receipt, {"status": "interrupted"})
                continue
            state = json.loads(receipt.read_text())
            valid |= state.get("valid") is True
            invalid += state.get("valid") is False
        if valid:
            accepted.append(case_id)
            continue
        number = len(previous)
        while invalid < 2:
            if gpu_processes(devices):
                raise RuntimeError("selected GPUs must be free before starting the next attempt")
            number += 1
            attempt = directory / f"attempt-{number:04d}"
            attempt.mkdir(parents=True)
            command = [sys.executable, str(root / "run_xbench.py"), "run", "--catalog", str(catalog),
                       "--case", case_id, "--repetitions", "1", "--cache-root", str(attempt), "--fast-fail"]
            print(f"starting {case_id} {label}, attempt {number}", flush=True)
            with (attempt / "xbench.log").open("w") as log:
                try:
                    result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
                finally:
                    cleanup(attempt, devices)
            if result.returncode in (-2, -15, 130, 143):
                write_json(attempt / "result.json", {"status": "interrupted"})
                raise InterruptedError("batch interrupted")
            try:
                if result.returncode:
                    raise ValueError(f"xbench exited with status {result.returncode}")
                report = verify_attempt(attempt, case["launch_settings"]["mps"])
                case_manifest = json.loads((Path(report["xbench_run"]).parent / "case.json").read_text())
                if not all(case_manifest[key] == value for key, value in expected_digests[case_id].items()):
                    raise ValueError("actual workload differs from the frozen MPS pair")
            except (ValueError, OSError, KeyError) as error:
                write_json(attempt / "result.json", {"valid": False, "reason": str(error)})
                invalid += 1
                print(f"invalid attempt: {error}", flush=True)
            else:
                write_json(attempt / "result.json", {"valid": True, **report})
                accepted.append(case_id)
                break
        else:
            missing.append(case_id)
            write_json(directory / "result.json", {"status": "missing", "invalid_attempts": invalid})
    write_json(out / "summary.json", {"accepted": accepted, "missing": missing})
    print(f"Finished {len(accepted)} valid cases, {len(missing)} missing, in {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("formal",))
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gpus", nargs=5, required=True, metavar="GPU-UUID")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if len(set(args.gpus)) != 5 or any(not re.fullmatch(r"GPU-[\da-fA-F-]{36}", gpu) for gpu in args.gpus):
        parser.error("provide five distinct physical GPU UUIDs in logical GPU0 to GPU4 order")
    root = args.runtime.resolve()
    with (root / "batch.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_batch(root, root / "formal.toml", args.output.resolve(), args.gpus, args.resume)


if __name__ == "__main__":
    main()
