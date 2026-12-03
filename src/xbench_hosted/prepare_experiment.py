#!/usr/bin/env python3
"""Materialize the formal catalog and its private xbench overlay."""

import argparse
from importlib.machinery import PathFinder
import json
from pathlib import Path
import shutil
import sys
import uuid


COMMON = [
    "--dtype", "bfloat16", "--disable-cuda-graph", "--max-running-requests", "128",
    "--chunked-prefill-size", "1024", "--max-prefill-tokens", "8192",
    "--disable-custom-all-reduce", "--schedule-policy", "fcfs",
    "--skip-server-warmup", "--stream-interval", "1",
]
MODELS = [
    ("Qwen/Qwen3-30B-A3B", [0, 1, 2, 3], 4, 1, 29540),
    ("zai-org/GLM-4.7-Flash", [1, 2, 3, 4], 4, 4, 29550),
    ("deepseek-ai/DeepSeek-V2-Lite-Chat", [0, 4], 2, 2, 29560),
]
KVCACHED = {
    "KVCACHED_GPU_UTILIZATION": "0.98",
    "KVCACHED_PAGE_PREALLOC_ENABLED": "true",
    "KVCACHED_MIN_RESERVED_PAGES": "2",
    "KVCACHED_MAX_RESERVED_PAGES": "4",
    "KVCACHED_CONTIGUOUS_LAYOUT": "true",
    "KVCACHED_LOG_LEVEL": "INFO",
    "KVCACHED_SANITY_CHECK": "false",
}


def replace(path, marker, change):
    text = path.read_text()
    if text.count(marker) != 1:
        raise ValueError(f"unexpected source at {path}")
    path.write_text(text.replace(marker, change))


def install_overlay(crosspool, output):
    package = output / "overlay/xbench"
    shutil.copytree(crosspool / "src/xpool-dev/xbench", package, ignore=shutil.ignore_patterns("__pycache__"))
    launcher = output / "run_xbench.py"
    launcher.write_text('''from importlib.machinery import PathFinder
from pathlib import Path
import runpy
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "overlay"))
sys.meta_path.insert(0, PathFinder)
if __name__ == "__main__":
    if sys.argv[1:2] == ["--overlay-worker"]:
        del sys.argv[1]
        runpy.run_module("xbench.harness.serving.worker", run_name="__main__", alter_sys=True)
    else:
        from xbench.cli import main
        raise SystemExit(main())
''')
    serving = package / "harness/serving"
    replace(serving / "api.py", '            "model": endpoint.served_model_name,',
            '            "model": endpoint.served_model_name,\n            "rid": request.request_id,')
    workload = serving / "workload.py"
    source = workload.read_text()
    start = source.index("    warmup_requests: list[ScheduledRequest] = []")
    end = source.index("    prompts = tuple(resolved.values())", start)
    workload.write_text(source[:start] +
    '''    warmup_requests: list[ScheduledRequest] = []
    targets_by_id = {str(target.model_id): target for target in case.targets}
    warmup_plan = json.loads(Path(case.launch_settings["frozen_warmup"]).read_text())
    for entry in warmup_plan:
        target = targets_by_id[entry["model_id"]]
        prompt_id = entry["prompt_id"]
        warmup_rng = rng(target.model_id, "warmup")
        warmup_requests.append(ScheduledRequest(
            request_id=f"warmup-{target.model_id}-p{entry['percentile']}",
            model_id=target.model_id, arrival_seconds=0.0, prompt_id=prompt_id,
            max_new_tokens=request_budget(target, prompt_id, 32, warmup_rng, warmup=True),
        ))
''' + source[end:])
    replace(serving / "execution.py", """            async def dispatch() -> None:
                for request in workload.warmup:
""", """            async def dispatch_requests(requests) -> None:
                for request in requests:
""")
    replace(serving / "execution.py", """                stopped.set()

            async with asyncio.TaskGroup() as group:
                group.create_task(dispatch())""", """            async def dispatch() -> None:
                async with asyncio.TaskGroup() as model_group:
                    for model_id in targets:
                        requests = [request for request in workload.warmup if request.model_id == model_id]
                        model_group.create_task(dispatch_requests(requests))
                stopped.set()

            async with asyncio.TaskGroup() as group:
                group.create_task(dispatch())""")
    replace(serving / "runner.py", 'command=[sys.executable, "-m", "xbench.harness.serving.worker", str(directory)],',
            'command=[sys.executable, ' + repr(str(launcher)) +
            ', "--overlay-worker", str(directory)],')
    replace(serving / "hosted.py",
            "                group = os.getpgid(connection.pid) if connection.pid is not None else None",
            "                if connection.pid is None:\n                    continue\n"
            "                group = os.getpgid(connection.pid)")
    replace(serving / "execution.py", '                    print("xbench phase=warmup", file=sys.stderr)',
            '''                    async with asyncio.timeout(240):
                        while not (directory / "launch/ready.json").is_file():
                            check_alive()
                            await asyncio.sleep(0.2)
                    os.environ["THINKING_REQUEST_BODIES"] = str((directory / "request-bodies.jsonl").resolve())
                    validate_experiment_limits(directory, workload)
                    mark_phase(directory, "warmup_start")
                    print("xbench phase=warmup", file=sys.stderr)''')
    replace(serving / "execution.py", "                    await run_measurement(case, workload, endpoints, recorder, check_alive=check_alive)",
            '''                    mark_phase(directory, "warmup_complete")
                    await run_measurement(case, workload, endpoints, recorder, check_alive=check_alive)''')
    replace(serving / "execution.py", "                    if check_alive is not None:\n                        check_alive()",
            '''                    mark_phase(directory, "post_drain")
                    await asyncio.sleep(3)
                    mark_phase(directory, "cleanup")
                    check_alive()''')
    with (serving / "execution.py").open("a") as stream:
        stream.write('''

def mark_phase(directory, phase):
    import json
    import time

    with (directory / "phases.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"phase": phase, "wall_time_ns": time.time_ns(),
                                 "monotonic_seconds": time.perf_counter()}) + "\\n")


def validate_experiment_limits(directory, workload):
    import json

    from xpool.integrations.sglang.devkit.requests import SglangRequestLimits

    limits = {}
    for model_id in workload.model_ids:
        path = directory / "launch" / f"{model_id.name}.server-info.json"
        info = json.loads(path.read_bytes())
        # This catalog fixes CP and decode CP to one.
        info.setdefault("dcp_size", 1)
        limits[model_id] = SglangRequestLimits.from_server_info(json.dumps(info).encode(), context_length=8192)
    prompts = {(prompt.model_id, prompt.prompt_id): prompt for prompt in workload.prompts}
    for request in (*workload.warmup, *workload.requests):
        prompt = prompts[request.model_id, request.prompt_id]
        limits[request.model_id].validate_request(prompt.input_tokens, request.max_new_tokens)
''')
    replace(serving / "api.py", "import json\n", "import json\nimport os\n")
    replace(serving / "api.py", '        return {\n            "model": endpoint.served_model_name,',
            '        body = {\n            "model": endpoint.served_model_name,')
    replace(serving / "api.py", "    def consume(self, data:", '''        evidence = os.environ.get("THINKING_REQUEST_BODIES")
        if evidence:
            with open(evidence, "a", encoding="utf-8") as stream:
                stream.write(json.dumps(body, separators=(",", ":")) + "\\n")
        return body

    def consume(self, data:''')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path, help="frozen ShareGPT pool directory")
    parser.add_argument("output", type=Path, help="new runtime directory")
    parser.add_argument("--crosspool", required=True, type=Path)
    parser.add_argument("--server-python", required=True, type=Path)
    parser.add_argument("--model-root", default=Path("/storage/crosspool-models"), type=Path)
    args = parser.parse_args()
    pool, output = args.pool.resolve(strict=True), args.output.resolve()
    server_python = args.server_python.resolve(strict=True)
    import tomli_w

    models = []
    for path, placement, tp, dp, nccl in MODELS:
        model_path = args.model_root / path
        model_path.resolve(strict=True)
        models.append({
            "model_id": "local/" + path.split("/")[-1], "model_path": str(model_path),
            "placement": placement, "tp": tp, "dp": dp, "dp_attention": dp > 1,
            "context_length": 8192, "dist_init_port": nccl + 1000,
            "server_python": str(server_python),
            "arguments": [*COMMON, "--nccl-port", str(nccl)],
        })
    model_pools = json.loads((pool / "manifest.json").read_text())["model_pools"]
    cases = {}
    pairs = []
    for rate in (0.2, 0.5, 0.8, 1.0):
        for seed in (20261213, 20261214, 20261215):
            pair = {}
            for mps in ((False, True) if len(pairs) % 2 == 0 else (True, False)):
                case_id = str(uuid.uuid4())
                pair["on" if mps else "off"] = case_id
                cases[case_id] = {
                    "mode": "hosted", "description": f"Five-GPU thinking-off experiment, MPS {'on' if mps else 'off'}, rate {rate}, seed {seed}",
                    "script": str(Path(__file__).with_name("launch_experiment.sh").resolve()), "seed": seed, "max_inflight": 128,
                    "startup_timeout_seconds": 1800.0, "warmup_requests_per_target": 2,
                    "arrivals": {"kind": "poisson", "duration_seconds": 600.0, "rates": dict.fromkeys(model_pools, rate)},
                    "targets": [
                        {"model_id": model, "prompts": {"kind": "jsonl", "path": str(pool / name)},
                         "output_tokens": 1024, "sampling": {"temperature": 0.0, "ignore_eos": False}}
                        for model, name in model_pools.items()
                    ],
                    "launch_settings": {"mps": mps, "frozen_warmup": str(pool / "warmup.json"),
                                        "models": models, "kvcached": KVCACHED},
                }
            pairs.append({"rate": rate, "seed": seed, "cases": pair})

    install_overlay(args.crosspool.resolve(), output)
    catalog_path = output / "formal.toml"
    catalog_path.write_text(tomli_w.dumps({"serving_cases": cases}))

    sys.path.insert(0, str(output / "overlay"))
    sys.meta_path.insert(0, PathFinder)
    from xbench.harness.serving.case import BenchCatalog
    from xbench.harness.serving.workload import content_digest, prepare_workload

    catalog = BenchCatalog.from_file(catalog_path)
    for pair in pairs:
        left, right = map(prepare_workload, catalog.select(list(pair["cases"].values())))
        if (left.requests, left.prompts, left.warmup) != (right.requests, right.prompts, right.warmup):
            raise ValueError(f"workload differs within MPS pair: {pair['cases']}")
        pair.update(trace_sha256=content_digest(left.requests), prompts_sha256=content_digest(left.prompts),
                    warmup_sha256=content_digest(left.warmup))
    (output / "formal-pairs.json").write_text(json.dumps(pairs, indent=2) + "\n")


if __name__ == "__main__":
    main()
