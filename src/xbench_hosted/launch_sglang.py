#!/usr/bin/env python3
"""Launch SGLang services in xbench's process group."""

import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import platform
import runpy
import socket
import subprocess
import sys
import time
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener

from capture_and_verify import install_pool_capture


def service_command(settings, binding, *, capture=None):
    model_id, separator, url = binding.partition("@")
    if not separator or model_id != settings["model_id"]:
        raise SystemExit("expected --model MODEL_ID@URL for the configured model")
    address = urlsplit(url)
    if address.hostname is None or address.port is None:
        raise SystemExit("xbench must assign a host and port")
    python = settings["server_python"]
    argv = [
        python, "-m", "sglang.launch_server",
        "--model-path", settings["model_path"],
        "--served-model-name", model_id,
        "--host", address.hostname, "--port", str(address.port),
        "--tp", str(settings.get("tp", 1)), "--dp", str(settings.get("dp", 1)),
        "--context-length", str(settings.get("context_length", 2048)),
    ]
    if "mem_fraction_static" in settings or "placement" not in settings:
        argv.extend(["--mem-fraction-static", str(settings.get("mem_fraction_static", 0.25))])
    argv.extend(settings.get("arguments", ["--max-running-requests", "1", "--disable-cuda-graph"]))
    if settings.get("dp_attention"):
        argv.append("--enable-dp-attention")
        # xbench assigns adjacent HTTP ports, while SGLang needs a range per DP service.
        nccl_port = int(argv[argv.index("--nccl-port") + 1])
        dist_init_port = settings.get("dist_init_port", nccl_port + 1000)
        argv.extend(["--dist-init-addr", f"127.0.0.1:{dist_init_port}"])
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    placement = settings.get("placement", range(len(devices)))
    environment = {"CUDA_VISIBLE_DEVICES": ",".join(devices[index] for index in placement)}
    if "placement" in settings:
        # The original colocated baseline expects different free memory across ranks.
        environment["SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK"] = "0"
    if capture is not None:
        argv[1:3] = [str(Path(__file__).resolve()), "serve"]
        argv.extend([
            "--enable-metrics", "--disable-radix-cache", "--log-requests",
            "--log-requests-level", "3", "--log-requests-format", "json",
        ])
        argv.append("--enable-metrics-for-all-schedulers")
        environment.update(
            ENABLE_KVCACHED="1",
            KVCACHED_AUTOPATCH="1",
            XBENCH_SMOKE_CAPTURE=str(capture),
            XBENCH_SMOKE_MODEL=model_id,
        )
    return {"argv": argv, "environment": environment}


def check_internal_ports(records):
    """Verify the explicit NCCL and single-node DP TCP ports before loading weights."""
    listeners = []
    with ExitStack() as stack:
        for record in records:
            argv = record["argv"]
            model = argv[argv.index("--served-model-name") + 1]
            ports = []
            if "--nccl-port" in argv:
                ports.append(int(argv[argv.index("--nccl-port") + 1]))
            if "--dist-init-addr" in argv:
                first = int(argv[argv.index("--dist-init-addr") + 1].rsplit(":", 1)[1])
                ports.extend(range(first, first + 6))
            for port in ports:
                listener = stack.enter_context(socket.socket())
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listener.settimeout(1)
                try:
                    listener.bind(("127.0.0.1", port))
                    listener.listen()
                except OSError as error:
                    raise SystemExit(f"{model}: internal port {port} bind/listen failed: {error}") from error
                listeners.append((model, port, listener))

        for model, port, listener in listeners:
            try:
                with socket.create_connection(listener.getsockname(), timeout=1) as client:
                    client.sendall(b"p")
                    client.shutdown(socket.SHUT_WR)
                    with listener.accept()[0] as peer:
                        peer.settimeout(1)
                        if peer.recv(1) != b"p" or peer.recv(1) != b"":
                            raise OSError("unexpected data at the local listener")
                        peer.sendall(b"q")
                    if client.recv(1) != b"q":
                        raise OSError("client did not receive the local listener's reply")
            except OSError as error:
                raise SystemExit(f"{model}: internal port {port} loopback probe failed: {error}") from error


def start_services(models, bindings):
    urls = dict(binding.split("@", 1) for binding in bindings)
    records = [service_command(model, f"{model['model_id']}@{urls[model['model_id']]}") for model in models]
    Path("launch/commands.json").write_text(json.dumps({"commands": records}) + "\n", encoding="utf-8")
    check_internal_ports(records)
    if len(records) == 1:
        record = records[0]
        os.execve(record["argv"][0], record["argv"], os.environ | record["environment"])

    opener = build_opener(ProxyHandler({}))
    processes = []
    for model, record in zip(models, records, strict=True):
        process = subprocess.Popen(record["argv"], env=os.environ | record["environment"])
        processes.append(process)
        while all(child.poll() is None for child in processes):
            try:
                with opener.open(urls[model["model_id"]] + "/v1/models", timeout=1):
                    break
            except OSError:
                time.sleep(0.5)
        else:
            raise SystemExit("SGLang exited before all models became ready")
    while all(child.poll() is None for child in processes):
        time.sleep(0.5)
    raise SystemExit("a hosted SGLang service exited")


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("requirements").add_argument("--settings", required=True, type=Path)
    start = commands.add_parser("start")
    start.add_argument("--settings", required=True, type=Path)
    start.add_argument("--model", action="append", required=True)
    args = parser.parse_args()
    settings = json.loads(args.settings.read_text(encoding="utf-8"))
    models = settings.get("models", [settings])
    if args.command == "requirements":
        print(json.dumps({
            "device_count": settings.get("device_count", 1),
            "listeners": [[model["model_id"]] for model in models],
        }))
        return
    start_services(models, args.model)


def prepare_server():
    # Older Python builds omit these Linux OFD constants on this host.
    if sys.platform == "linux" and platform.machine() in {"x86_64", "aarch64"}:
        fcntl.F_OFD_GETLK = getattr(fcntl, "F_OFD_GETLK", 36)
        fcntl.F_OFD_SETLK = getattr(fcntl, "F_OFD_SETLK", 37)
    install_pool_capture()


if __name__ == "__mp_main__":
    prepare_server()
elif __name__ == "__main__":
    if sys.argv[1:2] == ["serve"]:
        del sys.argv[1]
        prepare_server()
        runpy.run_module("sglang.launch_server", run_name="__main__")
    else:
        main()
