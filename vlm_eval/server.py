"""The flags the llama.cpp server starts with, and the check that it runs with the settings of config.yaml."""
import hashlib
import json
import math
import os
import sys
from pathlib import Path

from vlm_eval import config, llm_client

FLAGS = ("ctx_size", "threads", "batch_size", "ubatch_size", "parallel", "flash_attn")


def machine():
    """The CPUs and the memory that Docker has."""
    kilobytes = next(line for line in open("/proc/meminfo") if line.startswith("MemTotal")).split()[1]
    return {"cpus": os.cpu_count(), "memory_gb": round(int(kilobytes) * 1024 / 1e9, 1)}


def check_machine(cfg):
    has, server = machine(), cfg["server"]
    print(f"  Docker has {has['cpus']} CPUs and {has['memory_gb']} GB of memory")
    if has["memory_gb"] < server["min_docker_memory_gb"]:
        print(f"  WARNING: give Docker at least {server['min_docker_memory_gb']} GB of memory")
    if has["cpus"] != server["threads"]:
        print(f"  WARNING: server.threads in config.yaml is {server['threads']}, not the number of CPUs Docker has")


def preset(cfg):
    """The start flags of every model, under the names llama-server gives them."""
    folder, embedding = cfg["paths"]["models"], cfg["models"]["embedding"]
    shared = {name: cfg["server"][name] for name in FLAGS} | {"cache_ram": 0}   # keep no prompt between calls
    models = {}
    for name, model in cfg["models"]["vlms"].items():
        models[name] = shared | llm_client.settings(cfg) | {
            "model": f"{folder}/{model['file']}", "mmproj": f"{folder}/{model['mmproj']}",
            "chat_template_file": f"/{model['template']}"}
        if model["image_max_tokens"]:
            models[name]["image_max_tokens"] = model["image_max_tokens"]
    models[llm_client.EMBEDDING] = shared | {
        "model": f"{folder}/{embedding['file']}", "embeddings": True, "pooling": embedding["pooling"]}
    return {name: {flag.replace("_", "-"): str(value).lower() if isinstance(value, bool) else str(value)
                   for flag, value in flags.items()} for name, flags in models.items()}


def write_preset(cfg):
    path = Path(cfg["paths"]["cache"], "server", "models.ini")
    path.parent.mkdir(parents=True, exist_ok=True)
    sections = [f"[{name}]\n" + "".join(f"{flag} = {value}\n" for flag, value in flags.items())
                for name, flags in preset(cfg).items()]
    path.write_text("\n".join(sections))
    print(f"  the server's flags are in {path}")


def expected_settings(cfg, name):
    """What the server must report for a model."""
    server, flags = cfg["server"], preset(cfg)[name]
    expected = {f"--{flag}": value for flag, value in flags.items()}
    expected |= {"build": server["build"], "model_path": flags["model"], "n_ctx": server["ctx_size"],
                 "slots": server["parallel"]}
    if name != llm_client.EMBEDDING:
        expected |= llm_client.settings(cfg)
        expected.pop("cache_prompt")   # /props does not report it; it is checked as a start flag
        expected["chat_template"] = Path(cfg["models"]["vlms"][name]["template"]).read_text()
    return expected


def reported_settings(cfg, name):
    """What the server reports for a model: its start flags (/models), and its state and defaults (/props)."""
    props = llm_client.props(cfg, name)   # loads the model
    lines = llm_client.models(cfg)[name]["preset"].splitlines()
    flags = {f"--{flag}": value for flag, value in (line.split(" = ", 1) for line in lines if " = " in line)}
    defaults = props["default_generation_settings"]
    return flags | (defaults["params"] or {}) | {
        "build": props["build_info"], "model_path": props["model_path"], "n_ctx": defaults["n_ctx"],
        "slots": props["total_slots"], "chat_template": props.get("chat_template")}


def differences(expected, reported):
    """The settings that differ, as {name: (expected, reported)}. The server keeps numbers in single precision."""
    def same(a, b):
        numbers = isinstance(a, (int, float)) and isinstance(b, (int, float))
        return math.isclose(a, b, rel_tol=1e-6) if numbers else a == b
    return {name: (value, reported.get(name)) for name, value in expected.items()
            if not same(value, reported.get(name))}


def stop_if_different(name, expected, reported):
    wrong = differences(expected, reported)
    for setting, (want, got) in wrong.items():
        print(f"  {name}: {setting} is {str(got)[:80]!r} on the server and {str(want)[:80]!r} in config.yaml")
    if wrong:
        raise SystemExit("The server does not run with the settings of config.yaml. ./run.sh setup restarts it.")


def check(cfg):
    """Stop if any model runs with a setting that differs from config.yaml. Returns what the server reports."""
    reports = {}
    for name in preset(cfg):
        expected, reports[name] = expected_settings(cfg, name), reported_settings(cfg, name)
        stop_if_different(name, expected, reports[name])
        print(f"  {name}: {len(expected)} settings read back, all equal to config.yaml")
    return reports


def check_last_call(cfg, model, path):
    """Stop if the server applied other settings to its last call than those sent. `path` is frame or clip."""
    sent = llm_client.settings(cfg, path)
    sent.pop("cache_prompt")   # the server does not report it with a call
    stop_if_different(model, sent, llm_client.last_settings(cfg, model))


def save_report(cfg, reports):
    """Keep what the server reports, and the machine it runs on, for results/run_meta.json."""
    models = {name: report | {"chat_template": hashlib.sha256((report["chat_template"] or "").encode()).hexdigest()}
              for name, report in reports.items()}   # the text of the template is in templates/
    path = Path(cfg["paths"]["cache"], "server.json")
    path.write_text(json.dumps({"docker": machine(), "models": models}, indent=1) + "\n")


if __name__ == "__main__":
    {"machine": check_machine, "preset": write_preset, "check": check}[sys.argv[1]](config.load())
