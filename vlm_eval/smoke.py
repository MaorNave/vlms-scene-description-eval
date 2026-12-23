"""M0 feasibility and timing: both models on the 5 development frames and on one 10-image development clip.

Writes data/cache/smoke_answers.jsonl and data/cache/timing.json, and prints the estimated time of the full run. No
development image is in the evaluation set: the frames are other keyframes, the clip is from another camera.
"""
import base64
import hashlib
import io
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from PIL import Image

from vlm_eval import config, llm_client, loops, nusc_io, server


def encode(cfg, path):
    """An image as the models get it: resized to the input size, JPEG, base64."""
    buffer = io.BytesIO()
    resized = Image.open(path).resize((cfg["image"]["width"], cfg["image"]["height"]), Image.LANCZOS)
    resized.save(buffer, "JPEG", quality=cfg["image"]["jpeg_quality"])
    return base64.b64encode(buffer.getvalue()).decode()


def development_set(cfg):
    """The 5 development frames (one image each) and the development clip (10 images)."""
    nusc = nusc_io.load(cfg)
    selection = json.loads(Path(cfg["paths"]["selection"]).read_text())

    def item(scene, camera, keyframes):
        images = [nusc_io.camera_image(nusc, keyframe["sample_token"], camera) for keyframe in keyframes]
        return {"scene": scene, "view": camera.removeprefix("CAM_").replace("_", "-").lower(),
                "frame_ids": [frame_id for frame_id, _ in images], "images": [encode(cfg, path) for _, path in images]}

    clip = cfg["smoke"]["clip"]
    return ([item(frame["scene"], frame["camera"], [frame]) for frame in selection["dev_frames"]],
            item(clip["scene"], clip["camera"], selection["scenes"][clip["scene"]]["frames"]))


def ask(cfg, model, prompt_id, item):
    """One call, as a row with the fields of the answers cache."""
    folder = Path(cfg["paths"]["prompts"])
    text = (folder / f"{prompt_id}.txt").read_text().strip()
    schema = (folder / "frame_schema.json").read_text() if prompt_id == "frame_json" else "null"
    path = "clip" if prompt_id == "clip" else "frame"
    answer = llm_client.chat(cfg, model, text.format(view=item["view"], n=len(item["images"])), item["images"], path,
                             json.loads(schema))
    return {"system": f"{model}|{prompt_id}", "model": model, "prompt_id": prompt_id, "scene": item["scene"],
            "prompt_hash": hashlib.sha1((text + schema).encode()).hexdigest(), "frame_ids": item["frame_ids"], **answer,
            **loops.review(answer["response"], answer["finish_reason"], prompt_id, cfg["loops"]),
            "settings": llm_client.settings(cfg, path), "created_at": datetime.now(timezone.utc).isoformat()}


def store(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def used_memory_gib():
    """The memory in use in the whole Docker machine, measured as in the pilot."""
    sizes = {line.split(":")[0]: int(line.split()[1]) for line in open("/proc/meminfo")}
    return (sizes["MemTotal"] - sizes["MemAvailable"]) / 2**20


def watch_memory(samples, stop):
    while not stop.wait(0.2):
        samples.append(used_memory_gib())


def print_row(row):
    loop = f" | loop: '{row['loop']['block']}' x{row['loop']['count']}" if row["loop"] else ""
    print(f"  {row['prompt_id']:<10} {row['scene']} {row['total_s']:6.1f} s | prompt {row['prompt_tokens']} of "
          f"{row['expected_prompt_tokens']} tokens | output {row['output_tokens']:3d}, {row['finish_reason']}"
          f"{', ' + row['outcome'] if row['outcome'] else ''}{', TRUNCATED' if row['truncated'] else ''}{loop}")


def run_model(cfg, model, frames, clip):
    """Every call of one model, with its load time and the peak memory while it runs."""
    llm_client.unload(cfg)
    samples, stop = [used_memory_gib()], threading.Event()
    threading.Thread(target=watch_memory, args=(samples, stop), daemon=True).start()
    started = time.monotonic()
    llm_client.props(cfg, model)
    load_s, rows = time.monotonic() - started, []
    print(f"{model}: loaded in {load_s:.1f} s")
    for prompt_id, items in (("frame_free", frames), ("frame_json", frames), ("clip", [clip])):
        for item in items:
            rows.append(ask(cfg, model, prompt_id, item))
            print_row(rows[-1])
        sent = llm_client.settings(cfg, "clip" if prompt_id == "clip" else "frame")
        sent.pop("cache_prompt")   # the server does not report it with a call
        server.stop_if_different(model, sent, llm_client.last_settings(cfg, model))
    stop.set()
    seconds = {p: mean(r["total_s"] for r in rows if r["prompt_id"] == p) for p in ("frame_free", "frame_json", "clip")}
    return rows, {"load_s": load_s, "seconds": seconds, "clip_prompt_tokens": rows[-1]["prompt_tokens"],
                  "memory_gib": {"empty_server": samples[0], "peak": max(samples)}}


def estimate(cfg, models):
    """Minutes of the full run: both prompts on 5 frames per scene, then one clip per scene, for every model."""
    scenes = len(json.loads(Path(cfg["paths"]["selection"]).read_text())["scenes"])
    frames = scenes * cfg["selection"]["clip_frames"] // 2
    minutes = {"frames": sum(m["seconds"]["frame_free"] + m["seconds"]["frame_json"] for m in models) * frames / 60,
               "clips": sum(m["seconds"]["clip"] for m in models) * scenes / 60}
    return minutes | {"total": sum(minutes.values())}


def main():
    cfg = config.load()
    print("Settings of the server")
    server.check(cfg)
    frames, clip = development_set(cfg)
    rows, timing = [], {"created_at": datetime.now(timezone.utc).isoformat(), "docker": server.machine(), "models": {}}
    for model in cfg["models"]["vlms"]:
        answers, timing["models"][model] = run_model(cfg, model, frames, clip)
        rows += answers
        store(rows, Path(cfg["paths"]["cache"], "smoke_answers.jsonl"))
        t = timing["models"][model]
        print(f"  mean seconds: P1 {t['seconds']['frame_free']:.1f}, P2 {t['seconds']['frame_json']:.1f}, clip "
              f"{t['seconds']['clip']:.1f} | peak Docker memory {t['memory_gib']['peak']:.1f} GiB "
              f"({t['memory_gib']['empty_server']:.1f} without a model)")
    vector = llm_client.embed(cfg, [cfg["blind"]["clip_answer"]])[0]
    timing |= {"embedding_size": len(vector), "estimate_minutes": estimate(cfg, timing["models"].values())}
    Path(cfg["paths"]["cache"], "timing.json").write_text(json.dumps(timing, indent=1) + "\n")
    minutes = timing["estimate_minutes"]
    print(f"{llm_client.EMBEDDING}: returns vectors of {len(vector)} numbers")
    print(f"Estimated full run: {minutes['frames']:.0f} min for the frames, {minutes['clips']:.0f} min for the clips, "
          f"{minutes['total']:.0f} min in total")
    if minutes["total"] > cfg["smoke"]["max_run_minutes"]:
        print(f"WARNING: this is more than {cfg['smoke']['max_run_minutes']} minutes. Do not start the full run yet.")


if __name__ == "__main__":
    main()
