"""The timing of the smoke test: both models on the 5 development frames and on one 10-image development clip.

Writes data/cache/smoke_answers.jsonl and data/cache/timing.json, and prints the estimated time of the full run. No
development image is in the evaluation set: the frames are other keyframes, the clip is from another camera.
"""
import base64
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from vlm_eval import build_set, config, infer, jsonl, llm_client, nusc_io, server


def development_set(cfg):
    """The 5 development frames (one image each) and the development clip (10 images)."""
    nusc = nusc_io.load(cfg)
    selection = json.loads(Path(cfg["paths"]["selection"]).read_text())

    def item(scene, camera, keyframes):
        images = [nusc_io.camera_image(nusc, keyframe["sample_token"], camera) for keyframe in keyframes]
        return {"scene": scene, "camera": camera, "frame_ids": [frame_id for frame_id, _ in images],
                "images": [base64.b64encode(build_set.resized(cfg, path)).decode() for _, path in images]}

    clip = cfg["smoke"]["clip"]
    return ([item(frame["scene"], frame["camera"], [frame]) for frame in selection["dev_frames"]],
            item(clip["scene"], clip["camera"], selection["scenes"][clip["scene"]]["frames"]))


def used_memory_gib():
    """The memory in use in the whole Docker machine."""
    sizes = {line.split(":")[0]: int(line.split()[1]) for line in open("/proc/meminfo")}
    return (sizes["MemTotal"] - sizes["MemAvailable"]) / 2**20


def watch_memory(samples, stop):
    while not stop.wait(0.2):
        samples.append(used_memory_gib())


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
            rows.append(infer.ask(cfg, model, prompt_id, item))
            print(f"  {infer.describe(rows[-1])}")
        server.check_last_call(cfg, model, infer.path_of(prompt_id))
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
        jsonl.write(Path(cfg["paths"]["cache"], "smoke_answers.jsonl"), rows)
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
