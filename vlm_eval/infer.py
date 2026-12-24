"""D10: both models on the evaluation set, in two stages: every frame alone with two prompts, then every clip.

Each answer goes to data/cache/answers.jsonl as soon as it returns, under a key made of everything that decides it, so
a run that was stopped goes on where it stopped, and a run with nothing left to do makes no call.
"""
import argparse
import base64
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from vlm_eval import build_set, config, jsonl, llm_client, loops, server

STAGES = {"frames": ("frame_free", "frame_json"), "clips": ("clip",)}   # also the names of the tables they read


def sha(kind, data):
    return hashlib.new(kind, data if isinstance(data, bytes) else data.encode()).hexdigest()


def read_prompt(cfg, prompt_id):
    """The text of a prompt, the JSON schema it is sent with (or None), and the hash of both."""
    folder = Path(cfg["paths"]["prompts"])
    text = (folder / f"{prompt_id}.txt").read_text().strip()
    schema = (folder / "frame_schema.json").read_text() if prompt_id == "frame_json" else "null"
    return text, json.loads(schema), sha("sha1", text + schema)


def path_of(prompt_id):
    return "clip" if prompt_id == "clip" else "frame"


def key(cfg, model, prompt_id, frame_ids):
    """The model files, the template, the prompt, the images and the settings of a call, as one hash."""
    files, image = cfg["models"]["vlms"][model], cfg["image"]
    parts = [files["sha256"], files["mmproj_sha256"], sha("sha256", Path(files["template"]).read_bytes()),
             read_prompt(cfg, prompt_id)[2], frame_ids, llm_client.settings(cfg, path_of(prompt_id)),
             [image["width"], image["height"], image["jpeg_quality"]]]
    return sha("sha1", json.dumps(parts, sort_keys=True))


def ask(cfg, model, prompt_id, item):
    """One call, as a row of the cache. `item` has the scene, the camera, the frame ids and the images in base64."""
    text, schema, prompt_hash = read_prompt(cfg, prompt_id)
    view, path = item["camera"].removeprefix("CAM_").replace("_", "-").lower(), path_of(prompt_id)
    answer = llm_client.chat(cfg, model, text.format(view=view, n=len(item["images"])), item["images"], path, schema)
    return {"key": key(cfg, model, prompt_id, item["frame_ids"]), "system": f"{model}|{prompt_id}", "model": model,
            "prompt_id": prompt_id, "prompt_hash": prompt_hash, "scene": item["scene"], "frame_ids": item["frame_ids"],
            **answer, **loops.review(answer["response"], answer["finish_reason"], prompt_id, cfg["loops"]),
            "settings": llm_client.settings(cfg, path), "created_at": datetime.now(timezone.utc).isoformat()}


def calls(cfg, stage, scenes=None):
    """Every call of a stage, in order: all calls of one model, then those of the next."""
    rows = jsonl.read(Path(cfg["paths"]["eval_set"], f"{stage}.jsonl"))
    return [{"model": model, "prompt_id": prompt_id, "scene": row["scene"], "camera": row["camera"],
             "frame_ids": row["frame_ids"] if stage == "clips" else [row["frame_id"]]}
            for model in cfg["models"]["vlms"] for prompt_id in STAGES[stage] for row in rows
            if not scenes or row["scene"] in scenes]


def answers(cfg):
    """The stored answers of the current configuration, by key. Others, of an older prompt or setting, are left out."""
    wanted = {key(cfg, call["model"], call["prompt_id"], call["frame_ids"]) for stage in STAGES
              for call in calls(cfg, stage)}
    rows = {row["key"]: row for row in jsonl.read(Path(cfg["paths"]["cache"], "answers.jsonl"))}
    return {name: row for name, row in rows.items() if name in wanted}


def describe(row):
    """The log line of a call."""
    loop = f", loop: '{row['loop']['block'][:40]}' x{row['loop']['count']}" if row["loop"] else ""
    return (f"{row['model']:<14} {row['prompt_id']:<10} {row['scene']} {row['frame_ids'][0][:8]} "
            f"{row['total_s']:5.1f} s | prompt {row['prompt_tokens']} of {row['expected_prompt_tokens']} tokens, "
            f"output {row['output_tokens']}, {row['finish_reason']}"
            f"{', ' + row['outcome'] if row['outcome'] else ''}{', TRUNCATED' if row['truncated'] else ''}{loop}")


def minutes_left(cfg, waiting, seconds):
    """From the mean time of each system: measured in this run, or by ./run.sh smoke before its first answer."""
    timing = Path(cfg["paths"]["cache"], "timing.json")
    smoke = json.loads(timing.read_text())["models"] if timing.exists() else {}

    def expected(call):
        done = seconds.get((call["model"], call["prompt_id"]))
        return mean(done) if done else smoke.get(call["model"], {}).get("seconds", {}).get(call["prompt_id"], 0)

    return sum(expected(call) for call in waiting) / 60


def run_stage(cfg, stage, scenes=None):
    cache = Path(cfg["paths"]["cache"], "answers.jsonl")
    jsonl.repair(cache)
    todo, stored = calls(cfg, stage, scenes), answers(cfg)
    waiting = [call for call in todo if key(cfg, call["model"], call["prompt_id"], call["frame_ids"]) not in stored]
    print(f"Stage {stage}: {len(todo)} calls, {len(todo) - len(waiting)} answered before, {len(waiting)} to go")
    folder, seconds = Path(cfg["paths"]["eval_set"], "images"), {}
    for i, call in enumerate(waiting):
        images = [base64.b64encode((folder / f"{name}.jpg").read_bytes()).decode() for name in call["frame_ids"]]
        row = ask(cfg, call["model"], call["prompt_id"], call | {"images": images})
        jsonl.append(cache, row)
        system = call["model"], call["prompt_id"]
        seconds.setdefault(system, []).append(row["total_s"])
        print(f"{len(todo) - len(waiting) + i + 1:3d}/{len(todo)} {describe(row)} | "
              f"{minutes_left(cfg, waiting[i + 1:], seconds):.0f} min left")
        if all((later["model"], later["prompt_id"]) != system for later in waiting[i + 1:]):   # its last call
            server.check_last_call(cfg, call["model"], path_of(call["prompt_id"]))
    print(f"Stage {stage}: done, {sum(map(sum, seconds.values())) / 60:.1f} minutes in {len(waiting)} calls")


def blind(cfg, frames, clips):
    """D15: the floor, a system that gives the same answer whatever the image shows, as rows like those of the cache."""
    return ([{"system": "blind|frame", "prompt_id": "frame_free", "scene": frame["scene"],
              "frame_ids": [frame["frame_id"]], "cleaned": cfg["blind"]["frame_answer"]} for frame in frames]
            + [{"system": "blind|clip", "prompt_id": "clip", "scene": clip["scene"], "frame_ids": clip["frame_ids"],
                "cleaned": cfg["blind"]["clip_answer"]} for clip in clips])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=[*STAGES, "all"], default="all")
    parser.add_argument("--scenes", nargs="*", help="only these scenes, for example scene-0061")
    args, cfg = parser.parse_args(), config.load()
    build_set.check(cfg)
    print("Settings of the server")
    server.save_report(cfg, server.check(cfg))
    for stage in cfg["run"]["stages"]:
        if args.stage in (stage, "all"):
            run_stage(cfg, stage, args.scenes)


if __name__ == "__main__":
    main()
