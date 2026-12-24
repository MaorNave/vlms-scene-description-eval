"""Score the stored answers and write results/: the tables, the predictions, run_meta.json and report.md."""
import json
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd

from vlm_eval import build_set, comparisons, config, infer, jsonl, llm_client, metrics, report_text, server


def frame_records(tables, rows):
    """The scored answers of every system on the frames that all systems answered, so that comparisons stay paired."""
    frames, objects, answered = {row["frame_id"]: row for row in tables["frames"]}, {}, {}
    for obj in tables["objects"]:
        objects.setdefault(obj["frame_id"], []).append(obj)
    for row in rows:
        if row["prompt_id"] != "clip":
            answered.setdefault(row["system"], {})[row["frame_ids"][0]] = row
    paired = [name for name in frames if all(name in answers for answers in answered.values())]
    return {system: [metrics.record(answers[name], frames[name], objects.get(name, [])) for name in paired]
            for system, answers in answered.items()}


def embeddings(cfg, texts):
    """{text: vector}. The vectors are stored, so that a second report needs no server."""
    path, model = Path(cfg["paths"]["cache"], "embeddings.json"), cfg["models"]["embedding"]["sha256"]
    names = {text: infer.sha("sha1", model + text) for text in texts}
    known = json.loads(path.read_text()) if path.exists() else {}
    missing = [text for text, name in names.items() if name not in known]
    if missing:
        server.check(cfg)
        known |= dict(zip((names[text] for text in missing), llm_client.embed(cfg, missing)))
        path.write_text(json.dumps(known))
    return {text: known[name] for text, name in names.items()}


def clip_rows(cfg, tables, rows):
    """D9: one row per system and scene, with the rank of the scene's own human description. The cleaned answers are
    compared, on the scenes that every system answered. Nothing is computed before the last clip answer is there: the
    embedding model would push the model that is still answering out of the server."""
    if sum(row["prompt_id"] == "clip" for row in rows) < len(infer.calls(cfg, "clips")):
        return []
    descriptions, answered = {row["scene"]: row["description"] for row in tables["scenes"]}, {}
    for row in [*infer.blind(cfg, [], tables["clips"]), *rows]:
        if row["prompt_id"] == "clip" and not row.get("truncated"):
            answered.setdefault(row["system"], {})[row["scene"]] = row["cleaned"].strip() or "no answer"
    paired = [scene for scene in descriptions if all(scene in answers for answers in answered.values())]
    vectors = embeddings(cfg, [*descriptions.values(), *(text for own in answered.values() for text in own.values())])
    human = {scene: vectors[text] for scene, text in descriptions.items()}
    return [{"system": system, "answer": answers[row["scene"]], **row} for system, answers in answered.items()
            for row in metrics.retrieval({scene: vectors[answers[scene]] for scene in paired}, human)]


def costs(rows, systems):
    """D15, D17: time, output length, loops, empty answers and the outcomes of the structured answers, per system."""
    result = []
    for system in dict.fromkeys(row["system"] for row in rows):
        own = [row for row in rows if row["system"] == system]
        seconds, structured = [row["total_s"] for row in own], [row["outcome"] for row in own if row["outcome"]]
        empty = systems[system]["empty_rate"] if system in systems else mean(not row["cleaned"].strip() for row in own)
        result.append({"system": system, "calls": len(own), "mean_s": mean(seconds),
                       "p90_s": float(np.percentile(seconds, 90)), "total_min": sum(seconds) / 60,
                       "mean_output_tokens": mean(row["output_tokens"] for row in own),
                       "loop_rate": mean(bool(row["loop"]) for row in own), "empty_rate": empty,
                       **{name: structured.count(name) if structured else None for name in ("ok", "cut", "invalid")},
                       "strict_parse_rate": structured.count("ok") / len(structured) if structured else None})
    return result


def predictions(rows, records, clips, tables):
    """The answers without images: those on frames with their facts and verdicts, and one entry per scene and model."""
    fields = ("system", "model", "prompt_id", "scene", "frame_ids", "response", "cleaned", "finish_reason", "outcome",
              "loop", "truncated")
    judged = {(record["system"], record["frame"]["frame_id"]): record for group in records.values() for record in group}
    ranks = {(row["system"], row["scene"]): row for row in clips}
    human = {row["scene"]: row["description"] for row in tables["scenes"]}
    frames, scenes = [], []
    for row in rows:
        base = {field: row[field] for field in fields}
        if row["prompt_id"] != "clip":
            record = judged.get((row["system"], row["frame_ids"][0]), {})
            frames.append(base | {name: record.get(name) for name in ("facts", "classes", "omitted", "time_ok")})
        else:
            rank = ranks.get((row["system"], row["scene"]), {})
            entry = {"scene": row["scene"], "model": row["model"], "description": row["cleaned"].strip(),
                     "human_description": human[row["scene"]]}
            scenes.append(entry | {name: rank.get(name) for name in ("similarity", "rank", "margin")} | base)
    return frames, scenes


def run_meta(cfg, rows):
    """What the run was made with: files, settings, prompts, machine, memory and time."""
    def entry(model):
        files = {name: model.get(name) for name in ("repo", "file", "sha256", "mmproj", "mmproj_sha256", "template")}
        if model.get("template"):
            files["template_sha256"] = infer.sha("sha256", Path(model["template"]).read_bytes())
        return {name: value for name, value in files.items() if value}

    def stored(name):   # written by the inference and by the smoke test
        path = Path(cfg["paths"]["cache"], name)
        return json.loads(path.read_text()) if path.exists() else {}

    reported = stored("server.json")
    minutes = {stage: sum(row["total_s"] for row in rows if row["prompt_id"] in prompts) / 60
               for stage, prompts in infer.STAGES.items()}
    return {"date": max((row["created_at"] for row in rows), default="")[:10],
            "models": {name: entry(model) for name, model in cfg["models"]["vlms"].items()},
            "embedding_model": entry(cfg["models"]["embedding"]),
            "prompt_hashes": {name: infer.read_prompt(cfg, name)[2] for prompts in infer.STAGES.values()
                              for name in prompts},
            "decoding": cfg["decoding"], "calls": len(rows), "truncated": sum(row["truncated"] for row in rows),
            "minutes": minutes | {"total": sum(minutes.values())}, "docker": reported.get("docker", {}),
            "docker_memory_gib": {name: model["memory_gib"] for name, model in stored("timing.json").get(
                "models", {}).items()},
            "server": {"image": cfg["server"]["image"], "build": cfg["server"]["build"],
                       "reported_settings": reported.get("models", {})}}


def evaluate(cfg):
    """Every result, from the evaluation set and the stored answers."""
    folder = Path(cfg["paths"]["eval_set"])
    tables = {name: jsonl.read(folder / f"{name}.jsonl") for name in ("frames", "objects", "clips", "scenes")}
    rows = list(infer.answers(cfg).values())
    scored = [*infer.blind(cfg, tables["frames"], []), *(row for row in rows if not row["truncated"])]
    records, clips = frame_records(tables, scored), clip_rows(cfg, tables, rows)
    systems = {system: metrics.score(group) for system, group in records.items()}
    scenes = [row["scene"] for row in tables["scenes"]]
    per_scene = {system: {scene: metrics.score([record for record in group if record["scene"] == scene])
                          for scene in scenes} for system, group in records.items()}
    return {"cfg": cfg, "manifest": json.loads((folder / "manifest.json").read_text()), "tables": tables, "rows": rows,
            "records": records, "systems": systems, "per_scene": per_scene, "clips": clips,
            "per_class": {system: metrics.by_class(group) for system, group in records.items()},
            "visibility": {system: metrics.visibility(group) for system, group in records.items()},
            "sensitivity": {system: metrics.sensitivity(group, cfg["tiers"]) for system, group in records.items()},
            "comparisons": comparisons.every_pair(cfg, per_scene, clips), "costs": costs(rows, systems),
            "meta": run_meta(cfg, rows)}


def write(cfg, results):
    folder = Path(cfg["paths"]["results"])
    (folder / "tables").mkdir(parents=True, exist_ok=True)

    def nested(name, column):   # {system: {key: {metric: value}}} as rows
        return [{"system": system, column: key, **values} for system, group in results[name].items()
                for key, values in group.items()]

    for name, rows in {"systems": [{"system": system, **values} for system, values in results["systems"].items()],
                       "per_scene": nested("per_scene", "scene"), "per_class": nested("per_class", "class"),
                       "visibility": nested("visibility", "group"), "sensitivity": nested("sensitivity", "thresholds"),
                       "comparisons": results["comparisons"], "clip_retrieval": results["clips"],
                       "costs": results["costs"]}.items():
        pd.DataFrame(rows).to_csv(folder / "tables" / f"{name}.csv", index=False, float_format="%.6f")
    frames, scenes = predictions(results["rows"], results["records"], results["clips"], results["tables"])
    jsonl.write(folder / "predictions" / "frames.jsonl", frames)
    jsonl.write(folder / "predictions" / "clips.jsonl", scenes)
    (folder / "run_meta.json").write_text(json.dumps(results["meta"], indent=1) + "\n")
    (folder / "report.md").write_text(report_text.report(results))


def main():
    cfg = config.load()
    build_set.check(cfg)
    results = evaluate(cfg)
    write(cfg, results)
    print(f"  {len(results['rows'])} answers scored. The report is in {cfg['paths']['results']}/report.md\n")
    print(report_text.main_table(results))


if __name__ == "__main__":
    main()
