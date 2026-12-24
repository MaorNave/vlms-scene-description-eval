"""Test 4: the whole pipeline without a model server, on a set of two scenes that the test writes.

One fake model is the oracle: it answers with the ground truth, so it has to score 100% on every metric. The other
names no object, loops and is cut at its limit. The last test puts both anchors, the oracle and the blind answer, on the
50 real frames, if they were built.
"""
import base64
import json
from pathlib import Path

import pytest
from PIL import Image

from vlm_eval import build_set, config, infer, jsonl, llm_client, metrics, report, report_details, server

CFG = config.load()
ORACLE, BROKEN = CFG["models"]["vlms"]
PERFECT = {"chair_i": 0, "chair_s": 0, "salient_recall": 1, "pedestrian_recall": 1, "image_dependence": 1,
           "count_accuracy": 1, "state_precision": 1, "state_recall": 1, "state_share": 1, "time_accuracy": 1,
           "empty_rate": 0, "unverifiable_share": 0}
SCENES = {   # two frames per scene, as (class, attribute, salient)
    "scene-a": ("Night, parked cars, pedestrian", [
        [("car", "vehicle.parked", True), ("car", "vehicle.parked", True), ("pedestrian", "pedestrian.moving", True)],
        [("car", "vehicle.moving", True), ("bus", "vehicle.stopped", False), ("barrier", None, True)]]),
    "scene-b": ("Truck, motorcycle, wait at intersection", [
        [("truck", "vehicle.stopped", True), ("motorcycle", "cycle.with_rider", True)],
        [("pedestrian", "pedestrian.standing", True), ("pedestrian", "pedestrian.standing", False),
         ("bus", "vehicle.moving", True), ("traffic_cone", None, True)]])}


def truth(frame):
    """(class, number of salient objects, a state of one of them) for every salient class."""
    for cls, count in frame["salient"].items():
        yield cls, count, min(metrics.true_states(cls, frame["salient_attributes"].get(cls, [])), default="none")


def as_list(frame):
    objects = [{"class": cls.replace("_", " "), "count": count, "state": state} for cls, count, state in truth(frame)]
    return json.dumps({"objects": objects, "time_of_day": frame["time_of_day"], "description": ""})


def as_text(frame):
    words = {"in_traffic": "moving {}", "ridden": "people riding {}", "none": "{}"}
    plural = {cls: "buses" if cls == "bus" else cls.replace("_", " ") + "s" for cls in frame["salient"]}
    said = [f"{count} " + words.get(state, state + " {}").format(plural[cls]) for cls, count, state in truth(frame)]
    return f"It is {frame['time_of_day']}. " + ". ".join(said)


@pytest.fixture
def cfg(tmp_path):
    return CFG | {"paths": CFG["paths"] | {name: str(tmp_path / name) for name in ("eval_set", "cache", "results")}}


@pytest.fixture
def small_set(cfg):
    """data/eval_set/ with two scenes: two frames and one clip of three images each."""
    folder, rows = Path(cfg["paths"]["eval_set"]), {"frames": [], "objects": [], "clips": [], "scenes": []}
    (folder / "images").mkdir(parents=True)
    Path(cfg["paths"]["cache"]).mkdir()
    for s, (scene, (description, frames)) in enumerate(SCENES.items()):
        frame_ids, shared = [f"{scene}-{i}" for i in range(3)], {"scene": scene, "camera": "CAM_FRONT"}
        time_of_day = "night" if description.startswith("Night") else "day"
        for i, frame_id in enumerate(frame_ids):
            Image.new("RGB", (32, 18), (80 * i, 120 * s, 0)).save(folder / "images" / f"{frame_id}.jpg")
        for frame_id, listed in zip(frame_ids, frames):
            objects = [{"frame_id": frame_id, "cls": cls, "attributes": [name] if name else [], "salient": salient,
                        "visibility": 4 if salient else 1, "depth_m": 10, "height_px": 90, "width_px": 90,
                        "lidar_pts": 9}
                       for cls, name, salient in listed]
            rows["objects"] += objects
            rows["frames"].append({"frame_id": frame_id, **shared, "t_sec": 0.0, "aux": {}, "time_of_day": time_of_day,
                                   "width": 32, "height": 18, **build_set.ground_truth(objects)})
        rows["clips"].append({**shared, "frame_ids": frame_ids, "t_sec": [0, 2, 4]})
        rows["scenes"].append({**shared, "description": description, "time_of_day": time_of_day, "location": "test",
                               "frame_ids": frame_ids[:2], "clip_frame_ids": frame_ids})
    for name, table in rows.items():
        jsonl.write(folder / f"{name}.jsonl", table)
    mix = {"tvd": 0.1, "random_median": 0.1, "random_p90": 0.2, "share_of_draws_further": 0.5, "set": [1], "pool": [1]}
    (folder / "manifest.json").write_text(json.dumps({
        "rows": {name: len(table) for name, table in rows.items()}, "facts": build_set.facts(
            rows["frames"], rows["objects"], cfg), "resize": build_set.resize_table(cfg, rows["objects"]),
        "representativeness": {"set_boxes": 9, "pool_boxes": 9, "pool_images": 6, "visibility": mix, "depth": mix,
                               "class": mix}}))
    return rows


@pytest.fixture
def calls(cfg, small_set, monkeypatch):
    """Replace the server by two fake models and a fake embedder. Returns the list of the calls they get."""
    made, frames = [], {row["frame_id"]: row for row in small_set["frames"]}
    descriptions = {row["clip_frame_ids"][0]: row["description"] for row in small_set["scenes"]}
    names = {base64.b64encode(path.read_bytes()).decode(): path.stem
             for path in Path(cfg["paths"]["eval_set"], "images").glob("*.jpg")}

    def chat(cfg, model, prompt, images, path, schema=None):
        made.append((model, path, len(images)))
        first, finish = names[images[0]], "stop"
        if model == ORACLE:
            text = descriptions[first] if path == "clip" else (as_list if schema else as_text)(frames[first])
        else:
            text = "no cars, " * 40 if path == "clip" else "A street with trees."
            text = '{"objects": [], "time_of_day": "day", "description": "' + "a road, " * 40 if schema else text
            finish = "stop" if text.endswith("trees.") else "length"
        return {"response": text, "finish_reason": finish, "prompt_tokens": 9, "expected_prompt_tokens": 9,
                "output_tokens": 9, "prompt_s": 0.1, "output_s": 0.1, "total_s": 0.2, "truncated": False}

    monkeypatch.setattr(llm_client, "chat", chat)
    monkeypatch.setattr(llm_client, "embed", lambda cfg, texts: [[text.lower().count(letter) + 0.01 for letter in
                                                                 "abcdefghijklmnopqrstuvwxyz"] for text in texts])
    monkeypatch.setattr(server, "check", lambda cfg: {})
    monkeypatch.setattr(server, "check_last_call", lambda cfg, model, path: None)
    return made


def run(cfg):
    for stage in cfg["run"]["stages"]:
        infer.run_stage(cfg, stage)


def test_a_stopped_run_goes_on_where_it_stopped(cfg, calls):
    run(cfg)
    assert len(calls) == 2 * 2 * 4 + 2 * 2   # 2 models x (2 prompts x 4 frames + 2 clips)
    assert calls[0] == (ORACLE, "frame", 1) and calls[-1] == (BROKEN, "clip", 3)
    run(cfg)
    assert len(calls) == 20   # nothing was left to do
    path = Path(cfg["paths"]["cache"], "answers.jsonl")
    path.write_text(path.read_text()[:-30])   # as if the run was killed while it wrote its last answer
    run(cfg)
    assert len(calls) == 21 and len({row["key"] for row in jsonl.read(path)}) == 20


def test_the_whole_pipeline(cfg, calls):
    run(cfg)
    results = report.evaluate(cfg)
    report.write(cfg, results)

    for prompt in ("frame_free", "frame_json"):
        assert results["systems"][f"{ORACLE}|{prompt}"].items() >= PERFECT.items()
        broken = results["systems"][f"{BROKEN}|{prompt}"]
        assert (broken["empty_rate"], broken["chair_i"], broken["salient_recall"]) == (1, None, 0)
    assert [row["rank"] for row in results["clips"] if row["system"] == f"{ORACLE}|clip"] == [1, 1]
    assert results["systems"]["blind|frame"]["image_dependence"] == 0

    readings = {(row["first"], row["metric"]): row["reading"] for row in results["comparisons"]}
    assert readings[f"{ORACLE}|frame_json", "chair_i"] == "cannot be compared"   # the other model names nothing
    costs = {row["system"]: row for row in results["costs"]}
    assert (costs[f"{BROKEN}|frame_json"]["cut"], costs[f"{BROKEN}|frame_json"]["loop_rate"]) == (4, 1)
    assert (costs[f"{ORACLE}|frame_json"]["ok"], costs[f"{ORACLE}|frame_json"]["loop_rate"]) == (4, 0)
    assert costs[f"{BROKEN}|clip"]["loop_rate"] == 1

    folder = Path(cfg["paths"]["results"])
    text = (folder / "report.md").read_text()
    assert [line for line in text.splitlines() if line.startswith("## ")] == [
        "## 1. The run", "## 2. The evaluation set", "## 3. Results on the frames", "## 4. Scene by scene",
        "## 5. Slices", "## 6. Scene descriptions from the clips",
        "## 7. Do the thresholds matter? Pedestrians only", "## 8. Costs and robustness", "## 9. Three errors",
        "## 10. Limitations"]
    assert "**All answers of" in text and "hallucination cannot be compared" not in text.lower()
    assert "**Rare states.** A sitting pedestrian is clearly visible in only 0 frames" in text
    assert {path.stem for path in (folder / "tables").glob("*.csv")} == {
        "systems", "per_scene", "comparisons", "per_class", "visibility", "clip_retrieval", "sensitivity", "costs"}
    assert len(jsonl.read(folder / "predictions" / "clips.jsonl")) == 2 * 2   # one entry per scene and model
    assert len(jsonl.read(folder / "predictions" / "frames.jsonl")) == 2 * 2 * 4
    assert json.loads((folder / "run_meta.json").read_text())["calls"] == 20


@pytest.mark.skipif(not Path(CFG["paths"]["eval_set"], "manifest.json").exists(), reason="run ./run.sh build first")
def test_the_two_anchors_on_the_50_frames():
    folder = Path(CFG["paths"]["eval_set"])
    tables = {name: jsonl.read(folder / f"{name}.jsonl") for name in ("frames", "objects", "clips")}
    assert report_details.seen_in({"tables": tables}, "sitting", "pedestrian") == "3 frames (2 scenes)"   # D8
    assert report_details.seen_in({"tables": tables}, "parked", "bicycle", "motorcycle") == "7 frames (4 scenes)"
    rows = infer.blind(CFG, tables["frames"], tables["clips"]) + [
        {"system": f"oracle|{prompt_id}", "prompt_id": prompt_id, "frame_ids": [frame["frame_id"]],
         "cleaned": text(frame)}
        for prompt_id, text in (("frame_json", as_list), ("frame_free", as_text)) for frame in tables["frames"]]
    records = report.frame_records(tables, rows)
    for system in ("oracle|frame_json", "oracle|frame_free"):
        assert metrics.score(records[system]).items() >= PERFECT.items()
    blind = metrics.score(records["blind|frame"])
    assert blind["salient_recall"] == 42 / 119 and blind["chair_i"] == 5 / 50 and blind["image_dependence"] == 0
