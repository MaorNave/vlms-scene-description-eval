"""Test 5: the pipeline against the real models. Every image of a call is read, no prompt is cut, the answer is stored
with its timings, and a structured answer can be parsed or recovered. How an answer ends is not checked: a loop is
behavior of the model, which D17 measures, not a fault of the pipeline."""
import json

import pytest

from vlm_eval import config, infer, jsonl, server, smoke

pytestmark = pytest.mark.server
CFG = config.load()


@pytest.fixture(scope="module")
def development_set():
    server.check(CFG)
    return smoke.development_set(CFG)


@pytest.mark.parametrize("prompt_id", ["frame_json", "clip"])
@pytest.mark.parametrize("model", CFG["models"]["vlms"])
def test_call(development_set, tmp_path, model, prompt_id):
    frames, clip = development_set
    item = clip if prompt_id == "clip" else frames[0]
    assert len(item["images"]) == (10 if prompt_id == "clip" else 1)

    jsonl.append(tmp_path / "answers.jsonl", infer.ask(CFG, model, prompt_id, item))
    row, = jsonl.read(tmp_path / "answers.jsonl")

    assert row["prompt_tokens"] == row["expected_prompt_tokens"]
    assert not row["truncated"]
    assert row["finish_reason"] in ("stop", "length") and row["output_tokens"] > 0
    assert row["prompt_s"] > 0 and row["total_s"] >= row["prompt_s"] + row["output_s"] - 0.1
    if prompt_id == "frame_json":
        assert isinstance(json.loads(row["cleaned"])["objects"], list)
