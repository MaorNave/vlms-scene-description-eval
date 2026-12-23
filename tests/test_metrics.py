"""Test 3: the metrics on cases computed by hand. So far the loop cases of D17; the metrics follow with metrics.py."""
import json

import pytest

from vlm_eval import config, loops

LIMITS = config.load()["loops"]


@pytest.mark.parametrize("before, block, count", [   # the loops of the pilot
    ("12:00 PM, clear, urban road, no pedestrians, ", "no vehicles, ", 182),
    ("Morning, overcast, street, grass, road, sidewalk, ", "people, cars, people, trees, ", 70),
    ("No vehicles in the road, ", "no construction vehicles, ", 80),
])
def test_loop_is_found(before, block, count):
    loop = loops.detect(before + block * count, "length", LIMITS)
    assert loop["block"] == block.replace(",", "").strip()
    assert loop["count"] == count
    assert loops.detect(before + block * count, "stop", LIMITS) is None   # an answer that ended by itself has no loop


def test_loop_with_a_partial_last_copy():
    assert loops.detect("clear, no cars, no cars, no cars, no ca", "length", LIMITS)["count"] == 4
    assert loops.detect("clear, no cars, no cars, no", "length", LIMITS) is None   # two copies and a half


def test_loop_with_a_long_block():   # 30 words, from an answer of SmolVLM2 on a development frame
    before = ("A busy city street with cars, trucks, and buses crossing the intersection. There is a construction "
              "vehicle and a traffic cone in the scene. The pedestrian is walking and the traffic cone is in the middle "
              "of the intersection. ")
    block = ("The traffic cone is in the middle of the intersection. The construction vehicle is in the middle of the "
             "intersection. The pedestrian is walking in the middle of the intersection. ")
    after = "The traffic cone is in the middle of"
    loop = loops.detect(before + block * 3 + after, "length", LIMITS)
    assert len(loop["block"].split()) == 30 and loop["count"] == 3
    assert loops.detect(before + block * 3 + after, "stop", LIMITS) is None
    assert loops.detect(before + block * 2 + after, "length", LIMITS) is None


@pytest.mark.parametrize("text, finish_reason", [
    (json.dumps({"objects": [{"class": "traffic cone", "count": 1, "state": "none"}] * 4, "time_of_day": "night",
                 "description": "Nighttime scene."}), "stop"),
    ("1 car in_traffic, 1 motorcycle in_traffic, 1 car in_traffic", "stop"),
    ("1 car in_traffic, 1 motorcycle in_traffic, 1 car in_traffic", "length"),
])
def test_no_loop(text, finish_reason):
    assert loops.detect(text, finish_reason, LIMITS) is None


def structured(classes, rest=""):
    objects = ", ".join(json.dumps({"class": c, "count": 1, "state": "parked"}) for c in classes)
    return '{"objects": [' + objects + rest


def test_structured_answer_keeps_the_facts_before_the_loop():
    in_description = structured(["car", "bus"], '], "time_of_day": "day", "description": "' + "no vehicles, " * 90)
    review = loops.review(in_description, "length", "frame_json", LIMITS)
    facts = json.loads(review["cleaned"])
    assert review["outcome"] == "cut" and review["loop"]["count"] == 90
    assert [o["class"] for o in facts["objects"]] == ["car", "bus"] and facts["time_of_day"] == "day"

    in_objects = loops.review(structured(["car"] + ["truck"] * 40, ', {"class": "tr'), "length", "frame_json", LIMITS)
    assert [o["class"] for o in json.loads(in_objects["cleaned"])["objects"]] == ["car", "truck"]


def test_structured_answer_cut_without_a_loop():
    cut = loops.review(structured(["car", "bus"], ', {"class": "truck", "cou'), "length", "frame_json", LIMITS)
    assert cut["loop"] is None and [o["class"] for o in json.loads(cut["cleaned"])["objects"]] == ["car", "bus"]


@pytest.mark.parametrize("text, cleaned", [
    ("Day, clear, cars, trees, Cars, " + "no vehicles, " * 40 + "no veh", "Day, clear, cars, trees, no vehicles"),
    ("parked cars, moving cars, moving cars, moving cars, mov", "parked cars, moving cars"),
    ("day, a street with cars and" + " cars and" * 30, "day, a street with cars and"),
    ("day, clear, street, cars, day, pedestr", "day, clear, street, cars"),
])
def test_clip_answer_is_cleaned(text, cleaned):
    assert loops.review(text, "length", "clip", LIMITS)["cleaned"] == cleaned


def test_an_answer_that_ended_by_itself_is_not_changed():
    text = "day, clear, cars, cars"
    assert loops.review(text, "stop", "clip", LIMITS) == {"outcome": None, "loop": None, "cleaned": text}


@pytest.mark.parametrize("text, finish_reason, outcome", [
    (structured(["car"], '], "time_of_day": "day", "description": "A car."}'), "stop", "ok"),
    (structured([], '], "time_of_day": "day", "description": "Empty."}'), "stop", "ok"),
    (structured(["car"], '], "time_of_day": "day", "description": "A car'), "length", "cut"),
    (structured(["car"], ', "time_of_day": "day"}'), "stop", "invalid"),
])
def test_outcomes(text, finish_reason, outcome):
    assert loops.outcome(text, finish_reason) == outcome
