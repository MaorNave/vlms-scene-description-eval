"""Test 1: sentences with known facts. One case or more for every rule of the taxonomy and of the extractor."""
import json

import pytest

from vlm_eval import taxonomy


def summary(text):
    """The facts of a sentence in short: {class or classes: (count, state)}, and the negated classes."""
    mentions = taxonomy.from_text(text)["mentions"]
    return ({"/".join(m["accepts"]): (m["count"], m["state"]) for m in mentions if not m["negated"]},
            {m["cls"] for m in mentions if m["negated"]})


@pytest.mark.parametrize("text, mentions", [
    ("A cyclist rides past parked cars.", {"bicycle": (1, "ridden"), "car": (None, "parked")}),
    ("A man on a scooter waits at the light.", {"motorcycle/pedestrian": (1, "ridden")}),
    ("Two vans and a pickup are parked.", {"car/truck": (2, None), "truck": (1, "parked")}),
    ("A row of bikes in a rack.", {"bicycle": (None, None)}),
    ("Orange traffic cones and a water barrier.", {"traffic_cone": (None, None), "barrier": (1, None)}),
    ("A dump truck next to an excavator.", {"truck": (1, None), "construction_vehicle": (1, None)}),
    ("A woman pushing a stroller.", {"pedestrian": (1, None)}),
    ("A police car and an ambulance.", {"car": (1, None)}),
    ("A man in a red shirt riding a bicycle near a woman.", {"bicycle": (1, "ridden"), "pedestrian": (1, None)}),
    ("Three people on motorcycles are waiting.", {"motorcycle": (3, "ridden")}),
    ("A rider next to a minibus.", {"motorcycle/bicycle": (1, "ridden"), "bus/car": (1, None)}),
    ("A person on a segway.", {"pedestrian": (1, None)}),
    ("Two construction workers stand by a cement mixer.",
     {"pedestrian": (2, "standing"), "construction_vehicle": (1, None)}),
    ("A few cars, several trucks, many people and lots of cones.",
     {"car": (None, None), "truck": (None, None), "pedestrian": (None, None), "traffic_cone": (None, None)}),
    ("12 large white parked cars, a group of people crossing.",
     {"car": (12, "parked"), "pedestrian": (None, "walking")}),
    ("A person waiting near a bus, a car stopped at the corner.",
     {"pedestrian": (1, "standing"), "bus": (1, None), "car": (1, "in_traffic")}),
    ("A person sitting next to a parked motorcycle.", {"pedestrian": (1, "sitting"), "motorcycle": (1, "parked")}),
    ("Heavy traffic: many vehicles near a bus stop, a pedestrian crossing and a bike lane.", {}),
    ("The road is seen from a car.", {}),
])
def test_mentions(text, mentions):
    assert summary(text) == (mentions, set())


@pytest.mark.parametrize("text, mentions, negated", [
    ("There are no pedestrians on the street.", set(), {"pedestrian"}),
    ("No cars, trucks, or cyclists are visible, and a bus is parked.", {"bus"}, {"car", "truck", "bicycle"}),
    ("There are no other cars or pedestrians, but a truck is ahead.", {"truck"}, {"car", "pedestrian"}),
    ("No pedestrians, cars are parked along the road.", {"car"}, {"pedestrian"}),
    ("A road without buses and with a car.", {"car"}, {"bus"}),
    ("There aren't any barriers.", set(), {"barrier"}),
])
def test_negation(text, mentions, negated):
    found, not_there = summary(text)
    assert (set(found), not_there) == (mentions, negated)


def test_the_example_of_the_design():
    text = ("A daytime street with two parked cars on the right, a bus approaching, and several pedestrians walking. "
            "No cyclists are visible.")
    assert summary(text) == ({"car": (2, "parked"), "bus": (1, "in_traffic"), "pedestrian": (None, "walking")},
                             {"bicycle"})
    assert taxonomy.from_text(text)["time_of_day"] == "day"


def test_nouns_that_cannot_be_checked():
    facts = taxonomy.from_text("A metal fence along the sidewalk and a crane. No trees, a traffic light, a guardrail.")
    assert facts["mentions"] == []
    assert facts["unverifiable"] == ["fence", "sidewalk", "crane", "traffic light", "guardrail"]


@pytest.mark.parametrize("text, time_of_day", [
    ("A quiet street at night.", "night"), ("The sky is dark and there are trees.", "night"),
    ("A sunny street.", "day"), ("A dark blue car in daylight.", "day"), ("A dark car on a road.", None),
    ("Cars on a road.", None),
])
def test_time_of_day(text, time_of_day):
    assert taxonomy.from_text(text)["time_of_day"] == time_of_day


@pytest.mark.parametrize("text, count", [
    ("Three people cross the street. A man pulls a suitcase. A woman walks.", 3),   # the same people, described again
    ("A man is crossing the street with a woman and a child.", 3),
    ("Several people cross. A man waits.", None),
    ("The people cross. The man waits.", None),
    ("A man waits. The man wears a hat.", 1),
])
def test_count_of_a_class_named_more_than_once(text, count):
    assert taxonomy.stated_count(taxonomy.from_text(text)["mentions"]) == count


def test_structured_answer():
    objects = [{"class": "construction vehicle", "count": 2, "state": "parked"},
               {"class": "car", "count": 1, "state": "parked"}, {"class": "car", "count": 3, "state": "in_traffic"},
               {"class": "traffic cone", "count": 4, "state": "in_traffic"},   # a cone has no state
               {"class": "bicycle", "count": 1, "state": "walking"}]           # nor does a bicycle walk
    facts = taxonomy.from_json(json.dumps({"objects": objects, "time_of_day": "night", "description": "Two buses."}))
    assert [(m["cls"], m["count"], m["state"]) for m in facts["mentions"]] == [
        ("construction_vehicle", 2, "parked"), ("car", 1, "parked"), ("car", 3, "in_traffic"),
        ("traffic_cone", 4, None), ("bicycle", 1, None)]
    assert taxonomy.stated_count([m for m in facts["mentions"] if m["cls"] == "car"]) == 4
    assert facts["time_of_day"] == "night"
    empty = {"mentions": [], "time_of_day": None, "unverifiable": []}
    assert taxonomy.from_json("not JSON") == taxonomy.from_json("[]") == empty
