"""Test 3: the metrics, and the detector of loops, on cases computed by hand."""
import json

import pytest

from vlm_eval import build_set, comparisons, config, loops, metrics
from vlm_eval.taxonomy import CLASSES

LIMITS, TIERS = config.load()["loops"], config.load()["tiers"]


def obj(cls, attribute=None, salient=True, **facts):
    return {"cls": cls, "salient": salient, "attributes": [attribute] if attribute else [], "visibility": 4,
            "depth_m": 10, "height_px": 100 if salient else 10, "lidar_pts": 5} | facts


def answer(*objects, time_of_day="day"):
    """A structured answer that lists (class, count, state)."""
    items = [{"class": cls.replace("_", " "), "count": count, "state": state} for cls, count, state in objects]
    return json.dumps({"objects": items, "time_of_day": time_of_day, "description": ""})


def scored(text, *objects, time_of_day="day", racks=0, scene="scene"):
    """The record of one answer on a frame with these objects. Text that is not JSON is read as free text."""
    frame = {"scene": scene, "time_of_day": time_of_day, "aux": {"bicycle_rack": racks} if racks else {},
             **build_set.ground_truth(objects)}
    row = {"system": "test", "prompt_id": "frame_json" if text.startswith("{") else "frame_free", "cleaned": text}
    return metrics.record(row, frame, objects)


STREET = (obj("car", "vehicle.parked"), obj("car", "vehicle.moving"), obj("car", "vehicle.parked", salient=False),
          obj("pedestrian", "pedestrian.moving"), obj("traffic_cone"), obj("bus", "vehicle.moving", salient=False))


def test_perfect_answer():
    right = answer(("car", 2, "parked"), ("pedestrian", 1, "walking"), ("traffic_cone", 1, "none"))
    result = metrics.score([scored(right, *STREET),
                            scored(answer(("truck", 1, "parked")), obj("truck", "vehicle.parked"))])
    assert (result["chair_i"], result["chair_s"], result["empty_rate"], result["unverifiable_share"]) == (0, 0, 0, 0)
    for name in ("salient_recall", "pedestrian_recall", "image_dependence", "count_accuracy", "state_precision",
                 "state_recall", "state_share", "time_accuracy"):
        assert result[name] == 1
    assert result["facts_per_frame"] == (3 + 3 + 2 + 1 + 1 + 1 + 1 + 1) / 2   # classes, counts, states, day or night


def test_empty_answer():
    result = metrics.score([scored(answer(), *STREET)])
    assert result["chair_i"] is None and result["chair_s"] is None   # shown as n/a, not as 0% hallucination
    assert result["count_accuracy"] is None and result["state_precision"] is None
    assert (result["empty_rate"], result["salient_recall"], result["state_recall"]) == (1, 0, 0)


def test_answer_with_everything_wrong():
    wrong = answer(("truck", 2, "parked"), ("bicycle", 1, "ridden"), time_of_day="night")
    result = metrics.score([scored(wrong, *STREET)])
    assert (result["chair_i"], result["chair_s"]) == (1, 1)
    for name in ("salient_recall", "count_accuracy", "state_precision", "state_recall", "time_accuracy"):
        assert result[name] == 0


def test_the_example_of_level_1():   # scene-0061 at 10.1 s, in the design
    in_image = (obj("car", "vehicle.moving"), obj("truck", "vehicle.moving"), obj("barrier"), obj("traffic_cone"),
                obj("construction_vehicle", "vehicle.moving"))
    record = scored("A van, an excavator, barriers, a bus and pedestrians.", *in_image)
    assert {cls: entry["verdict"] for cls, entry in record["classes"].items()} == {
        "car": "correct", "construction_vehicle": "correct", "barrier": "correct", "bus": "hallucinated",
        "pedestrian": "hallucinated"}
    assert sorted(record["omitted"]) == ["traffic_cone", "truck"]
    result = metrics.score([record])
    assert (result["chair_i"], result["chair_s"], result["salient_recall"]) == (2 / 5, 1, 3 / 5)


def test_the_example_of_level_2():   # the same frame: an omitted class is a miss of the state recall
    in_image = (obj("car", "vehicle.moving"), obj("truck", "vehicle.stopped"),
                obj("construction_vehicle", "vehicle.moving"))
    result = metrics.score([scored(answer(("car", 1, "in_traffic"), ("construction_vehicle", 1, "parked")), *in_image)])
    assert (result["state_precision"], result["state_recall"]) == (1 / 2, 1 / 3)


@pytest.mark.parametrize("count, right", [(2, False), (3, True), (20, True), (21, False)])
def test_count_between_salient_and_visible(count, right):
    cones = [obj("traffic_cone")] * 3 + [obj("traffic_cone", salient=False)] * 17
    assert scored(answer(("traffic_cone", count, "none")), *cones)["classes"]["traffic_cone"]["count_ok"] is right


def test_a_state_of_an_object_that_is_not_salient_counts_for_precision_only():
    in_image = (obj("car", "vehicle.moving"), obj("car", "vehicle.parked", salient=False))
    result = metrics.score([scored(answer(("car", 1, "parked")), *in_image)])
    assert (result["state_precision"], result["state_recall"]) == (1, 0)


@pytest.mark.parametrize("in_image, cls, verdict", [
    ("car", "car", "correct"), ("truck", "truck", "correct"), ("bus", "car", "hallucinated")])
def test_a_van_is_a_car_or_a_truck(in_image, cls, verdict):
    assert scored("A white van.", obj(in_image))["classes"][cls]["verdict"] == verdict


def test_a_bicycle_at_a_rack_cannot_be_checked():
    named, silent = scored("A car and a bicycle.", obj("car"), racks=1), scored("A car.", obj("car"), racks=1)
    assert named["classes"]["bicycle"] == {"verdict": "unverifiable", "count": None, "count_ok": None, "states": {}}
    result = metrics.score([named])
    assert (result["chair_i"], result["chair_s"], result["unverifiable_share"]) == (0, 0, 1 / 2)
    assert metrics.by_class([named, silent])["bicycle"]["absent_frames"] == 0   # nor does it count as a false alarm
    assert scored("A bicycle.", obj("bicycle"), racks=1)["classes"]["bicycle"]["verdict"] == "correct"


def test_a_person_may_be_the_rider_of_a_cycle():
    ridden, parked = obj("bicycle", "cycle.with_rider"), obj("bicycle", "cycle.without_rider")
    assert scored("A person.", ridden)["classes"]["pedestrian"]["verdict"] == "correct"
    assert scored("A person.", parked)["classes"]["pedestrian"]["verdict"] == "hallucinated"


def test_a_person_on_a_stand_up_scooter_has_no_state_to_check():   # a pedestrian with the attribute of a cycle
    result = metrics.score([scored("A walking person.", obj("pedestrian", "cycle.with_rider"))])
    assert (result["state_recall"], result["state_precision"]) == (None, 0)


FRAMES = [(obj("car"), obj("bus")), (obj("car"), obj("pedestrian")), (obj("bus"), obj("truck")), (obj("bicycle"),)]


@pytest.mark.parametrize("text", [
    "car", "A white van.", "A scooter, a van and a rider.", answer(), answer(*((cls, 1, "none") for cls in CLASSES))])
def test_an_answer_that_ignores_the_image_has_no_image_dependence(text):
    assert metrics.score([scored(text, *objects) for objects in FRAMES])["image_dependence"] == 0


def test_image_dependence():
    truth = [scored(answer(*((o["cls"], 1, "none") for o in objects)), *objects) for objects in FRAMES]
    assert metrics.score(truth)["image_dependence"] == 1
    # car: named in 1 of the 2 frames that have it and in 1 of the 2 that do not; bus: only where it is not, so below 0
    mixed = [scored(answer(*((cls, 1, "none") for cls in said)), *objects)
             for said, objects in zip((["car"], ["bus"], ["car"], []), FRAMES)]
    rows = metrics.by_class(mixed)
    assert rows["car"]["image_dependence"] == 0 and rows["bus"]["image_dependence"] == 0
    assert (rows["bus"]["recall"], rows["bus"]["false_alarm_rate"]) == (0, 1 / 2)
    hidden = scored(answer(), obj("car", salient=False))   # in the image but not salient: left out for its class
    assert metrics.by_class([hidden])["car"]["absent_frames"] == metrics.by_class([hidden])["car"]["salient_pairs"] == 0


@pytest.mark.parametrize("wins, losses, chance", [
    (9, 1, 0.0215), (8, 2, 0.1094), (7, 3, 0.3438), (5, 5, 1), (0, 0, 1)])
def test_sign_test(wins, losses, chance):
    assert comparisons.sign_test(wins, losses) == pytest.approx(chance, abs=1e-4)


def test_comparison_scene_by_scene():
    first, second = {str(i): 0.1 for i in range(10)}, {str(i): 0.2 for i in range(10)}
    assert comparisons.compare(first, second, sign=-1) | {"chance": 0} == {
        "wins": 10, "losses": 0, "ties": 0, "chance": 0, "reading": "consistent"}
    second |= {"0": 0.1, "1": None}   # equal, and a scene in which the second system names no class
    result = comparisons.compare(first, second, sign=-1)
    assert (result["wins"], result["ties"], result["reading"]) == (8, 2, "trend")
    nothing = comparisons.compare(first, dict.fromkeys(first), sign=-1)
    assert (nothing["ties"], nothing["reading"]) == (10, "cannot be compared")


def test_which_prompt_is_better():
    def split(wins, losses):
        return comparisons.compare({i: int(i < wins) for i in range(10)}, {i: int(i >= 10 - losses) for i in range(10)})

    for hallucination, recall, verdict in (
            (split(9, 1), split(5, 5), "P1 wins"), (split(1, 9), split(5, 5), "P2 wins"),
            (split(9, 1), split(1, 9), "a trade-off: P1 hallucinates less"),
            (split(1, 9), split(8, 2), "a trade-off: P2 hallucinates less"), (split(6, 4), split(1, 9), "no winner")):
        assert comparisons.prompt_verdict(hallucination, recall, ("P1", "P2")).startswith(verdict)


def test_retrieval():
    human = {"a": [1, 0, 0], "b": [0, 1, 0], "c": [0, 0, 1]}
    found = {row["scene"]: row for row in metrics.retrieval({"a": [1, 0, 0], "b": [2, 1, 0], "c": [0, 0, 3]}, human)}
    assert [found[scene]["rank"] for scene in "abc"] == [1, 2, 1]
    assert found["a"]["margin"] == 1 and found["b"]["closest_scene"] == "a"
    same = metrics.retrieval(dict.fromkeys(human, [3, 2, 1]), human)   # one sentence for every scene is at chance
    assert sum(row["rank"] == 1 for row in same) == 1 and sum(row["rank"] for row in same) == 1 + 2 + 3
    assert sum(row["margin"] for row in same) == pytest.approx(0)


def test_thresholds_change_what_is_required():
    near, far = obj("pedestrian", depth_m=10), obj("pedestrian", depth_m=45)   # 45 m is too far for the strict tier
    records = [scored(answer(("pedestrian", 1, "walking")), near, far), scored(answer(), far)]
    rows = metrics.sensitivity(records, TIERS)
    assert rows["default"] == {"salient_pairs": 2, "recall": 1 / 2, "count_accuracy": 0, "counts_stated": 1}
    assert rows["strict"] == {"salient_pairs": 1, "recall": 1, "count_accuracy": 1, "counts_stated": 1}


# --- D17: loops, cleaning and outcomes


@pytest.mark.parametrize("before, block, count", [   # loops of real answers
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
              "vehicle and a traffic cone in the scene. The pedestrian is walking and the traffic cone is in the "
              "middle of the intersection. ")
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
