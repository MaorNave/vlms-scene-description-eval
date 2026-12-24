"""The metrics: objects, counts and states per frame (D7, D8), scenes (D9), and the sensitivity analysis (D4).

Every function takes plain rows and returns numbers. A metric without anything to measure is None, never 0.
"""
import math
from statistics import mean

from vlm_eval import nusc_io, taxonomy
from vlm_eval.taxonomy import CLASSES, STATES


def share(part, whole):
    return part / whole if whole else None


# --- one answer against one frame

def cannot_tell(cls, frame, objects):
    """D5: the class has no box of its own in the image, but the annotation does not rule it out either: bicycles at a
    rack are inside the box of the rack, which also covers empty racks, and a rider is inside the box of the cycle."""
    if cls in frame["in_image"]:
        return False
    if cls == "bicycle":
        return nusc_io.RACK in frame["aux"]
    return cls == "pedestrian" and any("cycle.with_rider" in obj["attributes"] for obj in objects)


def resolve(mention, frame, objects):
    """The class a mention counts for, and its verdict. A word with several classes, such as "van", is correct if one of
    them is in the image, and counts for the first one that is."""
    for cls in mention["accepts"]:
        if cls in frame["in_image"]:
            return cls, "correct"
    first = mention["accepts"][0]
    if cannot_tell(first, frame, objects):
        return first, "rider" if first == "pedestrian" else "unverifiable"
    return first, "hallucinated"


def judge(facts, frame, objects):
    """Check the facts of an answer against the ground truth of its frame, class by class."""
    groups, classes = {}, {}
    for mention in facts["mentions"]:
        if not mention["negated"]:
            groups.setdefault(resolve(mention, frame, objects), []).append(mention)
    for (cls, verdict), mentions in groups.items():
        checked = verdict in ("correct", "hallucinated")   # a person who is a rider has no count or state of their own
        count = taxonomy.stated_count(mentions) if checked else None
        in_range = frame["salient"].get(cls, 0) <= (count or 0) <= frame["in_image"].get(cls, 0)
        true = true_states(cls, [name for obj in objects if obj["cls"] == cls for name in obj["attributes"]])
        states = {mention["state"] for mention in mentions if checked and mention["state"] in STATES[cls]}
        classes[cls] = {"verdict": "correct" if verdict == "rider" else verdict, "count": count,
                        "count_ok": None if count is None else in_range,
                        "states": {state: state in true for state in sorted(states)}}
    denied = {mention["cls"] for mention in facts["mentions"] if mention["negated"]}
    said = facts["time_of_day"]
    return {"classes": classes, "omitted": [cls for cls in frame["salient"] if cls not in classes],
            "denied": sorted(cls for cls in denied if cls in frame["salient"] and cls not in classes),
            "time_ok": None if said is None else said == frame["time_of_day"]}


def record(row, frame, objects):
    """An answer with its facts and verdicts. `named` are the classes by the words alone, whatever the image shows."""
    facts = taxonomy.extract(row["prompt_id"], row["cleaned"])
    named = {mention["cls"] for mention in facts["mentions"] if not mention["negated"]}
    return {"system": row["system"], "scene": frame["scene"], "frame": frame, "objects": objects, "facts": facts,
            "named": named, **judge(facts, frame, objects)}


# --- a group of answers of one system: all its frames, or those of one scene

def by_class(records):
    """D7: per class, how often it is named when it is salient (hit) and when it is not in the image (false alarm).

    The image dependence of the class is the difference, or 0 if it is negative. An answer that ignores the image names
    a class equally often in both, so it gets 0. For that the class of a word must not depend on the image: here a
    "van" is always a car.
    """
    rows = {}
    for cls in CLASSES:
        there = [cls in r["named"] for r in records if cls in r["frame"]["salient"]]
        absent = [cls in r["named"] for r in records
                  if cls not in r["frame"]["in_image"] and not cannot_tell(cls, r["frame"], r["objects"])]
        recall = [cls in r["classes"] for r in records if cls in r["frame"]["salient"]]
        rows[cls] = {"salient_pairs": len(there), "recalled": sum(recall), "recall": share(sum(recall), len(recall)),
                     "absent_frames": len(absent), "false_alarms": sum(absent),
                     "false_alarm_rate": share(sum(absent), len(absent)),
                     "image_dependence": max(0.0, mean(there) - mean(absent)) if there and absent else None}
    return rows


def visibility(records):
    """D3: per visibility group, how many (frame, class) pairs there are and how many the answers name."""
    rows = {}
    for group in ("easy", "partly", "hard"):
        named = [cls in r["classes"] for r in records for cls, its_group in r["frame"]["vis_group"].items()
                 if its_group == group]
        rows[group] = {"pairs": len(named), "named": sum(named), "recall": share(sum(named), len(named))}
    return rows


def true_states(cls, attributes):
    """The states that these nuScenes attributes confirm. A person on a stand-up scooter is a pedestrian with the
    attribute of a cycle, which is no state of a pedestrian."""
    return {state for state, names in STATES[cls].items() if set(names) & set(attributes)}


def state_hits(records):
    """D8: for each (frame, class) with a salient object in a known state, whether the answer names the class with the
    state of one of these objects."""
    return [bool(true & set(r["classes"].get(cls, {"states": {}})["states"]))
            for r in records for cls, attributes in r["frame"]["salient_attributes"].items()
            if (true := true_states(cls, attributes))]


def score(records):
    """Every frame metric of a group of answers."""
    checked = [(cls, entry) for r in records for cls, entry in r["classes"].items()
               if entry["verdict"] != "unverifiable"]
    wrong = [sum(entry["verdict"] == "hallucinated" for entry in r["classes"].values()) for r in records]
    counts = [entry["count_ok"] for _, entry in checked if entry["count_ok"] is not None]
    states = [ok for _, entry in checked for ok in entry["states"].values()]
    with_state = [bool(entry["states"]) for cls, entry in checked if STATES[cls]]
    times = [r["time_ok"] for r in records if r["time_ok"] is not None]
    uncheckable = sum(len(set(r["facts"]["unverifiable"])) for r in records) + sum(
        entry["verdict"] == "unverifiable" for r in records for entry in r["classes"].values())
    classes, hits = by_class(records), state_hits(records)
    dependence = [row["image_dependence"] for row in classes.values() if row["image_dependence"] is not None]
    salient = sum(row["salient_pairs"] for row in classes.values())
    return {"frames": len(records), "chair_i": share(sum(wrong), len(checked)),
            "chair_s": share(sum(map(bool, wrong)), len(records)) if checked else None,   # no class named: undefined
            "salient_recall": share(sum(row["recalled"] for row in classes.values()), salient),
            "pedestrian_recall": classes["pedestrian"]["recall"],
            "image_dependence": mean(dependence) if dependence else None,
            "count_accuracy": share(sum(counts), len(counts)), "counts_stated": len(counts),
            "state_precision": share(sum(states), len(states)), "states_stated": len(states),
            "state_recall": share(sum(hits), len(hits)), "state_share": share(sum(with_state), len(with_state)),
            "time_accuracy": share(sum(times), len(times)), "times_stated": len(times),
            "facts_per_frame": share(len(checked) + len(counts) + len(states) + len(times), len(records)),
            "unverifiable_share": share(uncheckable, uncheckable + len(checked)),
            "empty_rate": share(sum(not r["named"] for r in records), len(records)),
            "salient_denied": sum(len(r["denied"]) for r in records)}


# --- clips and thresholds

def cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


def retrieval(vectors, descriptions):
    """D9: for each scene, where its own human description ranks among all of them by similarity to the answer."""
    rows = []
    for scene, vector in vectors.items():
        similarity = {other: cosine(vector, description) for other, description in descriptions.items()}
        others = [value for other, value in similarity.items() if other != scene]
        rows.append({"scene": scene, "similarity": similarity[scene], "margin": similarity[scene] - mean(others),
                     "rank": 1 + sum(value > similarity[scene] for value in others),
                     "closest_scene": max(similarity, key=similarity.get)})
    return rows


def sensitivity(records, tiers):
    """D4: pedestrian recall and count accuracy of one system when "salient" is stricter or looser."""
    rows = {}
    for name, tier in tiers.items():
        required = [sum(obj["cls"] == "pedestrian" and nusc_io.salient(obj, tier) for obj in r["objects"])
                    for r in records]
        named = ["pedestrian" in r["classes"] for r, n in zip(records, required) if n]
        counts = [n <= entry["count"] <= r["frame"]["in_image"].get("pedestrian", 0) for r, n in zip(records, required)
                  if (entry := r["classes"].get("pedestrian")) and entry["count"] is not None]
        rows[name] = {"salient_pairs": len(named), "recall": share(sum(named), len(named)),
                      "count_accuracy": share(sum(counts), len(counts)), "counts_stated": len(counts)}
    return rows
