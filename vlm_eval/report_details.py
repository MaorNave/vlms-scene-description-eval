"""The text of results/report.md, sections 5 to 10: slices, clips, thresholds, costs, examples and limitations."""
from statistics import mean

from vlm_eval import metrics, nusc_io
from vlm_eval.infer import STAGES
from vlm_eval.markdown import CLIP_METRICS, PROMPTS, label, names, number, percent, shorten, split, table

GROUPS = {"easy": "Easy: an object is 80–100% visible", "partly": "Partly hidden: 40–80% visible, indicative",
          "hard": "Hard: no object is salient, a bonus"}


def slice_section(results):
    cfg, systems = results["cfg"], list(results["systems"])
    header, first = [label(cfg, system) for system in systems], systems[0]
    seen = [[title, results["visibility"][first][group]["pairs"],
             *(percent(results["visibility"][system][group]["recall"]) for system in systems)]
            for group, title in GROUPS.items()]
    classes = [[names([cls]), row["salient_pairs"], row["absent_frames"],
                *(f"{percent(own['recall'], 0)} / {percent(own['false_alarm_rate'], 0)}"
                  for own in (results["per_class"][system][cls] for system in systems))]
               for cls, row in results["per_class"][first].items()]
    light = []
    for time in ("day", "night"):
        scores = [metrics.score([record for record in results["records"][system]
                                 if record["frame"]["time_of_day"] == time]) for system in systems]
        scenes = sum(scene["time_of_day"] == time for scene in results["tables"]["scenes"])
        light.append([time.capitalize(), scenes,
                      *(f"{percent(s['salient_recall'], 0)} / {percent(s['chair_i'], 0)}" for s in scores)])
    return f"""## 5. Slices

Recall by visibility:

{table(["(frame, class) pairs", "Pairs", *header], seen)}
By class: how often a class is named when it is salient / when it is not in the image.

{table(["Class", "Frames with it", "Frames without it", *header], classes)}
Day and night, descriptive only: salient recall / CHAIR-i.

{table(["Light", "Scenes", *header], light)}"""


def clip_section(results):
    cfg, clips, scenes = results["cfg"], results["clips"], results["tables"]["scenes"]
    if not clips:
        return "## 6. Scene descriptions from the clips\n\nThe clip answers are not complete yet.\n"
    own, n = {}, len(scenes)
    for row in clips:
        own.setdefault(row["system"], {})[row["scene"]] = row
    rows = [["Chance", percent(1 / n, 0), number((n + 1) / 2, 1), "0.000", ""]]
    rows += [[label(cfg, system), percent(mean(row["rank"] == 1 for row in found.values()), 0),
              number(mean(row["rank"] for row in found.values()), 1),
              number(mean(row["margin"] for row in found.values()), 3),
              number(mean(row["similarity"] for row in found.values()))] for system, found in own.items()]
    models = [system for system in own if not system.startswith("blind")]
    answers = [[scene["scene"], scene["description"],
                *(f"{shorten(own[system][scene['scene']]['answer'])} (rank {own[system][scene['scene']]['rank']})"
                  for system in models)] for scene in scenes if scene["scene"] in own[models[0]]]
    splits = [[CLIP_METRICS[row["metric"]], split(row)] for row in results["comparisons"] if row["first"] in own]
    versus = " – ".join(model["short"] for model in cfg["models"]["vlms"].values())
    return f"""## 6. Scene descriptions from the clips

Each model describes a clip in one line. The test: is the human description of the same scene the closest of the {n} \
to the answer (top-1), and what is its rank? The margin is the similarity to that description minus the mean \
similarity to the others. With {n} scenes this is indicative.

{table(["System", "Top-1 ↑", "Mean rank ↓", "Margin ↑", "Similarity to the own description"], rows)}
{table(["Scene by scene", versus], splits)}
{table(["Scene", "Human description", *(label(cfg, system) for system in models)], answers)}"""


def ranking(cfg, found):
    """D4: does another threshold change which model is ahead on pedestrians?"""
    models, changes = list(cfg["models"]["vlms"]), []

    def ahead(tier, prompt, field):   # 1: the first model, -1: the second, 0: none
        a, b = (found[f"{model}|{prompt}"][tier][field] for model in models)
        return 0 if None in (a, b) else (a > b) - (a < b)

    for prompt in STAGES["frames"]:
        for field, title in (("recall", "recall"), ("count_accuracy", "counts")):
            if all(f"{model}|{prompt}" in found for model in models):
                changes += [f"{title} with {PROMPTS[prompt]} ({tier.replace('_', ' ')})" for tier in cfg["tiers"]
                            if ahead(tier, prompt, field) != ahead("default", prompt, field)]
    if changes:
        return f"Which model is ahead changes for {'; '.join(changes)}, and in no other case."
    return "The same model is ahead under every variant, for recall and for counts, with both prompts."


def sensitivity_section(results):
    cfg, systems, found = results["cfg"], list(results["systems"]), results["sensitivity"]
    rows = [["without the LiDAR rule" if tier == "no_lidar" else tier, found[systems[0]][tier]["salient_pairs"],
             *(f"{percent(found[system][tier]['recall'], 0)} / {percent(found[system][tier]['count_accuracy'], 0)}"
               for system in systems)] for tier in cfg["tiers"]]
    return f"""## 7. Do the thresholds matter? Pedestrians only

"Salient" rests on thresholds for visibility, distance, size and LiDAR points. Here they move for pedestrians, the \
class that is most costly to miss. Each cell gives the pedestrian recall / the share of right pedestrian counts.

{table(["Thresholds", "Salient pedestrian pairs", *(label(cfg, system) for system in systems)], rows)}
{ranking(cfg, found)} The hallucination rate does not depend on the thresholds: it compares the answers with \
everything that is in the image, and the thresholds only move objects between salient and visible.
"""


def cost_section(results):
    def rate(value):
        return "–" if value is None else percent(value, 0)

    rows = [[label(results["cfg"], row["system"]), row["calls"], number(row["mean_s"], 1), number(row["p90_s"], 1),
             number(row["mean_output_tokens"], 0), number(row["total_min"], 1), rate(row["loop_rate"]),
             rate(row["empty_rate"]), "–" if row["ok"] is None else f"{row['ok']} / {row['cut']} / {row['invalid']}",
             rate(row["strict_parse_rate"])] for row in results["costs"]]
    header = ["System", "Calls", "Seconds per call, mean", "90th percentile", "Output tokens, mean", "Minutes in total",
              "Loops", "Empty answers", "P2: ok / cut / invalid", "Valid JSON"]
    return f"""## 8. Costs and robustness

{table(header, rows)}
- The {results['meta']['calls']} calls took {results['meta']['minutes']['total']:.1f} minutes in total.
- **Loop**: the answer repeats a block of words up to its output limit. It is cut after the first copy and then \
scored. The rate describes the answers and does not decide which system is better.
- **P2 outcomes**: ok = ended by itself with valid JSON; cut = stopped at the output limit, where the objects before \
the cut are scored; invalid = ended by itself without valid JSON, which is the only real format failure.
"""


def invented(record):
    return [cls for cls, entry in record["classes"].items() if entry["verdict"] == "hallucinated"]


def tallest_pedestrian(record):
    return max((obj["height_px"] for obj in record["objects"] if obj["cls"] == "pedestrian" and obj["salient"]),
               default=0)


def wrong_states(record):
    return {cls: [state for state, right in entry["states"].items() if not right]
            for cls, entry in record["classes"].items()
            if cls in record["frame"]["salient_attributes"] and not all(entry["states"].values())}


def example_section(results):
    """Three errors, chosen by rule: the most invented classes, the tallest missed pedestrian, the most wrong states."""
    cfg = results["cfg"]
    said = {(row["system"], row["frame_ids"][0]): row["cleaned"] for row in results["rows"]}
    records = [record for system, group in results["records"].items() if system != "blind|frame" for record in group]

    def show(record):
        frame, text = record["frame"], said[record["system"], record["frame"]["frame_id"]]
        answer = f'"{shorten(text, 400)}"' if "free" in record["system"] else f"a list with {names(record['classes'])}"
        return (f"{label(cfg, record['system'])}, {record['scene']} at {frame['t_sec']} s (frame "
                f"`{frame['frame_id']}`). The answer: {answer}.").replace('.".', '."')

    texts = []
    if records and invented(worst := max(records, key=lambda record: len(invented(record)))):
        texts.append(f"**Invented objects.** {show(worst)} Not in the image: {names(invented(worst))}. In the image: "
                     f"{names(worst['frame']['in_image'])}.")
    if missed := [record for record in records if "pedestrian" in record["omitted"]]:
        worst = max(missed, key=tallest_pedestrian)
        texts.append(f"**A missed pedestrian.** {show(worst)} Clearly visible pedestrians: "
                     f"{worst['frame']['salient']['pedestrian']}. The tallest takes up "
                     f"{percent(tallest_pedestrian(worst) / nusc_io.HEIGHT, 0)} of the height of the image.")
    if wrong := [record for record in records if wrong_states(record)]:
        worst = max(wrong, key=lambda record: len(wrong_states(record)))
        true = {cls: names(attribute.split(".")[1] for attribute in attributes)
                for cls, attributes in worst["frame"]["salient_attributes"].items()}
        texts.append(f"**Wrong states.** {show(worst)} " + " ".join(
            f"It says {names([cls])}: {names(states)}, and the annotation says {true[cls]}."
            for cls, states in wrong_states(worst).items()))
    return "## 9. Three errors\n\n" + "\n".join(f"{i}. {text}" for i, text in enumerate(texts, 1)) + "\n"


def seen_in(results, state, *classes):
    scenes = [frame["scene"] for frame in results["tables"]["frames"] if any(
        state in metrics.true_states(cls, frame["salient_attributes"].get(cls, ())) for cls in classes)]
    return f"{len(scenes)} frames ({len(set(scenes))} scenes)"


def limits_section(results):
    n, per_class = len(results["tables"]["scenes"]), next(iter(results["per_class"].values()))
    small = {cls: row["salient_pairs"] for cls, row in per_class.items() if 0 < row["salient_pairs"] < 10}
    few = (f"- **Small classes.** {len(small)} classes ({names(small)}) are salient in only {min(small.values())} to "
           f"{max(small.values())} frames each, so one frame moves their recall by {100 / max(small.values()):.0f} to "
           f"{100 / min(small.values()):.0f} points.\n" if small else "")
    return f"""## 10. Limitations

- **Sample size.** The {n} scenes are the independent units, whether a scene contributes 5 frames or a 10-frame clip, \
so only consistent differences can be detected.
{few}- **Rare states.** A sitting pedestrian is clearly visible in only {seen_in(results, "sitting", "pedestrian")}, \
and a parked bicycle or motorcycle in {seen_in(results, "parked", "bicycle", "motorcycle")}, so what the state scores \
say about them is indicative.
- **Free text** is read with a word table and a few rules. A paraphrase that the table does not know is missed. \
So is a state that "and", "with" or a comma separates from its object ("a bus and a car driving" gives a state to the \
car only), so the state recall of P1 is a lower bound.
- **Visibility** is annotated over all six cameras together, not for the one camera that the models see.
- **The human descriptions** are short and partial. Some describe the view ahead where the evaluation uses a side \
camera, most of all in scene-0757. This limits what the clip test can show.
- **Cut answers.** An answer that loops or stops at its limit is scored on what came before; section 8 says how often \
this happened.
"""
