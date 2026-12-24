"""The text of results/report.md, sections 1 to 4: the run, the evaluation set, the results and the comparisons.

Every number and every reading comes from the results. Sections 5 to 10 are in report_details.py.
"""
from vlm_eval import comparisons, report_details
from vlm_eval.markdown import METRICS, PROMPTS, label, number, percent, short_name, split, table


def run_section(results):
    cfg, meta = results["cfg"], results["meta"]
    docker, minutes, limits = meta.get("docker", {}), meta["minutes"], cfg["decoding"]["max_tokens"]
    rows = [[model["name"], f"`{model['file']}` with its vision file and its own chat template"]
            for model in cfg["models"]["vlms"].values()]
    rows += [["Server", f"llama.cpp {cfg['server']['build']} in Docker, on CPU"],
             ["Machine", f"Docker with {docker.get('cpus', '?')} CPUs and {docker.get('memory_gb', '?')} GB of memory"],
             ["Decoding", f"temperature 0, seed {cfg['decoding']['seed']}, no penalties; at most {limits['frame']} "
                          f"tokens per frame answer and {limits['clip']} per clip answer"],
             ["Calls", f"{meta['calls']}, in {minutes['total']:.1f} minutes: {minutes['frames']:.1f} for the frames "
                       f"and {minutes['clips']:.1f} for the clips"],
             ["Date", meta["date"]]]
    cut = [f"{label(cfg, row['system'])} on {row['scene']}" for row in results["rows"] if row["truncated"]]
    text = (f"{len(cut)} prompts were truncated and are not scored: {', '.join(cut)}." if cut else
            "Every image of every call was read: no prompt was truncated.")
    return f"""## 1. The run

{table(["", ""], rows)}
{text} File hashes, the prompts' hashes, the embedding model of section 6 and every setting that the server reports \
are in `run_meta.json`.
"""


def set_section(results):
    manifest, width = results["manifest"], str(results["cfg"]["image"]["width"])
    facts, check = manifest["facts"], manifest["representativeness"]
    groups, kept = facts["visibility_groups"], manifest["resize"]["share_of_at_least_one_patch"][width]
    rows = [[name.capitalize(), f"{check[name]['tvd']:.3f}",
             f"{check[name]['random_median']:.3f} / {check[name]['random_p90']:.3f}",
             percent(check[name]["share_of_draws_further"], 0)] for name in ("visibility", "depth", "class")]
    mix = {name: " / ".join(percent(value, 0) for value in check["visibility"][name]) for name in ("set", "pool")}
    header = ["Distribution", "Distance of the set", "Random sets: median / 90th percentile",
              "Share of random sets further away"]
    return f"""## 2. The evaluation set

- {manifest['rows']['scenes']} scenes, one front camera per scene. {manifest['rows']['frames']} frames go to the \
models one by one, and each scene also goes in as one clip of {len(results['tables']['clips'][0]['frame_ids'])} \
frames.
- {facts['salient_pairs']} (frame, class) pairs are salient: the class is clearly visible, so an answer has to name \
it. {facts['salient_pedestrian_pairs']} of them are pedestrians, and {facts['pairs_with_a_state']} have a state to \
check.
- By visibility: {groups['easy']} easy pairs and {groups['partly']} partly hidden ones. {groups['hard']} more are \
hard (far, tiny or mostly hidden) and never required.
- {facts['frames_with_a_rack']} frames show a bicycle rack, {facts['frames_with_a_rack_and_no_bicycle']} of them \
without an annotated bicycle. A bicycle named there cannot be checked.
- At the input width of {width} pixels, {percent(kept['salient'])} of the salient objects and \
{percent(kept['salient_pedestrian'])} of the salient pedestrians cover at least one image patch.

Is the set representative? Its {check['set_boxes']} boxes are compared with the {check['pool_boxes']} boxes of all \
{check['pool_images']} images of the front cameras. The distance is the total variation distance (0 = the same \
distribution, 1 = no overlap). Random sets of the same structure show what is normal.

{table(header, rows)}
Visibility of the boxes (0–40 / 40–60 / 60–80 / 80–100%): {mix['set']} in the set and {mix['pool']} in all the images.
"""


def main_table(results):
    header = ["System", "CHAIR-i ↓", "CHAIR-s ↓", "Salient recall ↑", "Pedestrian recall ↑", "Image dependence ↑",
              "Counts ↑", "States, precision ↑", "States, recall ↑", "Day or night ↑", "Empty answers"]
    return table(header, [
        [label(results["cfg"], system), percent(s["chair_i"]), percent(s["chair_s"]), percent(s["salient_recall"]),
         percent(s["pedestrian_recall"]), number(s["image_dependence"]), percent(s["count_accuracy"]),
         percent(s["state_precision"]), percent(s["state_recall"]), percent(s["time_accuracy"]),
         percent(s["empty_rate"], 0)] for system, s in results["systems"].items()])


def results_section(results):
    cfg, systems = results["cfg"], results["systems"]
    empty = "".join(f"- **All answers of {label(cfg, system)} are empty**, so its hallucination metrics do not apply.\n"
                    for system, s in systems.items() if s["empty_rate"] == 1)
    said = [[label(cfg, system), number(s["facts_per_frame"], 1), percent(s["unverifiable_share"], 0),
             s["counts_stated"], s["states_stated"], percent(s["state_share"], 0), s["times_stated"],
             s["salient_denied"]] for system, s in systems.items()]
    header = ["System", "Checkable facts per frame", "Nouns that cannot be checked", "Counts stated", "States stated",
              "Named classes with a state", "Day or night stated", "Salient classes denied"]
    return f"""## 3. Results on the frames

All systems answered the same {next(iter(systems.values()))['frames']} frames. ↓: lower is better, ↑: higher is better.

{main_table(results)}
- **CHAIR-i**: of the classes that the answers name, the share that is not in the image. **CHAIR-s**: the share of \
frames with at least one such class.
- **Salient recall**: of the clearly visible classes, the share that the answers name.
- **Image dependence**: how much more often a class is named when it is there than when it is not, averaged over the \
classes. Any answer that ignores the image scores 0, and the ground truth scores 1.
- **Counts**: the share of stated numbers that lie between the salient and the visible count.
- **States**: the share of stated states that an object of that class has (precision), and the share of salient \
classes named with a right state (recall, where a class that is not named is a miss).
- A count or a state of a class that is not in the image is wrong. n/a: there is nothing to measure.
{empty}
How to read the scores: the blind row is the floor, and a model has to beat it clearly. The ceiling is the ground \
truth itself. Fed in as an answer, it scores 100% on every frame metric and finds its own scene for every clip; this \
is test 4, which passed before this report was written.

How much the answers say:

{table(header, said)}"""


def comparison_section(results):
    cfg, found = results["cfg"], {}
    for row in results["comparisons"]:
        if row["metric"] in METRICS:
            found.setdefault((row["first"], row["second"]), {})[row["metric"]] = row
    models = [pair for pair in found if short_name(cfg, pair[0]) != short_name(cfg, pair[1])]
    prompts = [pair for pair in found if pair not in models]

    def splits(headers, pairs):
        return table(["Metric", *headers], [[title, *(split(found[pair][metric]) for pair in pairs)]
                                            for metric, title in METRICS.items()])

    by_model = splits([f"{short_name(cfg, first)} – {short_name(cfg, second)}, {PROMPTS[first.split('|')[1]]}"
                       for first, second in models], models)
    by_prompt = splits([f"P1 – P2, {short_name(cfg, first)}" for first, _ in prompts], prompts)
    verdicts = "".join(f"- {short_name(cfg, pair[0])}: " + comparisons.prompt_verdict(
        found[pair]["chair_i"], found[pair]["salient_recall"], ("P1", "P2")) + ".\n" for pair in prompts)
    return f"""## 4. Scene by scene

The frames of one scene are alike, so the scene is the unit of comparison. Each cell gives the number of scenes in \
which the first system is better, then the number for the second, without the tied scenes. The percentage is the \
chance of a split this lopsided if the two were equal (sign test). A scene in which a system names no class is a tie \
for hallucination.

The reading was fixed before the run and counts all 10 scenes: 9 or 10 won are a consistent difference, 8 are a \
trend, and 7 or fewer allow no conclusion. With ties it is stricter than the percentage: 6–0 with 4 tied scenes is no \
conclusion, although such a split is rare by chance.

The two models with the same prompt:

{by_model}
The two prompts with the same model:

{by_prompt}
Which prompt is better? The rule was fixed before the run: the hallucination rate decides, and salient recall is the \
guard, so a win on one at the cost of the other is a trade-off.

{verdicts}"""


def report(results):
    details = report_details
    sections = (run_section, set_section, results_section, comparison_section, details.slice_section,
                details.clip_section, details.sensitivity_section, details.cost_section, details.example_section,
                details.limits_section)
    models = " and ".join(model["name"] for model in results["cfg"]["models"]["vlms"].values())
    rows = results["manifest"]["rows"]
    return f"""# How well do two small models describe driving scenes?

{models} describe the same {rows['scenes']} scenes of nuScenes v1.0-mini: {rows['frames']} single frames with two \
prompts (P1 asks for free text, P2 for a JSON list of objects), and one clip per scene. The frame answers are checked \
against the annotated objects, and the clip answers against the human description of the scene. The reasons behind \
every choice are in `DESIGN_SUMMARY.md`.

""" + "\n".join(section(results) for section in sections)
