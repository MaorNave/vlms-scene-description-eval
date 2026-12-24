"""D15: two systems scene by scene, with a sign test, and the rule for the better prompt (D12)."""
import math

from vlm_eval.infer import STAGES

FRAME_METRICS = {"chair_i": -1, "chair_s": -1, "salient_recall": 1, "pedestrian_recall": 1, "image_dependence": 1,
                 "count_accuracy": 1, "state_precision": 1, "state_recall": 1}   # 1: higher is better, -1: lower
CLIP_METRICS = {"similarity": 1, "margin": 1, "rank": -1}


def sign_test(wins, losses):
    """D15: how often a split at least this lopsided comes up if the two systems are equal (two-sided)."""
    n = wins + losses
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(max(wins, losses), n + 1)) / 2 ** n)


def compare(first, second, sign=1):
    """D15: in how many scenes each of two systems is better, from {scene: value}. A scene without a value for one of
    them is a tie, as is a scene with equal values, and ties are left out of the chance."""
    both = [(first[scene], second[scene]) for scene in first if None not in (first[scene], second[scene])]
    wins = sum((a - b) * sign > 1e-9 for a, b in both)
    losses = sum((b - a) * sign > 1e-9 for a, b in both)
    most = max(wins, losses)
    reading = "consistent" if most >= 9 else "trend" if most == 8 else "no conclusion"
    return {"wins": wins, "losses": losses, "ties": len(first) - wins - losses, "chance": sign_test(wins, losses),
            "reading": reading if both else "cannot be compared"}


def prompt_verdict(hallucination, recall, names):
    """D12, fixed before the run: the hallucination rate decides and salient recall is the guard. Both arguments compare
    the first prompt with the second."""
    strength = {"consistent": "a consistent difference", "trend": "a trend"}.get(hallucination["reading"])
    if not strength:
        return "no winner: the hallucination rate does not separate the two prompts"
    first = hallucination["wins"] > hallucination["losses"]
    won, lost = max(hallucination["wins"], hallucination["losses"]), recall["losses" if first else "wins"]
    scenes = recall["wins"] + recall["losses"] + recall["ties"]
    less = f"hallucinates less in {won} of {scenes} scenes ({strength})"
    if lost > scenes / 2:
        return f"a trade-off: {names[not first]} {less} but has a lower recall in {lost}"
    return f"{names[not first]} wins: it {less} and has a lower recall in only {lost}"


def every_pair(cfg, per_scene, clips):
    """The two models with each prompt, the two prompts with each model, and the two models on the clips, for every
    metric. `per_scene` is {system: {scene: scores}}, and `clips` has one row per system and scene."""
    a, b = cfg["models"]["vlms"]
    free, listed = STAGES["frames"]
    values = per_scene | {system: {row["scene"]: row for row in clips if row["system"] == system}
                          for system in dict.fromkeys(row["system"] for row in clips)}
    pairs = [(f"{a}|{free}", f"{b}|{free}"), (f"{a}|{listed}", f"{b}|{listed}"), (f"{a}|{free}", f"{a}|{listed}"),
             (f"{b}|{free}", f"{b}|{listed}"), (f"{a}|clip", f"{b}|clip")]
    return [{"first": first, "second": second, "metric": metric, **compare(
                {scene: scores[metric] for scene, scores in values[first].items()},
                {scene: scores[metric] for scene, scores in values[second].items()}, sign)}
            for first, second in pairs if first in values and second in values
            for metric, sign in (CLIP_METRICS if first.endswith("clip") else FRAME_METRICS).items()]
