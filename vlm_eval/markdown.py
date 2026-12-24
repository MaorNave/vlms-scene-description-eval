"""Pieces of Markdown that the report and the app share: numbers, names and tables."""

PROMPTS = {"frame_free": "P1 free text", "frame_json": "P2 JSON list", "clip": "clip"}
METRICS = {"chair_i": "Hallucination, CHAIR-i", "chair_s": "Hallucination, CHAIR-s", "salient_recall": "Salient recall",
           "pedestrian_recall": "Pedestrian recall", "image_dependence": "Image dependence", "count_accuracy": "Counts",
           "state_precision": "States, precision", "state_recall": "States, recall"}
CLIP_METRICS = {"similarity": "Closer to the human description", "margin": "Larger margin", "rank": "Better rank"}


def percent(value, digits=1):
    return "n/a" if value is None else f"{value:.{digits}%}"


def number(value, digits=2):
    return "n/a" if value is None else f"{value:.{digits}f}"


def table(header, rows):
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(cell) for cell in line) + " |" for line in lines) + "\n"


def short_name(cfg, system):
    return cfg["models"]["vlms"][system.split("|")[0]]["short"]


def label(cfg, system):
    model, prompt = system.split("|")
    if model == "blind":
        return "Blind sentence" if prompt == "clip" else f'Blind: always "{cfg["blind"]["frame_answer"]}"'
    return f"{short_name(cfg, system)}, {PROMPTS[prompt]}"


def names(classes):
    return ", ".join(cls.replace("_", " ") for cls in classes) or "nothing"


def split(row):
    """A comparison of two systems: scenes won by the first and by the second, the chance of that, and the reading."""
    if row["reading"] == "cannot be compared":
        return row["reading"]
    ties = f", {row['ties']} tied" if row["ties"] else ""
    reading = row["reading"] if row["reading"] == "no conclusion" else f"**{row['reading']}**"
    return f"{row['wins']}–{row['losses']}{ties} ({percent(row['chance'], int(row['chance'] < 0.01))}): {reading}"


def shorten(text, limit=220):
    text = " ".join(text.split()).replace("|", "/")
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " …"
