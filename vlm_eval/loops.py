"""D17: repetition loops, the cleaning of answers that were cut at their cap, and the outcome of a P2 answer."""
import json
import re


def detect(text, finish_reason, limits):
    """The block of words that repeats back to back up to the end of a cut answer, or None.

    The cap can stop an answer in the middle of a copy, or of a word, so the last copy may be partial. `start` is where
    the repetition starts in the text and `end` is where its first copy ends.
    """
    if finish_reason != "length":
        return None
    words = list(re.finditer(r"\w+", text.lower()))
    last = len(words) - 1
    for size in range(limits["min_block_words"], len(words) // limits["min_repeats"] + 1):   # any length that fits
        i = last
        while i >= size and (words[i][0] == words[i - size][0]
                             or i == last and words[i - size][0].startswith(words[i][0])):
            i -= 1
        first = i + 1 - size   # words[first:] repeats with this period
        count = (len(words) - first) // size
        if count >= limits["min_repeats"]:
            copy = words[first:first + size]
            return {"block": " ".join(word[0] for word in copy), "count": count,
                    "start": copy[0].start(), "end": copy[-1].end()}
    return None


def close_json(text, end):
    """P2: the complete objects that start before `end`, and the time of day, as valid JSON."""
    objects, position = [], text.find("[") + 1
    while (gap := re.compile(r"[\s,]*(?={)").match(text, position)) and gap.end() < end:
        try:
            item, position = json.JSONDecoder().raw_decode(text, gap.end())
        except ValueError:   # the object that the cap cut
            break
        objects.append(item)
    kept = {"objects": objects}
    if time_of_day := re.search(r'"time_of_day"\s*:\s*"(\w+)"', text[position:]):
        kept["time_of_day"] = time_of_day[1]
    return json.dumps(kept)


def unique_tags(text, loop):
    """Clip: each comma-separated tag once, up to the first copy of the loop, without a last tag that the cap cut."""
    if loop:
        comma = text.find(",", loop["end"])   # the first copy can end inside a tag: keep that tag whole
        tags = text[:comma if comma != -1 else loop["end"]].split(",")
    else:
        tags = text.split(",")[:-1] or [text]
    kept = {}
    for tag in tags:
        kept.setdefault(tag.strip().lower(), tag.strip())
    kept.pop("", None)
    return ", ".join(kept.values())


def clean(text, prompt_id, loop=None):
    """What is scored of an answer that was cut at its cap, with or without a loop."""
    end = loop["end"] if loop else len(text)
    if prompt_id == "frame_json":
        return close_json(text, end)
    if prompt_id == "clip":
        return unique_tags(text, loop)
    return text[:end]


def outcome(text, finish_reason):
    """P2: ok (ended by itself, valid JSON), cut (stopped at the cap) or invalid (ended by itself, invalid JSON)."""
    if finish_reason == "length":
        return "cut"
    try:
        return "ok" if {"objects", "time_of_day"} <= set(json.loads(text)) else "invalid"
    except (ValueError, TypeError):
        return "invalid"


def review(text, finish_reason, prompt_id, limits):
    """The D17 fields of an answer, as the cache stores them."""
    loop = detect(text, finish_reason, limits)
    return {"outcome": outcome(text, finish_reason) if prompt_id == "frame_json" else None, "loop": loop,
            "cleaned": clean(text, prompt_id, loop) if finish_reason == "length" else text}
