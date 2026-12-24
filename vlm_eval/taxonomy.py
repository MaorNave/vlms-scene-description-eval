"""The 9 object classes of the evaluation, and the way text becomes facts about them (D5, D12).

The rules follow the category definitions of nuScenes: a van is a car or a truck, a scooter is a motorcycle or a
pedestrian (kick scooters), and a rider belongs to the cycle. The words were fixed on the 5 development frames, before
any answer on the evaluation frames existed.
"""
import json
import re

CLASSES = ("car", "truck", "bus", "construction_vehicle", "motorcycle", "bicycle", "pedestrian", "traffic_cone",
           "barrier")
VEHICLE = {"parked": ("vehicle.parked",), "in_traffic": ("vehicle.moving", "vehicle.stopped")}
CYCLE = {"parked": ("cycle.without_rider",), "ridden": ("cycle.with_rider",)}
STATES = {   # the states a class can have, with the nuScenes attributes that confirm each
    "car": VEHICLE, "truck": VEHICLE, "bus": VEHICLE, "construction_vehicle": VEHICLE, "motorcycle": CYCLE,
    "bicycle": CYCLE, "traffic_cone": {}, "barrier": {},
    "pedestrian": {"walking": ("pedestrian.moving",), "standing": ("pedestrian.standing",),
                   "sitting": ("pedestrian.sitting_lying_down",)}}
STATE_WORDS = {   # free text: the words that give a state
    "parked": "parked parking", "ridden": "riding rides ride ridden cycling",
    "in_traffic": "moving moves driving drives approaching approaches passing passes turning turns stopped waiting "
                  "waits",
    "walking": "walking walks walk crossing crosses cross jaywalking", "sitting": "sitting sits sit seated lying",
    "standing": "standing stands stand waiting waits"}
NUMBERS = {word: number for number, words in enumerate(
    ("a an one another", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"), 1)
    for word in words.split()}
NEGATIONS = {"no", "not", "without", "none", "nobody", "zero", "neither", "nor"}
NOT_A_NUMBER = set(   # looking back from a noun for its number, stop at these words
    "several many few some multiple numerous lots various other any the this that these those its his her their our of "
    "in on at to by near behind beside along across from through between into over under around past next is are was "
    "were has have there where as for or".split()) | NEGATIONS

PERSON = (r"(?:persons?|people|m[ae]n|wom[ae]n|child(?:ren)?|kids?|boys?|girls?|lady|ladies|individuals?|pedestrians?|"
          r"(?:construction |road )?workers?|(?:police )?officers?|policem[ae]n)")
ON = rf"({PERSON})(?: (?!{PERSON}\b)[\w'-]+){{0,5}}? (?:on|riding|rides?) (?:[\w'-]+ ){{0,2}}?"   # a person on a ...
LEXICON = [   # (classes a phrase can mean, state it implies, phrase). The first phrase that covers a word wins.
    ((), None, r"(?:bus|truck) (?:stop|station|lane|shelter)s?|(?:bike|bicycle|cycle) (?:lane|path|rack)s?|car ?parks?|"
               r"pedestrian (?:crossing|crosswalk|walkway|bridge|path|signal|light|sign)s?|"
               r"construction (?:site|zone|area|work)s?"),
    (None, None, r"our (?:car|van|truck)|(?:inside|seen from|taken from|view from) (?:a|the) (?:moving )?car"),
    (("bicycle",), "ridden", ON + r"(?:bicycle|bike)s?|(?:bi)?cyclists?|bikers?|(?:bicycle|bike) riders?"),
    (("motorcycle",), "ridden", ON + r"(?:motor(?:cycle|bike)|moped|vespa)s?|motorcyclists?|"
                                     r"motor(?:cycle|bike) riders?"),
    (("pedestrian",), None, ON + r"(?:kick scooter|e-?scooter|electric scooter|segway|skateboard)s?"),
    (("pedestrian",), None, r"(?:kick scooter|e-?scooter|electric scooter|segway|skateboard)s?|pmds?"),
    (("motorcycle", "pedestrian"), "ridden", ON + r"scooters?|scooter riders?"),
    (("motorcycle", "bicycle"), "ridden", r"riders?"),
    (("motorcycle",), None, r"motor ?(?:cycle|bike|scooter)s?|mopeds?|vespas?"),
    (("motorcycle", "pedestrian"), None, r"scooters?"),
    (("bicycle",), None, r"bicycles?|bikes?"),
    (("construction_vehicle",), None, r"construction (?:vehicle|machine)s?|excavators?|bulldozers?|diggers?|backhoes?|"
                                      r"forklifts?|(?:road |steam ?)rollers?|(?:cement|concrete) mixers?(?! truck)"),
    (("bus", "car"), None, r"mini-?bus(?:es)?"),
    (("bus",), None, r"bus(?:es)?|coach(?:es)?"),
    (("truck",), None, r"trucks?|lorry|lorries|pick-?ups?(?: trucks?)?|semis?|(?:semi-?)?trailers?"),
    (("car", "truck"), None, r"(?:mini-?)?vans?"),
    (("car",), None, r"(?:police )?cars?|sedans?|suvs?|jeeps?|hatchbacks?|taxis?|ambulances?"),
    (("pedestrian",), None, PERSON + r"|crowds?|strollers?|prams?|wheelchairs?"),
    (("traffic_cone",), None, r"(?:traffic )?cones?|pylons?"),
    (("barrier",), None, r"(?:jersey |water )?barriers?|barricades?|road ?blocks?"),
    ((), None, r"fences?|guard ?-?rails?|railings?|cranes?|bollards?|(?:traffic|stop|street) ?(?:light|lamp|signal)s?|"
               r"lamp ?posts?|signs?|buildings?|trees?|poles?|lanes?|crosswalks?|curbs?|sidewalks?|(?:trash )?bins?|"
               r"shopping carts?|suitcases?|bags?")]
LEXICON = [(classes, state, re.compile(rf"\b(?:{phrase})\b")) for classes, state, phrase in LEXICON]


def words(text):
    return re.findall(r"[\w'-]+", text)


def clauses(text):
    """(number of the sentence, clause, whether it can go on with a list that the clause before it started)."""
    sentence, parts = 0, re.split(r"([.,;:!?\n]|\b(?:and|but|while|with)\b)", text)
    for i in range(0, len(parts), 2):
        separator = parts[i - 1] if i else ""
        sentence += separator in (".", "!", "?", "\n")
        if parts[i].strip():
            yield sentence, parts[i], separator in (",", "and")


def is_plural(noun):
    return (noun.endswith("s") and not noun.endswith("bus")
            or noun in ("people", "men", "women", "children", "policemen", "crowd"))


def phrases(clause):
    """The phrases of the lexicon in a clause, in the order of the text."""
    found = []
    for classes, state, pattern in LEXICON:
        for match in pattern.finditer(clause):
            if all(match.end() <= other["start"] or match.start() >= other["end"] for other in found):
                noun = pattern.groups and match[1] or match[0].split()[-1]   # "two people on bikes": count the people
                found.append({"start": match.start(), "end": match.end(), "span": match[0], "accepts": classes,
                              "state": state, "plural": is_plural(noun)})
    return sorted(found, key=lambda phrase: phrase["start"])


def number_before(before, plural):
    """The number that comes before a noun, or None. `before` holds the words between the noun and the one before it."""
    for word in reversed(before[-4:]):
        if word.isdigit():
            return int(word)
        if word in NUMBERS:
            return None if plural and NUMBERS[word] == 1 else NUMBERS[word]
        if word in NOT_A_NUMBER:
            return None
    return None


def give_states(clause, mentions):
    """Each state word goes to the nearest mention that can have it, and each mention keeps its nearest word."""
    nearest = {}
    for match in re.finditer(r"\bin traffic\b|[\w'-]+", clause):
        states = [state for state, text in STATE_WORDS.items() if match[0] in text.split()]
        states = ["in_traffic"] if match[0] == "in traffic" else states
        options = [(max(match.start() - mention["end"], mention["start"] - match.end()), i, state)
                   for i, mention in enumerate(mentions) for state in states if state in STATES[mention["accepts"][0]]]
        if options and min(options)[0] >= 0:   # below 0: the word is part of the mention
            distance, i, state = min(options)
            nearest[i] = min(nearest.get(i, (distance, state)), (distance, state))
    for i, (_, state) in nearest.items():
        mentions[i]["state"] = mentions[i]["state"] or state


def time_of_day(text):
    """By the first word that says so. "Dark" counts only when no other word does, and not as a color."""
    cues = {match.start(): value for value, pattern in (
        ("night", r"\b(?:night(?:-?time)?|evening)\b"), ("day", r"\b(?:day(?:-?time|light)?|sunny)\b"))
        for match in re.finditer(pattern, text)}
    color = r"[- ](?:colou?r|blue|gr[ae]y|green|red|brown|cloth|jacket|shirt|car|suv|sedan|van|truck|vehicle|bus)"
    return cues[min(cues)] if cues else "night" if re.search(rf"\bdark\b(?!{color})", text) else None


def from_text(text):
    """The facts of a free-text answer: mentions of the 9 classes, time of day, and nouns that cannot be checked."""
    text = text.lower().replace("’", "'")
    facts, negated_before = {"mentions": [], "time_of_day": time_of_day(text), "unverifiable": []}, False
    for sentence, clause, can_go_on in clauses(text):
        found, rest = phrases(clause), clause
        for phrase in reversed(found):
            rest = rest[:phrase["start"]] + rest[phrase["end"]:]
        list_goes_on = can_go_on and negated_before and (   # "no cars, trucks, or people are visible"
            words(clause)[:1] in (["or"], ["nor"]) or set(words(rest)) <= {"or", "nor", "any", "other"})
        end, negated_before, mentions = 0, False, []
        for phrase in found:
            before = words(clause[:phrase["start"]])[-4:]
            negated = list_goes_on or any(word in NEGATIONS or word.endswith("n't") for word in before)
            count = None if negated else number_before(words(clause[end:phrase["start"]]), phrase["plural"])
            end, negated_before = phrase["end"], negated
            if phrase["accepts"]:
                mentions.append(phrase | {"cls": phrase["accepts"][0], "count": count, "negated": negated,
                                          "several": phrase["plural"] and count is None, "sentence": sentence})
            elif phrase["accepts"] is not None and not negated:
                facts["unverifiable"].append(phrase["span"])
        give_states(clause, mentions)
        facts["mentions"] += mentions
    fields = ("cls", "accepts", "count", "several", "state", "negated", "span", "sentence")
    facts["mentions"] = [{field: mention[field] for field in fields} for mention in facts["mentions"]]
    return facts


def from_json(text):
    """The facts of a structured answer: its `objects` and `time_of_day`. A state its class cannot have is dropped."""
    try:
        answer = json.loads(text)
        items = [(item["class"].replace(" ", "_"), item["count"], item["state"]) for item in answer["objects"]]
    except (ValueError, KeyError, TypeError):
        return {"mentions": [], "time_of_day": None, "unverifiable": []}
    return {"mentions": [{"cls": cls, "accepts": (cls,), "count": count, "several": False,
                          "state": state if state in STATES[cls] else None, "negated": False,
                          "span": cls.replace("_", " "), "sentence": 0} for cls, count, state in items],
            "time_of_day": answer.get("time_of_day"), "unverifiable": []}


def extract(prompt_id, text):
    return from_json(text) if prompt_id == "frame_json" else from_text(text)


def stated_count(mentions):
    """How many objects of a class an answer states, or None.

    The numbers of one sentence add up, and the largest sentence counts: a later sentence often describes the same
    objects again ("Three people cross. A man ..."). A plural without a number leaves the total open.
    """
    sums = {}
    for mention in mentions:
        if mention["several"]:
            return None
        if mention["count"] is not None:
            sums[mention["sentence"]] = sums.get(mention["sentence"], 0) + mention["count"]
    return max(sums.values(), default=None)
