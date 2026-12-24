"""The app on http://localhost:8501: every frame with its ground truth and its answers, a live call, and the results.
It reads data/eval_set/ and results/, and calls the server only when the button of the live tab is pressed."""
import base64
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st
from PIL import Image, ImageDraw

from vlm_eval import config, infer, jsonl, metrics, nusc_io
from vlm_eval.markdown import CLIP_METRICS, METRICS, PROMPTS, label, names, short_name, split

CFG = config.load()
VLMS = CFG["models"]["vlms"]
EVAL_SET, RESULTS = Path(CFG["paths"]["eval_set"]), Path(CFG["paths"]["results"])
GRAY, BLUE, ORANGE = "#9c9c9c", "#338ced", "#e76624"
COLORS = dict(zip(["Blind", *(model["short"] for model in VLMS.values())], (GRAY, BLUE, ORANGE)))
SYMBOLS = {"green": "✓", "red": "✗", "orange": "○", "gray": "?"}
LEGEND = (":green-badge[✓ right] :red-badge[✗ wrong, or not in the image] :orange-badge[○ clearly visible but missed] "
          ":gray-badge[? cannot be checked]")


def pick(key):
    """The scene and the frame that the reader chooses, and the objects in the frame."""
    scenes = {row["scene"]: row for row in TABLES["scenes"]}
    left, right = st.columns([3, 2])
    scene = left.selectbox("Scene", scenes, format_func=lambda name: f"{name}: {scenes[name]['description']}",
                           key=f"{key}_scene")
    frames = {row["frame_id"]: row for row in TABLES["frames"] if row["scene"] == scene}
    frame = right.radio("Frame", frames, format_func=lambda name: f"{frames[name]['t_sec']:.0f} s", horizontal=True,
                        key=f"{key}_frame")
    return scenes[scene], frames[frame], [obj for obj in TABLES["objects"] if obj["frame_id"] == frame]


def with_boxes(frame, objects):
    """The original image with the box of every object: thick blue if it is salient, thin gray if it is not."""
    path = Path(frame["image_original"])
    image = Image.open(path if path.exists() else EVAL_SET / frame["image"]).convert("RGB")
    pen, scale, labels = ImageDraw.Draw(image), image.width / nusc_io.WIDTH, []
    for obj in sorted(objects, key=lambda obj: (obj["salient"], -obj["depth_m"])):   # salient and near boxes on top
        pen.rectangle([scale * value for value in obj["box2d"]], outline=BLUE if obj["salient"] else GRAY,
                      width=5 if obj["salient"] else 2)
    for obj in sorted((obj for obj in objects if obj["salient"]), key=lambda obj: obj["depth_m"]):
        corner, name = (scale * obj["box2d"][0] + 6, scale * obj["box2d"][1] + 4), names([obj["cls"]])
        x0, y0, x1, y1 = pen.textbbox(corner, name, font_size=22)
        if all(x1 < a or c < x0 or y1 < b or d < y0 for a, b, c, d in labels):   # no label on top of another
            labels.append((x0, y0, x1, y1))
            pen.text(corner, name, fill="white", font_size=22, stroke_width=3, stroke_fill="black")
    return image


def truth_table(frame):
    rows = [{"Class": names([cls]), "Clearly visible": frame["salient"].get(cls, 0), "In the image": count,
             "States of the clearly visible ones": ", ".join(
                 name.split(".")[1].replace("_", " ") for name in frame["salient_attributes"].get(cls, []))}
            for cls, count in frame["in_image"].items()]
    return pd.DataFrame(rows).sort_values("Clearly visible", ascending=False)


def flags(answer, frame):
    """The facts of an answer, one line per class, as badges with a color and a symbol."""
    def badge(color, text):
        return f":{color}-badge[{SYMBOLS[color]} {text}]"

    lines, colors = [], {"correct": "green", "hallucinated": "red", "unverifiable": "gray"}
    for cls, entry in answer["classes"].items():
        line = [badge(colors[entry["verdict"]], names([cls]))]
        if entry["count"] is not None:
            true = " to ".join(map(str, sorted({frame["salient"].get(cls, 0), frame["in_image"].get(cls, 0)})))
            line.append(badge("green" if entry["count_ok"] else "red", f"count {entry['count']}, true: {true}"))
        line += [badge("green" if right else "red", names([state])) for state, right in entry["states"].items()]
        lines.append(" ".join(line))
    if answer["omitted"]:
        lines.append(" ".join(badge("orange", names([cls])) for cls in answer["omitted"]))
    if answer["time_ok"] is not None:
        lines.append(badge("green" if answer["time_ok"] else "red", answer["facts"]["time_of_day"]))
    if words := dict.fromkeys(answer["facts"]["unverifiable"]):
        lines.append(" ".join(badge("gray", word) for word in words))
    return "  \n".join(lines)


def show_answer(row):
    """The raw answer, and what is scored of it if it was cut."""
    st.code(row["response"], language="json" if row["prompt_id"] == "frame_json" else None, wrap_lines=True, height=170)
    if row["cleaned"] != row["response"]:
        loop = f"it repeats \"{row['loop']['block'][:80]}\" {row['loop']['count']} times" if row["loop"] else "no loop"
        st.caption(f"Stopped at the output limit ({loop}). Scored: {row['cleaned']}")


def browser_tab():
    stored = {(row["system"], row["frame_ids"][0]): row for row in jsonl.read(RESULTS / "predictions/frames.jsonl")}
    _, frame, objects = pick("browser")
    left, right = st.columns([3, 2])
    left.image(with_boxes(frame, objects), width="stretch",
               caption="Blue: clearly visible, so an answer has to name it. Gray: in the image, but not required.")
    right.dataframe(truth_table(frame), hide_index=True)
    right.caption(f"Ground truth of frame {frame['frame_id']}, {frame['camera']}, {frame['time_of_day']}")
    right.markdown(LEGEND)
    for prompt_id in infer.STAGES["frames"]:
        for column, model in zip(st.columns(len(VLMS)), VLMS):
            with column:
                system = f"{model}|{prompt_id}"
                st.subheader(label(CFG, system))
                if row := stored.get((system, frame["frame_id"])):
                    show_answer(row)
                    st.markdown(flags(row, frame) if row["classes"] is not None else "Not scored yet.")
                else:
                    st.info("No answer yet. Run ./run.sh infer, then ./run.sh eval.")


def live_tab():
    left, right = st.columns(2)
    model = left.selectbox("Model", VLMS, format_func=lambda name: VLMS[name]["name"])
    prompt_id = right.selectbox("Prompt", PROMPTS, format_func=PROMPTS.get)
    scene, frame, objects = pick("live")
    frame_ids = scene["clip_frame_ids"] if prompt_id == "clip" else [frame["frame_id"]]
    files = [EVAL_SET / "images" / f"{name}.jpg" for name in frame_ids]
    left, right = st.columns([3, 2])
    left.image([str(file) for file in files], width=250 if prompt_id == "clip" else CFG["image"]["width"])
    left.caption("What the model gets. A call takes 3 to 60 seconds on a CPU, and waits for a call that is running.")
    if not right.button("Ask the model", type="primary"):
        return
    images = [base64.b64encode(file.read_bytes()).decode() for file in files]
    with right:
        try:
            with st.spinner("The model is answering"):
                row = infer.ask(CFG, model, prompt_id, scene | {"frame_ids": frame_ids, "images": images})
        except (requests.RequestException, RuntimeError) as error:
            st.error(f"The llama.cpp server did not answer. Start it with ./run.sh setup. ({error})")
            return
        show_answer(row)
        st.caption(f"{row['total_s']:.1f} seconds, {row['prompt_tokens']} tokens read, {row['output_tokens']} written")
        if prompt_id == "clip":
            st.markdown(f"The human description of the scene: **{scene['description']}**")
        else:
            st.markdown(flags(metrics.record(row, frame, objects), frame) + "\n\n" + LEGEND)


def read_table(name):
    """A table of results/, with the names of the systems in columns of their own."""
    path = RESULTS / "tables" / f"{name}.csv"
    rows = pd.read_csv(path) if path.stat().st_size > 1 else pd.DataFrame()
    if "system" in rows:
        rows["name"] = [label(CFG, system) for system in rows["system"]]
        rows["Model"] = ["Blind" if name.startswith("Blind") else name.split(",")[0] for name in rows["name"]]
    return rows


def show(rows, columns):
    """A table with one row per system. columns = {field: (title, format)}."""
    titles = {field: title for field, (title, _) in columns.items()}
    rows = rows.set_index("name").rename_axis("System")[list(titles)].rename(columns=titles)
    st.table(rows.style.format(dict(columns.values()), na_rep="n/a"))


def bars(rows, x, y, title, style=".0%", **scale):
    """One bar per model, side by side in each group."""
    return alt.Chart(rows, title=title).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X(f"{x}:N", title=None, sort=None, axis=alt.Axis(labelAngle=0)),
        xOffset=alt.XOffset("Model:N", sort=list(COLORS)),
        y=alt.Y(f"{y}:Q", title=None, axis=alt.Axis(format=style, tickCount=5), scale=alt.Scale(**scale)),
        color=alt.Color("Model:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=list(COLORS), range=list(COLORS.values()))),
        tooltip=["Model:N", alt.Tooltip(f"{x}:N"), alt.Tooltip(f"{y}:Q", format=style)])


def slices(systems):
    st.subheader("Recall by visibility")
    titles = {"easy": "Easy", "partly": "Partly hidden", "hard": "Hard (a bonus)"}
    seen = read_table("visibility").replace({"group": titles})
    for column, prompt_id in zip(st.columns(2), infer.STAGES["frames"]):
        rows = seen[seen["system"].str.endswith(prompt_id) | (seen["Model"] == "Blind")]
        column.altair_chart(bars(rows, "group", "recall", PROMPTS[prompt_id], domain=[0, 1]))
    st.subheader("By class")
    grids = (("recall", "How often a class is named when it is clearly visible", "Blues"),
             ("false_alarm_rate", "How often it is named when it is not in the image", "Oranges"))
    for column, (value, title, shades) in zip(st.columns(2), grids):
        grid = read_table("per_class").pivot(index="class", columns="name", values=value)[systems]
        grid = grid.rename_axis("Class").rename(index=lambda cls: names([cls])).style.format("{:.0%}", na_rep="n/a")
        column.caption(title)
        column.table(grid.background_gradient(cmap=shades, vmin=0, vmax=1))


def comparison_table():
    st.subheader("Scene by scene")
    st.caption("Scenes won by the first system – by the second (the chance of that if they were equal): the reading")
    columns = {}
    for row in read_table("comparisons").to_dict("records"):
        column = columns.setdefault(f"{label(CFG, row['first'])} – {label(CFG, row['second'])}", {})
        column[(METRICS | CLIP_METRICS)[row["metric"]]] = split(row)
    st.table(pd.DataFrame(columns).fillna(""))


def clip_tables():
    st.subheader("Scene descriptions from the clips")
    clips = read_table("clip_retrieval")
    if clips.empty:
        st.info("The clip answers are not complete yet.")
        return
    means = clips.assign(first=clips["rank"] == 1).groupby("name", sort=False).mean(numeric_only=True)
    show(means.round(3).add(0.0).reset_index(), {   # adding zero turns -0.0 into 0.0
        "first": ("Own scene first (chance: 10%)", "{:.0%}"), "rank": ("Mean rank (chance: 5.5)", "{:.1f}"),
        "margin": ("Margin (chance: 0)", "{:.3f}"), "similarity": ("Similarity to the own description", "{:.2f}")})
    scenes = {}
    for row in jsonl.read(RESULTS / "predictions/clips.jsonl"):
        scene = scenes.setdefault(row["scene"], {"Human description": row["human_description"]})
        scene[f"{short_name(CFG, row['system'])} (rank)"] = f"{row['description']} ({row['rank']})"
    st.table(pd.DataFrame(scenes).T)


def cost_table():
    st.subheader("Costs and robustness")
    costs = read_table("costs")
    costs["prompt"] = [PROMPTS[system.split("|")[1]] for system in costs["system"]]
    left, right = st.columns([1, 2])
    left.altair_chart(bars(costs, "prompt", "mean_s", "Seconds per call, mean", style=".0f"))
    with right:
        show(costs, {
            "calls": ("Calls", "{}"), "mean_s": ("Seconds, mean", "{:.1f}"), "p90_s": ("90th percentile", "{:.1f}"),
            "total_min": ("Minutes", "{:.1f}"), "mean_output_tokens": ("Output tokens", "{:.0f}"),
            "loop_rate": ("Loops", "{:.0%}"), "empty_rate": ("Empty answers", "{:.0%}"), "ok": ("P2 ok", "{:.0f}"),
            "cut": ("P2 cut", "{:.0f}"), "invalid": ("P2 invalid", "{:.0f}"),
            "strict_parse_rate": ("Valid JSON", "{:.0%}")})


def dashboard_tab():
    main = read_table("systems")
    st.subheader("Main results")
    show(main, {field: (title, "{:.2f}" if field == "image_dependence" else "{:.1%}")
                for field, title in (METRICS | {"empty_rate": "Empty answers"}).items()})
    st.caption("Lower is better for hallucination, higher for the rest. The blind row says the same for every frame.")
    slices(list(main["name"]))
    comparison_table()
    clip_tables()
    cost_table()


st.set_page_config(page_title="VLM scene descriptions", layout="wide")
st.title("How well do two small models describe driving scenes?")
if not (EVAL_SET / "manifest.json").exists() or not (RESULTS / "report.md").exists():
    st.info("There are no results yet. Run ./run.sh all first.")
    st.stop()
TABLES = {name: jsonl.read(EVAL_SET / f"{name}.jsonl") for name in ("scenes", "frames", "objects")}
TABS = {"Frame browser": browser_tab, "Live inference": live_tab, "Dashboards": dashboard_tab}
for tab, content in zip(st.tabs(list(TABS)), TABS.values()):
    with tab:
        content()
