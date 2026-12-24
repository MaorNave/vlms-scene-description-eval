"""D1, D14: write the evaluation set, data/eval_set/. Everything after this step reads only that folder."""
import hashlib
import io
import json
import math
from pathlib import Path

from PIL import Image

from vlm_eval import config, jsonl, nusc_io, representativeness, selection


def resized(cfg, path):
    """An image as the models get it: the whole field of view at the input size, as JPEG bytes."""
    size, buffer = (cfg["image"]["width"], cfg["image"]["height"]), io.BytesIO()
    Image.open(path).resize(size, Image.LANCZOS).save(buffer, "JPEG", quality=cfg["image"]["jpeg_quality"])
    return buffer.getvalue()


def visibility_group(objects):
    """How well the best salient object of a class can be seen (D3)."""
    best = max((obj["visibility"] for obj in objects if obj["salient"]), default=None)
    return "hard" if best is None else "easy" if best == 4 else "partly"


def ground_truth(objects):
    """The facts of one frame per class, from its objects (D4)."""
    by_class = {cls: [obj for obj in objects if obj["cls"] == cls] for cls in sorted({obj["cls"] for obj in objects})}
    salient = {cls: [obj for obj in group if obj["salient"]] for cls, group in by_class.items()}
    attributes = {cls: sorted({name for obj in group for name in obj["attributes"]}) for cls, group in salient.items()}
    return {"salient": {cls: len(group) for cls, group in salient.items() if group},
            "in_image": {cls: len(group) for cls, group in by_class.items()},
            "salient_attributes": {cls: names for cls, names in attributes.items() if names},
            "vis_group": {cls: visibility_group(group) for cls, group in by_class.items()}}


def frame_objects(nusc, cfg, sample_token, camera):
    """The objects of one frame as the evaluation set stores them, and the number of bicycle racks."""
    boxes, scale = nusc_io.boxes(nusc, sample_token, camera), cfg["image"]["width"] / nusc_io.WIDTH
    objects = [obj | {"size_px_input": round(math.sqrt(obj["width_px"] * obj["height_px"]) * scale, 3),
                      "salient": nusc_io.salient(obj, cfg["tiers"]["default"])}
               for obj in boxes if obj["cls"] != nusc_io.RACK]
    return objects, len(boxes) - len(objects)


def scene_rows(nusc, cfg, chosen):
    """The frame, object, clip and scene rows of one scene, and the original image file of every clip frame."""
    scene, camera = chosen["scene"], chosen["camera"]
    shared = {"scene": scene["name"], "camera": camera}
    time_of_day = "night" if scene["description"].startswith("Night") else "day"
    start, frames, objects, times, originals = nusc.get("sample", chosen["keyframes"][0]), [], [], [], {}
    for token in chosen["clip"]:
        frame_id, original = nusc_io.camera_image(nusc, token, camera)
        originals[frame_id] = original
        times.append(round((nusc.get("sample", token)["timestamp"] - start["timestamp"]) / 1e6, 1))
        if token in chosen["frames"]:
            in_frame, racks = frame_objects(nusc, cfg, token, camera)
            objects += in_frame
            frames.append({"frame_id": frame_id, **shared, "sample_token": token, "t_sec": times[-1],
                           "image": f"images/{frame_id}.jpg", "image_original": original,
                           "width": cfg["image"]["width"], "height": cfg["image"]["height"], **ground_truth(in_frame),
                           "aux": {nusc_io.RACK: racks} if racks else {}, "time_of_day": time_of_day})
    clip = {**shared, "frame_ids": list(originals), "t_sec": times}
    row = {**shared, "description": scene["description"], "location": nusc_io.location(nusc, scene),
           "time_of_day": time_of_day, "frame_ids": [frame["frame_id"] for frame in frames],
           "clip_frame_ids": list(originals)}
    return {"frames": frames, "objects": objects, "clips": [clip], "scenes": [row]}, originals


def tables(nusc, cfg):
    """The rows of every table of the set, and the original image file of every clip frame."""
    rows, originals = {"frames": [], "objects": [], "clips": [], "scenes": []}, {}
    for chosen in selection.select(nusc, cfg):
        of_scene, images = scene_rows(nusc, cfg, chosen)
        originals |= images
        for name in rows:
            rows[name] += of_scene[name]
    return rows, originals


def resize_table(cfg, objects):
    """D14: the share of objects whose size, sqrt(width x height), is at least one image patch at three input sizes."""
    groups = {"salient": [obj for obj in objects if obj["salient"]], "in_image": objects}
    groups["salient_pedestrian"] = [obj for obj in groups["salient"] if obj["cls"] == "pedestrian"]

    def share(group, width):
        sizes = [math.sqrt(obj["width_px"] * obj["height_px"]) * width / nusc_io.WIDTH for obj in group]
        return round(sum(size >= cfg["image"]["patch_px"] for size in sizes) / len(sizes), 3)

    return {"objects": {name: len(group) for name, group in groups.items()},
            "share_of_at_least_one_patch": {str(width): {name: share(group, width) for name, group in groups.items()}
                                            for width in cfg["image"]["check_widths"]}}


def config_hash(cfg):
    """Of the settings that decide what is in the set, so that a set built with other settings is noticed."""
    settings = {name: cfg[name] for name in ("dataset", "selection", "tiers", "image", "representativeness")}
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def check(cfg):
    """Stop if the evaluation set is missing or was built with other settings."""
    path = Path(cfg["paths"]["eval_set"], "manifest.json")
    if not path.exists() or json.loads(path.read_text())["config_hash"] != config_hash(cfg):
        raise SystemExit(f"{path.parent} is missing or was built with other settings. Run ./run.sh build.")


def facts(frames, objects, cfg):
    """The numbers that describe the 50 frames: what can be checked in them, and how much of it."""
    groups = [group for frame in frames for group in frame["vis_group"].values()]
    pedestrians = {name: len({obj["frame_id"] for obj in objects
                              if obj["cls"] == "pedestrian" and nusc_io.salient(obj, tier)})
                   for name, tier in cfg["tiers"].items()}
    racks = [frame for frame in frames if frame["aux"]]
    return {"salient_pairs": sum(len(frame["salient"]) for frame in frames),
            "salient_pedestrian_pairs": sum("pedestrian" in frame["salient"] for frame in frames),
            "salient_pedestrian_pairs_per_tier": pedestrians,
            "pairs_with_a_state": sum(len(frame["salient_attributes"]) for frame in frames),
            "visibility_groups": {name: groups.count(name) for name in ("easy", "partly", "hard")},
            "frames_with_a_rack": len(racks),
            "frames_with_a_rack_and_no_bicycle": sum("bicycle" not in frame["in_image"] for frame in racks)}


def write(cfg, rows, originals, manifest):
    folder = Path(cfg["paths"]["eval_set"])
    (folder / "images").mkdir(parents=True, exist_ok=True)
    for old in (folder / "images").glob("*.jpg"):   # an earlier build may have selected other frames
        if old.stem not in originals:
            old.unlink()
    for frame_id, original in originals.items():
        (folder / "images" / f"{frame_id}.jpg").write_bytes(resized(cfg, original))
    for name, table in rows.items():
        jsonl.write(folder / f"{name}.jsonl", table)
    files = sorted(path for path in folder.rglob("*") if path.suffix in (".jsonl", ".jpg"))
    hashes = {str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    (folder / "manifest.json").write_text(json.dumps(manifest | {"files": hashes}, indent=1) + "\n")


def print_tables(manifest):
    print("  rows: " + ", ".join(f"{count} {name}" for name, count in manifest["rows"].items()))
    for name, value in manifest["facts"].items():
        print(f"  {name}: {value}")
    check = manifest["representativeness"]
    print(f"\n  The 50 frames ({check['set_boxes']} boxes) against the pool ({check['pool_images']} images, "
          f"{check['pool_boxes']} boxes); TVD: 0 = same distribution, 1 = no overlap")
    print(f"  {'':<11} {'TVD':>6} {'random median':>14} {'random 90%':>11} {'draws further':>14}")
    for name in representativeness.DISTRIBUTIONS:
        row = check[name]
        print(f"  {name:<11} {row['tvd']:>6.3f} {row['random_median']:>14.3f} {row['random_p90']:>11.3f} "
              f"{row['share_of_draws_further']:>14.0%}")
        if row["tvd"] > row["random_p90"]:
            print(f"  WARNING: the {name} mix is further from the pool than 90% of the random draws")
    print("  visibility 0-40 / 40-60 / 60-80 / 80-100%: set "
          + " / ".join(f"{share:.2f}" for share in check["visibility"]["set"]) + ", pool "
          + " / ".join(f"{share:.2f}" for share in check["visibility"]["pool"]))
    sizes = manifest["resize"]
    print(f"\n  Objects that keep at least one 16-px patch, by input width; objects: {sizes['objects']}")
    for width, shares in sizes["share_of_at_least_one_patch"].items():
        print(f"  {width:>5} px: " + ", ".join(f"{name} {share:.1%}" for name, share in shares.items()))


def main():
    cfg = config.load()
    nusc = nusc_io.load(cfg)
    rows, originals = tables(nusc, cfg)
    per_scene = len(rows["frames"]) // len(rows["scenes"])
    manifest = {"dataset": cfg["dataset"]["version"], "config_hash": config_hash(cfg), "selection": cfg["selection"],
                "tiers": cfg["tiers"], "image": cfg["image"],
                "rows": {name: len(table) for name, table in rows.items()} | {"images": len(originals)},
                "facts": facts(rows["frames"], rows["objects"], cfg),
                "representativeness": representativeness.check(nusc, cfg, rows["objects"], per_scene),
                "resize": resize_table(cfg, rows["objects"])}
    write(cfg, rows, originals, manifest)
    print(f"  {cfg['paths']['eval_set']} is ready")
    print_tables(manifest)


if __name__ == "__main__":
    main()
