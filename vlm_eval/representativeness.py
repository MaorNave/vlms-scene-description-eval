"""D3: does the evaluation set look like the data it comes from? Visibility, depth and class mix against the pool."""
import numpy as np

from vlm_eval import nusc_io
from vlm_eval.taxonomy import CLASSES

DISTRIBUTIONS = ("visibility", "depth", "class")


def histograms(objects, depth_bins):
    """The boxes of the 9 classes, counted per visibility level (1-4), depth range and class."""
    objects = [obj for obj in objects if obj["cls"] != nusc_io.RACK]
    depths = np.digitize([obj["depth_m"] for obj in objects], depth_bins)
    return {"visibility": np.bincount([obj["visibility"] - 1 for obj in objects], minlength=4),
            "depth": np.bincount(depths.astype(int), minlength=len(depth_bins) + 1),
            "class": np.bincount([CLASSES.index(obj["cls"]) for obj in objects], minlength=len(CLASSES))}


def total(images):
    return {name: sum(image[name] for image in images) for name in DISTRIBUTIONS}


def distances(some, pool):
    """Total variation distance of every distribution: 0 = identical, 1 = no overlap."""
    return {name: float(np.abs(some[name] / some[name].sum() - pool[name] / pool[name].sum()).sum() / 2)
            for name in pool}


def check(nusc, cfg, selected, frames_per_scene):
    """Compare the set with the pool (every keyframe of the front cameras) and with random sets of its structure:
    one camera per scene and as many keyframes per scene as the set has.

    `selected` holds the objects of the set, `frames_per_scene` the size of a random set per scene.
    """
    settings, cameras = cfg["representativeness"], cfg["selection"]["cameras"]
    rng = np.random.default_rng(settings["seed"])
    scenes = [[[histograms(nusc_io.boxes(nusc, token, camera), settings["depth_bins_m"])
                for token in nusc_io.keyframes(nusc, scene)] for camera in cameras] for scene in nusc.scene]
    pool = total([image for scene in scenes for camera in scene for image in camera])
    chosen = histograms(selected, settings["depth_bins_m"])
    draws = []
    for _ in range(settings["draws"]):
        images = []
        for scene in scenes:
            camera = scene[rng.integers(len(cameras))]
            images += [camera[i] for i in rng.choice(len(camera), frames_per_scene, replace=False)]
        draws.append(distances(total(images), pool))
    result = {"pool_images": sum(len(camera) for scene in scenes for camera in scene),
              "pool_boxes": int(pool["class"].sum()), "set_boxes": int(chosen["class"].sum())}
    for name, distance in distances(chosen, pool).items():
        random = np.array([draw[name] for draw in draws])
        result[name] = {"pool": (pool[name] / pool[name].sum()).round(3).tolist(),
                        "set": (chosen[name] / chosen[name].sum()).round(3).tolist(), "tvd": round(distance, 3),
                        "random_median": round(float(np.median(random)), 3),
                        "random_p90": round(float(np.percentile(random, 90)), 3),
                        "share_of_draws_further": round(float((random > distance).mean()), 3)}
    return result
