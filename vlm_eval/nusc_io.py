"""The only module that reads the nuScenes tables, through the official devkit."""
import functools

import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.geometry_utils import BoxVisibility, view_points

WIDTH, HEIGHT = 1600, 900   # of every camera image, in pixels
RACK = "bicycle_rack"       # not one of the 9 classes: its box also covers empty racks, so it confirms no bicycle (D5)
CATEGORIES = {   # a nuScenes category, or its beginning -> class. Every other category is ignored.
    "human.pedestrian.": "pedestrian", "vehicle.car": "car", "vehicle.emergency.": "car", "vehicle.truck": "truck",
    "vehicle.trailer": "truck", "vehicle.bus.": "bus", "vehicle.construction": "construction_vehicle",
    "vehicle.motorcycle": "motorcycle", "vehicle.bicycle": "bicycle", "movable_object.trafficcone": "traffic_cone",
    "movable_object.barrier": "barrier", "static_object.bicycle_rack": RACK}


def load(cfg):
    return NuScenes(cfg["dataset"]["version"], cfg["paths"]["nuscenes_root"], verbose=False)


def camera_image(nusc, sample_token, camera):
    """The frame_id (camera sample_data token) and the image file of one camera at one keyframe."""
    frame_id = nusc.get("sample", sample_token)["data"][camera]
    return frame_id, nusc.get_sample_data_path(frame_id)


def keyframes(nusc, scene):
    """The annotated keyframes (sample tokens) of a scene, in time order."""
    tokens, token = [], scene["first_sample_token"]
    while token:
        tokens.append(token)
        token = nusc.get("sample", token)["next"]
    return tokens


def location(nusc, scene):
    return nusc.get("log", scene["log_token"])["location"]


def object_class(category):
    return next((cls for beginning, cls in CATEGORIES.items() if category.startswith(beginning)), None)


@functools.cache
def boxes(nusc, sample_token, camera):
    """The objects of the 9 classes and the bicycle racks in one image: raw facts, no thresholds."""
    frame_id = nusc.get("sample", sample_token)["data"][camera]
    image = nusc.get("sample_data", frame_id)
    _, in_image, intrinsic = nusc.get_sample_data(frame_id, box_vis_level=BoxVisibility.ANY)
    rows = []
    for box in in_image:   # in the frame of the camera, so the third coordinate is the depth
        annotation = nusc.get("sample_annotation", box.token)
        if (cls := object_class(annotation["category_name"])) is None:
            continue
        corners = view_points(box.corners(), intrinsic, normalize=True)
        x0, x1 = np.clip([corners[0].min(), corners[0].max()], 0, image["width"])
        y0, y1 = np.clip([corners[1].min(), corners[1].max()], 0, image["height"])
        rows.append({
            "frame_id": frame_id, "ann_token": box.token, "category": annotation["category_name"], "cls": cls,
            "visibility": int(annotation["visibility_token"]), "depth_m": round(float(box.center[2]), 3),
            "box2d": [round(float(value), 3) for value in (x0, y0, x1, y1)],
            "height_px": round(float(y1 - y0), 3), "width_px": round(float(x1 - x0), 3),
            "lidar_pts": annotation["num_lidar_pts"],
            "attributes": [nusc.get("attribute", token)["name"] for token in annotation["attribute_tokens"]]})
    return rows


def salient(obj, tier):
    """D4: whether an object in the image is clear enough to be required, under the thresholds of a tier."""
    return (obj["visibility"] >= tier["min_visibility"] and obj["depth_m"] <= tier["max_depth_m"]
            and obj["height_px"] >= tier["min_height_px"] and obj["lidar_pts"] >= tier["min_lidar_pts"])
