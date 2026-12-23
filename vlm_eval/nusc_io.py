"""The only module that reads the nuScenes tables, through the official devkit."""
from nuscenes.nuscenes import NuScenes


def load(cfg):
    return NuScenes(cfg["dataset"]["version"], cfg["paths"]["nuscenes_root"], verbose=False)


def camera_image(nusc, sample_token, camera):
    """The frame_id (camera sample_data token) and the image file of one camera at one keyframe."""
    frame_id = nusc.get("sample", sample_token)["data"][camera]
    return frame_id, nusc.get_sample_data_path(frame_id)
