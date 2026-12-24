"""D2: for every scene one front camera, 10 nested keyframes (the clip) and 5 of them (the frame path)."""
from vlm_eval import nusc_io


def clip_indices(n, count):
    """`count` of `n` keyframes: half of them evenly spaced, and one about 2 s before each.

    Python rounds halves to the even number. The reference selection was made that way, so keep it.
    """
    later = [round((i + 0.5) * n / (count // 2)) for i in range(count // 2)]
    return sorted(later + [max(0, round(k - n / count)) for k in later])


def frame_path(clip, rule):
    """The clip keyframes that also go to the models one by one."""
    return {"earlier_of_each_pair": clip[::2]}[rule]


def coverage(objects, tier):
    """What a camera shows over the clip: distinct salient classes, then distinct (class, visibility) cells."""
    objects = [obj for obj in objects if obj["cls"] != nusc_io.RACK]
    return (len({obj["cls"] for obj in objects if nusc_io.salient(obj, tier)}),
            len({(obj["cls"], obj["visibility"]) for obj in objects}))


def select(nusc, cfg):
    """One row per scene: its camera, the 10 keyframes of the clip and the 5 of the frame path."""
    rule, rows = cfg["selection"], []
    for scene in nusc.scene:
        keyframes = nusc_io.keyframes(nusc, scene)
        clip = [keyframes[i] for i in clip_indices(len(keyframes), rule["clip_frames"])]

        def score(camera):
            objects = [obj for token in clip for obj in nusc_io.boxes(nusc, token, camera)]
            return *coverage(objects, cfg["tiers"]["default"]), camera == "CAM_FRONT"

        rows.append({"scene": scene, "keyframes": keyframes, "camera": max(rule["cameras"], key=score), "clip": clip,
                     "frames": frame_path(clip, rule["frame_path"])})
    return rows
