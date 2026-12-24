"""Test 2: the build, which reads nuScenes through the devkit, gives the cameras, the frames and the ground truth that
were computed before the pipeline was written, with an independent projection of the boxes."""
import json
from pathlib import Path

import pytest

from vlm_eval import build_set, config, nusc_io

CFG, FIXTURES = config.load(), Path(__file__).parent / "fixtures"
SCENES = json.loads((FIXTURES / "expected_selection.json").read_text())["scenes"]
EXPECTED = {(frame["camera"], frame["sample_token"]): frame
            for frame in json.loads((FIXTURES / "expected_gt.json").read_text())["frames"]}
FRAME_PATH = [(name, scene["camera"], scene["frames"][i]["sample_token"]) for name, scene in SCENES.items()
              for i in (0, 2, 4, 6, 8)]
NAMES = {"constr_veh": "construction_vehicle", "cone": "traffic_cone"}   # two classes have short names in the fixture

pytestmark = pytest.mark.skipif(
    not Path(CFG["paths"]["nuscenes_root"], CFG["dataset"]["version"], "scene.json").exists(),
    reason="there is no local copy of nuScenes")


@pytest.fixture(scope="module")
def built():
    nusc = nusc_io.load(CFG)
    rows, _ = build_set.tables(nusc, CFG)
    return {"nusc": nusc, "frames": {(row["camera"], row["sample_token"]): row for row in rows["frames"]},
            "clips": {row["scene"]: row for row in rows["clips"]}}


@pytest.mark.parametrize("scene", SCENES)
def test_camera_and_10_frames(built, scene):
    clip, expected = built["clips"][scene], SCENES[scene]
    samples = [built["nusc"].get("sample_data", frame_id)["sample_token"] for frame_id in clip["frame_ids"]]
    assert clip["camera"] == expected["camera"]
    assert samples == [frame["sample_token"] for frame in expected["frames"]]
    assert clip["t_sec"] == [frame["t_sec"] for frame in expected["frames"]]


@pytest.mark.parametrize("scene, camera, sample_token", FRAME_PATH)
def test_frame(built, scene, camera, sample_token):
    row, expected = built["frames"][camera, sample_token], EXPECTED[camera, sample_token]
    assert row["scene"] == scene
    for field in ("salient", "in_image", "salient_attributes"):
        assert row[field] == {NAMES.get(cls, cls): value for cls, value in expected[field].items()}


def test_the_frame_path_has_no_other_frame(built):
    assert len(built["frames"]) == len(FRAME_PATH) == 50
