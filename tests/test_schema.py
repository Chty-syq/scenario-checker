from copy import deepcopy

import pytest

from scenario_checker.dataset import pilot_scenes
from scenario_checker.schema import validate_scene


@pytest.mark.parametrize("field,value", [
    ("position", [0, float("nan"), 1]),
    ("position", [0, float("inf"), 1]),
    ("size", [1, -1, 1]),
    ("size", [1, 1]),
    ("type", "python"),
    ("type", []),
    ("color", []),
    ("yaw_deg", 90),
    ("yaw_deg", True),
])
def test_invalid_candidate_is_rejected(field, value):
    candidate = deepcopy(pilot_scenes()["03_depth_ambiguity"])
    candidate["objects"][0][field] = value
    with pytest.raises(ValueError):
        validate_scene(candidate)


def test_nonuniform_sphere_is_rejected():
    candidate = deepcopy(pilot_scenes()["03_depth_ambiguity"])
    candidate["objects"][0].update(type="sphere", size=[1, 2, 1])
    with pytest.raises(ValueError):
        validate_scene(candidate)


def test_candidate_cannot_inject_camera_or_code():
    candidate = deepcopy(pilot_scenes()["03_depth_ambiguity"])
    candidate["camera"] = {"position": [0, 0, 1]}
    with pytest.raises(ValueError):
        validate_scene(candidate)
