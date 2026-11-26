from pathlib import Path

from PIL import Image
import pytest

from scenario_checker.dataset import generate
from scenario_checker.experiment import export_observation, feedback
from scenario_checker.schema import read_json, write_json


@pytest.mark.parametrize("condition,expected", [("single", {"front"}), ("single_feedback", {"front"}), ("multi", {"front", "right", "top"}), ("multi_feedback", {"front", "right", "top"})])
def test_export_contains_only_observed_views(tmp_path, condition, expected):
    dataset = tmp_path / "private"
    spec = generate(dataset, resolution=32)
    scene_id = spec["scene_ids"][0]
    source = dataset / "reference" / scene_id
    source.mkdir(parents=True)
    for camera in spec["cameras"]:
        Image.new("RGBA", (32, 32), "white").save(source / f"{camera['id']}.png")
    output = export_observation(dataset, scene_id, condition, tmp_path / "public")
    public = read_json(output / "observation.json")
    assert {c["id"] for c in public["cameras"]} == expected
    assert {p.stem for p in output.glob("*.png")} == expected
    assert not set(spec["held_out_views"]) & expected
    assert set(p.name for p in output.iterdir()) == {f"{v}.png" for v in expected} | {"observation.json", "prompt.txt"}
    assert "objects" not in public and "scene_ids" not in public


def test_feedback_runs_without_private_dataset_and_preserves_reference(tmp_path, monkeypatch):
    public = tmp_path / "observation"
    public.mkdir()
    metadata = {
        "resolution": 32,
        "render_settings": {"samples": 3, "seed": 91},
        "palette_srgb": {"red": [0.8, 0.12, 0.16]},
        "cameras": [{"id": "front", "position": [0, -8, 1], "target": [0, 0, 1], "ortho_scale": 6}],
        "images": ["front.png"],
    }
    write_json(public / "observation.json", metadata)
    Image.new("RGB", (32, 32), "red").save(public / "front.png")
    candidate = tmp_path / "candidate.json"
    write_json(candidate, {"schema_version": 1, "objects": []})

    def fake_render(data, spec, output, **kwargs):
        assert {c["id"] for c in spec["cameras"]} == {"front"}
        assert spec["samples"] == 3 and spec["seed"] == 91
        Path(output).mkdir(parents=True)
        Image.new("RGBA", (32, 32), "blue").save(Path(output) / "front.png")
    monkeypatch.setattr("scenario_checker.experiment.render", fake_render)
    first = feedback(public, candidate, tmp_path / "feedback1")
    second = feedback(first, candidate, tmp_path / "feedback2")
    for directory in (first, second):
        with Image.open(directory / "front.png") as image:
            assert image.getpixel((0, 0)) == (255, 0, 0)
        with Image.open(directory / "current_front.png") as image:
            assert image.getpixel((0, 0)) == (0, 0, 255)


def test_generate_does_not_overwrite_existing_results(tmp_path):
    generate(tmp_path / "dataset")
    with pytest.raises(ValueError, match="not empty"):
        generate(tmp_path / "dataset")
