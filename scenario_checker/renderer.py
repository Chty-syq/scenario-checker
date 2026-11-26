import os
from pathlib import Path
import shutil
import subprocess

from .schema import read_json, validate_scene, write_json

ROOT = Path(__file__).resolve().parents[1]


def find_blender(explicit=None):
    configured = explicit or os.environ.get("BLENDER_BIN")
    candidates = [configured] if configured else [
        shutil.which("blender"),
        ROOT / ".tools/Blender.app/Contents/MacOS/Blender",
        "/Applications/Blender.app/Contents/MacOS/Blender",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return str(Path(candidate).resolve())
    raise FileNotFoundError("Blender not found. Run scripts/bootstrap_blender.py or set BLENDER_BIN to its executable.")


def render(data, spec, output, views=None, blender=None, save_blend=False):
    validate_scene(data)
    executable = find_blender(blender)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    cameras = spec["cameras"] if views is None else [c for c in spec["cameras"] if c["id"] in views]
    if views is not None and {c["id"] for c in cameras} != set(views):
        raise ValueError("Unknown camera ID")
    job = {"scene": data, "protocol": spec, "cameras": cameras, "output": str(output), "save_blend": save_blend}
    write_json(output / "render_job.json", job)
    command = [executable, "--background", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1", "--python", str(Path(__file__).with_name("blender_render.py")), "--", str(output / "render_job.json")]
    with (output / "blender.log").open("w") as log:
        completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=600)
    if completed.returncode:
        raise RuntimeError(f"Blender failed ({completed.returncode}); see {output / 'blender.log'}")
    for camera in cameras:
        if not (output / (camera["id"] + ".png")).exists():
            raise RuntimeError(f"Missing rendered image: {camera['id']}")
    return read_json(output / "renderer.json")
