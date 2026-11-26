"""Runs inside Blender's Python, called by renderer.py. Input is validated JSON."""
import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector


def linear(v):
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def main():
    job_path = Path(sys.argv[sys.argv.index("--") + 1])
    job = json.loads(job_path.read_text())
    spec = job["protocol"]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = spec["samples"]
    scene.cycles.seed = spec["seed"]
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 4
    scene.render.resolution_x = spec["resolution"]
    scene.render.resolution_y = spec["resolution"]
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.film_transparent = True
    scene.render.use_file_extension = True
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0
    scene.view_settings.gamma = 1
    materials = {}
    for color, rgb in spec["palette_srgb"].items():
        mat = bpy.data.materials.new(color)
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        nodes.clear()
        emission = nodes.new("ShaderNodeEmission")
        emission.inputs["Color"].default_value = (*[linear(v) for v in rgb], 1)
        emission.inputs["Strength"].default_value = 1
        output = nodes.new("ShaderNodeOutputMaterial")
        mat.node_tree.links.new(emission.outputs[0], output.inputs["Surface"])
        materials[color] = mat
    for i, item in enumerate(job["scene"]["objects"]):
        if item["type"] == "box":
            bpy.ops.mesh.primitive_cube_add(size=1, location=item["position"])
        elif item["type"] == "sphere":
            bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=0.5, location=item["position"])
        else:
            bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=0.5, depth=1, location=item["position"])
        ob = bpy.context.object
        ob.name = f"object_{i}_{item['color']}_{item['type']}"
        ob.dimensions = item["size"]
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        ob.rotation_euler[2] = math.radians(item["yaw_deg"])
        ob.data.materials.append(materials[item["color"]])
    camera_data = bpy.data.cameras.new("EvaluationCamera")
    camera = bpy.data.objects.new("EvaluationCamera", camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera_data.type = "ORTHO"
    camera_data.clip_start = 0.01
    camera_data.clip_end = 100
    dest = Path(job["output"])
    dest.mkdir(parents=True, exist_ok=True)
    for view in job["cameras"]:
        camera.location = view["position"]
        direction = Vector(view["target"]) - camera.location
        camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        camera_data.ortho_scale = view["ortho_scale"]
        scene.render.filepath = str(dest / (view["id"] + ".png"))
        bpy.ops.render.render(write_still=True)
    if job.get("save_blend"):
        bpy.ops.wm.save_as_mainfile(filepath=str(dest / "scene.blend"))
    (dest / "renderer.json").write_text(json.dumps({"blender_version": bpy.app.version_string, "engine": "CYCLES", "device": "CPU", "samples": spec["samples"], "seed": spec["seed"]}, indent=2) + "\n")


if __name__ == "__main__":
    main()
