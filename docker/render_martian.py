"""Run MARTIAN's main.py inside Blender on a cropped terrain (Blender's Python, cwd /opt/martian).

MARTIAN's code does the scene, light, cameras, sampling and rendering. This driver only
  * selects the GPU (a fresh Blender has none selected and would silently use the CPU); OptiX builds the BVH
    on the GPU in seconds, CYCLES_DEVICE=CUDA builds it on the CPU (about 30 s more for every image);
    CYCLES_DEVICE=CPU renders without a GPU,
  * seeds the query sampling and sets the sampling area (--xrange/--yrange accept one value only),
  * replaces two memory-hungry helpers by equivalents with the same geometry: the mesh is filled with
    foreach_set instead of Python lists, and the height below a camera comes from Object.ray_cast
    instead of a BMesh copy of the whole terrain for every query,
  * asks Cycles to keep the scene data between images.
Usage: blender -b --python-exit-code 1 --python render_martian.py -- <config.yaml> <MARTIAN arguments>
"""
import os
import shutil
import sys

import bpy
import numpy as np

sys.path.insert(0, os.getcwd())
split = sys.argv.index("--")
config, rest = sys.argv[split + 1], sys.argv[split + 2:]
shutil.copy(config, os.path.join("configs", os.path.basename(config)))
sys.argv = sys.argv[:split + 1] + ["--main_yaml", os.path.basename(config), "--keep_blender_running"] + rest

import main as martian  # noqa: E402
from blender_addons.hirise_dtmimporter.dtmimporter.mesh.terrain import BTerrain  # noqa: E402
from classes import blender_runner  # noqa: E402


def mesh_from_dtm(dtm, name="Terrain"):
    """Same vertices and triangles as the importer for a terrain without missing posts."""
    h, w = dtm.data.shape
    if np.isnan(dtm.data).any():
        raise ValueError("terrain window with missing posts")
    y, x = np.indices((h, w), dtype=np.float32)
    verts = np.stack([x * dtm.mesh_scale, -y * dtm.mesh_scale, dtm.data], axis=-1).astype(np.float32)
    top = (np.arange(h - 1, dtype=np.int32)[:, None] * w + np.arange(w - 1, dtype=np.int32)).ravel()
    low = top + w
    faces = np.stack([low, top + 1, top, low, low + 1, top + 1], axis=1).ravel()
    n_faces = faces.size // 3
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(h * w)
    mesh.vertices.foreach_set("co", verts.ravel())
    mesh.loops.add(faces.size)
    mesh.loops.foreach_set("vertex_index", faces)
    mesh.polygons.add(n_faces)
    mesh.polygons.foreach_set("loop_start", np.arange(0, faces.size, 3, dtype=np.int32))
    mesh.update(calc_edges=True)
    mesh.polygons.foreach_set("use_smooth", np.zeros(n_faces, dtype=bool))
    print(f"[render] mesh {w} x {h} posts, {n_faces} triangles, spacing {dtm.mesh_scale} m")
    return mesh


def camera_above_terrain(camera, terrain, x, y, altitude):
    """Camera at the given altitude over the terrain point below (x, y)."""
    inv = terrain.matrix_world.inverted()
    origin = inv @ blender_runner.blend_utils.Vector((x, y, 100000))
    hit, location, _, _ = terrain.ray_cast(origin, inv.to_3x3() @ blender_runner.blend_utils.Vector((0, 0, -1)))
    if not hit:
        raise RuntimeError("no terrain below the camera")
    camera.location = (x, y, (terrain.matrix_world @ location).z + altitude)


def keep_scene(scene, cycles_config, print_data=True):
    """MARTIAN's settings; keep scene data between images."""
    set_cycles(scene=scene, cycles_config=cycles_config, print_data=print_data)
    scene.render.use_persistent_data = True


def make_runner(args):
    np.random.seed(int(os.environ.get("RENDER_SEED", "0")))
    if "SAMPLE_HALF" in os.environ:
        half_x, half_y = (float(v) for v in os.environ["SAMPLE_HALF"].split(","))
        args.xrange, args.yrange = [-half_x, half_x], [-half_y, half_y]
    return blender_runner.BlenderRunner(args)


prefs = bpy.context.preferences.addons["cycles"].preferences
device = os.environ.get("CYCLES_DEVICE", "OPTIX")
prefs.compute_device_type = "NONE" if device == "CPU" else device
prefs.get_devices()
for dev in prefs.devices:
    dev.use = dev.type != "CPU"
    print("[render] device", dev.name, dev.type, dev.use)
if device != "CPU" and not any(d.use for d in prefs.devices):
    raise RuntimeError("no GPU device for Cycles")

set_cycles = blender_runner.blend_utils.set_cycles
blender_runner.blend_utils.set_cycles = keep_scene
BTerrain._mesh_from_dtm = staticmethod(mesh_from_dtm)
blender_runner.blend_utils.set_camera_above_terrain = camera_above_terrain
martian.BlenderRunner = make_runner
martian.main()
