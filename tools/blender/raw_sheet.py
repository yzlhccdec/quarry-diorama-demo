"""Blender --background --python raw_sheet.py -- WINDOWS_OUTPUT_DIR: 2x2 Cycles sheet of the four Tripo sources."""
import math
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'public' / 'assets' / 'raw'
OUT = Path(sys.argv[sys.argv.index('--') + 1]).resolve()
NAMES = ('quarry_diorama_hero', 'quarry_cliff_wall_a', 'quarry_cliff_corner_b', 'leaning_tree_trunk')
TILE = 900


def gpu(scene):
    scene.render.engine = 'CYCLES'
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'OPTIX'
    prefs.refresh_devices()
    for d in prefs.devices:
        d.use = d.type == 'OPTIX'
    scene.cycles.device = 'GPU'


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    gpu(scene)
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    scene.render.resolution_x = scene.render.resolution_y = TILE
    scene.view_settings.view_transform = 'AgX'
    world = bpy.data.worlds.new('w')
    scene.world = world
    world.color = (.13, .2, .23)
    sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN'))
    sun.data.energy = 3.5
    sun.rotation_euler = (math.radians(50), 0, math.radians(35))
    scene.collection.objects.link(sun)
    cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam'))
    cam.data.type = 'ORTHO'
    scene.collection.objects.link(cam)
    scene.camera = cam
    tiles = []
    for name in NAMES:
        before = set(scene.objects)
        bpy.ops.import_scene.gltf(filepath=str(RAW / f'{name}.glb'))
        objs = [o for o in scene.objects if o not in before]
        meshes = [o for o in objs if o.type == 'MESH']
        pts = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
        lo = Vector([min(v[i] for v in pts) for i in range(3)])
        hi = Vector([max(v[i] for v in pts) for i in range(3)])
        tris = sum(len(p.vertices) - 2 for o in meshes for p in o.data.polygons)
        mats = {s.material.name for o in meshes for s in o.material_slots if s.material}
        imgs = {(i.name, tuple(i.size)) for i in bpy.data.images}
        print('RAW', name, 'objs', [(o.name, o.type) for o in objs], 'tris', tris, 'mats', sorted(mats),
              'bbox', tuple(round(v, 3) for v in lo), tuple(round(v, 3) for v in hi), flush=True)
        print('IMAGES', sorted(imgs), flush=True)
        center = (lo + hi) / 2
        size = (hi - lo).length
        cam.data.ortho_scale = size * .95
        cam.location = center + Vector((1, -1, .8)).normalized() * size * 2
        cam.rotation_euler = (center - cam.location).to_track_quat('-Z', 'Y').to_euler()
        cam.data.clip_end = size * 6
        path = OUT / f'raw_{name}.png'
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        tiles.append(path)
        for o in objs:
            o.hide_render = True
    sheet = np.zeros((TILE * 2, TILE * 2, 4), dtype=np.float32)
    for i, path in enumerate(tiles):
        img = bpy.data.images.load(str(path))
        px = np.array(img.pixels[:], dtype=np.float32).reshape(TILE, TILE, 4)
        r, c = 1 - i // 2, i % 2  # Blender pixel rows start at the bottom
        sheet[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE] = px
    out = bpy.data.images.new('sheet', TILE * 2, TILE * 2)
    out.pixels = sheet.ravel()
    out.filepath_raw = str(OUT / 'raw_assets_sheet.png')
    out.file_format = 'PNG'
    out.save()
    print('SHEET_COMPLETE', out.filepath_raw, flush=True)


main()
