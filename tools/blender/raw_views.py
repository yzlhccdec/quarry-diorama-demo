"""Blender --background --python raw_views.py -- OUTDIR: 3 rocks x 5 views (+X,-X,+Y,-Y,top) sheet plus manifold stats."""
import math
from pathlib import Path
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'public' / 'assets' / 'raw'
OUT = Path(sys.argv[sys.argv.index('--') + 1]).resolve()
NAMES = ('quarry_diorama_hero', 'quarry_cliff_wall_a', 'quarry_cliff_corner_b', 'leaning_tree_trunk')
DIRS = [(1, 0, .25), (-1, 0, .25), (0, 1, .25), (0, -1, .25), (0.01, 0.01, 1)]
T = 360

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE'
scene.render.resolution_x = scene.render.resolution_y = T
scene.view_settings.view_transform = 'Standard'
world = bpy.data.worlds.new('w')
scene.world = world
world.color = (.4, .4, .4)
sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN'))
sun.data.energy = 3
sun.rotation_euler = (math.radians(40), 0, math.radians(30))
scene.collection.objects.link(sun)
cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam'))
cam.data.type = 'ORTHO'
cam.data.ortho_scale = 1.25
scene.collection.objects.link(cam)
scene.camera = cam
sheet = np.zeros((T * len(NAMES), T * len(DIRS), 4), dtype=np.float32)
for r, name in enumerate(NAMES):
    before = set(scene.objects)
    bpy.ops.import_scene.gltf(filepath=str(RAW / f'{name}.glb'))
    objs = [o for o in scene.objects if o not in before]
    for o in objs:
        if o.type == 'MESH':
            bm = bmesh.new()
            bm.from_mesh(o.data)
            nm = sum(not e.is_manifold for e in bm.edges)
            bd = sum(e.is_boundary for e in bm.edges)
            print('MANIFOLD', name, 'verts', len(bm.verts), 'nonmanifold_edges', nm, 'boundary', bd,
                  'world_matrix', [list(map(lambda v: round(v, 3), row)) for row in o.matrix_world], flush=True)
            for img in bpy.data.images:
                print('IMGFMT', img.name, img.file_format, img.packed_file is not None, flush=True)
            bm.free()
    for c, d in enumerate(DIRS):
        v = Vector(d).normalized()
        cam.location = v * 4
        cam.rotation_euler = (-v).to_track_quat('-Z', 'Y').to_euler()
        path = OUT / f'view_{r}_{c}.png'
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(str(path))
        px = np.array(img.pixels[:], dtype=np.float32).reshape(T, T, 4)
        rr = len(NAMES) - 1 - r
        sheet[rr * T:(rr + 1) * T, c * T:(c + 1) * T] = px
        bpy.data.images.remove(img)
        path.unlink()
    for o in objs:
        o.hide_render = True
out = bpy.data.images.new('sheet', T * len(DIRS), T * len(NAMES))
out.pixels = sheet.ravel()
out.filepath_raw = str(OUT / 'raw_views.png')
out.file_format = 'PNG'
out.save()
print('VIEWS_COMPLETE', flush=True)
