"""Blender --background --python raw_probe.py: top-down height maps (raw local Blender axes, rows +Y..-Y, cols -X..+X) and manifold after merge."""
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree

RAW = Path(__file__).resolve().parents[2] / 'public' / 'assets' / 'raw'
N = 13
bpy.ops.wm.read_factory_settings(use_empty=True)
for name in ('quarry_diorama_hero', 'quarry_cliff_wall_a', 'quarry_cliff_corner_b', 'leaning_tree_trunk'):
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=str(RAW / f'{name}.glb'))
    obj = [o for o in bpy.context.scene.objects if o not in before and o.type == 'MESH'][0]
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    print(name, 'after merge: verts', len(bm.verts), 'nonmanifold', sum(not e.is_manifold for e in bm.edges), flush=True)
    bvh = BVHTree.FromBMesh(bm)
    lo = Vector([min(v.co[i] for v in bm.verts) for i in range(3)])
    hi = Vector([max(v.co[i] for v in bm.verts) for i in range(3)])
    print(name, 'bbox', tuple(round(v, 3) for v in lo), tuple(round(v, 3) for v in hi))
    for r in range(N):
        y = hi.y - (r + .5) / N * (hi.y - lo.y)
        row = []
        for c in range(N):
            x = lo.x + (c + .5) / N * (hi.x - lo.x)
            hit = bvh.ray_cast(Vector((x, y, hi.z + 1)), Vector((0, 0, -1)))
            row.append(f'{(hit[0].z - lo.z) / (hi.z - lo.z):4.2f}' if hit[0] else ' -- ')
        print(' '.join(row))
    if name == 'leaning_tree_trunk':
        zs = sorted(v.co.z for v in bm.verts)
        for frac in (.1, .3, .5, .7, .9):
            z = lo.z + frac * (hi.z - lo.z)
            band = [v.co for v in bm.verts if abs(v.co.z - z) < .02]
            cx = sum(v.x for v in band) / len(band)
            cy = sum(v.y for v in band) / len(band)
            print('tree band', frac, 'n', len(band), 'center', round(cx, 3), round(cy, 3),
                  'spread', round(max(v.x for v in band) - min(v.x for v in band), 3))
    bm.free()
