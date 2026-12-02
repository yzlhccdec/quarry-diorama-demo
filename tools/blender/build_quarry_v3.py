"""Run with Blender --background --python build_quarry_v3.py -- WINDOWS_BUILD_DIR [--quick] [--report].

v3 quarry: ~85 hand-placed sawn limestone blocks (boolean chips -> voxel remesh -> Geometry Nodes world-space triplanar
displacement from 16-bit 4K Poly Haven scans -> decimate), joined into three zones (A left+back cliffs, B right cliff +
sun ledge + steps, C pool floor) that are smart-UV'd and Cycles-baked to diffuse / tangent normal / ORM maps.
Poly Haven scan rocks (boulder_01, rock_moss_set_01) line the pool floor and cliff feet. Tree, swing, fence, towels,
export and preview reuse build_quarry.py (v2). Contract coordinates are glTF Y-up (x, y, z); Blender is (x, -z, y), see p().
Previews, compare image and report go to the parent of WINDOWS_BUILD_DIR.
"""
import json
import math
from pathlib import Path
from random import Random
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_quarry as v2  # noqa: E402  (shared helpers; its main() only runs when executed directly)
from build_quarry import p, q, mat, load, mesh, tris, bvh_of, ground, card, pixels  # noqa: E402

TEX3 = Path(__file__).with_name('textures_v3')
OUT, QUICK, C, WATER, GROUPS = v2.OUT, v2.QUICK, v2.C, v2.WATER, v2.GROUPS
TMP = OUT.parent
REPORT = '--report' in sys.argv
R = Random(7301)
VOXEL = .07 if QUICK else .04
TARGET_TRIS = 120_000 if QUICK else 250_000
BAKE = dict(A=1024, B=1024, C=512) if QUICK else dict(A=4096, B=4096, C=2048)
ROCKS = [('quarry_wall', 2.3), ('quarry_wall_02', 2.3), ('rock_face_03', 3.0)]  # (Poly Haven id, metres per tile)
LEDGE, LEDGE_Y = dict(x=[2.3, 5.0], z=[-1.62, 1.0]), 4.35
STONE_LUM = .5  # linear mean luminance every rock scan is normalised to: clear off-white limestone
STONE_TINT = (1.01, 1.0, .95)  # near-neutral grey-white, only a hint of warmth
MOSS = (.05, .185, .014)
TREE_XY = (.35, 4.15)  # Blender xy of the tree cleft (contract x .35, z -4.15): damp, mossy recess
SAND = (.70, .40, .15)
BLOCKS = []
# preview water (x, z), clockwise from above: open glass at z 5 and at x 5 in front of the low steps, elsewhere inside rock
WATER_OUTLINE = [(-4.2, -4.2), (4.0, -4.2), (4.0, 1.6), (4.85, 1.6), (4.85, 2.8), (4.995, 2.8), (4.995, 4.995),
                 (-3.15, 4.995), (-3.15, 2.2), (-4.2, 2.2)]

# ---------------------------------------------------------------- node helpers (shader and geometry trees alike)


def _in(nt, sock, val):
    if isinstance(val, bpy.types.NodeSocket):
        nt.links.new(val, sock)
    elif sock.type == 'VECTOR' and isinstance(val, (int, float)):
        sock.default_value = (val,) * 3
    else:
        sock.default_value = val


def vm(nt, op, a, b=None):
    n = nt.nodes.new('ShaderNodeVectorMath')
    n.operation = op
    _in(nt, n.inputs[0], a)
    if b is not None:
        _in(nt, n.inputs['Scale'] if op == 'SCALE' else n.inputs[1], b)
    return n.outputs['Vector']


def mth(nt, op, a, b=None, clamp=False):
    n = nt.nodes.new('ShaderNodeMath')
    n.operation = op
    n.use_clamp = clamp
    _in(nt, n.inputs[0], a)
    if b is not None:
        _in(nt, n.inputs[1], b)
    return n.outputs[0]


def mix(nt, a, b, f, kind='RGBA', blend='MIX'):
    n = nt.nodes.new('ShaderNodeMix')
    n.data_type = kind
    if kind == 'RGBA':
        n.blend_type = blend
    t = {'RGBA': 'RGBA', 'VECTOR': 'VECTOR', 'FLOAT': 'VALUE'}[kind]
    ab = [s for s in n.inputs if s.type == t and s.name in ('A', 'B')]
    _in(nt, n.inputs[0], f)
    _in(nt, ab[0], a)
    _in(nt, ab[1], b)
    return next(s for s in n.outputs if s.type == t)


def sep(nt, v):
    n = nt.nodes.new('ShaderNodeSeparateXYZ')
    _in(nt, n.inputs[0], v)
    return n.outputs


def ramp(nt, v, a, b):
    """Smoothstep of v from a to b (a > b inverts), clamped to 0..1."""
    n = nt.nodes.new('ShaderNodeMapRange')
    n.interpolation_type = 'SMOOTHSTEP'
    _in(nt, n.inputs['Value'], v)
    n.inputs['From Min'].default_value, n.inputs['From Max'].default_value = a, b
    return n.outputs['Result']


def tri_weights(nt, normal):
    a = vm(nt, 'ABSOLUTE', normal)
    a = vm(nt, 'MULTIPLY', a, a)
    x, y, z = sep(nt, vm(nt, 'MULTIPLY', a, a))[:3]
    total = mth(nt, 'ADD', mth(nt, 'ADD', x, y), z)
    return [mth(nt, 'DIVIDE', c, total) for c in (x, y, z)]


def triplanar(nt, image, coord, w):
    """X faces read (y, z), Y faces (x, z), Z faces (x, y) -- identical in GN and shader so relief and colour line up."""
    s = sep(nt, coord)
    acc = None
    for (a, b), wk in zip(((1, 2), (0, 2), (0, 1)), w):
        cmb = nt.nodes.new('ShaderNodeCombineXYZ')
        nt.links.new(s[a], cmb.inputs[0])
        nt.links.new(s[b], cmb.inputs[1])
        if nt.bl_idname == 'GeometryNodeTree':
            t = nt.nodes.new('GeometryNodeImageTexture')
            _in(nt, t.inputs['Image'], image)
        else:
            t = nt.nodes.new('ShaderNodeTexImage')
            t.image = image
        nt.links.new(cmb.outputs[0], t.inputs['Vector'])
        part = vm(nt, 'SCALE', t.outputs['Color'], wk)
        acc = part if acc is None else vm(nt, 'ADD', acc, part)
    return acc


def soft_clamp(nt, v, edge=4.9, width=.1):
    """|v| passes through up to edge, then eases into edge + width (tanh), so outer relief is squashed, not sliced."""
    a = mth(nt, 'ABSOLUTE', v)
    over = mth(nt, 'MAXIMUM', mth(nt, 'SUBTRACT', a, edge), 0)
    eased = mth(nt, 'ADD', mth(nt, 'MINIMUM', a, edge), mth(nt, 'MULTIPLY', mth(nt, 'TANH', mth(nt, 'DIVIDE', over, width)), width))
    return mth(nt, 'MULTIPLY', mth(nt, 'SIGN', v), eased)


def displace_group():
    ng = bpy.data.node_groups.new('Triplanar 16-bit scan displacement', 'GeometryNodeTree')
    io = ng.interface
    io.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    for name, kind in (('Height', 'NodeSocketImage'), ('Tile', 'NodeSocketFloat'), ('Strength', 'NodeSocketFloat'),
                       ('Offset', 'NodeSocketVector'), ('Macro', 'NodeSocketFloat'), ('Seed', 'NodeSocketFloat')):
        io.new_socket(name, in_out='INPUT', socket_type=kind)
    io.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    N = ng.nodes
    gi, go = N.new('NodeGroupInput'), N.new('NodeGroupOutput')
    pos = N.new('GeometryNodeInputPosition').outputs[0]
    nor = N.new('GeometryNodeInputNormal').outputs[0]
    coord = vm(ng, 'SCALE', vm(ng, 'ADD', pos, gi.outputs['Offset']), mth(ng, 'DIVIDE', 1.0, gi.outputs['Tile']))
    h = triplanar(ng, gi.outputs['Height'], coord, tri_weights(ng, nor))
    noise = N.new('ShaderNodeTexNoise')
    noise.noise_dimensions = '4D'
    ng.links.new(pos, noise.inputs['Vector'])
    ng.links.new(gi.outputs['Seed'], noise.inputs['W'])
    noise.inputs['Scale'].default_value = .45
    noise.inputs['Detail'].default_value = 3
    d = mth(ng, 'ADD', mth(ng, 'MULTIPLY', mth(ng, 'SUBTRACT', h, .5), gi.outputs['Strength']),
            mth(ng, 'MULTIPLY', mth(ng, 'SUBTRACT', noise.outputs['Fac'], .5), gi.outputs['Macro']))
    move = N.new('GeometryNodeSetPosition')
    ng.links.new(gi.outputs['Geometry'], move.inputs['Geometry'])
    ng.links.new(vm(ng, 'SCALE', nor, d), move.inputs['Offset'])
    x, y, z = sep(ng, N.new('GeometryNodeInputPosition').outputs[0])[:3]
    cmb = N.new('ShaderNodeCombineXYZ')
    ng.links.new(soft_clamp(ng, x), cmb.inputs[0])
    ng.links.new(soft_clamp(ng, y), cmb.inputs[1])
    ng.links.new(mth(ng, 'MINIMUM', mth(ng, 'MAXIMUM', z, 0), 9.99), cmb.inputs[2])
    keep = N.new('GeometryNodeSetPosition')
    ng.links.new(move.outputs[0], keep.inputs['Geometry'])
    ng.links.new(cmb.outputs[0], keep.inputs['Position'])
    ng.links.new(keep.outputs[0], go.inputs[0])
    ids = {i.name: i.identifier for i in io.items_tree if getattr(i, 'in_out', '') == 'INPUT'}
    return ng, ids


# ---------------------------------------------------------------- block layout (contract coords: x, y up, z)

def B(zone, x0, x1, y0, y1, z0, z1, **kw):
    BLOCKS.append(dict(zone=zone, lo=(x0, y0, z0), hi=(x1, y1, z1), **kw))


def layout():
    # A: left cliff (inner face ~x -2.9 at the waterline, so the water edge at x -3.2 stays inside rock)
    B('A', -5, -2.9, 0, 1.75, 2.25, 5)
    B('A', -5, -2.92, 1.78, 2.95, 2.6, 5)
    B('A', -5, -2.97, 1.78, 3.6, 2.25, 2.57)  # lower notch block between pillar and terraces
    B('A', -5, -2.93, 2.98, 4.0, 2.6, 5)  # front-left pillar top, 4.0 m
    B('A', -5, -2.95, 0, 2.2, -.5, 2.22)
    B('A', -4.2, -2.6, 2.23, 3.75, -.3, 2.22, mz=.15)  # low mossy step just above the water
    B('A', -5, -4.23, 2.23, 3.9, -.5, 2.22)
    B('A', -5, -3.4, 3.93, 5.4, -.25, 2.22)
    B('A', -3.37, -2.7, 3.78, 4.3, .4, 1.9, mz=.1)
    B('A', -5, -2.9, 0, 1.6, -2.65, -.53)
    B('A', -5, -2.9, 1.63, 3.4, -2.65, -.53)
    B('A', -4.6, -2.75, 3.43, 4.55, -2.5, -.3, mz=.1)
    B('A', -5, -4.63, 3.43, 5.4, -2.65, -.3)
    B('A', -4.6, -3.1, 4.58, 5.4, -2.3, -.28)
    B('A', -5, -3.3, 5.43, 7.4, -1.65, 1.25)  # tall left cliff
    B('A', -5, -3.5, 7.43, 9.2, -1.3, 1.0)
    B('A', -5, -3.05, 5.43, 6.9, -2.65, -1.68)
    # A: back cliff (inner face ~z -2.5)
    B('A', -5, -2.98, 0, 2.4, -5, -2.68)
    B('A', -5, -3.05, 2.43, 4.6, -5, -2.7)
    B('A', -5, -3.1, 4.63, 6.8, -5, -2.72)
    B('A', -5, -3.2, 6.83, 8.3, -5, -2.85)
    for k in range(5):  # broken little stair climbing the back-left corner
        z1 = -3.0 - .36 * k
        B('A', -4.55 + .04 * k, -3.45 - .03 * k, 8.33, 8.33 + .28 * (k + 1), z1 - .34, z1, strength=.07, macro=.03, chips=2)
    B('A', -2.95, -1.0, 0, 1.9, -5, -2.5)
    B('A', -2.95, -.97, 1.93, 3.9, -5, -2.45)
    B('A', -2.95, -1.2, 3.93, 6.0, -5, -2.75)
    B('A', -2.9, -1.0, 6.03, 7.9, -5, -3.0)
    B('A', -1.17, -.3, 3.93, 6.7, -5, -2.6)
    B('A', -.97, 1.35, 0, 2.6, -5, -2.55)
    B('A', -.95, -.3, 2.63, 3.9, -5, -2.55)
    B('A', -.27, 1.35, 2.63, 4.3, -4.62, -2.6, mz=.15)  # cleft shelf the tree roots in
    B('A', -.27, 1.35, 2.63, 6.3, -5, -4.65)
    # B: upper cliff (bike plateau, top 8.3), four staggered courses
    courses = [((0, 2.2), (1.38, 3.3, 5), (-5, -3.4, -1.65)), ((2.23, 4.4), (1.38, 2.6, 5), (-5, -2.9, -1.7)),
               ((4.43, 6.3), (1.38, 3.9, 5), (-5, -3.0, -1.62)), ((6.33, 8.3), (1.38, 3.0, 5), (-5, -1.68))]
    for (y0, y1), xs, zs in courses:
        top = y1 > 8
        for i in range(len(xs) - 1):
            for j in range(len(zs) - 1):
                B('B', xs[i] + (.03 if i else 0), xs[i + 1], y0, y1, zs[j] + (.03 if j else 0), zs[j + 1],
                  **(dict(strength=.06, macro=.025) if top else {}))
    # B: sun ledge (sandstone slab on two courses)
    B('B', 2.3, 3.6, 0, 2.0, -1.62, 1.0)
    B('B', 3.63, 5, 0, 2.0, -1.62, 1.0)
    B('B', 2.3, 5, 2.03, 3.4, -1.62, -.2)
    B('B', 2.3, 5, 2.03, 3.4, -.17, 1.0)
    B('B', 2.3, 5, 3.43, LEDGE_Y, -1.62, 1.0, sand=1, mz=-.4, strength=.03, macro=.015, chips=3, tilt=0)
    # B: entry steps, six cut blocks from 3.85 down to 0.6 under water
    for k, top in enumerate((3.85, 3.15, 2.45, 1.75, 1.1, .6)):
        z0 = 1.03 + .59 * k
        z1 = z0 + .56
        x0, x1 = 2.25 - .05 * k, (5.0 if z1 <= 3.0 else 4.82)
        y0 = max(0, top - 1.2)
        parts = ((x0, 3.6, 0), (3.63, x1, R.uniform(-.05, .05))) if k < 3 else ((x0, x1, 0),)
        for a, b, dy in parts:
            B('B', a, b, y0, top + dy, z0, z1, mz=.3, strength=.2, chips=2)
        if y0 - .03 > .3:
            B('B', x0 + .05, x1, 0, y0 - .03, z0, z1, mz=.2)
    # C: pool floor, staggered thick slabs (tops 0.42-0.75) right out to the front cut faces
    rows = [(-2.75, -.9), (-.87, .9), (.93, 2.6), (2.63, 3.95), (3.98, 5.0)]
    for r, (z0, z1) in enumerate(rows):
        x = -3.1
        while x < 4.9:
            w = R.uniform(1.2, 2.2)
            x1 = min(4.98, x + w) if 4.98 - (x + w) > .6 else 4.98
            top = R.uniform(.45, .6) if r == 4 else R.uniform(.42, .75)
            B('C', x, x1, 0, top, z0, z1, mz=.1, strength=.15, macro=.06, tilt=2.5)
            x = x1 + .03


# ---------------------------------------------------------------- block meshes

def block_object(spec, ng, ids, ratio, cutters):
    (x0, y0, z0), (x1, y1, z1) = spec['lo'], spec['hi']
    centre = p((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)
    size = Vector((x1 - x0, z1 - z0, y1 - y0))  # Blender axes
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    tilt = spec.get('tilt', .8)
    rot = Matrix.Rotation(math.radians(R.uniform(-tilt, tilt)), 4, 'X') @ Matrix.Rotation(math.radians(R.uniform(-tilt, tilt)), 4, 'Y') @ \
        Matrix.Rotation(math.radians(R.uniform(-.6, .6) if tilt else 0), 4, 'Z')
    bmesh.ops.transform(bm, matrix=Matrix.Translation(centre) @ rot @ Matrix.Diagonal((*size, 1)), verts=bm.verts)
    data = bpy.data.meshes.new('block')
    bm.to_mesh(data)
    bm.free()
    obj = bpy.data.objects.new('block', data)
    bpy.context.collection.objects.link(obj)
    for _ in range(spec.get('chips', R.randint(1, 3))):
        # a rotated cube centred on a random top corner or upper vertical edge bites out a broken arris
        cs = R.uniform(.2, .45) * min(size.x, size.y, size.z, 1.6)
        corner = Vector((R.choice((-.5, .5)) * size.x, R.choice((-.5, .5)) * size.y, R.uniform(.05, .5) * size.z))
        if R.random() < .4:  # along a top edge instead of a corner
            axis = R.randrange(2)
            corner[axis] = R.uniform(-.4, .4) * size[axis]
            corner.z = .5 * size.z
        bpy.ops.mesh.primitive_cube_add(size=1, location=centre + corner)
        cut = bpy.context.object
        cut.scale = (cs * R.uniform(.7, 1.4), cs * R.uniform(.7, 1.4), cs * R.uniform(.5, 1.0))
        cut.rotation_euler = (R.uniform(0, math.tau), R.uniform(0, math.tau), R.uniform(0, math.tau))
        cutters.append(cut)
        m = obj.modifiers.new('chip', 'BOOLEAN')
        m.operation, m.object, m.solver = 'DIFFERENCE', cut, 'EXACT'
    rem = obj.modifiers.new('voxels', 'REMESH')
    rem.mode, rem.voxel_size, rem.adaptivity = 'VOXEL', VOXEL, 0
    src = spec.setdefault('src', R.randrange(len(ROCKS)))
    off = (R.uniform(-40, 40), R.uniform(-40, 40), R.uniform(-40, 40))
    gn = obj.modifiers.new('scan displacement', 'NODES')
    gn.node_group = ng
    vals = dict(Height=HEIGHT_LO[src], Tile=ROCKS[src][1], Strength=spec.get('strength', .32), Offset=off,
                Macro=spec.get('macro', .12), Seed=R.uniform(0, 100))
    for k, v in vals.items():  # Blender 5.x: modifier inputs live on .properties.inputs, not as id properties
        getattr(gn.properties.inputs, ids[k]).value = v
    dec = obj.modifiers.new('decimate', 'DECIMATE')
    dec.ratio = ratio
    dg = bpy.context.evaluated_depsgraph_get()
    obj.data = bpy.data.meshes.new_from_object(obj.evaluated_get(dg))
    obj.modifiers.clear()
    bpy.data.meshes.remove(data)
    n = len(obj.data.vertices)
    for name, kind, value in (('src', 'FLOAT', src), ('tile', 'FLOAT', ROCKS[src][1]), ('off', 'FLOAT_VECTOR', off),
                              ('blk', 'FLOAT', R.random()), ('mz', 'FLOAT', spec.get('mz', 0)), ('sand', 'FLOAT', spec.get('sand', 0))):
        attr = obj.data.attributes.new(name, kind, 'POINT')
        attr.data.foreach_set('vector' if kind == 'FLOAT_VECTOR' else 'value', np.tile(np.array(value, np.float32), n).ravel())
    return obj


HEIGHT_LO = []


def build_quarry():
    layout()
    for tid, _ in ROCKS:  # the mesh only resolves ~VOXEL detail: displace from a box-filtered copy of the 16-bit map
        img = load(TEX3 / tid / f'{tid}_disp_4k.png', data=True).copy()
        img.name = f'{tid}_disp_lo'
        img.scale(512, 512)
        HEIGHT_LO.append(img)
    ng, ids = displace_group()
    area = sum(2 * ((b['hi'][0] - b['lo'][0]) * (b['hi'][1] - b['lo'][1]) + (b['hi'][1] - b['lo'][1]) * (b['hi'][2] - b['lo'][2]) +
                    (b['hi'][0] - b['lo'][0]) * (b['hi'][2] - b['lo'][2])) for b in BLOCKS)
    ratio = min(1.0, TARGET_TRIS / (2 * area / VOXEL ** 2))
    print('BLOCKS', len(BLOCKS), 'area m2', round(area), 'decimate ratio', round(ratio, 4), flush=True)
    zones, cutters = {}, []
    for i, spec in enumerate(BLOCKS):
        zones.setdefault(spec['zone'], []).append(block_object(spec, ng, ids, ratio, cutters))
        if i % 10 == 0:
            print('BLOCK', i, flush=True)
    for c in cutters:
        bpy.data.objects.remove(c, do_unlink=True)
    out = {}
    for key, objs in sorted(zones.items()):
        out[key] = v2.join(objs, f'QuarryZone{key}')
        print('ZONE', key, 'blocks', len(objs), 'tris', tris(out[key]), flush=True)
    return out


# ---------------------------------------------------------------- bake-source material and zone bakes

def scan(tid, kind):
    ext = 'png' if kind == 'disp' else 'jpg'
    return load(TEX3 / tid / f'{tid}_{kind}_4k.{ext}', data=kind != 'diff')


def mean_lum(image):
    small = image.copy()
    small.scale(64, 64)
    px = pixels(small)
    bpy.data.images.remove(small)
    rgb = px[:, :3] ** 2.2 if not image.is_float else px[:, :3]  # byte pixels come back in sRGB
    return float((rgb @ np.array([.2126, .7152, .0722])).mean())


def rock_material(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    N = nt.nodes
    bs = N.get('Principled BSDF')
    geo = N.new('ShaderNodeNewGeometry')

    def attr(n, out='Fac'):
        a = N.new('ShaderNodeAttribute')
        a.attribute_name = n
        return a.outputs[out]

    src, tile, blk, mz, sand = attr('src'), attr('tile'), attr('blk'), attr('mz'), attr('sand')
    pos, nrm = geo.outputs['Position'], geo.outputs['Normal']
    w = tri_weights(nt, nrm)
    rc = vm(nt, 'DIVIDE', vm(nt, 'ADD', pos, attr('off', 'Vector')), tile)
    cols, hts = [], []
    for tid, _ in ROCKS:
        diff = scan(tid, 'diff')
        cols.append(vm(nt, 'SCALE', triplanar(nt, diff, rc, w), STONE_LUM / mean_lum(diff)))
        hts.append(triplanar(nt, scan(tid, 'disp'), rc, w))

    def pick(socks, kind):
        first = mix(nt, socks[0], socks[1], mth(nt, 'MINIMUM', src, 1), kind)
        return mix(nt, first, socks[2], mth(nt, 'MAXIMUM', mth(nt, 'SUBTRACT', src, 1), 0), kind)

    rock = pick(cols, 'VECTOR')
    lum = N.new('ShaderNodeRGBToBW')
    nt.links.new(rock, lum.inputs[0])
    warm = vm(nt, 'SCALE', STONE_TINT, lum.outputs[0])
    up = mth(nt, 'MAXIMUM', sep(nt, nrm)[2], 0)
    wet = ramp(nt, sep(nt, pos)[2], WATER + .35, WATER - .15)
    # per-block brightness; submerged floor slabs vary much more so the pool bed reads as separate stones
    blk_gain = mix(nt, mth(nt, 'ADD', .9, mth(nt, 'MULTIPLY', blk, .2)), mth(nt, 'ADD', .7, mth(nt, 'MULTIPLY', blk, .6)), wet, 'FLOAT')
    rock = vm(nt, 'SCALE', mix(nt, rock, warm, .65, 'VECTOR'), blk_gain)
    # large damp-grey water stains running down the vertical faces
    stain_map = N.new('ShaderNodeMapping')
    nt.links.new(pos, stain_map.inputs['Vector'])
    stain_map.inputs['Scale'].default_value = (1, 1, .3)
    stain = N.new('ShaderNodeTexNoise')
    nt.links.new(stain_map.outputs[0], stain.inputs['Vector'])
    stain.inputs['Scale'].default_value = .55
    stain.inputs['Detail'].default_value = 4
    stainf = mth(nt, 'MULTIPLY', ramp(nt, stain.outputs['Fac'], .5, .68), mth(nt, 'MULTIPLY', mth(nt, 'SUBTRACT', 1, up), .45))
    rock = mix(nt, rock, vm(nt, 'SCALE', (.5, .52, .55), lum.outputs[0]), stainf, 'VECTOR')
    # moss: fixed vivid green modulated by the mossy_rock scan's own light/dark structure
    mc = vm(nt, 'DIVIDE', pos, 3.0)
    mdiff = scan('mossy_rock', 'diff')
    ml = N.new('ShaderNodeRGBToBW')
    nt.links.new(triplanar(nt, mdiff, mc, w), ml.inputs[0])
    moss = vm(nt, 'SCALE', MOSS, mth(nt, 'ADD', .35, mth(nt, 'MULTIPLY', ml.outputs[0], 1.3 / max(.05, mean_lum(mdiff) ** .45))))
    ao = N.new('ShaderNodeAmbientOcclusion')
    ao.samples = 16
    ao.inputs['Distance'].default_value = .45
    streak_map = N.new('ShaderNodeMapping')
    nt.links.new(pos, streak_map.inputs['Vector'])
    streak_map.inputs['Scale'].default_value = (1, 1, .22)  # stretched upright: damp runs down the vertical joints
    streak = N.new('ShaderNodeTexNoise')
    nt.links.new(streak_map.outputs[0], streak.inputs['Vector'])
    streak.inputs['Scale'].default_value = 2.2
    streak.inputs['Detail'].default_value = 5
    tree_d = N.new('ShaderNodeVectorMath')
    tree_d.operation = 'DISTANCE'
    _in(nt, tree_d.inputs[0], vm(nt, 'MULTIPLY', pos, (1, 1, 0)))
    tree_d.inputs[1].default_value = (*TREE_XY, 0)
    damp = mth(nt, 'ADD', mth(nt, 'MULTIPLY', ramp(nt, tree_d.outputs['Value'], 2.6, .9), .35),  # wet recess under the tree
               mth(nt, 'ADD', mth(nt, 'MULTIPLY', mth(nt, 'MULTIPLY', up, mth(nt, 'MULTIPLY', ramp(nt, sep(nt, pos)[2], WATER + 1.3, WATER + .3),
                                                                             ramp(nt, sep(nt, pos)[2], WATER - 1.0, WATER - .3))), .3),  # step tops at the waterline
                   mth(nt, 'MULTIPLY', mth(nt, 'SUBTRACT', blk, .5), mth(nt, 'MULTIPLY', wet, .9))))  # mossy vs clean pool slabs
    m_raw = mth(nt, 'ADD', mth(nt, 'MULTIPLY', mth(nt, 'SUBTRACT', 1, ao.outputs['AO']), 2.2),
                mth(nt, 'ADD', mth(nt, 'MULTIPLY', up, .28),
                    mth(nt, 'ADD', mth(nt, 'MULTIPLY', mth(nt, 'SUBTRACT', streak.outputs['Fac'], .5), .9),
                        mth(nt, 'ADD', mth(nt, 'MULTIPLY', mth(nt, 'SUBTRACT', .5, geo.outputs['Pointiness']), 1.2),
                            mth(nt, 'ADD', damp, mth(nt, 'SUBTRACT', mz, .55))))))
    mossf = ramp(nt, m_raw, 0, .35)
    sdiff = scan('dense_sand', 'diff')
    sl = N.new('ShaderNodeRGBToBW')
    nt.links.new(triplanar(nt, sdiff, vm(nt, 'DIVIDE', pos, 1.8), w), sl.inputs[0])
    sandc = vm(nt, 'SCALE', SAND, mth(nt, 'ADD', .55, mth(nt, 'MULTIPLY', sl.outputs[0], .45 / max(.05, mean_lum(sdiff) ** .45))))
    sandf = mth(nt, 'MULTIPLY', sand, ramp(nt, up, .45, .8))
    base = mix(nt, rock, moss, mossf, 'VECTOR')
    base = mix(nt, base, sandc, sandf, 'VECTOR')
    # cavity: scan cracks (low height) and block joints (AO) darken the albedo, as on the real cut faces
    crack = ramp(nt, sep(nt, pick(hts, 'VECTOR'))[0], .22, .5)
    cav = mth(nt, 'MULTIPLY', crack, ramp(nt, ao.outputs['AO'], .35, .9))
    base = vm(nt, 'SCALE', base, mth(nt, 'ADD', .34, mth(nt, 'MULTIPLY', cav, .66)))
    base = mix(nt, base, (.66, .68, .64, 1), mth(nt, 'MULTIPLY', wet, .9), 'RGBA', 'MULTIPLY')
    nt.links.new(base, bs.inputs['Base Color'])
    rough = triplanar(nt, scan('quarry_wall', 'rough'), rc, w)
    rough = mix(nt, mix(nt, rough, .9, mossf, 'FLOAT'), .45, wet, 'FLOAT')
    nt.links.new(rough, bs.inputs['Roughness'])
    bump = N.new('ShaderNodeBump')
    bump.inputs['Strength'].default_value = .85
    bump.inputs['Distance'].default_value = .035
    nt.links.new(pick(hts, 'VECTOR'), bump.inputs['Height'])
    nt.links.new(bump.outputs['Normal'], bs.inputs['Normal'])
    return m


def gltf_output_node(nt):
    ng = bpy.data.node_groups.get('glTF Material Output')
    if ng is None:
        ng = bpy.data.node_groups.new('glTF Material Output', 'ShaderNodeTree')
        ng.interface.new_socket('Occlusion', in_out='INPUT', socket_type='NodeSocketFloat')
    n = nt.nodes.new('ShaderNodeGroup')
    n.node_tree = ng
    return n


def save_jpg(img, name, quality=92):
    path = OUT / 'tex_v3' / f'{name}.jpg'
    path.parent.mkdir(exist_ok=True)
    img.filepath_raw = str(path)
    img.file_format = 'JPEG'
    img.save(filepath=str(path), quality=quality)
    out = load(path, img.colorspace_settings.name == 'Non-Color')
    out.name = name
    return out


def baked_material(name, diff, nor, orm):
    m, bs = mat(name)
    nt = m.node_tree
    td, tn, to = (nt.nodes.new('ShaderNodeTexImage') for _ in range(3))
    td.image, tn.image, to.image = diff, nor, orm
    nt.links.new(td.outputs['Color'], bs.inputs['Base Color'])
    nm = nt.nodes.new('ShaderNodeNormalMap')
    nm.uv_map = 'UVMap'
    nt.links.new(tn.outputs['Color'], nm.inputs['Color'])
    nt.links.new(nm.outputs['Normal'], bs.inputs['Normal'])
    sc = nt.nodes.new('ShaderNodeSeparateColor')
    nt.links.new(to.outputs['Color'], sc.inputs['Color'])
    nt.links.new(sc.outputs['Green'], bs.inputs['Roughness'])
    nt.links.new(sc.outputs['Blue'], bs.inputs['Metallic'])
    nt.links.new(sc.outputs['Red'], gltf_output_node(nt).inputs['Occlusion'])
    return m


def bake_zone(obj, key, size, src_mat):
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    dead = [f for f in bm.faces if f.normal.z < -.8 and f.calc_center_median().z < .06]  # base underside, never seen
    bmesh.ops.delete(bm, geom=dead, context='FACES')
    bm.to_mesh(me)
    bm.free()
    for f in me.polygons:
        f.use_smooth = True
    me.uv_layers.new(name='UVMap')
    v2.select([obj])
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=.0015, area_weight=.0, correct_aspect=True)
    bpy.ops.object.mode_set(mode='OBJECT')
    me.materials.clear()
    me.materials.append(src_mat)
    nt = src_mat.node_tree
    target = nt.nodes.new('ShaderNodeTexImage')
    nt.nodes.active = target
    scene = bpy.context.scene
    maps = {}
    for kind in ('DIFFUSE', 'NORMAL', 'ROUGHNESS', 'AO'):
        img = bpy.data.images.new(f'quarry_{key}_{kind.lower()}', size, size, alpha=False)
        if kind != 'DIFFUSE':
            img.colorspace_settings.name = 'Non-Color'
        target.image = img
        scene.cycles.samples = (64 if QUICK else 160) if kind == 'AO' else (8 if QUICK else 24)
        kw = dict(type=kind, margin=8, use_clear=True)
        if kind == 'DIFFUSE':
            kw['pass_filter'] = {'COLOR'}
        if kind == 'NORMAL':
            kw['normal_space'] = 'TANGENT'
        bpy.ops.object.bake(**kw)
        maps[kind] = img
        print('BAKED', key, kind, size, flush=True)
    orm = bpy.data.images.new(f'quarry_{key}_orm', size, size, alpha=False)
    orm.colorspace_settings.name = 'Non-Color'
    px = pixels(maps['AO'])
    px[:, 1] = pixels(maps['ROUGHNESS'])[:, 0]
    px[:, 2] = 0
    orm.pixels.foreach_set(px.ravel())
    orm.scale(size // 2, size // 2)  # AO / roughness are low-frequency: half resolution keeps the GLB web-sized
    m = baked_material(f'Quarry limestone baked zone {key}', save_jpg(maps['DIFFUSE'], f'quarry_{key}_diffuse', 88),
                       save_jpg(maps['NORMAL'], f'quarry_{key}_normal', 90), save_jpg(orm, f'quarry_{key}_orm', 88))
    me.materials.clear()
    me.materials.append(m)


# ---------------------------------------------------------------- Poly Haven scan rocks

def import_scan(mid, target_tris):
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=str(TEX3 / mid / f'{mid}_2k.gltf'))
    new = [o for o in bpy.context.scene.objects if o not in before]
    pieces = []
    for o in new:
        if o.type != 'MESH':
            continue
        o.data.transform(o.matrix_world)
        o.parent = None
        o.matrix_world = Matrix()
        if tris(o) > target_tris:
            dec = o.modifiers.new('decimate', 'DECIMATE')
            dec.ratio = target_tris / tris(o)
            dg = bpy.context.evaluated_depsgraph_get()
            old = o.data
            o.data = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
            o.modifiers.clear()
            bpy.data.meshes.remove(old)
        co = np.array([v.co for v in o.data.vertices])
        lo, hi = co.min(0), co.max(0)
        o.data.transform(Matrix.Translation(-Vector(((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]))))
        pieces.append((o, float(max(hi - lo))))
    for o in new:
        if o.type != 'MESH':
            bpy.data.objects.remove(o, do_unlink=True)
    done = {}  # pieces share materials: grade and resave each image once
    for o, _ in pieces:
        for s in o.material_slots:
            for n in s.material.node_tree.nodes:
                if n.type == 'TEX_IMAGE' and n.image:
                    if n.image.name not in done:
                        new = scan_texture(n.image, f'{mid}_{n.image.name.rsplit(".", 1)[0]}_1k')
                        done[n.image.name] = done[new.name] = new
                    n.image = done[n.image.name]
    return sorted(pieces, key=lambda t: -t[1])


def limestone_grade(rgb):
    """sRGB scan albedo -> the cliffs' grey-white limestone (same tint and luminance); moss pixels keep their green."""
    lin = rgb ** 2.2
    lum = lin @ np.array([.2126, .7152, .0722], np.float32)
    green = np.clip((rgb[:, 1] - (rgb[:, 0] * .62 + rgb[:, 2] * .38) - .02) / .06, 0, 1)[:, None]
    gain = float(np.clip(STONE_LUM * .5 / max(float(lum.mean()), 1e-3), .5, 3))  # cliffs lose ~half to cavity/AO grading
    stone = (lin * .35 + lum[:, None] * np.array(STONE_TINT, np.float32) * .65) * gain
    return np.clip(stone * (1 - green) + lin * gain * green, 0, 1) ** (1 / 2.2)


def scan_texture(image, name):
    """1K JPEG copy (albedo regraded) as a fresh datablock: reusing the imported one exported its packed 2K original."""
    if image.size[0] > 1024:
        image.scale(1024, 1024)
    if image.colorspace_settings.name != 'Non-Color':
        px = pixels(image)
        px[:, :3] = limestone_grade(px[:, :3])
        image.pixels.foreach_set(px.ravel())
    path = OUT / 'tex_v3' / f'{name}.jpg'
    path.parent.mkdir(exist_ok=True)
    image.filepath_raw = str(path)
    image.file_format = 'JPEG'
    image.save(filepath=str(path), quality=88)
    out = bpy.data.images.load(str(path))
    out.colorspace_settings.name = image.colorspace_settings.name
    out.name = name
    return out


# (x, z, longest side m, yaw deg, sink fraction): underwater floor rubble and dry cliff-foot transitions
BOULDERS = [(-2.35, 3.85, .95, 20, .2), (-2.2, -1.85, 1.1, 75, .2), (1.45, -2.1, .9, 140, .2), (1.65, 4.3, .75, 210, .25)]
MOSS_ROCKS = [(-2.95, 1.0, .75, 10, .15), (-2.95, -1.3, .7, 80, .15), (-.8, 4.35, .9, 30, .2), (.95, 3.25, .7, 120, .2),
              (-1.6, .55, .8, 200, .2), (.2, -1.75, .85, 260, .2), (2.0, .25, .7, 300, .2), (-1.9, 2.4, .6, 45, .2),
              (2.6, 4.55, .55, 160, .2), (-.3, -2.2, .7, 15, .2)]


def scan_rocks(bvh):
    out = []
    for mid, places, target in (('boulder_01', BOULDERS, 5000), ('rock_moss_set_01', MOSS_ROCKS, 1800)):
        pieces = import_scan(mid, target)
        for i, (x, z, size, yaw, sink) in enumerate(places):
            src, length = pieces[i % len(pieces)]
            o = src.copy()
            bpy.context.collection.objects.link(o)
            s = size / length
            hit = ground(bvh, x, z)
            h = max(v.co.z for v in src.data.vertices) * s
            o.matrix_world = Matrix.Translation(hit[0] - Vector((0, 0, h * sink))) @ Matrix.Rotation(math.radians(yaw), 4, 'Z') @ Matrix.Scale(s, 4)
            o.name = f'{mid}_scan_{i}'
            out.append(o)
        for src, _ in pieces:
            bpy.data.objects.remove(src, do_unlink=True)
    bpy.context.view_layer.update()
    for o in out:  # bake scale into the mesh so the BVH and exporter see world geometry
        o.data = o.data.copy()
        o.data.transform(o.matrix_world)
        o.matrix_world = Matrix()
    print('SCAN ROCKS', len(out), 'tris', sum(tris(o) for o in out), flush=True)
    return out


# ---------------------------------------------------------------- v3 tree and cliff plants (monkeypatched into v2)

def build_tree(bvh):
    """Taller, slimmer Tripo trunk rooted in the back cleft, leaning 19 deg out over the pool so the crown sits high."""
    tree = v2.import_raw('leaning_tree_trunk', 4096, v2.stone_grade(0, 1.05, (.55, .78, .45)), 'tree')
    tree.hide_render = tree.hide_viewport = False
    co = np.array([v.co for v in tree.data.vertices])
    lo, hi = co.min(0), co.max(0)
    height = 10.6
    s = height / (hi[2] - lo[2])
    base = Vector((co[:, 0].mean(), co[:, 1].mean(), lo[2]))
    hit = ground(bvh, .35, -4.15)
    root = hit[0] - Vector((0, 0, 1.5))  # bury the scan's root boulder so only the roots grip the cleft
    lean = Vector((0, 0, 1)).rotation_difference((Vector((0, 0, 1)) + p(-.3, 0, 1).normalized() * math.tan(math.radians(19))).normalized())
    radial = Matrix.Diagonal((.82, .82, 1, 1))  # slimmer trunk and narrower spread for the same height
    m = Matrix.Translation(root) @ lean.to_matrix().to_4x4() @ Matrix.Rotation(math.radians(35), 4, 'Z') @ radial @ \
        Matrix.Scale(s, 4) @ Matrix.Translation(-base)
    tree.data.transform(m)
    tree.data.update()
    tree.name = 'LeaningTreeTrunk'
    attr = tree.data.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT')
    for d in attr.data:
        d.color = (1, 1, 1, 1)
    print('TREE root', q(root), 'tris', tris(tree), flush=True)
    return tree, root, height


def keep_out(x, z):
    """Sun ledge, entry steps and the bike plateau stay bare (towels, swimmer and bike own them)."""
    return (x > 2.15 and -1.75 < z < 4.7) or (x > 1.3 and z < -1.6)


def cliff_plants(bvh, tree_root):
    """Shrub clumps on real ledge tops and bright ivy curtains on pool-facing and outer faces, cut to their floor."""
    S = v2
    shrubs = ([], [], [], [])
    sites = []
    candidates = [(R.uniform(-4.85, -2.6), R.uniform(-4.85, 4.85)) for _ in range(300)] + \
                 [(R.uniform(-2.8, 1.3), R.uniform(-4.85, -2.6)) for _ in range(120)]
    for x, z in candidates:
        hit = ground(bvh, x, z)
        if not hit or hit[1].z < .72 or hit[0].z < WATER + .6 or keep_out(x, z):
            continue
        if (hit[0].xy - tree_root.xy).length < 1.3 or any((hit[0] - s).length < .9 for s in sites):
            continue
        sites.append(hit[0])
        if len(sites) >= 40:
            break
    for site in sites:
        size = R.uniform(.5, 1.05)
        for k in range(R.randint(6, 9)):
            theta = k * 2.39996 + R.uniform(-.4, .4)
            side = Vector((math.cos(theta), math.sin(theta), R.uniform(-.2, .2))).normalized()
            up = Vector((-side.y * .35, side.x * .35, 1)).normalized()
            t = R.random()
            color = S.SHADE.lerp(S.MIDGREEN, t) if t < .6 else S.MIDGREEN.lerp(S.SUNLIT, (t - .6) * 1.5)
            card(shrubs, site + side * R.uniform(-.12, .12) - Vector((0, 0, .08)), side * size * R.uniform(.7, 1.1),
                 up * size * R.uniform(.6, 1.0), .05 * size, color)
    ivy = ([], [], [], [])
    hung = []
    # (x range, z range, y range, facing, plane test, count): west terraces, left pillar, back wall, east outer face
    bands = [((-3.6, -2.4), (-2.4, 2.2), (3.6, 7.2), (1, 0), lambda h: h.x > -4.4, 12),
             ((-2.9, -2.4), (2.4, 4.8), (1.2, 4.0), (1, 0), lambda h: h.x > -3.3, 5),
             ((-2.9, 1.3), (-3.6, -2.4), (4.2, 8.0), (0, 1), lambda h: -h.y < -2.2, 12),
             ((5.0, 5.0), (-4.6, 4.7), (.8, 4.3), (1, 0), lambda h: h.x > 4.75, 12),
             ((-4.8, 4.6), (5.0, 5.0), (.6, 3.9), (0, 1), lambda h: -h.y > 4.75 and (h.x < -2.9 or h.x > 4.4), 5)]
    for xr, zr, yr, (fx, fz), on_plane, want in bands:
        made = 0
        for _ in range(400):
            if made >= want:
                break
            x, z, y = R.uniform(*xr), R.uniform(*zr), R.uniform(*yr)
            if fx and x > 4.9 and -.45 < z < 1.0:  # the rim towel hangs here
                continue
            hit = bvh.ray_cast(p(x + fx * 3, y, z + fz * 3), -p(fx, 0, fz))
            if not hit[0] or abs(hit[1].z) > .5 or not on_plane(hit[0]) or any((hit[0] - h).length < .6 for h in hung):
                continue
            normal = Vector((hit[1].x, hit[1].y, 0)).normalized()
            top = hit[0] + normal * .07
            below = bvh.ray_cast(top + normal * .05, Vector((0, 0, -1)))
            room = (top.z - below[0].z - .06) if below[0] else top.z
            length = min(R.uniform(1.3, 2.7), room)
            if length < .6:
                continue
            hung.append(hit[0])
            made += 1
            side = Vector((0, 0, 1)).cross(normal).normalized()
            t = R.random()
            color = S.MIDGREEN.lerp(S.SUNLIT, .25 + .5 * t) * 1.3  # bright emerald ivy, not shade green
            for dx, f in ((-.22, 1), (.22, R.uniform(.6, .85))):  # two overlapping cards: a full curtain, ragged hem
                card(ivy, top + side * dx - Vector((0, 0, length * f)), side * R.uniform(.8, 1.3), Vector((0, 0, length * f)), .06, color)
    print('PLANTS shrub sites', len(sites), 'ivy curtains', len(hung), flush=True)
    return shrubs, ivy


_canopy = v2.canopy


def canopy(tree, root, height):
    """v2 crown minus the cards hanging below root + 53 % height: a lifted crown that shows the leaning trunk."""
    (verts, faces, uvs, colors), anchors = _canopy(tree, root, height)
    cut = root.z + height * .53
    out = ([], [], [], [])
    for c in range(len(verts) // 9):  # card() emits 9 verts / 4 quads each
        if min(v.z for v in verts[9 * c:9 * c + 9]) < cut:
            continue
        shift = len(out[0]) - 9 * c
        out[0].extend(verts[9 * c:9 * c + 9])
        out[3].extend(colors[9 * c:9 * c + 9])
        out[1].extend(tuple(i + shift for i in f) for f in faces[4 * c:4 * c + 4])
        out[2].extend(uvs[4 * c:4 * c + 4])
    print('CANOPY lifted: kept', len(out[0]) // 9, 'of', len(verts) // 9, 'cards above', round(cut, 2), flush=True)
    return out, [a for a in anchors if a.z >= cut]


_drape = v2.drape
TOWEL_GAP = .05  # hanging towel stands this far off the outermost rock above it


def drape(bvh, grid, lift=.012):
    """v2 drape, but the part past the rim falls like cloth: it rolls over the rim at rim height, then each row hangs
    TOWEL_GAP outside the outermost rock at or above it (ray-sampled densely between rows too), so no stone corner
    can poke through between vertices."""
    out = _drape(bvh, grid, lift)
    hang = [(i, x, z, h) for i, (x, z, h) in enumerate(grid) if h > 0]
    if not hang:
        return out
    zs = [z for _, _, z, _ in hang]
    top = max(ground(bvh, x, z)[0].z for x in (4.9, 4.97, 4.995) for z in np.linspace(min(zs), max(zs), 12)) + .02
    rows = sorted({h for *_, h in hang})
    reach, face = 4.0, {}
    for h in rows:  # top to bottom: cloth never tucks back in under an overhang
        y = top - (h - rows[0])
        for dy in np.linspace(-.14, .06, 11):  # rows are ~.12 m apart: also see a corner just above the next row
            for z in np.linspace(min(zs) - .03, max(zs) + .03, 30):
                hit = bvh.ray_cast(p(6, y + dy, z), Vector((-1, 0, 0)), 2)
                if hit[0]:
                    reach = max(reach, hit[0].x)
        face[h] = reach + TOWEL_GAP
    for i, _, z, h in hang:
        out[i] = p(face[h], top - (h - rows[0]), z)
    return out


def towel_check(bvh):
    """Self-check: no edge of the hanging towel crosses rock, and every hanging vertex keeps ~TOWEL_GAP clearance."""
    towel = next(o for o in GROUPS['props'] if o.name.startswith('Beach towel draped'))
    w = [towel.matrix_world @ v.co for v in towel.data.vertices]
    crossing = sum(1 for e in towel.data.edges for a, b in [(w[e.vertices[0]], w[e.vertices[1]])]
                   if min(a.x, b.x) > 4.93 and (b - a).length > 1e-6 and bvh.ray_cast(a, b - a, (b - a).length)[0])
    gap = min((v - bvh.find_nearest(v, 3)[0]).length for v in w if v.x > 4.99)
    print('TOWEL hanging edges through rock', crossing, 'min clearance', round(gap, 3), flush=True)
    assert crossing == 0 and gap > .03, (crossing, gap)


v2.build_tree, v2.cliff_plants, v2.canopy, v2.drape, v2.TOWEL_HANG = build_tree, cliff_plants, canopy, drape, 1.4
v2.TOWEL_X1 = 4.97 + 1.4 / 2.4 + .03  # enough cloth past the rim to actually fall TOWEL_HANG
v2.SHADE = Vector((.24, .38, .22))  # lighter crown core: layered, not a black hole


# ---------------------------------------------------------------- main, compare, report

def gltf_stats(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(path))
    meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    n, lo, hi, mats = 0, np.full(3, 1e9), np.full(3, -1e9), set()
    for o in meshes:
        o.data.calc_loop_triangles()
        n += len(o.data.loop_triangles)
        co = np.array([tuple(o.matrix_world @ v.co) for v in o.data.vertices])
        if len(co):
            co = co[:, [0, 2, 1]] * (1, 1, -1)  # Blender Z-up -> glTF Y-up
            lo, hi = np.minimum(lo, co.min(0)), np.maximum(hi, co.max(0))
        mats |= {s.material.name for s in o.material_slots if s.material}
    imgs = sorted(f'{i.name} {i.size[0]}x{i.size[1]}' for i in bpy.data.images if i.size[0])
    return dict(bytes=path.stat().st_size, triangles=n, meshes=len(meshes), materials=len(mats),
                bboxMin=[round(float(v), 3) for v in lo], bboxMax=[round(float(v), 3) for v in hi],
                materialNames=sorted(mats), textures=imgs)


def report():
    lines = []
    for key in ('quarry', 'foliage', 'props'):
        s = gltf_stats(v2.ASSETS / C['assets'][key])
        lines.append(f"{C['assets'][key]}: {s['bytes'] / 2 ** 20:.2f} MiB ({s['bytes']} B), {s['triangles']} tris, "
                     f"{s['meshes']} meshes, {s['materials']} materials")
        lines.append(f"  bbox min {s['bboxMin']} max {s['bboxMax']}")
        lines.append(f"  materials: {', '.join(s['materialNames'])}")
        lines.extend(f'  texture {t}' for t in s['textures'])
    c = json.loads(v2.CONTRACT.read_text(encoding='utf-8'))
    for k in ('bounds', 'upperCliff', 'sunbathingLedge', 'poolBaseY', 'treeAnchor', 'treeCrownCenter', 'swingBranchAnchors',
              'swingSeatCenter', 'swimmerStandPos', 'bicyclePos', 'fenceLine'):
        lines.append(f'contract {k}: {json.dumps(c.get(k))}')
    text = '\n'.join(lines) + '\n'
    (TMP / 'blender_report_v3.txt').write_text(text, encoding='utf-8')
    print(text, 'REPORT_COMPLETE', flush=True)


def compare():
    """author-blender.jpg (left) next to the v3 preview (right), both scaled to 1350 px high."""
    parts = []
    for path in (TMP.parent / 'x-2127910838048559254' / 'media' / 'author-blender.jpg', TMP / 'blender_preview_v3.png'):
        img = bpy.data.images.load(str(path))
        w, h = img.size
        img.scale(round(w * 1350 / h), 1350)
        parts.append(pixels(img).reshape(1350, img.size[0], 4))
    px = np.concatenate(parts, axis=1)
    out = bpy.data.images.new('compare_rock_v3', px.shape[1], 1350, alpha=False)
    out.pixels.foreach_set(px.ravel())
    out.filepath_raw = str(TMP / 'compare_rock_v3.png')
    out.file_format = 'PNG'
    out.save()
    print('COMPARE_COMPLETE', out.filepath_raw, flush=True)


def main():
    if REPORT:
        return report()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    v2.gpu(scene)
    zones = build_quarry()
    rocks = scan_rocks(bvh_of(list(zones.values())))
    src_mat = rock_material('Quarry limestone bake source')
    for key, obj in zones.items():
        bake_zone(obj, key, BAKE[key], src_mat)
    quarry = list(zones.values()) + rocks
    GROUPS['quarry'].extend(quarry)
    bvh = bvh_of(quarry)
    ledge_hit, cliff_hit = ground(bvh, 3.7, -.2), ground(bvh, 3.6, -3.4)
    ledge = dict(LEDGE, topY=round(ledge_hit[0].z, 3))
    print('LEDGE top', ledge['topY'], 'CLIFF top', round(cliff_hit[0].z, 3), flush=True)
    assert abs(ledge['topY'] - LEDGE_Y) < .08 and abs(cliff_hit[0].z - 8.3) < .1, (ledge['topY'], cliff_hit[0].z)

    tree, root, crown = v2.build_foliage(bvh)
    seat_pos, ropes = v2.find_swing(tree, bvh)
    seat = v2.swing_seat(seat_pos)
    feet = v2.fence(bvh, cliff_hit[0].z)
    v2.cloth(bvh)
    towel_check(bvh)
    bike_pos = ground(bvh, 3.45, -3.55)[0]
    swimmer = ground(bvh, 2.88, .15)[0]

    v2.export()
    co = np.concatenate([np.array([tuple(o.matrix_world @ v.co) for v in o.data.vertices]) for o in quarry])
    v2.update_contract({
        'bounds': {'x': [-v2.HALF, v2.HALF], 'y': [0.0, round(float(co[:, 2].max()), 3)], 'z': [-v2.HALF, v2.HALF]},
        'leftPillar': dict(C['leftPillar'], topY=round(ground(bvh, -4.0, 3.6)[0].z, 3)),
        'upperCliff': {'x': [1.38, 5.0], 'z': [-5.0, -1.68], 'topY': round(cliff_hit[0].z, 3)},
        'sunbathingLedge': ledge,
        'poolBaseY': [0.0, round(ground(bvh, .5, 2.0)[0].z, 3)],
        'pool': dict(C['pool'], rightPlatformAndStairs={'x': [2.25, 5.0], 'z': [-1.62, 4.57]},
                     openFaces=[{'z': 5.0, 'x': [-2.9, 5.0]}, {'x': 5.0, 'z': [2.8, 5.0]}]),
        'treeAnchor': q(root),
        'treeCrownCenter': q(crown),
        'swingBranchAnchors': [q(t) for t in ropes],
        'swingSeatCenter': q(seat_pos),
        'swingMaxAngleDeg': v2.SWING_MAX_DEG,
        'swimmerStandPos': q(swimmer),
        'bicyclePos': q(bike_pos),
        'fenceLine': {'height': C['fenceLine']['height'], 'posts': feet},
    })
    v2.preview_scene(seat, ropes, bike_pos, -.35, floor_y=.25, outline=WATER_OUTLINE,
                     shots=((str(TMP / 'blender_preview_v3.png'), C['camera']['position']),
                            (str(TMP / 'blender_preview_v3_back.png'), [-17.5, 13.5, 19.5])))
    compare()


if __name__ == '__main__':
    try:
        main()
    except Exception:  # Blender --background exits 0 on script errors; make failures visible to the caller
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        import os
        os._exit(1)
