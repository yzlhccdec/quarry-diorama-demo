"""Run with Blender --background --python build_quarry.py -- WINDOWS_OUTPUT_DIR [--quick].

Assembles the quarry diorama from the four Tripo H3.1 scans in public/assets/raw, clips it to the
10 x 10 m contract box, exports quarry_block.glb / tree_foliage.glb / props.glb, rewrites the computed
anchors in scene-contract.json and renders two Cycles previews into WINDOWS_OUTPUT_DIR.
Contract coordinates are glTF Y-up (x, y, z); Blender works in (x, -z, y), see p().
"""
import json
import math
from pathlib import Path
from random import Random
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[2]
TEX = Path(__file__).with_name('textures')
RAW = ROOT / 'public' / 'assets' / 'raw'
ASSETS = ROOT / 'public' / 'assets'
ARGS = sys.argv[sys.argv.index('--') + 1:]
OUT = Path(ARGS[0]).resolve()
QUICK = '--quick' in ARGS
CONTRACT = ROOT / 'scene-contract.json'
C = json.loads(CONTRACT.read_text(encoding='utf-8'))
R = Random(52027)
GROUPS = {key: [] for key in ('quarry', 'foliage', 'props')}
HALF = 5.0
WATER = C['waterY']
LEDGE, LEDGE_Y = dict(x=[2.7, 5.0], z=[-1.35, .68]), 4.35  # flat sawn sunbathing top that carries the towels and book
TOWEL_HANG = .85  # how far the rim towel falls down the outer face (v3 raises it)
TOWEL_X1 = 5.0  # rim towel's far edge before draping; past 4.97 the extra length hangs (2.4 m down per m)
SUN = Vector((.62, .58, .53)).normalized()  # contract direction towards the sun: front-right, raking


def p(x, height, z):
    return Vector((x, -z, height))


def q(v):
    """Blender -> contract, rounded for JSON."""
    return [round(v.x, 3), round(v.z, 3), round(-v.y, 3)]


def view_layer():
    return bpy.context.view_layer.objects


def select(objects):
    bpy.ops.object.select_all(action='DESELECT')
    for obj in objects:
        obj.select_set(True)
    view_layer().active = objects[0]


def apply(obj, modifier):
    view_layer().active = obj
    bpy.ops.object.modifier_apply(modifier=modifier.name)


def join(objects, name):
    select(objects)
    if len(objects) > 1:
        bpy.ops.object.join()
    objects[0].name = name
    return objects[0]


def mat(name, color=(.5, .5, .5), rough=.65, metal=0):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    material.diffuse_color = (*color, 1)
    bs = material.node_tree.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value = (*color, 1)
    bs.inputs['Roughness'].default_value = rough
    bs.inputs['Metallic'].default_value = metal
    return material, bs


def node(m, kind):
    return m.node_tree.nodes.new(kind)


def link(m, a, b):
    m.node_tree.links.new(a, b)


def load(path, data=False):
    image = bpy.data.images.load(str(path), check_existing=True)
    if data:
        image.colorspace_settings.name = 'Non-Color'
    return image


def tint_with_vertex_color(m, bs):
    """Base colour = texture x COLOR_0; the glTF exporter keeps the texture and exports the colour attribute."""
    tex_link = bs.inputs['Base Color'].links[0]
    attr = node(m, 'ShaderNodeVertexColor')
    attr.layer_name = 'Col'
    mix = node(m, 'ShaderNodeMix')
    mix.data_type = 'RGBA'
    mix.blend_type = 'MULTIPLY'
    # Mix has one A/B/Result socket per data type with the same name; pick the colour ones by type
    sock = lambda socks, name: next(s for s in socks if s.name == name and s.type == 'RGBA')
    mix.inputs[0].default_value = 1
    link(m, tex_link.from_socket, sock(mix.inputs, 'A'))
    link(m, attr.outputs['Color'], sock(mix.inputs, 'B'))
    link(m, sock(mix.outputs, 'Result'), bs.inputs['Base Color'])


def alpha_material(name, image, cutoff, rough):
    m, bs = mat(name, rough=rough)
    t = node(m, 'ShaderNodeTexImage')
    t.image = image
    link(m, t.outputs['Color'], bs.inputs['Base Color'])
    if cutoff is None:
        link(m, t.outputs['Alpha'], bs.inputs['Alpha'])
        m.surface_render_method = 'BLENDED'
    else:
        gt = node(m, 'ShaderNodeMath')
        gt.operation = 'GREATER_THAN'
        gt.inputs[1].default_value = cutoff
        link(m, t.outputs['Alpha'], gt.inputs[0])
        link(m, gt.outputs[0], bs.inputs['Alpha'])
    bs.inputs['Subsurface Weight'].default_value = 0
    return m, bs


def mesh(name, vertices, faces, material, uvs=None, colors=None):
    data = bpy.data.meshes.new(name)
    data.from_pydata(vertices, [], faces)
    data.update()
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    data.materials.append(material)
    if uvs is not None:
        uv = data.uv_layers.new(name='UVMap')
        for polygon, values in zip(data.polygons, uvs):
            for i, xy in zip(polygon.loop_indices, values):
                uv.data[i].uv = xy
    if colors is not None:
        attr = data.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT')
        for i, c in enumerate(colors):
            attr.data[i].color = (*c, 1)
    return obj


def box(name, center, dimensions, material, rounding=.0):
    bpy.ops.mesh.primitive_cube_add(size=1, location=center)
    obj = bpy.context.object
    obj.name = name
    for v in obj.data.vertices:
        v.co = tuple(x * size for x, size in zip(v.co, dimensions))
    obj.data.materials.append(material)
    if rounding:
        b = obj.modifiers.new('Rounded edge', 'BEVEL')
        b.width = rounding
        b.segments = 3
        apply(obj, b)
    return obj


def tube(name, points, radii, material, sides=10):
    points = [Vector(v) for v in points]
    verts, faces = [], []
    for i, (pos, radius) in enumerate(zip(points, radii)):
        tangent = (points[min(i + 1, len(points) - 1)] - points[max(0, i - 1)]).normalized()
        axis = Vector((0, 1, 0)) if abs(tangent.y) < .91 else Vector((1, 0, 0))
        u = tangent.cross(axis).normalized()
        v = tangent.cross(u).normalized()
        for j in range(sides):
            t = math.tau * j / sides
            verts.append(pos + (math.cos(t) * u + math.sin(t) * v) * radius)
    for i in range(len(points) - 1):
        for j in range(sides):
            a, b = j, (j + 1) % sides
            faces.append((i * sides + a, i * sides + b, (i + 1) * sides + b, (i + 1) * sides + a))
    obj = mesh(name, verts, faces, material)
    for f in obj.data.polygons:
        f.use_smooth = True
    return obj


# ---------------------------------------------------------------- Tripo sources and texture grading

def pixels(image):
    a = np.empty(image.size[0] * image.size[1] * 4, np.float32)
    image.pixels.foreach_get(a)
    return a.reshape(-1, 4)


def resave(image, size, name, grade=None):
    """Downscale an embedded Tripo map, optionally colour-grade it, save as JPEG and return the reloaded file image."""
    if image.size[0] > size:
        image.scale(size, size)
    if grade:
        px = pixels(image)
        px[:, :3] = grade(px[:, :3])
        image.pixels.foreach_set(px.ravel())
    path = OUT / 'tex_v2' / f'{name}.jpg'
    path.parent.mkdir(exist_ok=True)
    image.filepath_raw = str(path)
    image.file_format = 'JPEG'
    bpy.context.scene.render.image_settings.quality = 92
    image.save(filepath=str(path), quality=92)
    out = load(path, image.colorspace_settings.name == 'Non-Color')
    out.name = name
    return out


def stone_grade(warmth, gain, moss=(.74, .84, .58)):
    """Pull the stone towards cream limestone; Tripo's round lime moss blobs become stone with a faint lichen tint."""
    def grade(rgb):
        r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
        green = np.clip((g - (r * .62 + b * .38) - .035) / .07, 0, 1)[:, None]
        lum = (rgb @ np.array([.30, .59, .11], np.float32))[:, None]
        cream = lum * np.array([1.10, 1.0, .84], np.float32)
        stone = (rgb * (1 - warmth) + cream * warmth) * gain
        lichen = cream * gain * np.array(moss, np.float32)
        return np.clip(stone * (1 - green) + lichen * green, 0, 1)
    return grade


def import_raw(name, color_size, grade, key):
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=str(RAW / f'{name}.glb'))
    new = [o for o in bpy.context.scene.objects if o not in before]
    obj = [o for o in new if o.type == 'MESH'][0]
    for o in new:
        if o is not obj:
            bpy.data.objects.remove(o, do_unlink=True)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)  # glTF splits UV seams; weld into a closed solid
    bm.to_mesh(obj.data)
    bm.free()
    m = obj.data.materials[0]
    m.name = f'Tripo {key}'
    for n in m.node_tree.nodes:
        if n.type == 'TEX_IMAGE' and n.image:
            label = n.image.name.split('_')[0]
            is_color = label == 'Color'
            n.image = resave(n.image, color_size if is_color else 2048, f'{key}_{label.lower()}', grade if is_color else None)
    bs = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    if not bs.inputs['Base Color'].links[0].from_node.type == 'MIX':
        tint_with_vertex_color(m, bs)
    obj.name = key
    return obj


def periodic_noise(n, lo, hi, rng):
    """Tileable noise in [-1, 1]: random-phase 1/f spectrum restricted to lo..hi cycles per tile."""
    k = np.hypot(np.fft.fftfreq(n)[:, None] * n, np.fft.rfftfreq(n)[None, :] * n)
    amp = np.where((k >= lo) & (k <= hi), 1 / np.maximum(k, 1), 0)
    field = np.fft.irfft2(amp * np.exp(2j * np.pi * rng.random(amp.shape)), s=(n, n))
    return (field / np.abs(field).max()).astype(np.float32)


SECTION_TILE = 4.8


def scan_mean_color(image):
    """Average stone colour of a graded Tripo atlas (skips the dark atlas gaps and the lichen)."""
    small = image.copy()
    small.scale(256, 256)
    px = pixels(small)[:, :3]
    bpy.data.images.remove(small)
    lum = px @ np.array([.30, .59, .11], np.float32)
    keep = (lum > .3) & (px[:, 1] < px[:, 0] * 1.02)
    assert keep.sum() > 1000, ('no stone pixels in', image.name)
    print('SCAN mean colour', image.name, px[keep].mean(0).round(3), flush=True)
    return px[keep].mean(0)


def section_maps(base, n=2048):
    """Tileable weathered-limestone colour + OpenGL normal for one SECTION_TILE box-UV tile (rows = height), built
    around the scans' own mean colour: tone drift, ochre stains, rain streaks, Poly Haven rock grain and faint ~1.5 m
    bedding planes with a little moss. No vertical joints: on the box-mapped caps they read as cartoon brickwork."""
    rng = np.random.default_rng(7)
    u = ((np.arange(n) + .5) / n)[None, :]
    v = ((np.arange(n) + .5) / n)[:, None]
    wrap = lambda d: (d + .5) % 1 - .5
    groove = np.zeros((n, n), np.float32)
    moss = np.zeros((n, n), np.float32)
    beds = [.10, .43, .74]
    lines = [b + .006 * np.sin(math.tau * (2 * u + i * .37)) + .003 * np.sin(math.tau * (5 * u + i * .71)) for i, b in enumerate(beds)]
    for i, line in enumerate(lines):
        dv = wrap(v - line)
        groove = np.maximum(groove, np.exp(-(dv / .0045) ** 2))
        moss = np.maximum(moss, np.exp(-((dv + .006) / .007) ** 2))
    rock_img = load(TEX / 'polyhaven' / 'rock' / 'color.jpg')
    if tuple(rock_img.size) != (n, n):
        rock_img.scale(n, n)
    rock = pixels(rock_img)[:, :3] @ np.array([.30, .59, .11], np.float32)
    grain = ((rock - rock.mean()) / rock.std()).reshape(n, n)
    tone, stain = periodic_noise(n, 1, 4, rng), periodic_noise(n, 2, 8, rng)
    streak = np.clip(periodic_noise(n, 6, 40, rng)[:1] * 2.5, 0, 1) * np.clip(periodic_noise(n, 1, 3, rng) + .5, 0, 1)
    base = np.asarray(base, np.float32)
    grey = np.full(3, base @ np.array([.30, .59, .11], np.float32))
    a = np.clip(.35 + .5 * tone, 0, .8)[..., None]
    s = (np.clip(stain * 2 - .6, 0, 1) * .4)[..., None]
    col = (base * (1 - a) + grey * a) * (1 - s) + base * np.array((1.06, .92, .78), np.float32) * s
    col *= ((1 + .07 * grain + .06 * tone) * (1 - .22 * groove) * (1 - .12 * streak))[..., None]
    m = (moss * np.clip(periodic_noise(n, 3, 12, rng) * 2, 0, 1) * .3)[..., None]
    col = col * (1 - m) + np.array((.30, .38, .18), np.float32) * m
    h = .12 * grain - .4 * groove + .1 * tone
    nx = -(np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 5
    ny = -(np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 5
    nrm = np.stack([nx, ny, np.ones_like(h)], -1)
    nrm = nrm / np.linalg.norm(nrm, axis=-1, keepdims=True) * .5 + .5
    out = []
    for name, rgb, data in (('section_color', col, False), ('section_normal', nrm, True)):
        img = bpy.data.images.new(name, n, n)
        if data:
            img.colorspace_settings.name = 'Non-Color'
        img.pixels.foreach_set(np.concatenate([np.clip(rgb, 0, 1), np.ones((n, n, 1))], -1).astype(np.float32).ravel())
        out.append(resave(img, n, name))
    return out


def cap_material(scan_color):
    """Box-mapped sawn section stone, generated to match the graded Tripo limestone."""
    color, normal = section_maps(scan_mean_color(scan_color))
    m, bs = mat('Quarry section limestone (box mapped)', rough=.86)
    t = node(m, 'ShaderNodeTexImage')
    t.image = color
    link(m, t.outputs['Color'], bs.inputs['Base Color'])
    tint_with_vertex_color(m, bs)
    nt = node(m, 'ShaderNodeTexImage')
    nt.image = normal
    nm = node(m, 'ShaderNodeNormalMap')
    link(m, nt.outputs['Color'], nm.inputs['Color'])
    link(m, nm.outputs['Normal'], bs.inputs['Normal'])
    return m


def floor_material():
    """Pool floor: Poly Haven clean_pebbles, world-projected on the slab top."""
    m, bs = mat('Pool floor pebbles', rough=.8)
    t = node(m, 'ShaderNodeTexImage')
    t.image = load(TEX / 'polyhaven' / 'gravel' / 'color.jpg')
    link(m, t.outputs['Color'], bs.inputs['Base Color'])
    tint_with_vertex_color(m, bs)
    nt = node(m, 'ShaderNodeTexImage')
    nt.image = load(TEX / 'polyhaven' / 'gravel' / 'normal.jpg', True)
    nm = node(m, 'ShaderNodeNormalMap')
    link(m, nt.outputs['Color'], nm.inputs['Color'])
    link(m, nm.outputs['Normal'], bs.inputs['Normal'])
    return m


# ---------------------------------------------------------------- quarry assembly

def place(src, name, x, y, z, rot=0, decimate=None, flip=False):
    """Copy a Tripo source, rotate about the vertical (degrees), then fit its bbox to the contract box x/y/z ranges."""
    obj = src.copy()
    obj.data = src.data.copy()
    obj.name = name
    obj.hide_render = obj.hide_viewport = False  # copies inherit the hidden source flags; hidden objects skip join/booleans
    bpy.context.collection.objects.link(obj)
    rotation = Matrix.Rotation(math.radians(rot), 4, 'Z')
    if flip:
        rotation = rotation @ Matrix.Rotation(math.pi, 4, 'Y')
    obj.data.transform(rotation)
    co = np.array([v.co for v in obj.data.vertices])
    lo, hi = co.min(0), co.max(0)
    a, b = p(x[0], y[0], z[1]), p(x[1], y[1], z[0])
    target_lo, target_hi = np.minimum(a, b), np.maximum(a, b)
    co = target_lo + (co - lo) / (hi - lo) * (target_hi - target_lo)
    obj.data.vertices.foreach_set('co', co.ravel())
    obj.data.update()
    if decimate:
        d = obj.modifiers.new('Decimate', 'DECIMATE')
        d.ratio = decimate
        apply(obj, d)
    return obj


def clip(obj, cutter, cap, operation='INTERSECT'):
    if cap.name not in obj.data.materials:
        obj.data.materials.append(cap)
    b = obj.modifiers.new('Clip to contract box', 'BOOLEAN')
    b.operation = operation
    b.solver = 'EXACT'
    b.object = cutter
    b.material_mode = 'TRANSFER'
    b.use_hole_tolerant = True
    apply(obj, b)
    assert len(obj.data.polygons) > 4, ('boolean emptied', obj.name)


def box_uv(obj, cap, tile=SECTION_TILE):
    """World-space box projection on section faces, identical across pieces so coplanar caps never shimmer."""
    if cap.name not in obj.data.materials:
        return 0
    index = list(obj.data.materials).index(cap)
    uv = obj.data.uv_layers.active.data
    mw = obj.matrix_world
    count = 0
    for poly in obj.data.polygons:
        if poly.material_index != index:
            continue
        count += 1
        n = poly.normal
        axis = max(range(3), key=lambda i: abs(n[i]))
        for li in poly.loop_indices:
            w = mw @ obj.data.vertices[obj.data.loops[li].vertex_index].co
            a, b = [w[i] for i in range(3) if i != axis]
            uv[li].uv = (a / tile, b / tile)
    return count


def block(name, x, y, z, material, rounding=.0):
    """Axis-aligned stone block from contract ranges (x, height, z)."""
    return box(name, p(sum(x) / 2, sum(y) / 2, sum(z) / 2), (x[1] - x[0], z[1] - z[0], y[1] - y[0]), material, rounding)


def pool_stones(cap):
    """Low flat limestone slabs and pebble clusters on the pool floor (tops at y ~0.45-0.65) so the Three.js caustics
    have relief to play over. Own RNG so the canopy / plant sequences stay as they were."""
    rng = Random(4511)
    bm = bmesh.new()
    floor_y = C['poolBaseY'][1]
    placed = []

    def stone(x, z, rx, rz, th, yaw, tilt, subdiv, sides=0):
        geom = bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=1)
        verts = geom['verts']
        ph = [rng.uniform(0, math.tau) for _ in range(3)]
        # broken-flagstone outline: the hull of `sides` jittered cleavage planes instead of an ellipse (no "coins")
        planes = [(k + rng.uniform(-.3, .3)) * math.tau / sides for k in range(sides)]
        for v in verts:
            d = v.co.normalized()
            r = 1 + .1 * math.sin(3 * d.x + ph[0]) * math.cos(2 * d.y + ph[1]) + .05 * math.sin(5 * d.z + ph[2])
            if sides:
                a = math.atan2(d.y, d.x)
                r *= min([1.7] + [1 / math.cos(a - t) for t in planes if math.cos(a - t) > .2]) * .78
            v.co = Vector((d.x * r * rx, d.y * r * rz, d.z * th * (.6 if d.z > 0 else 1)))  # flat top, rounded belly
        m = Matrix.Translation(p(x, floor_y + th * .3, z)) @ Matrix.Rotation(yaw, 4, 'Z') @ Matrix.Rotation(tilt, 4, 'X')
        bmesh.ops.transform(bm, matrix=m, verts=verts)

    def free(x, z, r):  # inside the visible pool floor, clear of the poolBaseY probe at (0.5, 2.0)
        return math.dist((x, z), (.5, 2.0)) > .6 + r and all(math.dist((x, z), xz) > (r + pr) * .75 for xz, pr in placed)

    while len(placed) < 16:
        x, z, rx = rng.uniform(-2.6, 1.7), rng.uniform(-2.1, 4.5), rng.uniform(.25, .7)
        if free(x, z, rx):
            placed.append(((x, z), rx))
            stone(x, z, rx, rx * rng.uniform(.5, .85), rng.uniform(.07, .15), rng.uniform(0, math.pi), rng.uniform(-.08, .08),
                  2, rng.randint(4, 6))
    clusters = 0
    while clusters < 9:
        cx, cz = rng.uniform(-2.5, 1.6), rng.uniform(-2.0, 4.4)
        if not free(cx, cz, .35):
            continue
        clusters += 1
        placed.append(((cx, cz), .35))
        for _ in range(rng.randint(7, 14)):
            r = rng.uniform(.04, .11)
            stone(cx + rng.uniform(-.4, .4), cz + rng.uniform(-.4, .4), r, r * rng.uniform(.7, 1), r * .55,
                  rng.uniform(0, math.pi), 0, 1)
    data = bpy.data.meshes.new('Pool floor stones')
    bm.to_mesh(data)
    bm.free()
    data.uv_layers.new(name='UVMap')
    data.materials.append(cap)
    for f in data.polygons:
        f.use_smooth = True
    obj = bpy.data.objects.new(data.name, data)
    bpy.context.collection.objects.link(obj)
    return obj


def build_quarry():
    floor = floor_material()
    # The stylised hero scan is not used: only the photographic wall_a / corner_b limestone scans.
    wall = import_raw('quarry_cliff_wall_a', 4096, stone_grade(.55, 1.05), 'cliff_wall')
    corner = import_raw('quarry_cliff_corner_b', 4096, stone_grade(.45, 1.07), 'cliff_corner')
    for src in (wall, corner):
        src.hide_render = src.hide_viewport = True
    # section colour is matched to wall_a's graded scan atlas
    cap = cap_material(next(n.image for n in wall.data.materials[0].node_tree.nodes
                            if n.type == 'TEX_IMAGE' and n.image.name == 'cliff_wall_color'))

    # Thick stone base: pebble pool floor on top, section limestone on every cut side.
    slab = block('Quarry floor slab', (-5.3, 5.3), (0, C['poolBaseY'][1]), (-5.3, 5.3), cap)
    slab.data.materials.append(floor)
    for poly in slab.data.polygons:
        poly.material_index = int(poly.normal.z > .9)
    # Solid cores behind the outer cut planes so the sections read as flat sawn stone, never as scan recesses.
    pieces = [slab] + [block(name, x, y, z, cap) for name, x, y, z in (
        ('West core', (-5.3, -4.4), (0, 3.2), (-5.3, 5.3)),
        ('North core', (-5.3, 5.3), (0, 3.2), (-5.3, -4.4)),
        ('East core', (4.4, 5.3), (0, 3.0), (-5.3, 3.0)),
        ('Front-left core', (-5.3, -3.3), (0, 3.2), (4.4, 5.3)),
        # one flat top for the towels: the scan is sawn off 1 cm lower below, so only this face shows (no coplanar fight)
        ('Sunbathing ledge core', (LEDGE['x'][0], 5.3), (0, LEDGE_Y), (LEDGE['z'][0], LEDGE['z'][1])))]
    bm = bmesh.new()  # dense enough for the per-vertex ochre / damp tint in quarry_colors
    bm.from_mesh(pieces[-1].data)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=12, use_grid_fill=True)
    bm.to_mesh(pieces[-1].data)
    bm.free()
    # Cut-stone entry steps descending from the sunbathing ledge into the water (towards +Z).
    for i, (z0, z1, top, x0) in enumerate(((1.25, 1.82, 4.28, 2.3), (1.8, 2.32, 3.93, 2.55),
                                           (2.3, 2.7, 3.6, 2.4), (2.68, 3.0, 3.37, 2.7))):
        pieces.append(block(f'Entry step {i + 1}', (x0, 5.3), (0, top), (z0, z1), cap, .045))
    # (source, name, x, y, z, rotation, decimate) - rotations point the craggiest faces at the pool.
    # Outer edges reach +-6.3: the scans flare at the base, so only an overshoot lets the clip saw through their
    # full-height tops and leave flat outer sections.
    E = 6.3
    layout = [
        (wall, 'West lower wall', (-E, -2.9), (0, 4.1), (-E, .3), 90, .24),
        (corner, 'Front-left pillar', (-E, -2.95), (0, 4.0), (-.4, E), 90, .24),
        (corner, 'North lower wall', (-3.2, 2.2), (0, 3.9), (-E, -2.6), 0, .24),
        (wall, 'West tower', (-E, -2.55), (3.55, 9.7), (-E, -1.65), 0, .24),
        (corner, 'West broken ledges', (-E, -2.75), (3.4, 7.3), (-2.05, 2.55), 180, .24),
        (wall, 'North wall west', (-3.05, -.45), (3.5, 8.9), (-E, -2.75), -90, .24),
        (corner, 'North notch rubble under the tree', (-.75, 1.95), (3.4, 6.05), (-E, -2.85), 180, .22),
        (wall, 'East cliff base', (1.75, E), (0, 4.75), (-E, -1.55), 90, .22),
        (wall, 'East high cliff', (1.85, E), (4.2, 8.55), (-E, -1.75), 180, .24),
        (wall, 'Sunbathing ledge', (2.05, E), (0, 4.62), (-1.85, 1.55), 180, .24),
    ]
    for src, name, x, y, z, rot, dec in layout:
        pieces.append(place(src, name, x, y, z, rot, dec))
    cutter = box('Contract clip box', p(0, 20, 0), (2 * HALF, 2 * HALF, 40), cap)
    flatten = block('Ledge flattening cutter', (LEDGE['x'][0], 6), (LEDGE_Y - .01, 12), (LEDGE['z'][0], LEDGE['z'][1]), cap)
    caps = 0
    for obj in pieces:
        clip(obj, cutter, cap)
        if obj.name == 'Sunbathing ledge':  # the only piece reaching above LEDGE_Y inside the towel rectangle
            clip(obj, flatten, cap, 'DIFFERENCE')
        n = box_uv(obj, cap)
        box_uv(obj, floor, 1.6)
        print('PIECE', obj.name, 'tris', tris(obj), 'cap faces', n, flush=True)
        caps += n
    stones = pool_stones(cap)
    caps += box_uv(stones, cap)
    print('PIECE', stones.name, 'tris', tris(stones), flush=True)
    pieces.append(stones)
    for obj in (cutter, flatten):
        bpy.data.objects.remove(obj, do_unlink=True)
    for src in (wall, corner):
        bpy.data.objects.remove(src, do_unlink=True)
    quarry = join(pieces, 'QuarryBlock')
    print('QUARRY pieces', len(pieces), 'cap faces', caps, 'tris', tris(quarry), flush=True)
    return quarry


def tris(obj):
    return sum(len(f.vertices) - 2 for f in obj.data.polygons)


def bvh_of(objects):
    bm = bmesh.new()
    for obj in objects:
        tmp = bmesh.new()
        tmp.from_mesh(obj.data)
        tmp.transform(obj.matrix_world)
        data = bpy.data.meshes.new('tmp')
        tmp.to_mesh(data)
        bm.from_mesh(data)
        bpy.data.meshes.remove(data)
        tmp.free()
    tree = BVHTree.FromBMesh(bm)
    bm.free()
    return tree


def ground(bvh, x, z, top=30):
    hit = bvh.ray_cast(p(x, top, z), Vector((0, 0, -1)))
    return hit if hit[0] else None


def quarry_colors(quarry, ledge):
    """COLOR_0: ochre sun-baked sandstone on the bathing ledge, damp darkening near and under the waterline."""
    attr = quarry.data.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT')
    quarry.data.color_attributes.active_color = attr
    normals = [v.normal for v in quarry.data.vertices]
    for i, v in enumerate(quarry.data.vertices):
        x, h, z = v.co.x, v.co.z, -v.co.y
        c = Vector((1, 1, 1))
        wet = min(1, max(0, (WATER + .35 - h) / .5))
        c = c.lerp(Vector((.70, .74, .66)), wet * .8)
        inside = min(x - ledge['x'][0], ledge['x'][1] + .3 - x, z - ledge['z'][0], ledge['z'][1] - z)
        if inside > -.25 and h > ledge['topY'] - .7 and normals[i].z > .35:
            c = c.lerp(Vector((1.0, .72, .45)), min(1, (inside + .25) / .45) * min(1, (h - ledge['topY'] + .7) / .4))
        n = math.sin(x * 1.7 + z * .9) * math.sin(h * 1.3 - x * .6)
        attr.data[i].color = (*(c * (.94 + .06 * n)), 1)


# ---------------------------------------------------------------- tree and foliage

def build_tree(bvh):
    tree = import_raw('leaning_tree_trunk', 4096, stone_grade(0, 1.05, (.55, .78, .45)), 'tree')
    tree.hide_render = tree.hide_viewport = False
    co = np.array([v.co for v in tree.data.vertices])
    lo, hi = co.min(0), co.max(0)
    height = 9.5
    s = height / (hi[2] - lo[2])
    base = Vector(((co[:, 0].mean()), co[:, 1].mean(), lo[2]))
    root_xz = (0.35, -4.15)
    hit = ground(bvh, *root_xz)
    root = hit[0] - Vector((0, 0, 1.7))  # bury the scan's grey root boulder so only the roots grip the crevice
    lean = Quaternion(Vector((1, 0, 0)).cross(Vector((0, 0, 1))).normalized(), 0)
    lean_dir = p(-.25, 0, 1).normalized()
    lean = Vector((0, 0, 1)).rotation_difference((Vector((0, 0, 1)) + lean_dir * math.tan(math.radians(16))).normalized())
    m = Matrix.Translation(root) @ lean.to_matrix().to_4x4() @ Matrix.Rotation(math.radians(35), 4, 'Z') @ \
        Matrix.Scale(s, 4) @ Matrix.Translation(-base)
    tree.data.transform(m)
    tree.data.update()
    tree.name = 'LeaningTreeTrunk'
    attr = tree.data.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT')
    for d in attr.data:
        d.color = (1, 1, 1, 1)
    print('TREE root', q(root), 'tris', tris(tree), flush=True)
    return tree, root, height


def leaf_texture():
    src = load(TEX / 'leaf_cluster_rgba.png')
    img = src.copy()
    img.name = 'leaf_spray_neutral'
    px = pixels(img)
    lum = px[:, :3] @ np.array([.30, .59, .11], np.float32)
    # a bright yellow-green base so COLOR_0 can tint it from sunlit lime to shaded ink-green
    px[:, :3] = np.clip(lum[:, None] / max(.05, float(lum[px[:, 3] > .5].mean())) * np.array([.58, .74, .25]), 0, 1)
    img.pixels.foreach_set(px.ravel())
    path = OUT / 'tex_v2' / 'leaf_spray_neutral.png'
    img.filepath_raw = str(path)
    img.file_format = 'PNG'
    img.save()
    return load(path)


def card(buf, anchor, side, up, bend, color):
    verts, faces, uvs, colors = buf
    at = len(verts)
    normal = side.cross(up).normalized()
    for j in range(3):
        for i in range(3):
            verts.append(anchor + side * (i / 2 - .5) + up * (j / 2) + normal * (bend * (i - 1) ** 2 + .4 * bend * (j - 1) ** 2))
            colors.append(color)
    for j in range(2):
        for i in range(2):
            v = at + i + 3 * j
            faces.append((v, v + 1, v + 4, v + 3))
            uvs.append([(i / 2, j / 2), ((i + 1) / 2, j / 2), ((i + 1) / 2, (j + 1) / 2), (i / 2, (j + 1) / 2)])


SUNLIT, MIDGREEN, SHADE = Vector((1.12, 1.06, .62)), Vector((.60, .80, .55)), Vector((.20, .32, .20))


def canopy(tree, root, height):
    """Leaf sprays seeded on real Tripo branch vertices, shaded by crown depth and sun side; sparse enough to let light through."""
    crown_floor = root.z + height * .42
    twigs = [v.co for v in tree.data.vertices if v.co.z > crown_floor and (v.co.xy - root.xy).length > .9]
    centre = sum(twigs, Vector()) / len(twigs)
    # Round the silhouette: soft-clamp the upper crown (branch wood and leaf anchors alike) into a lobed ellipsoid so
    # the few long tips stop spiking up as bare V forks; the lower crown and the swing branches are left untouched.
    d = np.array([v - centre for v in twigs])
    rh = float(np.percentile(np.hypot(d[:, 0], d[:, 1]), 85))
    rv = float(np.percentile(d[d[:, 2] > 0, 2], 85))

    def envelope(off):
        lobe = 1 + .08 * math.cos(3 * math.atan2(off.y, off.x) + .7)
        return math.sqrt((off.x ** 2 + off.y ** 2) / rh ** 2 + off.z ** 2 / rv ** 2) / lobe

    def squash(v):
        off = v - centre
        w = min(1, max(0, (off.z / rv + .1) / .4))
        e = envelope(off)
        if w == 0 or e <= .8:
            return v
        f = .8 + .22 * math.tanh((e - .8) / .22)
        return centre + off * (1 + w * w * (3 - 2 * w) * (f / e - 1))

    co = np.array([squash(v.co) for v in tree.data.vertices], np.float32)
    tree.data.vertices.foreach_set('co', co.ravel())
    tree.data.update()
    twigs = [squash(v) for v in twigs]
    sun = p(*SUN).normalized()
    buf = ([], [], [], [])
    anchors = []
    picks = R.sample(twigs, min(len(twigs), 4000))
    picks.sort(key=lambda v: -(v - centre).length)
    for v in picks:  # keep outer twigs first, at least 0.34 m apart, so clusters follow branch tips with gaps between
        if all((v - a).length > .34 for a in anchors):
            anchors.append(v)
        if len(anchors) >= 300:  # the extra inner clusters give the crown its dark core
            break
    # Fill the gaps of the upper envelope near real branches so the crown reads as one full cloud, not separate forks.
    from mathutils.kdtree import KDTree
    kd = KDTree(len(twigs))
    for i, v in enumerate(twigs):
        kd.insert(v, i)
    kd.balance()
    filled = 0
    for k in range(900):
        h = 1 - 1.25 * (k + .5) / 900  # Fibonacci directions from the crown top down to slightly below its equator
        ring, az = math.sqrt(max(0, 1 - h * h)), k * 2.39996
        unit = Vector((math.cos(az) * ring * rh, math.sin(az) * ring * rh, h * rv))
        v = centre + unit / envelope(unit) * R.uniform(.72, .92)
        if kd.find(v)[2] < 1.1 and all((v - a).length > .5 for a in anchors):
            anchors.append(v)
            filled += 1
    reach = max((a - centre).length for a in anchors)
    print('CANOPY envelope rh', round(rh, 2), 'rv', round(rv, 2), 'fill clusters', filled, flush=True)
    for a in anchors:
        out = (a - centre)
        depth = min(1, out.length / reach)
        top = min(1, max(0, (a.z - centre.z) / reach + .5))
        # three tiers: sunlit yellow-green crown top, lush mid layer, dark inner core
        base_t = .45 * top + .35 * depth + .25 * max(0, out.normalized().dot(sun))
        for k in range(R.randint(3, 5)):
            t = base_t + R.uniform(-.12, .12)
            color = SHADE.lerp(MIDGREEN, min(1, max(0, t / .38))) if t < .38 else \
                MIDGREEN if t < .62 else MIDGREEN.lerp(SUNLIT, min(1, (t - .62) / .25))
            theta = R.uniform(0, math.tau)
            horiz = Vector((math.cos(theta), math.sin(theta), 0))
            outward = (out.normalized() * .55 + horiz * .45 + Vector((0, 0, R.uniform(-.1, .45)))).normalized()
            side = outward.cross(Vector((0, 0, 1))).normalized()
            if side.length < .1:
                side = horiz
            side = (side + Vector((0, 0, R.uniform(-.3, .3)))).normalized()
            length = R.uniform(.75, 1.25)
            card(buf, a - outward * length * .15, side * length * .85, outward * length, R.uniform(.03, .12) * length, color)
    return buf, anchors


def cliff_plants(bvh, tree_root):
    """Shrub clumps on real ledge tops (ray-cast) and ivy curtains hung on pool-facing faces."""
    shrubs = ([], [], [], [])
    sites = []
    candidates = [(R.uniform(-4.85, -2.6), R.uniform(-4.85, 4.85)) for _ in range(220)] + \
                 [(R.uniform(-2.8, 1.9), R.uniform(-4.85, -2.7)) for _ in range(90)] + \
                 [(R.uniform(1.8, 4.85), R.uniform(-4.85, 3.1)) for _ in range(140)]
    for x, z in candidates:
        hit = ground(bvh, x, z)
        if not hit or hit[1].z < .72 or hit[0].z < WATER + .9:
            continue
        on_ledge = 2.25 < x and -1.55 < z < 1.45
        on_bike_top = 2.0 < x and z < -1.7 and hit[0].z > 8.0 and not (x > 4.3 or z < -4.4)
        if on_ledge or on_bike_top:  # the towels own the whole ledge top
            continue
        if (hit[0].xy - tree_root.xy).length < 1.3:
            continue
        if any((hit[0] - s).length < .95 for s in sites):
            continue
        sites.append(hit[0])
        if len(sites) >= 30:
            break
    for site in sites:
        size = R.uniform(.45, .95)
        for k in range(R.randint(5, 8)):
            theta = k * 2.39996 + R.uniform(-.4, .4)
            side = Vector((math.cos(theta), math.sin(theta), R.uniform(-.2, .2))).normalized()
            up = Vector((-side.y * .35, side.x * .35, 1)).normalized()
            t = R.random()
            color = SHADE.lerp(MIDGREEN, t) if t < .7 else MIDGREEN.lerp(SUNLIT, (t - .7) * 1.6)
            card(shrubs, site + side * R.uniform(-.12, .12) - Vector((0, 0, .08)), side * size * R.uniform(.7, 1.1),
                 up * size * R.uniform(.6, 1.0), .05 * size, color * .9)
    ivy = ([], [], [], [])
    hung = []
    # (contract x range, z range, y range, facing) bands where curtains hang: west ledges, north wall, east outer face, east cliff
    bands = [((-3.6, -2.4), (-1.8, 4.6), (4.2, 7.0), (1, 0)), ((-2.9, 1.5), (-3.6, -2.4), (4.5, 8.2), (0, 1)),
             ((4.9, 5.2), (-1.3, 2.4), (1.6, 4.3), (1, 0)), ((2.2, 4.8), (-2.4, -1.4), (5.0, 8.2), (0, 1))]
    for band_index, (xr, zr, yr, (fx, fz)) in enumerate(bands):
        made = 0
        for _ in range(200):
            if made >= (9 if band_index != 2 else 7):
                break
            x, z, y = R.uniform(*xr), R.uniform(*zr), R.uniform(*yr)
            if band_index == 2 and -.3 < z < .85:  # keep the towel that hangs over the east rim clear
                continue
            start = p(x + fx * 3, y, z + fz * 3)
            hit = bvh.ray_cast(start, -p(fx, 0, fz))
            if not hit[0] or hit[1].z > .5 or any((hit[0] - h).length < .55 for h in hung):
                continue
            hung.append(hit[0])
            made += 1
            normal = Vector((hit[1].x, hit[1].y, 0)).normalized()
            side = Vector((0, 0, 1)).cross(normal).normalized()
            length = R.uniform(1.0, 2.3)
            top = hit[0] + normal * .06
            t = R.random()
            color = SHADE.lerp(MIDGREEN, .4 + .6 * t)
            card(ivy, top - Vector((0, 0, length)), side * R.uniform(.45, .8), Vector((0, 0, length)), .05, color)
    print('PLANTS shrub sites', len(sites), 'ivy curtains', len(hung), flush=True)
    return shrubs, ivy


def build_foliage(bvh):
    tree, root, height = build_tree(bvh)
    leaf_img = leaf_texture()
    leaf, lbs = alpha_material('Leaf sprays (COLOR_0 tinted)', leaf_img, .45, .72)
    tint_with_vertex_color(leaf, lbs)
    vine, vbs = alpha_material('Ivy curtains (COLOR_0 tinted)', load(TEX / 'vine_rgba.png'), .41, .66)
    tint_with_vertex_color(vine, vbs)
    for m in (leaf, vine):
        m.use_backface_culling = False
    crown, anchors = canopy(tree, root, height)
    shrubs, ivy = cliff_plants(bvh, root)
    objs = [tree]
    for name, buf, m in (('TreeCanopyLeaves', crown, leaf), ('CliffShrubs', shrubs, leaf), ('IvyCurtains', ivy, vine)):
        if buf[0]:
            obj = mesh(name, buf[0], buf[1], m, buf[2], buf[3])
            objs.append(obj)
    GROUPS['foliage'].extend(objs)
    centre = sum(anchors, Vector()) / len(anchors)
    print('CANOPY clusters', len(anchors), 'cards', len(crown[1]) // 4, 'centre', q(centre), flush=True)
    return tree, root, centre


SWING_MAX_DEG, SWING_CLEARANCE = 30, .25
# seated 1.55 m rider around the seat centre (x across the seat, y fore/aft, z up): hips, dangling shins, head
RIDER = [Vector((u, v, w)) for u in (-.4, 0, .4) for v in (-.45, 0, .45) for w in (-.6, 0, .55, 1.0)]


def swing_clearance(seat, tops, bvhs):
    """Smallest rider distance to rock / tree over a full fore-aft swing of +-SWING_MAX_DEG about the rope-top axis."""
    axis = (tops[1] - tops[0]).normalized()
    pivot = tops[0] + axis * (seat - tops[0]).dot(axis)
    worst = (9.0, None)
    for k in range(-6, 7):
        rot = Matrix.Rotation(math.radians(SWING_MAX_DEG * k / 6), 3, axis)
        for off in RIDER:
            pt = pivot + rot @ (seat + off - pivot)
            for which, bvh in enumerate(bvhs):
                hit = bvh.find_nearest(pt, 2)
                if hit[0] and hit[3] < worst[0]:
                    worst = (hit[3], (which, SWING_MAX_DEG * k // 6, q(off), q(hit[0])))
    return worst


def find_swing(tree, quarry_bvh):
    """Seat over open water in front of the tree (x -0.7..0, z -0.9..0.1); each rope rises straight to a real Tripo
    branch on either side (the scan has two forward branches flanking this spot), and the rider must clear rock and
    tree by SWING_CLEARANCE over the whole swing."""
    tb = bvh_of([tree])
    found = []
    for i in range(15):
        for j in range(21):  # z up to +0.1: at z > -0.2 the back swing first clears the root reaching out at z -2.57
            x, z = -.7 + i * .05, -.9 + j * .05
            for k in range(18):
                d = .35 + k * .05
                tops = [tb.ray_cast(p(x + dx, WATER + .6, z), Vector((0, 0, 1)), 12)[0] for dx in (-d, d)]
                if None in tops or not all(7.2 < t.z < 11.5 for t in tops):
                    continue
                seat = p(x, WATER + 1.1, z)
                found.append((abs(tops[0].z - tops[1].z) * 3 + d * .5, seat, tops,
                              swing_clearance(seat, tops, [quarry_bvh, tb])))
                break  # narrowest rope spread that reaches wood on both sides
    ok = [f for f in found if f[3][0] >= SWING_CLEARANCE]
    if not ok:
        for f in sorted(found, key=lambda f: -f[3][0])[:6]:
            print('SWING candidate', q(f[1]), [q(t) for t in f[2]], 'clearance', round(f[3][0], 3), f[3][1], flush=True)
    assert ok, ('no clear swing spot under the forward branches', len(found))
    _, seat, tops, (clear, _) = min(ok, key=lambda f: f[0])
    print('SWING seat', q(seat), 'branch hits', [q(t) for t in tops], 'clearance', round(clear, 3), flush=True)
    return seat, tops


# ---------------------------------------------------------------- props

def fence(bvh, top_y):
    zinc = mat('Weathered galvanized zinc', (.23, .245, .237), .46, .79)[0]
    screen = alpha_material('Galvanized chain link mesh', load(TEX / 'fence_rgba.png'), None, .48)[0]
    height = C['fenceLine']['height']
    segments = [((1.95, -4.86), (4.86, -4.86)), ((4.86, -4.86), (4.86, -1.95))]
    posts, rails, panels = [], [], []
    seen = set()
    feet = []
    for a2, b2 in segments:
        # keep the longest stretch that stays on the cliff top, so no panel ever hangs in the air
        steps = int(math.dist(a2, b2) / .1)
        run, best, profile = [], [], []
        for i in range(steps + 1):
            x, z = (a2[k] + (b2[k] - a2[k]) * i / steps for k in (0, 1))
            hit = ground(bvh, x, z)
            profile.append(round(hit[0].z, 2) if hit else None)
            run = run + [hit[0]] if hit and hit[0].z > top_y - .6 else []
            best = max(best, run, key=len)
        run = best
        assert len(run) > 8, ('fence run too short', a2, b2, top_y, profile[::3])
        n = max(1, round((len(run) - 1) * .1 / 1.2))
        pts = [run[round(i * (len(run) - 1) / n)] for i in range(n + 1)]
        feet.append(pts)
        for f in pts:
            key = tuple(round(v, 2) for v in f)
            if key in seen:
                continue
            seen.add(key)
            posts.append(tube('Galvanized steel post', [f - Vector((0, 0, .12)), f + Vector((0, 0, height + .03))], [.032, .028], zinc, 10))
        for k in range(len(pts) - 1):
            a, b = pts[k], pts[k + 1]
            top_a, top_b = a + Vector((0, 0, height)), b + Vector((0, 0, height))
            rails.append(tube('Fence top rail', [top_a, top_b], [.022, .022], zinc, 8))
            u = (b - a).length / .39
            v = (height - .06) / .39
            panels.append(mesh('Chain link lattice', [a + Vector((0, 0, .06)), b + Vector((0, 0, .06)), top_b, top_a], [(0, 1, 2, 3)],
                               screen, [[(0, 0), (u, 0), (u, v), (0, v)]]))
    GROUPS['props'].extend([join(posts, 'FencePosts'), join(rails, 'FenceRails'), join(panels, 'FenceChainLink')])
    return [[q(f) for f in pts] for pts in feet]


def drape(bvh, grid, lift=.012):
    """Lay cloth vertices onto the rock: ray-cast down, or slide down the outer face once past the rim."""
    out = []
    for x, z, hang in grid:
        hit = ground(bvh, min(x, 4.97), z)
        base = hit[0] if hit else p(x, 4.35, z)
        if hang > 0:  # hug the real outer face (sawn section or scan recess) instead of a fixed x = 5 plane
            side = bvh.ray_cast(p(6, base.z - hang, z), Vector((-1, 0, 0)), 2)
            out.append(side[0] + side[1] * lift if side[0] else p(5.0 + lift, base.z - hang, z))
        else:
            out.append(base + Vector((0, 0, lift)))
    return out


def cloth(bvh):
    navy = mat('Towel dyed navy cotton', (.02, .06, .16), .88)[0]
    cream = mat('Towel unbleached cotton stripes', (.78, .76, .70), .91)[0]
    objs = []
    n, m = 40, 24
    # both towels lie inside the flat LEDGE rectangle; the second one runs over the east rim
    for k, (x0, x1, z0, z1, hang_from) in enumerate(((2.95, 4.55, -1.25, -.55, None), (3.55, TOWEL_X1, -.08, .6, 4.97))):
        grid = []
        for j in range(m + 1):
            for i in range(n + 1):
                u, v = i / n, j / m
                x = x0 + (x1 - x0) * u
                z = z0 + (z1 - z0) * v + .015 * math.sin(u * 11 + k)
                hang = 0
                if hang_from and x > hang_from - .02:
                    hang = (x - hang_from + .02) * 1.0 + .0
                    hang = min(hang * 2.4, TOWEL_HANG)
                grid.append((min(x, hang_from or x), z, hang))
        verts = drape(bvh, grid)
        faces, uvs, mats = [], [], []
        for j in range(m):
            for i in range(n):
                a = i + j * (n + 1)
                faces.append((a, a + 1, a + n + 2, a + n + 1))
                uvs.append([(i / n, j / m), ((i + 1) / n, j / m), ((i + 1) / n, (j + 1) / m), (i / n, (j + 1) / m)])
                mats.append(int((i * 9 // n) % 2 == 1))
        obj = mesh('Striped beach towel' if not k else 'Beach towel draped over the rim', verts, faces, navy, uvs)
        obj.data.materials.append(cream)
        for f, mi in zip(obj.data.polygons, mats):
            f.material_index = mi
            f.use_smooth = True
        sol = obj.modifiers.new('Cotton thickness', 'SOLIDIFY')
        sol.thickness = .008
        sol.offset = 1
        apply(obj, sol)
        objs.append(obj)
    # rolled towel (spiral) and a small book, seated on the measured ledge surface
    hit = ground(bvh, 3.1, .3)
    centre = hit[0] + Vector((0, 0, .13))
    verts, faces = [], []
    rings, cuts = 60, 20
    for i in range(rings + 1):
        t = i / rings
        r = .03 + .10 * t
        th = 5.5 * math.pi * t
        for j in range(cuts + 1):
            verts.append(Vector(((j / cuts - .5) * .5, r * math.cos(th), r * math.sin(th))))
    for i in range(rings):
        for j in range(cuts):
            a = i * (cuts + 1) + j
            faces.append((a, a + 1, a + cuts + 2, a + cuts + 1))
    roll = mesh('Rolled beach towel', verts, faces, navy)
    roll.data.materials.append(cream)
    for f in roll.data.polygons:
        f.material_index = int(f.index % cuts in (2, 3, 4, 10, 11, 12, 17))
        f.use_smooth = True
    sol = roll.modifiers.new('Roll thickness', 'SOLIDIFY')
    sol.thickness = .02
    apply(roll, sol)
    roll.location = centre  # pivot on its own centre: the yaw used to swing it about the world origin onto the steps
    roll.location.z = hit[0].z + .003 - min(v.co.z for v in roll.data.vertices)  # rest on the stone after solidify
    roll.rotation_euler.z = -.3
    objs.append(roll)
    cover = mat('Deep olive book cloth', (.076, .099, .047), .82)[0]
    paper = mat('Warm ivory page block', (.69, .624, .47), .84)[0]
    hit = ground(bvh, 3.35, -.3)
    base = hit[0]
    book = [box('Book lower board', base + Vector((0, 0, .009)), (.31, .224, .016), cover, .006),
            box('Book pages', base + Vector((0, 0, .036)), (.29, .205, .04), paper, .004),
            box('Book upper board', base + Vector((0, 0, .064)), (.31, .224, .016), cover, .006)]
    b = join(book, 'PocketBook')
    b.rotation_euler.z = -.4
    objs.append(b)
    bpy.context.view_layer.update()
    for obj in objs:  # self-check: nothing on the ledge may dip into the rock
        sink = 0
        for v in obj.data.vertices:
            w = obj.matrix_world @ v.co
            # depth behind the nearest rock surface; a downward ray misreads cloth hanging on a vertical face
            loc, nor, _, _ = bvh.find_nearest(w, .3)
            sink = max(sink, -(w - loc).dot(nor) if loc else 0)
        print('CLOTH', obj.name, 'max sink into rock', round(sink, 4), flush=True)
        assert sink < .004, (obj.name, sink)
    GROUPS['props'].extend(objs)


def swing_seat(seat_pos):
    wood = mat('Old oiled swing seat', (.201, .114, .050), .79)[0]
    seat = box('SwingSeat', Vector(), (.90, .30, .06), wood, .018)
    seat.location = seat_pos
    seat['ropeAttachLeft'] = [-.35, .03, 0.]
    seat['ropeAttachRight'] = [.35, .03, 0.]
    GROUPS['props'].append(seat)
    return seat


# ---------------------------------------------------------------- export, contract, preview

def gpu(scene, kind='OPTIX'):
    scene.render.engine = 'CYCLES'
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = kind
    prefs.refresh_devices()
    used = [d for d in prefs.devices if d.type == kind and 'RTX 5090' in d.name]
    assert used, [(d.name, d.type) for d in prefs.devices]
    for d in prefs.devices:
        d.use = d in used
    scene.cycles.device = 'GPU'
    print('Cycles device', kind, [d.name for d in used], flush=True)


def export():
    stats = {}
    for key, objects in GROUPS.items():
        select(objects)
        path = ASSETS / C['assets'][key]
        result = bpy.ops.export_scene.gltf(filepath=str(path), export_format='GLB', export_yup=True, use_selection=True,
                                           export_extras=True, export_materials='EXPORT', export_image_format='AUTO',
                                           export_vertex_color='MATERIAL', export_tangents=key != 'props')
        assert 'FINISHED' in result and path.stat().st_size > 10000, (result, path)
        mats = {s.material.name for o in objects for s in o.material_slots if s.material}
        stats[key] = dict(path=str(path), bytes=path.stat().st_size, tris=sum(tris(o) for o in objects if o.type == 'MESH'),
                          materials=len(mats), objects=[o.name for o in objects])
        print('GLB_COMPLETE', path, stats[key]['bytes'], flush=True)
    (OUT / 'export_stats.json').write_text(json.dumps(stats, indent=1))


def update_contract(anchors):
    data = json.loads(CONTRACT.read_text(encoding='utf-8'))
    data.update(anchors)
    CONTRACT.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    print('CONTRACT', json.dumps(anchors), flush=True)


def aim(obj, target):
    obj.rotation_euler = (target - obj.location).to_track_quat('-Z', 'Y').to_euler()


def srgb(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return [x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in c]


def preview_scene(seat, ropes, bike_pos, bike_yaw, shots=None, floor_y=None, outline=None):
    scene = bpy.context.scene
    gpu(scene)
    world = bpy.data.worlds.new('Studio void #21333b')
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes.get('Background')
    bg.inputs['Color'].default_value = (*srgb('#21333b'), 1)
    bg.inputs['Strength'].default_value = 1.0
    # camera sees the exact backdrop colour; lighting uses a brighter cool sky fill
    fill = nt.nodes.new('ShaderNodeBackground')
    fill.inputs['Color'].default_value = (.42, .55, .66, 1)
    fill.inputs['Strength'].default_value = .55
    lp = nt.nodes.new('ShaderNodeLightPath')
    mix = nt.nodes.new('ShaderNodeMixShader')
    nt.links.new(lp.outputs['Is Camera Ray'], mix.inputs[0])
    nt.links.new(fill.outputs[0], mix.inputs[1])
    nt.links.new(bg.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], nt.nodes.get('World Output').inputs['Surface'])
    sun = bpy.data.lights.new('Warm golden raking sun', 'SUN')
    sun.energy = 4.2
    sun.angle = math.radians(2.5)
    sun.color = (1.0, .84, .62)
    lamp = bpy.data.objects.new(sun.name, sun)
    scene.collection.objects.link(lamp)
    lamp.location = p(*(SUN * 30))
    aim(lamp, Vector())

    water, bs = mat('Preview only - clear turquoise quarry water', (.88, .99, .97), .04)
    bs.inputs['Transmission Weight'].default_value = 1.0
    bs.inputs['IOR'].default_value = 1.333
    absorption = node(water, 'ShaderNodeVolumeAbsorption')
    absorption.inputs['Color'].default_value = (.52, .96, .90, 1)  # clear turquoise, light enough to read the floor stones
    absorption.inputs['Density'].default_value = .08
    link(water, absorption.outputs[0], water.node_tree.nodes.get('Material Output').inputs['Volume'])
    wave = node(water, 'ShaderNodeTexNoise')
    wave.inputs['Scale'].default_value = 3.2
    wave.inputs['Detail'].default_value = 4
    bump = node(water, 'ShaderNodeBump')
    bump.inputs['Strength'].default_value = .18
    bump.inputs['Distance'].default_value = .04
    link(water, wave.outputs['Fac'], bump.inputs['Height'])
    link(water, bump.outputs['Normal'], bs.inputs['Normal'])
    # L-shaped volume: open glass faces at z = +5 and x = +5 (z > 3); it runs into the rock elsewhere so the rock hides it
    outline = outline or [(-4.2, -4.2), (3.6, -4.2), (3.6, 3.0), (4.995, 3.0), (4.995, 4.995), (-3.05, 4.995), (-3.05, 2.2), (-4.2, 2.2)]
    floor_y = C['poolBaseY'][1] - .01 if floor_y is None else floor_y
    verts = [p(x, floor_y, z) for x, z in outline] + [p(x, WATER, z) for x, z in outline]
    n = len(outline)
    # outline runs clockwise seen from above, so these windings give outward normals (needed for the refraction)
    faces = [tuple(range(n)), tuple(reversed(range(n, 2 * n)))] + [(i, n + i, n + (i + 1) % n, (i + 1) % n) for i in range(n)]
    vol = mesh('Preview water volume', verts, faces, water)
    assert vol.data.polygons[1].normal.z > .99 and vol.data.polygons[2].normal.y > .99, 'water normals inverted'

    hemp = mat('Preview swing ropes', (.285, .229, .135), .88)[0]
    for side, top in zip((-.35, .35), ropes):
        bottom = seat.location + Vector((side, 0, .03))
        tube('Preview swing rope', [bottom, top + Vector((0, 0, .05))], [.016, .016], hemp, 8)
    path = ASSETS / 'bicycle.glb'
    before = set(scene.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    objs = [ob for ob in scene.objects if ob not in before]
    pts = [o.matrix_world @ Vector(v) for o in objs if o.type == 'MESH' for v in o.bound_box]
    lo = Vector([min(v[i] for v in pts) for i in range(3)])
    hi = Vector([max(v[i] for v in pts) for i in range(3)])
    centre = (lo + hi) / 2
    centre.z = lo.z
    parent = bpy.data.objects.new('Preview bicycle anchor', None)
    scene.collection.objects.link(parent)
    for obj in objs:
        if obj.parent not in objs:
            obj.parent = parent
            obj.location -= centre
    parent.scale = (1.64,) * 3
    parent.rotation_euler.z = bike_yaw
    parent.location = bike_pos

    cam = bpy.data.cameras.new('Contract orthographic camera')
    cam.type = 'ORTHO'
    cam.ortho_scale = C['camera']['orthoScale']
    cam.clip_end = 300
    obj = bpy.data.objects.new(cam.name, cam)
    scene.collection.objects.link(obj)
    scene.camera = obj
    scene.render.resolution_x = 1080
    scene.render.resolution_y = 1350
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.cycles.samples = 64 if QUICK else 192
    scene.cycles.adaptive_threshold = .02
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 10
    scene.cycles.transmission_bounces = 10
    scene.cycles.volume_bounces = 2
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    target = p(*C['camera']['target'])
    shots = shots or (('blender_preview_v2.png', C['camera']['position']), ('blender_preview_v2_back.png', [-17.5, 13.5, 19.5]))
    for name, pos in shots:
        obj.location = p(*pos)
        aim(obj, target)
        scene.render.filepath = str(OUT / name)
        bpy.ops.render.render(write_still=True)
        print('PREVIEW_COMPLETE', scene.render.filepath, flush=True)


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    quarry = build_quarry()
    bvh = bvh_of([quarry])
    ledge_hit = ground(bvh, 3.7, -.2)
    cliff_hit = ground(bvh, 3.6, -3.4)
    ledge = dict(LEDGE, topY=round(ledge_hit[0].z, 3))
    assert abs(ledge['topY'] - LEDGE_Y) < .002, ('ledge top not flat', ledge['topY'])
    quarry_colors(quarry, ledge)
    GROUPS['quarry'].append(quarry)

    tree, root, crown = build_foliage(bvh)
    seat_pos, ropes = find_swing(tree, bvh)
    seat = swing_seat(seat_pos)
    feet = fence(bvh, cliff_hit[0].z)
    cloth(bvh)
    bike_hit = ground(bvh, 3.45, -3.55)
    bike_pos = bike_hit[0]
    swimmer = ground(bvh, 2.65, .2)[0]

    export()
    co = np.array([quarry.matrix_world @ v.co for v in quarry.data.vertices])
    update_contract({
        'bounds': {'x': [-HALF, HALF], 'y': [0.0, round(float(co[:, 2].max()), 3)], 'z': [-HALF, HALF]},
        'upperCliff': {'x': [2.0, 5.0], 'z': [-5.0, -1.8], 'topY': round(cliff_hit[0].z, 3)},
        'sunbathingLedge': ledge,
        'poolBaseY': [0.0, round(ground(bvh, .5, 2.0)[0].z, 3)],
        'pool': dict(C['pool'], rightPlatformAndStairs={'x': [2.0, 5.0], 'z': [-1.85, 3.0]},
                     openFaces=[{'z': 5.0, 'x': [-3.0, 5.0]}, {'x': 5.0, 'z': [3.0, 5.0]}]),
        'treeAnchor': q(root),
        'treeCrownCenter': q(crown),
        'swingBranchAnchors': [q(t) for t in ropes],
        'swingSeatCenter': q(seat_pos),
        'swingMaxAngleDeg': SWING_MAX_DEG,  # the rider clears rock and tree by >= SWING_CLEARANCE up to this angle
        'swimmerStandPos': q(swimmer),
        'bicyclePos': q(bike_pos),
        'fenceLine': {'height': C['fenceLine']['height'], 'posts': feet},
    })
    preview_scene(seat, ropes, bike_pos, -.35)


if __name__ == '__main__':
    main()
