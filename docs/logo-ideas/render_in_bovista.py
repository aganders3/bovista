"""Draws the puffball logo with bovista itself, as a mesh and as a label volume.

Run: uv run --with pillow python docs/logo-ideas/render_in_bovista.py
"""
import math
from pathlib import Path

import numpy as np
from PIL import Image

import bovista as bv
from make import AMBER, BROWN, CREAM, FERN, GOLD, MOSS, NIGHT, OCHRE, PALE, PINE
from puffball_cutaway import RIND, Ball

HERE = Path(__file__).parent
CORE = .77           # where the rind ends, as a part of the radius
PORE = .2            # angle of the opening on top, in radians
SPORES = [  # position, size, color, turn
    ((.00, 1.10, .05), .13, GOLD, .2), ((-.17, 1.22, .0), .10, FERN, .7), ((.18, 1.24, .1), .10, AMBER, 1.1),
    ((.0, 1.36, -.05), .08, FERN, .4), ((-.30, 1.40, .1), .065, AMBER, .9), ((.33, 1.42, .0), .065, FERN, .1), ((.38, 1.18, .0), .06, GOLD, .6)]
ROOTS = [((-.10, -.80, .1), (-.24, -1.02, .12)), ((.0, -.80, .12), (.02, -1.08, .16)), ((.10, -.80, .1), (.25, -1.0, .12))]


def rgb(color):
    return np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)]) / 255


def cut_axes():
    """The edges of the missing octant, about as in the drawing once seen from VIEW, with y up."""
    axes = np.array(Ball("", yaw=14, pitch=-1, roll=-6).axes) * (1, -1, 1)
    return axes if np.linalg.det(axes) > 0 else axes[::-1]


AXES = cut_axes()


def wart_centers(n=130):
    i = np.arange(n)
    y = 1 - 2 * (i + .5) / n
    r, t = np.sqrt(1 - y * y), i * 2.39996
    v = np.stack([r * np.cos(t), y, r * np.sin(t)], 1)
    near_cut = (v @ AXES.T > -.12).all(1)
    return v[(y < .9) & (y > -.9) & ~near_cut]


WARTS = wart_centers()


def wartiness(v):
    """0 on smooth skin, to 1 on top of a wart, for directions (n, 3)."""
    out = np.empty(len(v))
    for i in range(0, len(v), 100_000):
        out[i:i + 100_000] = (v[i:i + 100_000] @ WARTS.T).max(1)
    angle = np.arccos(np.clip(out, -1, 1))
    return np.clip(1 - (angle / .062) ** 2, 0, 1)


def radius(v):
    """How far the skin is from the center. The whole shape is this one function."""
    x, y, z = v.T
    squash = np.where(y > 0, .9, .84)
    r = 1 / np.sqrt(x * x + z * z + (y / squash) ** 2)
    r += .028 * np.sqrt(wartiness(v))
    polar, around = np.arccos(np.clip(y, -1, 1)), np.arctan2(z, x)
    r -= .12 * np.clip((PORE - polar) / .05, 0, 1)
    torn = .55 + .45 * np.cos(9 * around)
    return r + .07 * torn * np.exp(-((polar - PORE - .015) / .03) ** 2)


def skin_colors(v, smooth=True):
    polar = np.arccos(np.clip(v[:, 1], -1, 1))
    colors = np.tile(rgb(GOLD), (len(v), 1))
    wart = np.clip(wartiness(v) / .25, 0, 1)[:, None]
    colors += (rgb(PALE) - colors) * (wart if smooth else wart > .4)
    colors[polar < PORE + .05] = rgb(OCHRE)
    colors[polar < PORE] = rgb(BROWN)
    return colors


# --- As a mesh -------------------------------------------------------------------------

class Builder:
    def __init__(self):
        self.parts, self.count = [], 0

    def add(self, vertices, faces, colors, normals):
        colors, normals = np.broadcast_to(colors, vertices.shape), np.broadcast_to(normals, vertices.shape)
        self.parts.append((vertices, faces + self.count, colors, normals))
        self.count += len(vertices)

    def arrays(self):
        v, f, c, n = (np.concatenate(p) for p in zip(*self.parts))
        c = np.column_stack([c * 1.08, np.ones(len(c))])  # make up for the shading, which darkens
        return v.astype("f4"), f.astype("u4"), c.astype("f4"), n.astype("f4")


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def skin_normals(p):
    def implicit(q):
        return np.linalg.norm(q, axis=1) - radius(unit(q))
    e = .004
    return unit(np.stack([implicit(p + e * d) - implicit(p - e * d) for d in np.eye(3)], 1))


def triangle_grid(n):
    index = {}
    for i in range(n + 1):
        for j in range(n + 1 - i):
            index[i, j] = len(index)
    faces = []
    for i, j in index:
        if i + j < n:
            faces.append((index[i, j], index[i + 1, j], index[i, j + 1]))
        if i + j < n - 1:
            faces.append((index[i + 1, j], index[i + 1, j + 1], index[i, j + 1]))
    ij = np.array(list(index)) / n
    return np.column_stack([ij, 1 - ij.sum(1)]), np.array(faces)


def add_box(out, center, size, color, frame):
    for axis in range(3):
        for sign in (-1, 1):
            n, a, b = sign * frame[axis], frame[(axis + 1) % 3], frame[(axis + 2) % 3]
            corners = np.array([n - a - b, n + a - b, n + a + b, n - a + b]) * size / 2 + center
            out.add(corners, np.array([[0, 1, 2], [0, 2, 3]]), color, n)


def turned(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ np.array([[1, 0, 0], [0, math.cos(.4), -math.sin(.4)], [0, math.sin(.4), math.cos(.4)]])


def spots(n):
    """Where the spores in each cut face are: distance as a part of the radius, and angle."""
    i = np.arange(n)
    return CORE * (.25 + .65 * np.sqrt((i + .5) / n)), .16 + (i * .618 % 1) * 1.25


def mesh_arrays():
    out = Builder()
    weights, faces = triangle_grid(220)
    # the skin: the octants of a sphere, but one
    for signs in np.ndindex(2, 2, 2):
        if signs == (0, 0, 0):
            continue
        v = unit(np.tan(weights * math.pi / 4) @ (AXES * (1 - 2 * np.array(signs))[:, None]))
        p = v * radius(v)[:, None]
        out.add(p, faces, skin_colors(v), skin_normals(p))
    # what the cut shows: a quarter of a disc on each side
    floor = np.argmin([(AXES[i] + AXES[(i + 1) % 3])[1] for i in range(3)])
    t = np.linspace(0, math.pi / 2, 400)
    for i in range(3):
        a, b, normal = AXES[i], AXES[(i + 1) % 3], AXES[(i + 2) % 3]
        rim = np.cos(t)[:, None] * a + np.sin(t)[:, None] * b
        rim_r = radius(rim)[:, None]
        k = np.arange(len(t) - 1)
        quads = np.concatenate([np.stack([k, k + 1, k + len(t)], 1), np.stack([k + 1, k + len(t) + 1, k + len(t)], 1)])
        inner = FERN if i == floor else MOSS
        for start, stop, color in ((0, CORE, inner), (CORE, 1, RIND)):
            out.add(np.concatenate([rim * rim_r * start, rim * rim_r * stop]), quads, rgb(color), normal)
        for d, angle in zip(*spots(14)):
            v = math.cos(angle) * a + math.sin(angle) * b
            spin = angle * 5
            u, w = math.cos(spin) * a + math.sin(spin) * b, -math.sin(spin) * a + math.cos(spin) * b
            add_box(out, v * d * radius(v[None])[0], .05, rgb(MOSS if i == floor else FERN), np.array([u, w, normal]))
    for center, size, color, angle in SPORES:
        add_box(out, np.array(center), size, rgb(color), turned(angle))
    for start, end in ROOTS:
        start, end = np.array(start), np.array(end)
        axis = unit(end - start)
        a = unit(np.cross(axis, (0, 0, 1)))
        b = np.cross(axis, a)
        around = np.linspace(0, 2 * math.pi, 25)
        ring = np.cos(around)[:, None] * a + np.sin(around)[:, None] * b
        rings, normals = [], []
        for h in np.linspace(0, 1, 12):
            w = .042 * math.sqrt(1 - h ** 3)
            rings.append(start + (end - start) * h + ring * w)
            normals.append(ring)
        k = (np.arange(11)[:, None] * 25 + np.arange(24)).ravel()
        quads = np.concatenate([np.stack([k, k + 1, k + 25], 1), np.stack([k + 1, k + 26, k + 25], 1)])
        out.add(np.concatenate(rings), quads, rgb(OCHRE), np.concatenate(normals))
    return out.arrays()


# --- As labels -------------------------------------------------------------------------

LABELS = [GOLD, PALE, RIND, MOSS, FERN, BROWN, OCHRE, AMBER]  # IDs from 1
LOW, EXTENT = np.array([-1.2, -1.2, -1.2]), 2.8


def label_volume(n):
    """The same shape as (n, n, n) voxels of IDs, in zyx order."""
    ax = (np.arange(n) + .5) / n * EXTENT
    z, y, x = np.meshgrid(ax + LOW[2], ax + LOW[1], ax + LOW[0], indexing="ij")
    p = np.stack([x.ravel(), y.ravel(), z.ravel()], 1)
    ids = np.zeros(len(p), np.uint8)
    voxel = EXTENT / n
    near = np.flatnonzero(np.linalg.norm(p, axis=1) < 1.15)
    q = p[near]
    v = unit(q)
    r = radius(v)
    part = np.linalg.norm(q, axis=1) / r
    along = q @ AXES.T
    solid = (part < 1) & ~(along > 0).all(1)
    label = np.where(part < CORE, 4, 3)
    skin = (part > 1 - max(1.5 * voxel, .035)) | ((part > CORE) & (v[:, 1] > math.cos(PORE + .12)))
    colors = skin_colors(v, smooth=False)
    for i in (1, 2, 6, 7):
        label[skin & (np.abs(colors - rgb(LABELS[i - 1])).max(1) < .01)] = i
    # spores inside, next to the cut
    for i in range(3):
        a, b = AXES[i], AXES[(i + 1) % 3]
        for d, angle in zip(*spots(14)):
            c = math.cos(angle) * a + math.sin(angle) * b
            c = c * d * radius(c[None])[0]
            label[(np.abs(q - c).max(1) < max(.03, voxel * .75)) & (part < CORE)] = 5
    ids[near[solid]] = label[solid]
    for center, size, color, _ in SPORES:
        ids[np.abs(p - center).max(1) < max(size / 2, voxel * 1.01)] = LABELS.index(color) + 1
    for start, end in ROOTS:
        start, end = np.array(start), np.array(end)
        h = np.clip((p - start) @ (end - start) / ((end - start) @ (end - start)), 0, 1)
        close = np.linalg.norm(p - start - h[:, None] * (end - start), axis=1) < max(.042, voxel * .7)
        ids[close & (ids == 0)] = 7
    return ids.reshape(n, n, n)


def add_labels(viewer, n):
    data, chunk, size = label_volume(n), 32, EXTENT / n
    level = bv.LevelMetadata((n, n, n), (chunk,) * 3, (size,) * 3, 1.0, translation=tuple(float(c) for c in LOW[::-1]))
    visual = bv.LabelVolume(viewer, [level], max_tiles=max(8, math.ceil(n / chunk) ** 3))
    table = [0, 0, 0, 0]
    for color in LABELS:
        table += [*(rgb(color) * 255).round().astype(int).tolist(), 255]
    visual.set_label_table(bytes(table))
    visual.set_display_colors(True)
    viewer.add(visual)

    def load():
        for _ in range(200):
            viewer.prepare()
            wanted = visual.wanted_keys()
            if not wanted and not visual.pending_count():
                return
            for lod, t, z, y, x, _priority in wanted:
                tile = data[z * chunk:(z + 1) * chunk, y * chunk:(y + 1) * chunk, x * chunk:(x + 1) * chunk]
                visual.set_chunk_data_u8(lod, t, z, y, x, np.ascontiguousarray(tile))
        raise RuntimeError("tiles never finished loading")
    return load


def add_mesh(viewer):
    mesh = bv.Mesh(viewer)
    vertices, faces, colors, normals = mesh_arrays()
    mesh.set_data(vertices, faces, colors, normals=normals)
    mesh.set_light((-.3, .5, .8))
    viewer.add(mesh)
    return lambda: None


# From a little above, to look into the opening.
VIEW = (6, 14)


def look(viewer, yaw, pitch):
    yaw, pitch, target = math.radians(yaw), math.radians(pitch), (0, .17, 0)
    d = (math.sin(yaw) * math.cos(pitch), math.sin(pitch), math.cos(yaw) * math.cos(pitch))
    viewer.set_camera(tuple(t + 6 * c for t, c in zip(target, d)), target, (0, 1, 0), .1, 20, ortho_height=2.8)


def render(add, background, size=1400, views=(VIEW,)):
    """Pictures from each (yaw, pitch), drawn at twice the size and scaled down."""
    viewer = bv.Viewer(size, size)
    viewer.initialize_offscreen(size, size)
    viewer.set_background_color(*(float(c) for c in rgb(background)))
    load, pictures = add(viewer), []
    for view in views:
        look(viewer, *view)
        load()
        picture = Image.fromarray(viewer.render_to_array()).convert("RGB")
        pictures.append(picture.resize((size // 2, size // 2), Image.LANCZOS))
    return pictures


KINDS = [("mesh", add_mesh), ("labels-fine", lambda v: add_labels(v, 256)), ("labels-blocky", lambda v: add_labels(v, 48))]


def main():
    sheet = Image.new("RGB", (2100, 1400))
    for i, (name, add) in enumerate(KINDS):
        for j, (theme, background) in enumerate((("light", CREAM), ("dark", NIGHT))):
            picture, = render(add, background)
            picture.save(HERE / f"bovista-{name}-{theme}.png")
            sheet.paste(picture, (i * 700, j * 700))
    sheet.save(HERE / "bovista-render-sheet.png")
    n = 60
    sway = [(VIEW[0] + 28 * math.sin(2 * math.pi * i / n), VIEW[1] + 7 * math.sin(4 * math.pi * i / n)) for i in range(n)]
    first, *rest = render(add_mesh, NIGHT, 960, sway)
    first.save(HERE / "bovista-mesh-turning.webp", save_all=True, append_images=rest, duration=50, loop=0, quality=80)


if __name__ == "__main__":
    main()
