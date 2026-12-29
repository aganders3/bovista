"""Variations on the cutaway that look more like a puffball.

Run: python3 docs/logo-ideas/puffball_cutaway.py
"""
import math

from make import (AMBER, BROWN, CREAM, DARK, FERN, GOLD, HERE, MOSS, NIGHT, OCHRE, PALE, PINE,
                  circle, ellipse, line, mix, path, rect, square, svg, wordmark)

RIND = "#fff3cf"


def unit(v):
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v)


def turn(v, axis, degrees):
    """Rotate about the screen's x (0), y (1) or z (2) axis."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    v = list(v)
    v[i], v[j] = c * v[i] - s * v[j], s * v[i] + c * v[j]
    return tuple(v)


class Ball:
    """A squat ball with one octant removed. Screen axes: x right, y down, z to the viewer."""

    def __init__(self, uid, cx=100, cy=106, R=76, yaw=0, pitch=0, roll=0, squash=.9):
        self.uid, self.cx, self.cy, self.R, self.squash = uid, cx, cy, R, squash
        a, b = math.sqrt(2 / 3), math.sqrt(1 / 3)
        axes = [(a * math.cos(math.radians(d)), a * math.sin(math.radians(d)), b) for d in (30, 150, 270)]
        self.axes = [turn(turn(turn(v, 2, roll), 0, pitch), 1, yaw) for v in axes]

    def at(self, v):
        x, y, _ = v
        # flatter underneath than on top, and a little wider low down
        k = self.squash * (.93 if y > 0 else 1)
        return self.cx + self.R * x * (1 + .05 * y), self.cy + self.R * y * k

    def removed(self, v, margin=0):
        return all(sum(p * q for p, q in zip(v, a)) > -margin for a in self.axes)

    def outline(self, k=1):
        pts = [self.at((k * math.cos(t), k * math.sin(t), 0)) for t in (math.pi * i / 60 for i in range(120))]
        return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts) + "Z"

    def skin(self, warts=70, size=4.2, bumps=0):
        out = ""
        if bumps:
            for i in range(bumps):
                t = 2 * math.pi * i / bumps
                x, y = self.at((math.cos(t), math.sin(t), 0))
                out += circle(x, y, 3.6 + (i * 7 % 3) * .5, GOLD if math.sin(t - .75) < .35 else AMBER)
        out += f'<defs><clipPath id="{self.uid}s"><path d="{self.outline()}"/></clipPath></defs>'
        out += path(self.outline(), AMBER)
        R = self.R
        out += ellipse(self.cx - .16 * R, self.cy - .2 * R, 1.08 * R, .98 * R, GOLD, f'clip-path="url(#{self.uid}s)"')
        for i in range(warts):
            y = 1 - 2 * (i + .5) / warts
            r, t = math.sqrt(1 - y * y), i * 2.39996
            v = (r * math.cos(t), y, r * math.sin(t))
            if v[2] < .22 or self.removed(v, .13):
                continue
            px, py = self.at(v)
            tilt = math.degrees(math.atan2(v[1], v[0]))
            out += ellipse(px, py, size * max(v[2], .4), size, PALE, f'transform="rotate({tilt:.0f} {px:.1f} {py:.1f})"')
        return out

    def cut(self, core=.76, spores=9):
        faces = sorted(((self.axes[i], self.axes[(i + 1) % 3]) for i in range(3)), key=lambda f: -(f[0][1] + f[1][1]))
        out = ""
        floor, *walls = faces
        walls.sort(key=lambda f: f[0][0] + f[1][0])
        for (a, b), rind, inner, dot in ((floor, RIND, FERN, MOSS), (walls[0], mix(PALE, AMBER, .35), MOSS, FERN),
                                         (walls[1], mix(AMBER, OCHRE, .35), PINE, MOSS)):
            def point(t, k):
                return self.at(tuple(k * (math.cos(t) * p + math.sin(t) * q) for p, q in zip(a, b)))
            for k, fill in ((1, rind), (core, inner)):
                pts = [self.at((0, 0, 0))] + [point(math.pi / 2 * i / 30, k) for i in range(31)]
                d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts) + "Z"
                out += path(d, fill, f'stroke="{fill}" stroke-width=".6" stroke-linejoin="round"')
            for i in range(spores):
                k, t = core * (.3 + .6 * math.sqrt((i + .5) / spores)), .16 + (i * .618 % 1) * 1.25
                x, y = point(t, k)
                out += square(x, y, 4, dot, i * 37 % 90)
        return out

    def pore(self, w=17, y=-.9):
        """The torn opening on top, where the spores leave."""
        x, y = self.at((-.02, y, 0))
        teeth = 7
        d = f"M{x - w:.1f},{y:.1f}"
        for i in range(teeth):
            d += f" L{x - w + 2 * w * (i + .5) / teeth:.1f},{y - 8 - 3 * (i % 2):.1f} L{x - w + 2 * w * (i + 1) / teeth:.1f},{y - 1:.1f}"
        back = path(d + "Z", OCHRE, f'stroke="{OCHRE}" stroke-width="2" stroke-linejoin="round"')
        return back + ellipse(x, y, w, 5.5, BROWN)

    def root(self, ink):
        x, y = self.cx, self.at((0, 1, 0))[1]
        return "".join(line(f"M{x + a},{y - 4:.1f} q{b},7 {c},{d}", OCHRE, 4.5) for a, b, c, d in ((-7, -1, -9, 11), (0, 3, 1, 15), (7, 1, 10, 10)))


def spores(points):
    return "".join(square(*p) for p in points)


PLUME = ((98, 34, 10, GOLD, 10), (85, 25, 8, FERN, -16), (111, 24, 8, AMBER, 24), (97, 15, 6, FERN, 30),
         (74, 13, 5, AMBER, 12), (122, 11, 5, FERN, -12), (126, 29, 5, GOLD, 35))


def warty(ink, uid):
    b = Ball(uid, cy=100, R=84, squash=.93)
    return b.skin(90, 4.4) + b.cut()


def bumpy(ink, uid):
    b = Ball(uid, cy=98, R=80, squash=.93)
    return b.root(ink) + b.skin(80, 4.4, bumps=44) + b.cut()


def puffing(ink, uid):
    b = Ball(uid, cy=117, R=74, yaw=14, pitch=-15, roll=-6)
    return b.root(ink) + b.skin(80, 4) + b.pore() + b.cut() + spores(PLUME)


def pair(ink, uid):
    back = Ball(uid + "q", cx=62, cy=76, R=50)
    front = Ball(uid, cx=114, cy=118, R=72, yaw=8, pitch=-6)
    return back.skin(60, 3.4) + f'<g clip-path="url(#{uid}qs)">' + path(front.outline(1.09), OCHRE) + "</g>" + front.skin(80, 4.2) + front.cut()


def face(ink, uid):
    b = Ball(uid, cy=112, R=80, yaw=30, pitch=22, roll=12)
    out = b.root(ink) + b.skin(0) + b.cut(spores=7)
    out += "".join(circle(x, y, r, PALE) for x, y, r in ((48, 78, 4.5), (62, 64, 4), (40, 95, 3.5), (77, 54, 3.5), (62, 82, 3)))
    for x in (50, 86):
        out += ellipse(x, 131, 7.5, 9.5, DARK) + rect(x - 5, 124, 6, 6, "#ffffff", 'rx="1"')
    out += ellipse(38, 146, 7, 5, "#f08a3c", 'opacity=".75"') + ellipse(101, 146, 7, 5, "#f08a3c", 'opacity=".75"')
    return out + line("M60,148 Q68,157 77,148", BROWN, 5)


def simple(ink, uid):
    b = Ball(uid, cy=112, R=84, yaw=10, pitch=-12)
    return b.skin(34, 7) + b.pore(20) + b.cut(core=.72, spores=0)


VARIANTS = [("warty", warty, "A. Warty"), ("bumpy", bumpy, "B. Bumpy, with roots"), ("puffing", puffing, "C. Puffing"),
            ("pair", pair, "D. The pair"), ("face", face, "E. Bo, cut open"), ("simple", simple, "F. Simple")]
THEMES = (("light", PINE, CREAM), ("dark", "#e7ecca", NIGHT))


def place(draw, ink, uid, x, y, size):
    return f'<svg x="{x}" y="{y}" width="{size}" height="{size}" viewBox="0 0 200 200">{draw(ink, uid)}</svg>'


def main():
    sheet = rect(0, 0, 1080, 790, "#ffffff")
    for n, (slug, draw, title) in enumerate(VARIANTS):
        x, y = 15 + n % 3 * 355, 15 + n // 3 * 265
        for i, (theme, ink, bg) in enumerate(THEMES):
            (HERE / f"cutaway-{slug}-{theme}.svg").write_text(svg(draw(ink, "m")))
            left = x + i * 170
            sheet += rect(left, y, 170, 214, bg)
            for j, (dx, dy, size) in enumerate(((15, 12, 140), (33, 163, 40), (85, 171, 24), (121, 175, 16))):
                sheet += place(draw, ink, f"u{n}{i}{j}", left + dx, y + dy, size)
        sheet += f'<text x="{x + 4}" y="{y + 236}" font-family="Helvetica" font-weight="bold" font-size="17" fill="{DARK}">{title}</text>'
    for i, (theme, ink, bg) in enumerate(THEMES):
        for j, (slug, draw) in enumerate((("bumpy", bumpy), ("simple", simple))):
            word = wordmark(ink, f"w{i}{j}", draw)
            (HERE / f"wordmark-cutaway-{slug}-{theme}.svg").write_text(svg(word, "0 -14 494 130"))
            sheet += rect(15 + i * 525, 550 + j * 112, 525, 112, bg)
            sheet += f'<svg x="{100 + i * 525}" y="{562 + j * 112}" width="355" height="90" viewBox="0 -14 494 130">{word}</svg>'
    (HERE / "puffball-cutaway-sheet.svg").write_text(svg(sheet, "0 0 1080 790", 'width="1080" height="790"'))


if __name__ == "__main__":
    main()
