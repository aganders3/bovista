"""Draws the logo ideas: one SVG per idea for light and dark pages, and sheet.html.

Run: python3 docs/logo-ideas/make.py
"""
import math
from pathlib import Path

HERE = Path(__file__).parent
GOLD, AMBER, PALE = "#fed518", "#ebb148", "#f6dd9b"
TAN, BROWN, DARK = "#bd9b5d", "#624a1f", "#2a1c03"
MOSS, FERN, PINE = "#6f7d2e", "#9fb15a", "#3f4d1c"
CREAM, NIGHT = "#f6f8ec", "#14180c"
OCHRE = "#c98a1e"  # the one addition: a shade between amber and brown


def circle(x, y, r, fill, extra=""):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{fill}" {extra}/>'


def ellipse(x, y, rx, ry, fill, extra=""):
    return f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="{rx:.1f}" ry="{ry:.1f}" fill="{fill}" {extra}/>'


def rect(x, y, w, h, fill, extra=""):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}" {extra}/>'


def path(d, fill="none", extra=""):
    return f'<path d="{d}" fill="{fill}" {extra}/>'


def line(d, color, width):
    return path(d, "none", f'stroke="{color}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"')


def square(x, y, s, fill, angle=0):
    return rect(x - s / 2, y - s / 2, s, s, fill, f'rx="{s * .14:.1f}" transform="rotate({angle} {x:.1f} {y:.1f})"')


def mix(a, b, t):
    pa, pb = ([int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in (a, b))
    return "#" + "".join(f"{round(p + (q - p) * t):02x}" for p, q in zip(pa, pb))


def ramp(t):
    """Dark to light, 0 to 1."""
    stops = [OCHRE, AMBER, GOLD, PALE]
    t = min(max(t, 0), 1) * (len(stops) - 1)
    i = min(int(t), len(stops) - 2)
    return mix(stops[i], stops[i + 1], t - i)


def light(x, y, r):
    """Lambert shading of a sphere at the origin, lit from the upper left."""
    z = math.sqrt(max(r * r - x * x - y * y, 0))
    return max(0, (-.5 * x - .6 * y + .62 * z) / r)


# Each idea takes the ink color (which flips on dark pages) and a prefix for ids.

def cutaway(ink, uid):
    R, cx, cy = 80, 100, 100
    ax = {"x": (.7071 * R, .4082 * R), "y": (-.7071 * R, .4082 * R), "z": (0, -.8165 * R)}
    out = [circle(cx, cy, R, GOLD)]

    def quarter(a, b, k):
        (ux, uy), (vx, vy) = ax[a], ax[b]
        pts = []
        for i in range(41):
            t = math.pi / 2 * i / 40
            c, s = math.cos(t) * k, math.sin(t) * k
            pts.append(f"{cx + ux * c + vx * s:.1f},{cy + uy * c + vy * s:.1f}")
        return f"M{cx},{cy} L" + " L".join(pts) + "Z"

    for a, b, rind, core in (("x", "y", PALE, FERN), ("y", "z", AMBER, MOSS), ("x", "z", OCHRE, PINE)):
        out.append(path(quarter(a, b, 1), rind))
        out.append(path(quarter(a, b, .74), core))
    return "".join(out)


def slices(ink, uid):
    R, k = 68, .26
    cuts = (-20, 18)
    out = [f'<defs><clipPath id="{uid}a"><rect x="-90" y="-90" width="180" height="{90 + cuts[0]}"/></clipPath>'
           f'<clipPath id="{uid}b"><rect x="-90" y="{cuts[0]}" width="180" height="{cuts[1] - cuts[0]}"/></clipPath>'
           f'<clipPath id="{uid}c"><rect x="-90" y="{cuts[1]}" width="180" height="90"/></clipPath></defs>']

    def face(y):
        w = math.sqrt(R * R - y * y)
        s = ellipse(0, y, w, w * k, PALE) + ellipse(0, y, w * .8, w * k * .8, FERN)
        for i in range(1, 12):
            r, t = .68 * math.sqrt(i / 12), i * 2.4
            s += ellipse(w * r * math.cos(t), y + w * k * r * math.sin(t), 3, 2, PINE)
        return s

    def under(y, fill):
        w = math.sqrt(R * R - y * y)
        return ellipse(0, y, w, w * k, fill)

    bottom = circle(0, 0, R, OCHRE, f'clip-path="url(#{uid}c)"') + face(cuts[1])
    middle = under(cuts[1], AMBER) + circle(0, 0, R, AMBER, f'clip-path="url(#{uid}b)"') + face(cuts[0])
    top = under(cuts[0], GOLD) + circle(0, 0, R, GOLD, f'clip-path="url(#{uid}a)"')
    top += ellipse(-24, -46, 13, 6, PALE, 'transform="rotate(-32 -24 -46)"')
    out.append(f'<g transform="translate(100 101) rotate(-13)"><g transform="translate(-5 22)">{bottom}</g>'
               f'<g transform="translate(5 0)">{middle}</g><g transform="translate(-3 -23)">{top}</g></g>')
    return "".join(out)


def coarse_to_fine(ink, uid):
    R, x, out = 78, -78, []
    for size, columns in ((26, 2), (13, 2), (6.5, 3)):
        for _ in range(columns):
            n = math.ceil(R / size)
            for j in range(-n, n):
                mx, my = x + size / 2, (j + .5) * size
                if math.hypot(mx, my) < R * 1.0:
                    out.append(rect(100 + x + .6, 100 + j * size + .6, size - 1.2, size - 1.2,
                                    ramp(light(mx, my, R)), f'rx="{size * .09:.1f}"'))
            x += size
    smooth_from = x + .7
    stops = "".join(f'<stop offset="{o}" stop-color="{ramp(1 - o * .95)}"/>' for o in (0, .33, .66, 1))
    out.insert(0, f'<defs><radialGradient id="{uid}g" gradientUnits="userSpaceOnUse" cx="62" cy="54" r="132">{stops}'
                  f'</radialGradient><clipPath id="{uid}c"><rect x="{100 + smooth_from:.1f}" y="0" width="200" height="200"/></clipPath></defs>')
    out.append(circle(100, 100, R, f"url(#{uid}g)", f'clip-path="url(#{uid}c)"'))
    return "".join(out)


def puff(ink, uid):
    out = [ellipse(100, 183, 50, 6, ink, 'opacity=".22"')]
    out.append(path("M46,137 a54,48 0 0 1 108,0 c0,30 -24,46 -54,46 s-54,-16 -54,-46Z", GOLD))
    out.append(path("M154,137 c0,30 -24,46 -54,46 c-22,0 -41,-9 -49,-25 c42,18 78,2 86,-56 c11,9 17,21 17,35Z", AMBER))
    for x, y, r in ((62, 121, 4), (74, 108, 3), (60, 139, 3), (80, 126, 4.5), (97, 113, 3.5), (75, 145, 3.5), (99, 136, 3), (117, 118, 4)):
        out.append(circle(x, y, r, PALE))
    out.append(path("M80,96 l8,-9 6,6 7,-9 6,9 7,-6 6,9 q-20,13 -40,0Z", BROWN))
    for x, y, s, c, a in ((100, 72, 15, GOLD, 8), (82, 62, 11, FERN, -14), (119, 60, 12, AMBER, 22),
                          (101, 47, 11, FERN, 30), (72, 43, 9, GOLD, 12), (130, 39, 9, GOLD, -10),
                          (88, 29, 8, AMBER, -20), (113, 26, 8, FERN, 15), (145, 53, 6, FERN, 30),
                          (57, 57, 6, AMBER, 35), (100, 12, 5, GOLD, 10), (69, 20, 5, FERN, 40), (133, 16, 5, AMBER, 25)):
        out.append(square(x, y, s, c, a))
    return "".join(out)


def voxels(ink, uid):
    s, n, out = 13.2, 3, []
    ball = {(x, y, z) for x in range(-n, n + 1) for y in range(-n, n + 1) for z in range(-n, n + 1)
            if x * x + y * y + z * z <= 10.5}
    bite = {c for c in ball if min(c) >= 0}
    w, h = s * .866, s * .5
    for x, y, z in sorted(ball - bite, key=sum):
        px, py = 100 + (x - y) * w, 100 + (x + y) * h - z * s
        for d, step, skin, inside in (
                (f"M{px:.1f},{py - s:.1f} l{w:.2f},{h:.2f} l{-w:.2f},{h:.2f} l{-w:.2f},{-h:.2f}Z", (0, 0, 1), GOLD, FERN),
                (f"M{px - w:.1f},{py - h:.1f} l{w:.2f},{h:.2f} v{s} l{-w:.2f},{-h:.2f}Z", (0, 1, 0), AMBER, MOSS),
                (f"M{px + w:.1f},{py - h:.1f} l{-w:.2f},{h:.2f} v{s} l{w:.2f},{-h:.2f}Z", (1, 0, 0), OCHRE, PINE)):
            neighbor = (x + step[0], y + step[1], z + step[2])
            if neighbor in ball - bite:
                continue
            c = inside if neighbor in bite else skin
            out.append(path(d, c, f'stroke-width=".8" stroke-linejoin="round" stroke="{mix(c, BROWN, .3)}"'))
    return "".join(out)


def monogram(ink, uid):
    out = [rect(42, 74, 26, 100, ink, 'rx="5"'), circle(108, 124, 50, GOLD)]
    out.append(path("M158,124 a50,50 0 0 1 -88,33 c44,14 74,-16 71,-70 a50,50 0 0 1 17,37Z", AMBER))
    out.append(circle(108, 124, 14, ink))
    for x, y, s, c, a in ((49, 62, 13, ink, 0), (63, 57, 9, FERN, 12), (48, 44, 10, FERN, -10), (64, 38, 8, GOLD, 20),
                          (52, 26, 7, ink, 25), (74, 24, 6, FERN, -15), (62, 13, 5, GOLD, 10)):
        out.append(square(x, y, s, c, a))
    return "".join(out)


BODY = "M28,112 c0,-44 32,-74 72,-74 s72,30 72,74 c0,42 -30,62 -72,62 s-72,-20 -72,-62Z"


def body(uid):
    """The mascot's body, with a shadow along its lower right."""
    return (f'<defs><clipPath id="{uid}k"><path d="{BODY}"/></clipPath></defs>' + path(BODY, AMBER)
            + ellipse(84, 88, 84, 72, GOLD, f'clip-path="url(#{uid}k)"') + warts())


def warts():
    return "".join(circle(x, y, r, PALE) for x, y, r in
                   ((62, 72, 5), (78, 57, 4), (96, 64, 5.5), (116, 54, 4), (50, 90, 3.5), (133, 70, 4.5)))


def bo(ink, uid):
    out = [path("M86,42 q-14,-10 -3,-19 q3,-15 18,-10 q16,-5 17,10 q10,10 -4,19Z", FERN), body(uid)]
    for x in (74, 126):
        out += [ellipse(x, 112, 10, 12, DARK), rect(x - 6, 103, 7, 7, "#ffffff", 'rx="1"')]
    out += [ellipse(56, 132, 9, 5.5, "#f08a3c", 'opacity=".75"'), ellipse(144, 132, 9, 5.5, "#f08a3c", 'opacity=".75"')]
    out.append(ellipse(100, 135, 6.5, 7.5, BROWN))
    out += [square(133, 22, 9, FERN, 15), square(148, 9, 6, GOLD, -12), square(70, 14, 6, AMBER, 25)]
    return "".join(out)


def bo_3d(ink, uid):
    out = [body(uid)]
    out.append(path("M24,90 L176,90 L172,106 L166,106 L161,132 Q160,137 155,137 L117,137 Q112,137 110,132 L105,117 "
                    "Q100,111 95,117 L90,132 Q88,137 83,137 L45,137 Q40,137 39,132 L34,106 L28,106Z", DARK,
                    f'stroke="{CREAM}" stroke-width="5" stroke-linejoin="round"'))
    out.append(path("M44,99 H91 L83,129 H48Z", "#5fb3a1"))
    out.append(path("M109,99 H156 L152,129 H117Z", "#e8603c"))
    out += [path("M52,99 h10 l-8,30 h-6Z", "#ffffff", 'opacity=".35"'), path("M117,99 h10 l-6,24 h-1Z", "#ffffff", 'opacity=".35"')]
    out.append(line("M88,152 Q101,162 116,150", BROWN, 5))
    return "".join(out)


def fox(ink, uid):
    out = []
    # the puff, politely behind
    for x, y, r in ((160, 150, 17), (178, 137, 11), (176, 158, 10)):
        out.append(circle(x, y, r, FERN))
    out += [square(188, 118, 8, FERN, 18), square(172, 112, 6, MOSS, -12), square(190, 100, 5, MOSS, 30)]
    for m in ("", 'transform="matrix(-1 0 0 1 188 0)"'):
        out.append(f'<g {m}>' + path("M34,92 L36,28 Q37,22 43,26 L86,56Z", OCHRE) + path("M45,74 L46,42 L69,58Z", DARK) + "</g>")
    out.append(circle(94, 112, 66, GOLD))
    out.append(f'<defs><clipPath id="{uid}c"><circle cx="94" cy="112" r="66"/></clipPath></defs>')
    out.append(f'<g clip-path="url(#{uid}c)">' + path("M20,112 Q66,108 94,146 Q122,108 168,112 V190 H20Z", "#fff6dc") + "</g>")
    out += [line("M50,106 q9,9 19,2", DARK, 5), line("M119,108 q10,7 19,-2", DARK, 5)]
    out.append(path("M83,139 Q94,133 105,139 Q104,150 94,152 Q84,150 83,139Z", DARK))
    out.append(line("M94,152 q2,10 13,7", DARK, 4))
    return "".join(out)


def eye(ink, uid):
    out = [path("M8,104 Q100,8 192,104 Q100,200 8,104Z", ink), circle(100, 104, 45, GOLD)]
    n = 90
    for i in range(16, n):
        r, t = 44 * math.sqrt(i / n), i * 2.39996
        out.append(circle(100 + r * math.cos(t), 104 + r * math.sin(t), 1 + 1.7 * i / n, OCHRE))
    pts = []
    for i in range(16):
        r, t = (21 if i % 2 else 14), math.pi * i / 8 + .2
        pts.append(f"{100 + r * math.cos(t):.1f},{104 + r * math.sin(t):.1f}")
    out.append(f'<polygon points="{" ".join(pts)}" fill="{DARK}" stroke="{DARK}" stroke-width="4" stroke-linejoin="round"/>')
    out.append(rect(103, 88, 13, 13, "#ffffff", 'rx="2"'))
    for x, y, s, c, a in ((100, 32, 10, GOLD, 10), (66, 38, 8, FERN, -18), (134, 38, 8, AMBER, 20), (84, 16, 6, AMBER, 30), (118, 15, 6, FERN, 12)):
        out.append(square(x, y, s, c, a))
    return "".join(out)


def halftone(ink, uid):
    R, step, out = 82, 13, []
    a = math.radians(30)
    for i in range(-9, 10):
        for j in range(-9, 10):
            gx, gy = i * step, j * step
            x, y = gx * math.cos(a) - gy * math.sin(a), gx * math.sin(a) + gy * math.cos(a)
            if math.hypot(x, y) > R - 3:
                continue
            l = light(x, y, R)
            out.append(circle(100 + x, 100 + y, 2 + 5.3 * l, GOLD if l > .72 else AMBER if l > .4 else MOSS))
    return "".join(out)


def isosurfaces(ink, uid):
    out = []
    for r, c in ((82, PINE), (68, MOSS), (54, FERN), (40, AMBER), (26, GOLD), (11, PALE)):
        f, k = (82 - r) / 71, 5
        pts = []
        for i in range(120):
            t = 2 * math.pi * i / 120
            rr = r * (1 + .035 * math.sin(3 * t + f * 2) + .025 * math.sin(5 * t - f * 3))
            pts.append(f"{100 - 15 * f + rr * math.cos(t):.1f},{101 - 19 * f + rr * math.sin(t):.1f}")
        out.append(f'<polygon points="{" ".join(pts)}" fill="{c}"/>')
    return "".join(out)


IDEAS = [
    ("cutaway", cutaway, "Cutaway", "A puffball with one octant removed: three slice planes meeting in a volume."),
    ("coarse-to-fine", coarse_to_fine, "Coarse to fine", "Tiles sharpen from left to right, the way data loads."),
    ("slices", slices, "Slices", "Puffball, meet deli counter. Spores inside."),
    ("puff", puff, "Puff", "It does what puffballs do, but the spores are voxels."),
    ("monogram", monogram, "Little b", "The bowl is the puffball, and the stem blows away in voxels."),
    ("voxels", voxels, "Voxel ball", "Isometric cubes, with a bite out of the front."),
    ("bo", bo, "Bo", "A mascot. Mildly surprised by its own spores."),
    ("bo-3d", bo_3d, "Bo in 3D", "The same mascot, enjoying a volume."),
    ("fox", fox, "The vixen", "A sly nod to where the name comes from. Note the small green cloud."),
    ("eye", eye, "Good view", "“Boa vista”: the puffball as an iris, its opening as the pupil."),
    ("halftone", halftone, "Point cloud", "A sphere shaded only by the size of its dots."),
    ("isosurfaces", isosurfaces, "Isosurfaces", "Nested contours, half terrain map and half mushroom."),
]


def wordmark(ink, uid, mark):
    """Hand-drawn letters, so there's no font to license. `mark` stands in for the o."""
    w = 15
    out = [line("M20,12 V100", ink, w), f'<circle cx="50" cy="70" r="30" fill="none" stroke="{ink}" stroke-width="{w}"/>']
    out.append(f'<g transform="translate(94.5 24.5) scale(.455)">{mark(ink, uid)}</g>' if mark is not puff else
               f'<g transform="translate(80 -14.5) scale(.65)">{mark(ink, uid)}</g>')
    out.append(line("M197,40 L221,100 L245,40", ink, w))
    out.append(line("M272,40 V100", ink, w))
    out.append(square(272, 15, 16, GOLD, 12))
    out.append(line("M338,50 C334,42 327,40 319,40 C307,40 301,47 301,55 C301,66 310,68 319,70 C330,72 339,75 339,85 "
                    "C339,95 330,100 319,100 C310,100 302,97 298,89", ink, w))
    out.append(line("M374,16 V82 Q374,100 392,100 M360,40 H392", ink, w))
    out.append(f'<circle cx="444" cy="70" r="30" fill="none" stroke="{ink}" stroke-width="{w}"/>' + line("M474,40 V100", ink, w))
    return "".join(out)


WORDS = [("cutaway", cutaway), ("coarse-to-fine", coarse_to_fine), ("puff", puff)]


def svg(body, box="0 0 200 200", style=""):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{box}" {style}>{body}</svg>'


def main():
    themes = (("light", PINE, CREAM), ("dark", "#e7ecca", NIGHT))
    cards, words = [], []
    for n, (slug, draw, title, text) in enumerate(IDEAS, 1):
        tiles = ""
        for theme, ink, bg in themes:
            (HERE / f"{slug}-{theme}.svg").write_text(svg(draw(ink, "m")))
            small = "".join(svg(draw(ink, f"{slug}{theme}{px}"), style=f'width="{px}" height="{px}"') for px in (40, 24, 16))
            tiles += (f'<div class="tile" style="background:{bg}">{svg(draw(ink, slug + theme), style="class=big")}'
                      f'<div class="small">{small}</div></div>')
        cards.append(f'<section><div class="pair">{tiles}</div><h3>{n}. {title}</h3><p>{text}</p></section>')
    for slug, draw in WORDS:
        for theme, ink, bg in themes:
            (HERE / f"wordmark-{slug}-{theme}.svg").write_text(svg(wordmark(ink, "m", draw), "0 -14 494 130"))
            words.append(f'<div class="tile" style="background:{bg}">'
                         f'{svg(wordmark(ink, "w" + slug + theme, draw), "0 -14 494 130", "class=word")}</div>')
    (HERE / "sheet.html").write_text(f"""<!doctype html><html><head><meta charset="utf-8"><style>
body{{margin:0;font-family:var(--font-sans,system-ui)}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:24px 16px}}
.pair,.words{{display:grid;grid-template-columns:1fr 1fr;border-radius:var(--radius,10px);overflow:hidden;border:1px solid var(--border,#8884)}}
.words{{margin-top:12px}}
.tile{{padding:16px;display:flex;flex-direction:column;align-items:center;gap:12px;min-width:0}}
.big{{width:100%;max-width:150px}} .word{{width:100%}}
.small{{display:flex;align-items:center;gap:12px}}
h3{{margin:10px 0 2px;font-size:15px}} p{{margin:0;font-size:13px;color:var(--muted-foreground,#777)}}
h2{{font-size:16px;margin:28px 0 0}}
</style></head><body><div class="grid">{''.join(cards)}</div>
<h2>As a wordmark</h2><div class="words">{''.join(words)}</div></body></html>""")


if __name__ == "__main__":
    main()
