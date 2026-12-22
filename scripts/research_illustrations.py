"""Generate pencil-style illustrations for the research page.

Run from the repository root: python scripts/research_illustrations.py

Every shape is sampled into a polyline and drawn as a few thin, jittered
passes that overshoot their ends, like sketched pencil strokes. A grain
filter then breaks the strokes up like graphite on paper.
"""
import math
import random
import sys

OUT = sys.argv[1] if len(sys.argv) > 1 else "content/images/research"
W, H = 640, 180
GRAPHITE = "#80858e"
ACCENT = "#d43a45"


class Sketch:
    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.strokes = []  # (points, accent, weight, passes, overshoot)

    # primitives -------------------------------------------------------------

    def polyline(self, pts, accent=False, weight=1.0, passes=2, overshoot=3.0):
        self.strokes.append((list(pts), accent, weight, passes, overshoot))

    def line(self, p, q, **kw):
        n = max(2, int(math.dist(p, q) / 4))
        self.polyline([(p[0] + (q[0] - p[0]) * i / n, p[1] + (q[1] - p[1]) * i / n) for i in range(n + 1)], **kw)

    def dashed(self, pts, dash=7, gap=7, **kw):
        seg, run, on = [pts[0]], 0.0, True
        for a, b in zip(pts, pts[1:]):
            run += math.dist(a, b)
            if on:
                seg.append(b)
            if run >= (dash if on else gap):
                if on and len(seg) > 1:
                    self.polyline(seg, overshoot=1.0, **kw)
                on, run, seg = not on, 0.0, [b]
        if on and len(seg) > 1:
            self.polyline(seg, overshoot=1.0, **kw)

    def arrowhead(self, tip, direction, size=9, **kw):
        ang = math.atan2(direction[1], direction[0])
        for da in (2.6, -2.6):
            self.line(tip, (tip[0] + size * math.cos(ang + da), tip[1] + size * math.sin(ang + da)), overshoot=1.0, **kw)

    def arrow(self, p, q, **kw):
        self.line(p, q, **kw)
        self.arrowhead(q, (q[0] - p[0], q[1] - p[1]), **kw)

    def rect(self, x, y, w, h, r=8, **kw):
        pts = []
        corners = [(x + w - r, y + r, -90), (x + w - r, y + h - r, 0), (x + r, y + h - r, 90), (x + r, y + r, 180)]
        for cx, cy, a0 in corners:
            for i in range(7):
                a = math.radians(a0 + 90 * i / 6)
                pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
        pts.append(pts[0])
        self.polyline(pts, overshoot=0, **kw)

    def ellipse(self, cx, cy, rx, ry, a0=0, a1=360, **kw):
        n = max(12, int((a1 - a0) / 6))
        self.polyline([(cx + rx * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
                        cy + ry * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)], **kw)

    def bezier(self, p0, p1, p2, p3, n=60):
        return [tuple((1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t ** 2 * c + t ** 3 * d
                      for a, b, c, d in zip(p0, p1, p2, p3)) for t in (i / n for i in range(n + 1))]

    def hatch(self, inside, x0, x1, y0, y1, spacing=5, angle=-55, **kw):
        """Parallel strokes clipped to the region where inside(x, y) is true."""
        ang = math.radians(angle)
        dx, dy = math.cos(ang), math.sin(ang)
        nx, ny = -dy, dx
        span = abs(x1 - x0) + abs(y1 - y0)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        k = -span
        while k <= span:
            run = []
            for i in range(int(2 * span)):
                t = -span + i
                x, y = cx + nx * k + dx * t, cy + ny * k + dy * t
                if x0 <= x <= x1 and y0 <= y <= y1 and inside(x, y):
                    run.append((x, y))
                elif len(run) > 3:
                    self.polyline(run, weight=0.7, passes=1, overshoot=1.0, **kw)
                    run = []
                else:
                    run = []
            if len(run) > 3:
                self.polyline(run, weight=0.7, passes=1, overshoot=1.0, **kw)
            k += spacing + self.rng.uniform(-1, 1)

    def tick(self, x, y, accent=False, size=2.2):
        a = self.rng.uniform(0, math.pi)
        self.polyline([(x - size * math.cos(a), y - size * math.sin(a)), (x + size * math.cos(a), y + size * math.sin(a))],
                      accent=accent, weight=1.3, passes=2, overshoot=0.5)

    # rendering --------------------------------------------------------------

    def _jitter(self, pts, overshoot):
        rng = self.rng
        amp, freq, phase = rng.uniform(0.4, 1.0), rng.uniform(0.02, 0.05), rng.uniform(0, 6.3)
        shift = (rng.uniform(-0.8, 0.8), rng.uniform(-0.8, 0.8))
        out, s = [], 0.0
        for i, (x, y) in enumerate(pts):
            if i:
                s += math.dist(pts[i - 1], pts[i])
            w = amp * math.sin(freq * s + phase)
            out.append((x + shift[0] + w + rng.gauss(0, 0.15), y + shift[1] - w + rng.gauss(0, 0.15)))
        if overshoot and len(out) > 1:
            for idx, nb in ((0, 1), (-1, -2)):
                ex = out[idx][0] - out[nb][0]
                ey = out[idx][1] - out[nb][1]
                d = math.hypot(ex, ey) or 1.0
                o = overshoot * rng.uniform(0.3, 1.0)
                tip = (out[idx][0] + ex / d * o, out[idx][1] + ey / d * o)
                if idx == 0:
                    out.insert(0, tip)
                else:
                    out.append(tip)
        return out

    def svg(self, label):
        paths = []
        for pts, accent, weight, passes, overshoot in self.strokes:
            color = ACCENT if accent else GRAPHITE
            for _ in range(passes):
                jp = self._jitter(pts, overshoot)
                d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in jp)
                width = weight * self.rng.uniform(1.4, 1.9)
                opacity = self.rng.uniform(0.75, 0.95)
                paths.append(f'<path d="{d}" stroke="{color}" stroke-width="{width:.2f}" stroke-opacity="{opacity:.2f}"/>')
        body = "\n".join(paths)
        return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="{label}">
<defs>
  <filter id="graphite" filterUnits="userSpaceOnUse" x="0" y="0" width="{W}" height="{H}">
    <feTurbulence type="fractalNoise" baseFrequency="0.04" numOctaves="2" seed="4" result="warp"/>
    <feDisplacementMap in="SourceGraphic" in2="warp" scale="1.6" xChannelSelector="R" yChannelSelector="G" result="wobbly"/>
    <feTurbulence type="fractalNoise" baseFrequency="1.1" numOctaves="2" seed="9" result="paper"/>
    <feColorMatrix in="paper" type="matrix" values="0 0 0 0 0  0 0 0 0 0  0 0 0 0 0  1.9 0 0 0 -0.2" result="grain"/>
    <feComposite in="wobbly" in2="grain" operator="in"/>
  </filter>
</defs>
<g filter="url(#graphite)" fill="none" stroke-linecap="round" stroke-linejoin="round">
{body}
</g>
</svg>
"""


def wave(x0, x1, y, amp, freq, phase=0.0, n=60):
    return [(x0 + (x1 - x0) * i / n, y + amp * math.sin(freq * i / n * 2 * math.pi + phase)) for i in range(n + 1)]


def differentiable_systems():
    sk = Sketch(1)
    xs = [24, 180, 336, 492]
    for x in xs:
        sk.rect(x, 70, 124, 78, r=10)
    for a, b in zip(xs, xs[1:]):
        sk.arrow((a + 130, 109), (b - 6, 109))
    # geometry: a cube with a hatched side
    sk.polyline([(70, 96), (96, 96), (96, 122), (70, 122), (70, 96)], overshoot=1)
    sk.polyline([(70, 96), (82, 86), (108, 86), (96, 96)], overshoot=1)
    sk.polyline([(108, 86), (108, 112), (96, 122)], overshoot=1)
    sk.hatch(lambda x, y: x - 96 > 0 and y < 122 - (x - 96) * 10 / 12 and y > 96 - (x - 96) * 10 / 12,
             96, 108, 86, 122, spacing=3.5, angle=-70)
    # mesh: a triangulated patch
    for p, q in [((205, 88), (279, 88)), ((205, 109), (279, 109)), ((205, 130), (279, 130)),
                 ((205, 88), (205, 130)), ((242, 88), (242, 130)), ((279, 88), (279, 130)),
                 ((205, 109), (242, 88)), ((242, 109), (279, 88)), ((205, 130), (242, 109)), ((242, 130), (279, 109))]:
        sk.line(p, q, weight=0.9, overshoot=2)
    # solver: a few waves
    for y, ph in [(94, 0.0), (109, 1.2), (124, 2.4)]:
        sk.polyline(wave(354, 446, y, 5, 1.5, ph))
    # objective: a small bowl with its minimum
    sk.polyline([(520 + i * 1.7, 124 - 0.034 * (i * 1.7 - 34) ** 2) for i in range(41)])
    for a in range(0, 360, 45):
        sk.tick(554 + 1.5 * math.cos(math.radians(a)), 124 + 1.5 * math.sin(math.radians(a)), accent=True, size=2)
    # gradient flowing back through the whole chain
    curve = sk.bezier((554, 62), (500, 6), (140, 6), (86, 62))
    sk.dashed(curve, accent=True, weight=1.1)
    sk.arrowhead(curve[-1], (curve[-1][0] - curve[-3][0], curve[-1][1] - curve[-3][1]), accent=True)
    return sk.svg("Sketch of a chain of tools from geometry to an objective, with a gradient flowing back through all of them")


def learned_simulators():
    sk = Sketch(2)
    # expensive solver: a dense grid with flow lines
    sk.rect(24, 30, 180, 120, r=8)
    for x in range(36, 204, 12):
        sk.line((x, 32), (x, 148), weight=0.45, passes=1, overshoot=1)
    for y in range(42, 150, 12):
        sk.line((26, y), (202, y), weight=0.45, passes=1, overshoot=1)
    for y, ph in [(62, 0.0), (90, 1.0), (118, 2.0)]:
        sk.polyline(wave(34, 194, y, 9, 1.3, ph), weight=1.3)
    # learning step
    sk.dashed([(214 + i, 90) for i in range(46)], dash=6, gap=6)
    sk.arrowhead((262, 90), (1, 0))
    # small network
    layers = [(290, [65, 90, 115]), (330, [52, 77, 103, 128]), (370, [65, 90, 115])]
    for (xa, ya), (xb, yb) in zip(layers, layers[1:]):
        for y1 in ya:
            for y2 in yb:
                sk.line((xa + 6, y1), (xb - 6, y2), weight=0.5, passes=1, overshoot=0)
    for x, ys in layers:
        for y in ys:
            sk.ellipse(x, y, 6, 6, a0=sk.rng.uniform(0, 90), a1=sk.rng.uniform(380, 420), overshoot=1)
    # reused on many problems
    for yc, ph, fr in [(42, 0.3, 1.0), (90, 1.7, 1.6), (138, 2.9, 0.7)]:
        sk.arrow((386, 90), (512, yc), accent=True)
        sk.rect(520, yc - 17, 96, 34, r=6)
        sk.polyline(wave(528, 608, yc, 6, fr, ph, 40))
    return sk.svg("Sketch of an expensive solver teaching a small neural network, which is then reused on many problems")


def chaotic(x):
    t = (x - 230) / 386
    return 92 + 30 * math.sin(9.1 * t + 0.4) + 14 * math.sin(23.7 * t + 1.3) + 7 * math.sin(51.3 * t)


def earth_system():
    sk = Sketch(3)
    cx, cy, r = 120, 92, 70
    sk.ellipse(cx, cy, r, r, a1=372, weight=1.3)
    for rx in (26, 52):
        sk.ellipse(cx, cy, rx, r, a0=-90, a1=90, weight=0.6, passes=1)
        sk.ellipse(cx, cy, rx, r, a0=90, a1=270, weight=0.6, passes=1)
    for dy, rx in [(-38, 58), (0, 70), (38, 58)]:
        sk.ellipse(cx, cy + dy, rx, 7, a0=0, a1=180, weight=0.6, passes=1)
    # night side
    sk.hatch(lambda x, y: (x - cx) ** 2 + (y - cy) ** 2 < (r - 2) ** 2 and (x - cx + 8) ** 2 + (y - cy + 10) ** 2 > (r - 6) ** 2,
             cx - r, cx + r, cy - r, cy + r, spacing=4, angle=-55)
    # eddies
    for ex, ey, er in [(92, 66, 13), (150, 100, 15), (108, 126, 10)]:
        sk.polyline([(ex + er * (i / 50) * math.cos(2.2 * 2 * math.pi * i / 50),
                      ey + er * (i / 50) * math.sin(2.2 * 2 * math.pi * i / 50)) for i in range(51)], weight=1.1)
    # a chaotic trajectory and a perturbed twin that diverges
    xs = list(range(230, 617, 3))
    sk.polyline([(x, chaotic(x)) for x in xs], weight=1.2)
    x0 = 400
    twin = [(x, chaotic(x) + 0.0009 * (x - x0) ** 2 * math.sin((x - x0) / 23)) for x in xs if x >= x0]
    sk.dashed(twin, dash=5, gap=5, weight=0.9)
    sk.arrow((230, 160), (616, 160), weight=0.7, passes=1)
    # the local gradient at the point where the twins separate
    y0 = chaotic(x0)
    slope = chaotic(x0 + 0.5) - chaotic(x0 - 0.5)
    dx = 34 / math.sqrt(1 + slope ** 2)
    sk.line((x0 - dx, y0 - slope * dx), (x0 + dx, y0 + slope * dx), accent=True, weight=1.6)
    for a in range(0, 360, 40):
        sk.tick(x0 + 1.5 * math.cos(math.radians(a)), y0 + 1.5 * math.sin(math.radians(a)), accent=True, size=2)
    return sk.svg("Sketch of a globe with ocean eddies next to a chaotic time series that diverges from a perturbed twin")


def equation_discovery():
    sk = Sketch(4)
    rng = random.Random(3)
    # many noisy observations, a few rare events
    for i in range(170):
        x, y = 110 + rng.gauss(0, 34), 90 + rng.gauss(0, 22)
        if 22 < x < 200 and 30 < y < 150:
            sk.tick(x, y, accent=(i % 23 == 0), size=2.8 if i % 23 == 0 else 2.0)
    # distillation
    sk.dashed([(204 + i, 90) for i in range(36)], dash=5, gap=5)
    sk.arrowhead((240, 90), (1, 0))
    sk.polyline([(248, 40), (330, 82), (360, 82)])
    sk.polyline([(248, 140), (330, 98), (360, 98)])
    sk.arrow((366, 90), (392, 90), accent=True)
    # a clean law drawn through the same kind of data
    sk.line((412, 150), (612, 150), weight=0.8)
    sk.line((412, 150), (412, 34), weight=0.8)
    for _ in range(28):
        x = rng.uniform(420, 606)
        y = 146 - 100 * math.exp((x - 606) / 55) + rng.gauss(0, 7)
        sk.tick(x, max(40, y), size=1.6)
    sk.polyline([(x, 146 - 100 * math.exp((x - 606) / 55)) for x in range(418, 607, 3)], accent=True, weight=1.6, passes=3)
    return sk.svg("Sketch of a cloud of noisy observations distilled into a single clean curve")


for name, fn in [
    ("differentiable-systems", differentiable_systems),
    ("learned-simulators", learned_simulators),
    ("earth-system-models", earth_system),
    ("equation-discovery", equation_discovery),
]:
    with open(f"{OUT}/{name}.svg", "w") as f:
        f.write(fn())
    print(name)
