"""Generate pencil-style illustrations for the research page.

Run from the repository root: python scripts/research_illustrations.py
"""
import math
import random
import sys

OUT = sys.argv[1] if len(sys.argv) > 1 else "content/images/research"
GRAPHITE = "#8c919a"
ACCENT = "#df2043"
SERIF = "Georgia, 'Times New Roman', serif"


def header(label, w=640, h=180):
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="{label}">
<defs>
  <filter id="pencil" x="-5%" y="-10%" width="110%" height="120%">
    <feTurbulence type="fractalNoise" baseFrequency="0.035" numOctaves="2" seed="7" result="n"/>
    <feDisplacementMap in="SourceGraphic" in2="n" scale="3" xChannelSelector="R" yChannelSelector="G"/>
  </filter>
  <filter id="pencil2" x="-5%" y="-10%" width="110%" height="120%">
    <feTurbulence type="fractalNoise" baseFrequency="0.05" numOctaves="2" seed="23" result="n"/>
    <feDisplacementMap in="SourceGraphic" in2="n" scale="4" xChannelSelector="R" yChannelSelector="G"/>
  </filter>
  <marker id="head" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
    <path d="M1,1 L9,5 L1,9" fill="none" stroke="{GRAPHITE}" stroke-width="1.6" stroke-linecap="round"/>
  </marker>
  <marker id="head-accent" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
    <path d="M1,1 L9,5 L1,9" fill="none" stroke="{ACCENT}" stroke-width="1.6" stroke-linecap="round"/>
  </marker>
</defs>
<g id="art" filter="url(#pencil)" fill="none" stroke="{GRAPHITE}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
"""


FOOTER = """</g>
<use href="#art" filter="url(#pencil2)" opacity="0.35" transform="translate(1.5 1)"/>
</svg>
"""


def text(x, y, s, size=14, color=GRAPHITE, anchor="middle"):
    return (f'<text x="{x}" y="{y}" font-family="{SERIF}" font-style="italic" font-size="{size}" '
            f'fill="{color}" stroke="none" text-anchor="{anchor}">{s}</text>\n')


def poly(points):
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in points)


def wave(x0, x1, y, amp, freq, phase=0.0, n=60):
    return [(x0 + (x1 - x0) * i / n, y + amp * math.sin(freq * i / n * 2 * math.pi + phase)) for i in range(n + 1)]


def differentiable_systems():
    s = header("A chain of tools, from geometry to mesh to solver to objective, with a gradient flowing back through all of them")
    xs = [24, 180, 336, 492]
    for x in xs:
        s += f'<rect x="{x}" y="70" width="124" height="78" rx="10"/>\n'
    for a, b in zip(xs, xs[1:]):
        s += f'<line x1="{a + 128}" y1="109" x2="{b - 6}" y2="109" marker-end="url(#head)"/>\n'
    # geometry: a cube
    s += '<path d="M70,96 h26 v26 h-26 z M82,86 h26 v26 h-26 z M70,96 L82,86 M96,96 L108,86 M96,122 L108,112 M70,122 L82,112"/>\n'
    # mesh: triangulated grid
    s += '<path d="M205,88 h74 v42 h-74 z M230,88 v42 M255,88 v42 M205,109 h74 M205,88 L230,109 L255,88 L279,109 M205,109 L230,130 L255,109 L279,130"/>\n'
    # solver: waves
    for y, ph in [(94, 0.0), (109, 1.2), (124, 2.4)]:
        s += f'<polyline points="{poly(wave(354, 446, y, 5, 1.5, ph))}"/>\n'
    # objective
    s += text(554, 118, "J(θ)", size=26)
    for x, lab in zip(xs, ["geometry", "mesh", "solver", "objective"]):
        s += text(x + 62, 170, lab, size=13)
    # gradient flowing back
    s += (f'<path d="M554,64 C500,6 140,6 86,64" stroke="{ACCENT}" stroke-dasharray="7 7" '
          f'marker-end="url(#head-accent)"/>\n')
    s += text(320, 52, "∇", size=24, color=ACCENT)
    return s + FOOTER


def learned_simulators():
    s = header("An expensive solver teaches a small neural network, which is then reused on many different problems")
    # expensive solver: a dense grid with flow lines
    s += '<rect x="24" y="30" width="180" height="120" rx="8"/>\n'
    grid = " ".join(f"M{x},30 v120" for x in range(36, 204, 12)) + " " + " ".join(f"M24,{y} h180" for y in range(42, 150, 12))
    s += f'<path d="{grid}" stroke-width="0.8" opacity="0.45"/>\n'
    for y, ph in [(62, 0.0), (90, 1.0), (118, 2.0)]:
        s += f'<polyline points="{poly(wave(34, 194, y, 9, 1.3, ph))}" stroke-width="2.2"/>\n'
    # learn
    s += '<line x1="214" y1="90" x2="262" y2="90" stroke-dasharray="5 6" marker-end="url(#head)"/>\n'
    s += text(238, 78, "learn", size=13)
    # small network
    layers = [(290, [65, 90, 115]), (330, [52, 77, 103, 128]), (370, [65, 90, 115])]
    for (xa, ya), (xb, yb) in zip(layers, layers[1:]):
        for y1 in ya:
            for y2 in yb:
                s += f'<line x1="{xa}" y1="{y1}" x2="{xb}" y2="{y2}" stroke-width="0.9" opacity="0.6"/>\n'
    for x, ys in layers:
        for y in ys:
            s += f'<circle cx="{x}" cy="{y}" r="6"/>\n'
    # reuse on many problems
    for yc, ph, fr in [(42, 0.3, 1.0), (90, 1.7, 1.6), (138, 2.9, 0.7)]:
        s += f'<line x1="386" y1="90" x2="512" y2="{yc}" stroke="{ACCENT}" marker-end="url(#head-accent)"/>\n'
        s += f'<rect x="520" y="{yc - 17}" width="96" height="34" rx="6"/>\n'
        s += f'<polyline points="{poly(wave(528, 608, yc, 6, fr, ph, 40))}"/>\n'
    s += text(114, 172, "solver", size=13)
    s += text(330, 172, "surrogate", size=13)
    s += text(568, 172, "many problems", size=13)
    return s + FOOTER


def chaotic(x):
    t = (x - 230) / 386
    return 92 + 30 * math.sin(9.1 * t + 0.4) + 14 * math.sin(23.7 * t + 1.3) + 7 * math.sin(51.3 * t)


def spiral(cx, cy, r, turns=2.2, n=50):
    return [(cx + r * (i / n) * math.cos(turns * 2 * math.pi * i / n), cy + r * (i / n) * math.sin(turns * 2 * math.pi * i / n)) for i in range(n + 1)]


def earth_system():
    s = header("A globe with ocean eddies next to a chaotic time series, with a gradient that stops being useful as trajectories diverge")
    cx, cy, r = 120, 92, 70
    s += f'<circle cx="{cx}" cy="{cy}" r="{r}"/>\n'
    for rx in (26, 52):
        s += f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{r}" stroke-width="1" opacity="0.6"/>\n'
    for dy, rx in [(-38, 58), (0, 70), (38, 58)]:
        s += f'<ellipse cx="{cx}" cy="{cy + dy}" rx="{rx}" ry="7" stroke-width="1" opacity="0.6"/>\n'
    for ex, ey, er in [(92, 66, 13), (150, 100, 15), (108, 126, 10)]:
        s += f'<polyline points="{poly(spiral(ex, ey, er))}" stroke-width="1.8"/>\n'
    # chaotic trajectory and a perturbed twin that diverges
    xs = list(range(230, 617, 3))
    s += f'<polyline points="{poly([(x, chaotic(x)) for x in xs])}"/>\n'
    x0 = 400
    twin = [(x, chaotic(x) + 0.0009 * (x - x0) ** 2 * math.sin((x - x0) / 23)) for x in xs if x >= x0]
    s += f'<polyline points="{poly(twin)}" stroke-dasharray="4 5" opacity="0.8"/>\n'
    s += f'<line x1="230" y1="160" x2="616" y2="160" stroke-width="1.2" marker-end="url(#head)"/>\n'
    s += text(600, 176, "time", size=13, anchor="end")
    # local gradient at the divergence point
    y0 = chaotic(x0)
    slope = (chaotic(x0 + 0.5) - chaotic(x0 - 0.5))
    dx = 34 / math.sqrt(1 + slope ** 2)
    s += f'<line x1="{x0 - dx:.1f}" y1="{y0 - slope * dx:.1f}" x2="{x0 + dx:.1f}" y2="{y0 + slope * dx:.1f}" stroke="{ACCENT}" stroke-width="2.4"/>\n'
    s += f'<circle cx="{x0}" cy="{y0:.1f}" r="3.5" fill="{ACCENT}" stroke="{ACCENT}"/>\n'
    s += text(x0, y0 - 30, "∂/∂θ", size=18, color=ACCENT)
    return s + FOOTER


def equation_discovery():
    s = header("A cloud of data points, with a few rare events, distilled into a short equation")
    rng = random.Random(3)
    dots = ""
    for i in range(150):
        x = 110 + rng.gauss(0, 34)
        y = 90 + rng.gauss(0, 22)
        if not (22 < x < 200 and 30 < y < 150):
            continue
        rare = i % 23 == 0
        color = ACCENT if rare else GRAPHITE
        dots += f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{2.6 if rare else 1.7}" fill="{color}" stroke="none"/>\n'
    s += dots
    # funnel
    s += '<path d="M232,40 L322,82 L352,82 M232,140 L322,98 L352,98"/>\n'
    s += '<line x1="204" y1="90" x2="240" y2="90" stroke-dasharray="4 5" marker-end="url(#head)"/>\n'
    s += f'<line x1="356" y1="90" x2="376" y2="90" stroke="{ACCENT}" marker-end="url(#head-accent)"/>\n'
    s += text(384, 98, "P = exp(−k₁ + k₂r − …)", size=22, anchor="start")
    s += text(110, 172, "four billion waves", size=13)
    s += text(290, 172, "distill", size=13)
    s += text(500, 172, "rogue wave risk", size=13)
    return s + FOOTER


for name, fn in [
    ("differentiable-systems", differentiable_systems),
    ("learned-simulators", learned_simulators),
    ("earth-system-models", earth_system),
    ("equation-discovery", equation_discovery),
]:
    with open(f"{OUT}/{name}.svg", "w") as f:
        f.write(fn())
    print(name)
