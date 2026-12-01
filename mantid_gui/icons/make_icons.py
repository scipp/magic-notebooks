import numpy as np, itertools, sys
from fontTools.ttLib import TTFont
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen

def text_path(font_file, text, size, x, y, track=0.0, center=False):
    f = TTFont(font_file); gs = f.getGlyphSet(); cmap = f.getBestCmap()
    s = size/f['head'].unitsPerEm
    widths = [gs[cmap[ord(c)]].width*s for c in text]
    total = sum(widths) + track*(len(text)-1)
    if center: x -= total/2
    pen = SVGPathPen(gs); xs = []
    for c, w in zip(text, widths):
        tp = TransformPen(pen, (s, 0, 0, -s, x, y))
        gs[cmap[ord(c)]].draw(tp); xs.append((x, w)); x += w + track
    return pen.getCommands(), xs, total

BOLD = '/usr/share/fonts/opentype/inter/InterDisplay-Bold.otf'
SEMI = '/usr/share/fonts/opentype/inter/InterDisplay-SemiBold.otf'

def laue(cx, cy, R, seed=7):
    """Transmission Laue pattern of a cubic crystal: beam into the screen,
    flat detector; spots fall on ellipses (zones) through the centre."""
    rng = np.random.default_rng(seed)
    a = np.radians([5, 7, 22])
    def rot(ax, t):
        c, s = np.cos(t), np.sin(t); m = np.eye(3); i, j = [k for k in range(3) if k != ax]
        m[i, i] = c; m[j, j] = c; m[i, j] = -s; m[j, i] = s; return m
    U = rot(0, a[0]) @ rot(1, a[1]) @ rot(2, a[2])
    spots = []
    for h, k, l in itertools.product(range(-7, 8), repeat=3):
        if (h, k, l) == (0, 0, 0) or np.gcd.reduce([abs(h), abs(k), abs(l)]) != 1: continue
        if (h + k) % 2 or (k + l) % 2: continue          # F-centred
        n = U @ np.array([h, k, l], float); n /= np.linalg.norm(n)
        ki = np.array([0, 0, 1.0]); c = ki @ n
        if abs(c) < 0.015 or abs(c) > 0.62: continue      # 2theta < ~54 deg
        kf = ki - 2*c*n
        if kf[2] <= 0: continue
        x, y = kf[0]/kf[2], kf[1]/kf[2]
        r = np.hypot(x, y)
        if r*R > R: continue
        hs = (h*73856093 ^ k*19349663 ^ l*83492791) & 0xffff
        inten = (0.15 + 0.85*(hs/65535.0)**2)/(h*h + k*k + l*l)**0.6
        spots.append((cx + R*x, cy - R*y, r, inten, np.arctan2(-y, x)))
    return spots

def stars(seed, n=90):
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        out.append('<circle cx="%.1f" cy="%.1f" r="%.1f" fill="#fff" opacity="%.2f"/>' % (
            rng.uniform(30, 482), rng.uniform(30, 482), rng.choice([0.7, 1.0, 1.3]), rng.uniform(0.25, 0.6)))
    return "".join(out)

def sparkle(x, y, r, color, op=1.0):
    q = r*0.12
    return ('<path d="M%.1f,%.1f Q%.1f,%.1f %.1f,%.1f Q%.1f,%.1f %.1f,%.1f Q%.1f,%.1f %.1f,%.1f Q%.1f,%.1f %.1f,%.1f Z" '
            'fill="%s" opacity="%.2f" filter="url(#glow)"/>') % (
        x, y - r, x + q, y - q, x + r, y, x + q, y + q, x, y + r, x - q, y + q, x - r, y, x - q, y - q, x, y - r, color, op)

def icon(label, accent, accent_dark, neb1, neb2, mode='color', R=300):
    W = 512
    # word: M A G [i] C, Inter Display Bold
    size = 124; base = 318; track = 6; islot = 44
    f = TTFont(BOLD); gs = f.getGlyphSet(); cmap = f.getBestCmap(); s = size/f['head'].unitsPerEm
    w = {c: gs[cmap[ord(c)]].width*s for c in "MAGC"}
    total = w['M'] + w['A'] + w['G'] + islot + w['C'] + 4*track
    x0 = (W - total)/2
    p1, _, _ = text_path(BOLD, "MAG", size, x0, base, track)
    ix = x0 + w['M'] + w['A'] + w['G'] + 3*track + islot/2
    p2, _, _ = text_path(BOLD, "C", size, ix + islot/2 + track, base)
    xh = 1056*s; stem = 19
    top = base - 1490*s*0.80
    dot_y = base - 1490*s - 6
    ix_dot = ix + (base-dot_y)*np.tan(np.radians(10))
    # Laue pattern from the dot
    spots = laue(ix_dot, dot_y, R)
    sp = []
    pal = ["#ffe7a3", "#ffc069", "#ff9a52", "#e8703a", "#d9967a"]
    spots = [t for t in spots if not (t[1] > base - 8 or t[1] < 18 or t[0] < 18
                                      or t[0] > 494 or t[2] < 0.04)]
    order = np.argsort([t[3] for t in spots])
    ranks = np.empty(len(spots)); ranks[order] = np.linspace(0, 1, len(spots))
    for i in order:
        x, y, r, inten, ang = spots[i]
        t = float(ranks[i])
        if mode == 'color':
            # intensity as a colour scale: weak = blue-violet, strong = white-gold
            cmap = ["#4a5bd8", "#8a4fe0", "#d84aa8", "#ff7a4a", "#ffc35a", "#fff3c2"]
            col = cmap[int(np.searchsorted([0.25, 0.5, 0.72, 0.87, 0.95], t))]
        else:
            col = pal[4 - int(np.searchsorted([0.4, 0.7, 0.87, 0.95], t))]
        rad = 1.7 + 8.0*t**5
        op = 0.55 + 0.45*t
        sp.append('<ellipse cx="%.1f" cy="%.1f" rx="%.1f" ry="%.1f" transform="rotate(%.1f %.1f %.1f)" fill="%s" opacity="%.2f"/>'
                  % (x, y, rad*1.35, rad*0.8, np.degrees(-ang) if False else np.degrees(ang), x, y, col, op))
    spots_svg = "".join(sp)
    pill_w = 300; pill_x = (W - pill_w)/2
    lab, _, _ = text_path(SEMI, label, 50, W/2, 412, track=0.5, center=True)
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512">
<defs>
 <radialGradient id="bg" cx="50%" cy="38%" r="75%"><stop offset="0" stop-color="#4d2390"/><stop offset="0.45" stop-color="#22104f"/><stop offset="1" stop-color="#090519"/></radialGradient>
 <radialGradient id="neb1" cx="72%" cy="22%" r="45%"><stop offset="0" stop-color="{neb1}" stop-opacity="0.28"/><stop offset="1" stop-color="{neb1}" stop-opacity="0"/></radialGradient>
 <radialGradient id="neb2" cx="18%" cy="82%" r="45%"><stop offset="0" stop-color="{neb2}" stop-opacity="0.22"/><stop offset="1" stop-color="{neb2}" stop-opacity="0"/></radialGradient>
 <radialGradient id="halo" cx="50%" cy="50%" r="50%"><stop offset="0" stop-color="#ffd9a0" stop-opacity="0.55"/><stop offset="0.35" stop-color="#ff9a52" stop-opacity="0.18"/><stop offset="1" stop-color="#ff9a52" stop-opacity="0"/></radialGradient>
 <radialGradient id="sample" cx="40%" cy="35%" r="65%"><stop offset="0" stop-color="#fff6dc"/><stop offset="0.35" stop-color="#ffb35c"/><stop offset="1" stop-color="#8a2a12"/></radialGradient>
 <linearGradient id="gold" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fff4b0"/><stop offset="0.5" stop-color="#ffc83d"/><stop offset="1" stop-color="#e07b12"/></linearGradient>
 <linearGradient id="wand" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#2a1a4a"/><stop offset="0.45" stop-color="#3d2a66"/><stop offset="1" stop-color="#140b28"/></linearGradient>
 <linearGradient id="hat" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#3b5bd6"/><stop offset="0.55" stop-color="#2a2a8f"/><stop offset="1" stop-color="#160f4a"/></linearGradient>
 <filter id="glow" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="3.5" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
 <filter id="spotglow" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="2.2" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
 <filter id="softglow" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="6" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
 <clipPath id="clip"><rect x="16" y="16" width="480" height="480" rx="104"/></clipPath>
</defs>
<g clip-path="url(#clip)">
 <rect width="512" height="512" fill="url(#bg)"/><rect width="512" height="512" fill="url(#neb1)"/><rect width="512" height="512" fill="url(#neb2)"/>
 {stars(3, 16)}
 <circle cx="{ix_dot:.1f}" cy="{dot_y:.1f}" r="160" fill="url(#halo)"/>
 <g filter="url(#spotglow)">{spots_svg}</g>
 {sparkle(440, 446, 8, "#c9f6ff", 0.8)}
 <path d="{p1}" fill="url(#gold)" stroke="#5a2a00" stroke-width="1.5" filter="url(#softglow)"/>
 <path d="{p2}" fill="url(#gold)" stroke="#5a2a00" stroke-width="1.5" filter="url(#softglow)"/>

 <!-- the i: a wand, its dot the crystal the Laue pattern comes from -->
 <g transform="rotate(10 {ix:.1f} {base:.1f})">
  <rect x="{ix-stem/2:.1f}" y="{top:.1f}" width="{stem}" height="{base-top:.1f}" rx="6" fill="url(#wand)" stroke="#c9a8ff" stroke-width="1.8"/>
  <rect x="{ix-stem/2:.1f}" y="{base-34:.1f}" width="{stem}" height="34" rx="6" fill="url(#gold)" stroke="#5a2a00" stroke-width="1.2"/>
  <rect x="{ix-stem/2:.1f}" y="{top:.1f}" width="{stem}" height="14" rx="5" fill="#f4f0ff" filter="url(#glow)"/>
 </g>
 <circle cx="{ix_dot:.1f}" cy="{dot_y:.1f}" r="20" fill="none" stroke="#f3d6cf" stroke-opacity="0.75" stroke-width="3.5"/>
 <circle cx="{ix_dot:.1f}" cy="{dot_y:.1f}" r="12.5" fill="url(#sample)" filter="url(#glow)"/>
 {sparkle(ix_dot, dot_y, 30, "#ffffff", 0.6)}
 <rect x="{pill_x:.1f}" y="356" width="{pill_w}" height="76" rx="38" fill="{accent_dark}" fill-opacity="0.55" stroke="{accent}" stroke-opacity="0.75" stroke-width="2.5"/>
 <path d="{lab}" fill="{accent}" filter="url(#glow)"/>
</g>
<rect x="16" y="16" width="480" height="480" rx="104" fill="none" stroke="#c9a8ff" stroke-opacity="0.5" stroke-width="3"/>
</svg>'''

V = {"McStas": ("#bff4ff", "#0b2a44", "#ff5fd2", "#2fd4ff"),
     "Mantid": ("#b9ffd2", "#0b3a26", "#ff5fd2", "#3dffa0"),
     "Scipp":  ("#ffe0a8", "#3f2808", "#ff8a3d", "#2fd4ff"),
     "NeXus":  ("#ffc6ec", "#3d0d2e", "#b06bff", "#ff5fd2")}
import sys
mode = sys.argv[1] if len(sys.argv) > 1 else 'color'
R = float(sys.argv[2]) if len(sys.argv) > 2 else 300
for name, (a, d, n1, n2) in V.items():
    open("MAGiC_%s.svg" % name, "w").write(icon(name, a, d, n1, n2, mode, R))
print("ok")
