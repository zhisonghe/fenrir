"""Generate the fenrir logo (SVG + PNG).

A low-poly wolf head (Fenrir) whose facets form a gene-network mesh; a gold
sub-network marks the "enriched" module against the rest of the nodes.

    python docs/logo/make_logo.py path/to/Poppins-Bold.ttf

The wordmark uses Poppins Bold (SIL OFL); text is converted to outlines in the SVG.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Circle, Polygon
from matplotlib.path import Path as MPath
from scipy.spatial import Delaunay, cKDTree

plt.rcParams["svg.fonttype"] = "path"
OUT = Path(__file__).parent
FONT = sys.argv[1] if len(sys.argv) > 1 else "Poppins-Bold.ttf"
if not Path(FONT).exists():
    sys.exit(f"Font not found: {FONT}. Download Poppins-Bold.ttf (SIL OFL, fonts.google.com/specimen/Poppins) and pass its path.")

PLUM, GOLD = "#4a3b52", "#f7c92e"
FUR = LinearSegmentedColormap.from_list("fur", ["#26307a", "#4a3d9a", "#8a3fa0", "#d4607f", "#f08a7a"])

# --- wolf silhouette (left half, x<=100; mirrored). y points down. -------------------------------
LEFT = [(100, 50), (88, 46), (76, 42), (58, 6), (33, 72), (19, 98), (29, 108), (10, 130), (38, 131),
        (27, 160), (54, 148), (50, 180), (74, 166), (78, 184), (86, 197), (100, 203)]
# full outline: left side down, then the mirrored right side back up
POLY = np.array(LEFT + [(200 - x, y) for x, y in LEFT[-2::-1]])
OUTLINE = MPath(POLY)


def mirror(pts):
    return [(200 - x, y) for x, y in pts]


def build_mesh(seed=7, step=13.0):
    rng = np.random.default_rng(seed)
    # boundary nodes: polygon vertices + points along the edges
    bpts = []
    for a, b in zip(POLY, np.roll(POLY, -1, axis=0)):
        n = max(int(np.hypot(*(b - a)) // step), 1)
        bpts += [a + (b - a) * t / n for t in range(n)]
    bpts = np.array(bpts)
    tree = cKDTree(bpts)
    pts = []
    for x in np.arange(20, 181, step):
        for y in np.arange(20, 210, step * 0.9):
            p = np.array([x + rng.uniform(-4, 4) + (7 if int(y // step) % 2 else 0), y + rng.uniform(-4, 4)])
            if OUTLINE.contains_point(p) and tree.query(p)[0] > step * 0.55:
                pts.append(p)
    # keep the mesh mirror-symmetric: mirror the left half, drop the right half
    pts = [p for p in pts if p[0] < 96]
    extra = [np.array(p, float) for p in [(57, 24), (55, 42), (46, 56), (66, 47), (62, 60), (50, 38)]]
    pts = np.array(pts + extra + [np.array([200 - p[0], p[1]]) for p in pts + extra]
                   + [np.array([100.0, 100.0]), np.array([100.0, 150.0])])
    bsym = [p for p in bpts if p[0] < 99.5]
    bpts = np.array(bsym + [np.array([200 - p[0], p[1]]) for p in bsym] + [np.array([100.0, 56.0]), np.array([100.0, 210.0])])
    allp = np.vstack([bpts, pts])
    tri = Delaunay(allp)
    keep = []
    for s in tri.simplices:
        a, b, c = allp[s]
        cen = (a + b + c) / 3
        mids = [0.9 * m + 0.1 * cen for m in ((a + b) / 2, (b + c) / 2, (a + c) / 2)] + [cen]  # nudged inward: boundary nodes are collinear
        if all(OUTLINE.contains_point(m) for m in mids):
            keep.append(s)
    return allp, np.array(keep)


def facet_color(cen, rng):
    t = np.clip((cen[1] - 20) / 190, 0, 1)
    rgb = np.array(FUR(t)[:3])
    light = 1.0 + 0.10 * (100 - cen[0]) / 100 + rng.uniform(-0.09, 0.09)   # light from the left
    rgb = np.clip(rgb * light, 0, 1)
    # muzzle: lighter
    if 80 < cen[0] < 120 and cen[1] > 112:
        rgb = rgb * 0.75 + np.array(to_rgb("#ffe3d6")) * 0.25
    # inner ears: darker
    for ear in (INNER_EAR, mirror(INNER_EAR)):
        if MPath(ear).contains_point(cen):
            rgb = rgb * 0.55
    return rgb


INNER_EAR = [(58, 22), (72, 46), (46, 66)]
EYE = [(53, 85), (70, 88), (87, 102), (72, 102), (58, 95)]        # left eye (almond); mirrored for right
NOSE = [(86, 173), (114, 173), (100, 190)]


def draw_wolf(ax, seed=7, nodes=True, tf=None, lw_scale=1.0):
    T = tf if tf is not None else ax.transData
    rng = np.random.default_rng(seed)
    pts, tris = build_mesh()
    for s in tris:
        cen = pts[s].mean(axis=0)
        ax.add_patch(Polygon(pts[s], closed=True, fc=facet_color(cen, rng), ec="none", lw=0, zorder=2, transform=T))
    # gene-network overlay: mesh edges
    edges = {tuple(sorted((int(a), int(b)))) for s in tris for a, b in ((s[0], s[1]), (s[1], s[2]), (s[0], s[2]))}
    # enriched module: nodes near a cheek centre and a smaller one on the forehead
    hot = set()
    for centre, radius in (((62, 128), 27), ((132, 76), 15)):
        for i, p in enumerate(pts):
            if np.hypot(*(p - centre)) < radius:
                hot.add(i)
    for a, b in edges:
        both = a in hot and b in hot
        ax.plot(*zip(pts[a], pts[b]), color=GOLD if both else "white", alpha=0.95 if both else 0.30,
                lw=(1.5 if both else 0.55) * lw_scale, zorder=4 if both else 3, solid_capstyle="round", transform=T)
    if nodes:
        for i, p in enumerate(pts):
            if i in hot:
                ax.add_patch(Circle(p, 4.6, fc=GOLD, alpha=0.28, ec="none", zorder=5, transform=T))
                ax.add_patch(Circle(p, 2.5, fc=GOLD, ec="#fff6cf", lw=0.5, zorder=6, transform=T))
            else:
                ax.add_patch(Circle(p, 1.15, fc="white", alpha=0.8, ec="none", zorder=5, transform=T))
    # eyes
    for e in (EYE, mirror(EYE)):
        ax.add_patch(Polygon(e, fc="#1b1440", ec="none", zorder=7, transform=T))
        core = np.array(e).mean(axis=0)
        ax.add_patch(Polygon((np.array(e) - core) * 0.62 + core, fc=GOLD, ec="none", zorder=8, transform=T))
        ax.add_patch(Circle(core + np.array([2 if e is EYE else -2, 0.6]), 2.0, fc="#1b1440", zorder=9, transform=T))
    ax.add_patch(Polygon(NOSE, fc="#1b1440", ec="#1b1440", lw=2.2, joinstyle="round", zorder=7, transform=T))
    ax.add_patch(Circle((95, 177), 1.6, fc="white", alpha=0.7, zorder=8, transform=T))


def wordmark(ax, x, y, size, color):
    from matplotlib.textpath import TextPath
    from matplotlib.patches import PathPatch
    from matplotlib.transforms import Affine2D
    tp = TextPath((0, 0), "fenrir", size=size, prop=fm.FontProperties(fname=FONT))
    bb = tp.get_extents()
    tr = Affine2D().translate(-bb.x0 - bb.width / 2, 0).scale(1, -1).translate(x, y)   # y axis is inverted
    ax.add_patch(PathPatch(tp, fc=color, ec="none", transform=tr + ax.transData, zorder=10))
    return bb.width


def emblem(path_stem):
    fig, ax = plt.subplots(figsize=(4.6, 5.0))
    draw_wolf(ax)
    wordmark(ax, 100, 256, 50, PLUM)
    ax.set_xlim(-8, 208); ax.set_ylim(268, -4); ax.set_aspect("equal"); ax.axis("off")
    for ext in ("svg", "png"):
        fig.savefig(OUT / f"{path_stem}.{ext}", dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


if __name__ == "__main__":
    emblem("logo")
    print("wrote", sorted(p.name for p in OUT.glob("logo*")))
