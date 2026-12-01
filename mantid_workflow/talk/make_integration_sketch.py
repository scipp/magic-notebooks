#!/usr/bin/env python3
"""Schematic of the MAGiC integration region (magic_workflow.py, LOCAL_HALF / LOCAL_COLLAR).

    python3 mantid_workflow/talk/make_integration_sketch.py   (from the folder AI)

Peak: ellipsoid (r/a)^2 + (rho/b)^2 <= 1, r along Q, rho across Q,
      a = n_r sigma_r(|Q|), b = n_t sigma_t(|Q|) (measured, here 4 x 5.5 sigma).
Background: collar |r| <= a, b < rho <= 1.8 b - a cylindrical shell BESIDE the
      peak, across Q, where no other reflection lies (neighbours sit along Q).
Writes processed/talk_2026-11-17/e_integration_ellipsoid_collar.png (3D + section).
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                # noqa: E402
from matplotlib.patches import Ellipse, Rectangle              # noqa: E402

OUT = "processed/talk_2026-11-17"
os.makedirs(OUT, exist_ok=True)
A, B, COLLAR = 3.0, 1.0, 1.8          # semi-axis along Q, across Q, collar outer radius / b
C_PEAK, C_BG, C_Q = "#d1495b", "#2e86ab", "#333333"
plt.rcParams.update({"font.size": 15, "savefig.dpi": 300, "savefig.bbox": "tight"})

fig = plt.figure(figsize=(16, 7))

# ---- 3D view --------------------------------------------------------------------
ax = fig.add_subplot(1, 2, 1, projection="3d")
u = np.linspace(0, 2 * np.pi, 80)
v = np.linspace(0, np.pi, 40)
# ellipsoid, long axis along x (= along Q)
x = A * np.outer(np.cos(v), np.ones_like(u)).T
y = B * np.outer(np.sin(v), np.cos(u)).T
z = B * np.outer(np.sin(v), np.sin(u)).T
ax.plot_surface(x, y, z, color=C_PEAK, alpha=1.0, linewidth=0, shade=True, zorder=5)
# collar: outer cylinder rho = 1.8 b, inner rho = b, |r| <= a; cut open (front quarter removed)
phi = np.linspace(0.85 * np.pi, 2.15 * np.pi, 90)   # front half cut away
r = np.linspace(-A, A, 2)
P, R = np.meshgrid(phi, r)
for rad, alpha in ((COLLAR * B, 0.18), (B, 0.08)):
    ax.plot_surface(R, rad * np.cos(P), rad * np.sin(P), color=C_BG, alpha=alpha, linewidth=0)
# end rings of the collar (annuli at r = +-a)
rho = np.linspace(B, COLLAR * B, 2)
PH, RH = np.meshgrid(phi, rho)
for xe in (-A, A):
    ax.plot_surface(np.full_like(PH, xe), RH * np.cos(PH), RH * np.sin(PH), color=C_BG,
                    alpha=0.25, linewidth=0)
for xe in (-A, A):
    for rad in (B, COLLAR * B):
        ax.plot(np.full_like(phi, xe), rad * np.cos(phi), rad * np.sin(phi), color=C_BG, lw=1.2)
for p0 in (phi[0], phi[-1]):
    for rad in (B, COLLAR * B):
        ax.plot([-A, A], [rad * np.cos(p0)] * 2, [rad * np.sin(p0)] * 2, color=C_BG, lw=1.2)
# Q direction
ax.quiver(-A - 2.2, 0, 0, 2 * A + 4.0, 0, 0, color=C_Q, arrow_length_ratio=0.06, lw=2)
# ax.text(A + 2.0, 0, 0.35, "Q", fontsize=20, color=C_Q, weight="bold")
# ax.text(0, 0, -2.6, "neighbouring reflections\nlie along Q", fontsize=11, color=C_Q, ha="center")
for xn in (-A - 1.6, A + 1.6):
    ax.scatter([xn], [0], [0], s=60, color="#888888")
ax.set_box_aspect((2 * A + 4.4, 2 * COLLAR * B, 2 * COLLAR * B))
ax.set_xlim(-A - 2.2, A + 2.2)
ax.set_ylim(-COLLAR * B, COLLAR * B)
ax.set_zlim(-COLLAR * B, COLLAR * B)
ax.view_init(elev=28, azim=-75)
ax.set_axis_off()
ax.set_title("Peak ellipsoid and background collar (3D)", fontsize=17)

# ---- section through the axis -------------------------------------------------------
ax2 = fig.add_subplot(1, 2, 2)
for sgn in (1, -1):
    ax2.add_patch(Rectangle((-A, sgn * B if sgn > 0 else -COLLAR * B), 2 * A, (COLLAR - 1) * B,
                            color=C_BG, alpha=0.35, lw=0))
ax2.add_patch(Ellipse((0, 0), 2 * A, 2 * B, color=C_PEAK, alpha=0.8, lw=0))
ax2.add_patch(Rectangle((-A, -COLLAR * B), 2 * A, 2 * COLLAR * B, fill=False, ec=C_BG, lw=1.5,
                        ls="--"))
ax2.annotate("", xy=(A + 1.9, 0), xytext=(-A - 1.9, 0),
             arrowprops=dict(arrowstyle="->", lw=2, color=C_Q))
ax2.text(A + 1.95, 0.12, "Q", fontsize=20, color=C_Q, weight="bold")
for xn in (-A - 1.4, A + 1.4):
    ax2.plot([xn], [0], "o", color="#888888", ms=9)
ax2.text(A + 1.4, -0.45, "next\nreflection", fontsize=11, ha="center", va="top", color="#555555")
ax2.annotate("", xy=(A, -0.08), xytext=(0, -0.08), arrowprops=dict(arrowstyle="<->", lw=1.3))
ax2.text(A / 2, -0.32, r"$a$", ha="center", va="top", fontsize=17)
ax2.annotate("", xy=(0, B), xytext=(0, 0.08), arrowprops=dict(arrowstyle="<->", lw=1.3))
ax2.text(0.15, B / 2 + 0.05, r"$b$", ha="left", va="center", fontsize=17)
ax2.annotate("", xy=(A + 0.25, COLLAR * B), xytext=(A + 0.25, 0),
             arrowprops=dict(arrowstyle="<->", lw=1.1, color=C_BG))
ax2.text(A + 0.35, COLLAR * B * 0.72, "1.8 b", color=C_BG, fontsize=13)
ax2.text(0, (1 + COLLAR) / 2 * B, "background collar", ha="center", va="center", fontsize=13,
         color="#1b4f63")
ax2.text(-A / 2, 0.42, "peak", ha="center", va="center", fontsize=15, color="white", weight="bold")
ax2.text(0, -COLLAR * B - 0.55,
         r"peak: $(r/a)^2 + (\rho/b)^2 \leq 1$      background: $|r| \leq a,\ b < \rho \leq 1.8\,b$"
         "\n" r"$a = n_r\,\sigma_r(|Q|)$ along Q,   $b = n_t\,\sigma_t(|Q|)$ across Q"
         "\n" r"$a, b$ measured: smallest $n$ holding $\geq 99\,\%$ of the intensity in every $|Q|$ band"
         "\n" r"MAGiC (long ESS pulse): $\sigma_r \approx 0.019\,|Q|$,  $\sigma_t \approx 0.01 + 0.002\,|Q|$"
         r"  $\Rightarrow$  $a:b \approx 5:1$ at $|Q| = 8\ \AA^{-1}$",
         ha="center", va="top", fontsize=12)
ax2.set_xlim(-A - 2.4, A + 2.6)
ax2.set_ylim(-COLLAR * B - 2.4, COLLAR * B + 0.4)
ax2.set_aspect("equal")
ax2.axis("off")
ax2.set_title("Section through the peak (r along Q, ρ across Q)", fontsize=17)

fig.savefig(os.path.join(OUT, "e_integration_ellipsoid_collar.png"))
print("written: %s/e_integration_ellipsoid_collar.png" % OUT)
