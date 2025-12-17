# hprn_diagram.py
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, ConnectionPatch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os

# === CONFIG ===
OUTPUT = "hprn_pipeline.png"
DPI = 300
FIGSIZE = (14, 10)

# === CREATE FIGURE ===
fig, ax = plt.subplots(1, 1, figsize=FIGSIZE, dpi=DPI)
ax.set_xlim(0, 14)
ax.set_ylim(0, 10)
ax.axis('off')

# === COLORS ===
c_backbone = "#4C78A8"   # blue
c_hier = "#F58518"       # orange
c_proto = "#54A24B"      # green
c_dist = "#EECA3B"       # yellow
c_alpha = "#A4D65E"      # light green
c_reason = "#E45756"     # red
c_final = "#7F3C8D"      # purple

# === HELPER: Rounded Box ===
def rounded_box(x, y, w, h, text, color, fontsize=14, icon=None):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=color, ec="black", lw=1.5, alpha=0.9)
    ax.add_patch(box)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fontsize, fontweight='bold', color='white')
    if icon:
        ax.text(x + 0.3, y + h - 0.4, icon, ha='left', va='top', fontsize=20, color='white')

# === HELPER: Arrow ===
def arrow(x1, y1, x2, y2, color='black', lw=2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', lw=lw, color=color, shrinkA=10, shrinkB=10))

# === 1. Feature Extraction ===
rounded_box(1, 8.5, 3, 1.2, "Feature Extraction", c_backbone, icon="Camera")
ax.text(2.5, 8.1, "ResNet18", ha='center', va='center', fontsize=12, color='white')

# === 2. Hierarchical Projections ===
rounded_box(0.5, 6.8, 2.2, 1.0, "Coarse", c_hier)
rounded_box(2.8, 6.8, 2.2, 1.0, "Fine", c_hier)
ax.text(2.5, 7.3, "Hix", ha='center', va='center', fontsize=16, fontweight='bold', color=c_hier)

# === 3. Hierarchical Prototypes ===
rounded_box(1.5, 5.5, 2.0, 1.0, "Hierarchical\nPrototypes", c_proto, icon="Cube")
ax.text(2.5, 5.1, "Compute", ha='center', va='center', fontsize=10, color='white')

# === 4. Distance-based Classification ===
rounded_box(1.8, 4.0, 1.8, 1.0, "Distance-based\nClassification", c_dist, icon="Down Arrow")

# === 5. Structured Alpha ===
rounded_box(1.2, 2.7, 2.4, 1.0, "Structured Alpha\nComputation", c_alpha, icon="Brain")

# === 6. Adaptive Reasoning ===
rounded_box(0.8, 1.2, 3.0, 1.3, "Adaptive GRU Reasoning", c_reason, icon="Brain")
ax.text(2.3, 0.9, "+ Attention Aggregation", ha='center', va='center', fontsize=11, color='white')

# === 7. Final Output ===
rounded_box(5.5, 1.5, 2.0, 1.0, "Final\nPrediction", c_final, fontsize=13)

# === Arrows ===
arrow(2.5, 8.5, 2.5, 7.8)  # backbone → hix
arrow(1.6, 7.8, 1.6, 7.3)  # coarse
arrow(3.4, 7.8, 3.4, 7.3)  # fine
arrow(2.5, 6.8, 2.5, 6.5)  # hix → proto
arrow(2.5, 5.5, 2.5, 5.0)  # proto → dist
arrow(2.7, 4.0, 2.7, 3.7)  # dist → alpha
arrow(2.4, 2.7, 2.4, 2.5)  # alpha → reason
arrow(2.3, 1.2, 5.0, 1.5)  # reason → final

# === Support & Query Icons ===
ax.scatter([1.0, 4.0], [6.0, 6.0], s=200, c='white', edgecolors='black', zorder=5)
ax.text(1.0, 6.0, "S", ha='center', va='center', fontsize=14, fontweight='bold')
ax.text(4.0, 6.0, "Q", ha='center', va='center', fontsize=14, fontweight='bold')
ax.text(2.5, 6.3, "Support", ha='center', va='center', fontsize=11)
ax.text(2.5, 5.9, "Query", ha='center', va='center', fontsize=11)

# === Uncertainty Curve (Mini plot) ===
x_unc = np.linspace(0, 5, 100)
y_unc = np.exp(-x_unc) + 0.1 * np.random.randn(100)
y_unc = np.clip(y_unc, 0.1, 1.2)
ax.plot(x_unc + 8, y_unc + 3, color=c_reason, lw=2)
ax.fill_between(x_unc + 8, 0.1, y_unc + 3, color=c_reason, alpha=0.2)
ax.text(8.5, 4.2, "Uncertainty", rotation=30, fontsize=10, color=c_reason)
ax.axhline(0.5 + 3, 8, 13, color='red', linestyle='--', lw=1)
ax.text(12.8, 3.55, "ε = 0.5", fontsize=9, color='red')

# === Title ===
plt.suptitle("HPRN: Hierarchical Prototype Reasoning Network", fontsize=18, fontweight='bold', y=0.98)
ax.text(7, 0.3, "Micro-AGI Pipeline with Adaptive Symbolic Reasoning", ha='center', fontsize=12, style='italic')

# === Save ===
plt.tight_layout()
plt.savefig(OUTPUT, dpi=DPI, bbox_inches='tight', facecolor='white')
print(f"[Success] Đã lưu: {OUTPUT}")