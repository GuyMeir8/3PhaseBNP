import numpy as np
import matplotlib.pyplot as plt

# High-quality rendering parameters for publications
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'legend.fontsize': 11,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'figure.dpi': 300
})

# ==========================================
# 1. Extracted Datasets (1/r in nm^-1, Temp in K)
# ==========================================
# Bulk points are anchored at 1/r = 0 (as r -> infinity)

# Silver (Ag) Data
inv_r_ag_mine = np.array([0, 1/51.3, 1/11.0, 1/2.35])
T_ag_mine = np.array([1234.2, 1222.7, 1177.5, 855.6])

inv_r_ag_lit = np.array([0, 1/10.0, 1/2.0])
T_ag_lit = np.array([1234.2, 1150.0, 850.0])

# Copper (Cu) Data
inv_r_cu_mine = np.array([0, 1/44.9, 1/9.66, 1/2.07])
T_cu_mine = np.array([1356.3, 1343.4, 1294.1, 1009.3])

inv_r_cu_lit = np.array([0, 1/10.0, 1/2.0])
T_cu_lit = np.array([1356.3, 1350.0, 1220.0])

# Nickel (Ni) Data
inv_r_ni_mine = np.array([0, 1/42.9, 1/9.24, 1/1.99])
T_ni_mine = np.array([1727.7, 1713.6, 1660.1, 1363.4])

# Corrected Ni Literature values (Converted to Kelvin)
inv_r_ni_lit = np.array([0, 1/5.0, 1/2.0])
T_ni_lit = np.array([1727.7, 1273.0, 623.0])

# ==========================================
# 2. Setup Figure & Layers
# ==========================================

fig, ax = plt.subplots(figsize=(10, 7))

# Distinct material color palette
c_ag = '#2b8cbe'  # Silver/Blue
c_cu = '#d95f02'  # Warm Copper
c_ni = '#7570b3'  # Deep Nickel/Purple

# Plot Current Model lines (Solid lines with filled markers)
ax.plot(inv_r_ag_mine, T_ag_mine, color=c_ag, linestyle='-', linewidth=2.5, marker='o', markersize=7, label='Ag (Current Model)', zorder=5)
ax.plot(inv_r_cu_mine, T_cu_mine, color=c_cu, linestyle='-', linewidth=2.5, marker='o', markersize=7, label='Cu (Current Model)', zorder=5)
ax.plot(inv_r_ni_mine, T_ni_mine, color=c_ni, linestyle='-', linewidth=2.5, marker='o', markersize=7, label='Ni (Current Model)', zorder=5)

# Plot Literature lines (Dashed lines with distinct open markers)
ax.plot(inv_r_ag_lit, T_ag_lit, color=c_ag, linestyle='--', linewidth=2.0, marker='^', markersize=8, markerfacecolor='white', markeredgecolor=c_ag, markeredgewidth=1.5, label='Ag (Jabbareh & Monji, 2018)', zorder=6)
ax.plot(inv_r_cu_lit, T_cu_lit, color=c_cu, linestyle='--', linewidth=2.0, marker='s', markersize=7, markerfacecolor='white', markeredgecolor=c_cu, markeredgewidth=1.5, label='Cu (Jabbareh & Monji, 2018)', zorder=6)
ax.plot(inv_r_ni_lit, T_ni_lit, color=c_ni, linestyle='--', linewidth=2.0, marker='D', markersize=7, markerfacecolor='white', markeredgecolor=c_ni, markeredgewidth=1.5, label='Ni (Thorne et al., 2020)', zorder=6)

# ==========================================
# 3. Axes Formatting & Polish
# ==========================================

ax.set_xlabel('Inverse Nanoparticle Radius, $1/r$ ($\text{nm}^{-1}$)', fontweight='bold', labelpad=10)
ax.set_ylabel('Melting Temperature, $T$ (K)', fontweight='bold', labelpad=10)
ax.set_title('Melting Point Depression vs. Inverse Radius', pad=15, fontweight='bold')

# Ensure clear scaling without truncation
ax.set_xlim(-0.02, 0.55)
ax.set_ylim(500, 1850)

# Add polished grid framework
ax.grid(True, which='major', linestyle='-', alpha=0.3)
ax.grid(True, which='minor', linestyle=':', alpha=0.2)
ax.minorticks_on()

# Configure Legend cleanly
ax.legend(loc='lower left', frameon=True, facecolor='white', framealpha=0.95, edgecolor='none', shadow=True)

plt.tight_layout()
plt.savefig('Melting_Point_Depression_Updated_CorrectedNi.png', bbox_inches='tight')