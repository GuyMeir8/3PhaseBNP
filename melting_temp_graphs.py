import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple

from configurations_3_phase import ThreePhaseConfiguration
from BNP_Gibbs_en_calc_3_phase import GibbsEnergyCalculator3Phase

def _calculate_single_phase_energy(
    config: ThreePhaseConfiguration,
    T: float,
    n_total: float,
    xB_total: float,
    phase: str
) -> Tuple[float, float]:
    calc = GibbsEnergyCalculator3Phase(config)
    
    n_A = n_total * (1 - xB_total)
    n_B = n_total * xB_total
    
    n_mp = np.array([[n_A], [n_B]])
    x_mp = np.array([[1 - xB_total], [xB_total]])
    phases = (phase,)
    
    T_dep = calc._get_T_dependent_vars(T, phases)
    G_ideal = calc._calc_G_ideal(n_mp, x_mp, T, phases, T_dep)
    G_excess = calc._calc_G_excess(n_mp, x_mp, T, phases, T_dep)
    
    v_mp = T_dep.v_mp
    V_total = n_A * v_mp[0,0] + n_B * v_mp[1,0]
    
    r = calc.calc_r_from_V(V_total)
    area = 4 * np.pi * r**2
    
    sigma = calc._calculate_surface_tension(
        xB_alpha=xB_total,
        xB_beta=None,
        phase_alpha=phase,
        phase_beta=None,
        T=T,
        phases=phases,
        T_dependent_parameters=T_dep
    )
    
    G_surface = area * sigma
    return G_ideal + G_excess + G_surface, r


def _find_curve_crossing_temperature(
    temperatures: np.ndarray,
    y1: np.ndarray,
    y2: np.ndarray
) -> tuple[float, float, int, int] | None:
    """Return crossing temperature, interpolated y-value, and indices bracketing the crossing."""
    diff = y1 - y2
    valid = np.isfinite(diff)
    if not np.any(valid):
        return None

    valid_indices = np.where(valid)[0]
    for idx in range(len(valid_indices) - 1):
        i = valid_indices[idx]
        j = valid_indices[idx + 1]
        if j != i + 1:
            continue

        d_i = diff[i]
        d_j = diff[j]
        if d_i == 0.0:
            T_cross = temperatures[i]
            y_cross = y1[i]
            return T_cross, y_cross, i, i
        if d_i * d_j < 0.0:
            T_i = temperatures[i]
            T_j = temperatures[j]
            T_cross = T_i - d_i * (T_j - T_i) / (d_j - d_i)
            if np.isfinite(T_cross):
                slope = (y1[j] - y1[i]) / (T_j - T_i)
                y_cross = y1[i] + slope * (T_cross - T_i)
                return T_cross, y_cross, i, j
    return None


def _annotate_crossing(ax, T_cross: float, G_cross: float, r_cross: float):
    ax.scatter([T_cross], [G_cross], color="red", zorder=5, s=60, marker="o", edgecolor="black")
    text = f"T_cross = {T_cross:.1f} K\nr = {r_cross:.2e} m"
    ax.annotate(
        text,
        xy=(T_cross, G_cross),
        xytext=(10, 10),
        textcoords="offset points",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", alpha=0.8),
        arrowprops=dict(arrowstyle="->", color="black", lw=0.8)
    )

def main():
    print("--- Single Phase Edge Energy Plotter ---")
    mat_a = input("Enter Material A (e.g. Ag): ").strip() or "Ag"
    mat_b = input("Enter Material B (e.g. Cu): ").strip() or "Cu"
    
    try:
        t_min = float(input("Enter T min [K] (e.g. 800): ").strip() or 800.0)
        t_max = float(input("Enter T max [K] (e.g. 1400): ").strip() or 1400.0)
    except ValueError:
        print("Invalid temperature. Using defaults: 800 K and 1400 K.")
        t_min, t_max = 800.0, 1400.0

    try:
        n_total = float(input("Enter n_total [mol] (e.g. 5e-17): ").strip() or 5e-17)
    except ValueError:
        print("Invalid n_total. Using default: 5e-17.")
        n_total = 5e-17
    
    config = ThreePhaseConfiguration(
        materials=(mat_a, mat_b),
        t_min=t_min,
        t_max=t_max,
        t_step=1.0,
        n_total_values=[n_total]
    )

    temperatures = np.linspace(t_min, t_max, 100)
    edges = [0.001, 0.999]
    phases = ["FCC", "Liquid"]
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    for ax, xB in zip(axes, edges):
        curve_data = {}
        radii = None
        for phase in phases:
            g_vals = []
            r_vals = []
            for T in temperatures:
                try:
                    G, r = _calculate_single_phase_energy(config, T, n_total, xB, phase)
                    g_vals.append(G)
                    r_vals.append(r)
                except Exception:
                    g_vals.append(np.nan)
                    r_vals.append(np.nan)
            curve_data[phase] = np.array(g_vals)
            if radii is None:
                radii = np.array(r_vals)
            ax.plot(temperatures, curve_data[phase], label=phase, linewidth=2)

        if len(phases) >= 2 and radii is not None:
            crossing = _find_curve_crossing_temperature(
                temperatures,
                curve_data[phases[0]],
                curve_data[phases[1]]
            )
            if crossing is not None:
                T_cross, G_cross, i, j = crossing
                if i == j:
                    r_cross = radii[i]
                else:
                    T_i = temperatures[i]
                    T_j = temperatures[j]
                    r_i = radii[i]
                    r_j = radii[j]
                    r_cross = r_i + (r_j - r_i) * (T_cross - T_i) / (T_j - T_i)
                _annotate_crossing(ax, T_cross, G_cross, r_cross)

        ax.set_title(f"Composition: x_{mat_b} = {xB}")
        ax.set_xlabel("Temperature [K]")
        ax.set_ylabel("G_total [J]")
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.6)
        
    plt.suptitle(f"Single Phase Free Energies for {mat_a}-{mat_b} (n={n_total:.1e})", fontsize=16)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()