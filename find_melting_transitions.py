import pandas as pd
import numpy as np
import tkinter as tk
from tkinter import filedialog
import os
import matplotlib.pyplot as plt

def find_melting_transitions():
    print("Opening file dialog to select the AgCu RAW CSV file(s)...")
    root = tk.Tk()
    root.attributes('-topmost', True)
    root.withdraw()

    file_paths = filedialog.askopenfilenames(
        title="Select RAW Data CSV Files (Important!)",
        filetypes=(("CSV files", "*.csv"), ("All files", "*.*"))
    )

    if not file_paths:
        print("No files selected. Exiting.")
        return

    target_xBs = [0.01, 0.99]
    
    for file_path in file_paths:
        print(f"\n--- Results for {os.path.basename(file_path)} ---")
        try:
            df = pd.read_csv(file_path)
        except Exception as e:
            print(f"Error reading file: {e}")
            continue

        if not all(col in df.columns for col in ['n_total', 'xB_total', 'T', 'Geometry', 'PhaseAlpha']):
            print("File missing required columns.")
            continue

        n_values_in_file = df['n_total'].unique()
        if len(n_values_in_file) == 0:
            print("Could not find any 'n_total' values in the file. Skipping.")
            continue

        if len(n_values_in_file) > 1:
            print(f"Info: Multiple n_total values found: {n_values_in_file}. Results will be shown for each.")

        for n in n_values_in_file:
            print(f"\nProcessing for n = {n:g}:")
            df_n = df[df['n_total'] == n]

            for xb in target_xBs:
                df_xb = df_n[np.isclose(df_n['xB_total'], xb, atol=1e-4)]
                if df_xb.empty:
                    continue
                    
                if 'G_min' not in df_xb.columns:
                    print(f"  For xB={xb:g}, 'G_min' column missing.")
                    continue

                # Filter to only SinglePhase, and ignore failed calculations (G_min >= 1.0)
                df_sp = df_xb[(df_xb['Geometry'].astype(str).str.strip() == 'SinglePhase') & (df_xb['G_min'] < 1.0)].copy()
                if df_sp.empty:
                    print(f"  For xB={xb:g}, no SinglePhase data found.")
                    continue
                    
                df_sp['PhaseAlpha'] = df_sp['PhaseAlpha'].astype(str).str.strip()
                pivot_df = df_sp.pivot_table(index='T', columns='PhaseAlpha', values='G_min', aggfunc='min').sort_index()
                
                # Interpolate missing energies (fixes gaps caused by solver convergence failures)
                pivot_df = pivot_df.interpolate(method='index')

                if 'FCC' not in pivot_df.columns or 'Liquid' not in pivot_df.columns:
                    print(f"  For xB={xb:g}, missing FCC or Liquid SinglePhase data.")
                    continue

                # Prepare data for plotting
                temps = pivot_df.index.values
                g_fcc = pivot_df['FCC'].values
                g_liq = pivot_df['Liquid'].values
                
                # Find the exact melting temperature by interpolation
                last_fcc_preferred_t = None
                found_transition = False
                t_melt = None
                for i, t in enumerate(temps):
                    if pd.isna(g_fcc[i]) or pd.isna(g_liq[i]):
                        continue
                        
                    if g_fcc[i] < g_liq[i]:
                        last_fcc_preferred_t = t
                    elif g_liq[i] < g_fcc[i] and last_fcc_preferred_t is not None:
                        # Interpolate to find exact crossing temperature
                        t_prev = last_fcc_preferred_t
                        t_curr = t
                        g_fcc_prev = pivot_df.loc[t_prev, 'FCC']
                        g_fcc_curr = g_fcc[i]
                        g_liq_prev = pivot_df.loc[t_prev, 'Liquid']
                        g_liq_curr = g_liq[i]
                        
                        # Linear interpolation: find t where g_fcc(t) = g_liq(t)
                        # Assuming linear in this small interval
                        if g_fcc_curr != g_fcc_prev and g_liq_curr != g_liq_prev:
                            # Slope of FCC and Liquid lines
                            slope_fcc = (g_fcc_curr - g_fcc_prev) / (t_curr - t_prev)
                            slope_liq = (g_liq_curr - g_liq_prev) / (t_curr - t_prev)
                            
                            if slope_fcc != slope_liq:
                                dt = (g_liq_prev - g_fcc_prev) / (slope_fcc - slope_liq)
                                t_melt = t_prev + dt
                            else:
                                t_melt = (t_prev + t_curr) / 2.0
                        else:
                            t_melt = (t_prev + t_curr) / 2.0
                            
                        print(f"  For xB={xb:g}, T_melt = {t_melt:g} K")
                        found_transition = True
                        break
                
                if not found_transition:
                    print(f"  For xB={xb:g}, no FCC->Liquid SinglePhase energy crossing found.")
                    continue
                
                # Plot the data
                plt.figure(figsize=(10, 6))
                plt.plot(temps, g_fcc, 'b-', label='FCC', linewidth=2)
                plt.plot(temps, g_liq, 'r-', label='Liquid', linewidth=2)
                
                # Mark the crossing point
                if t_melt is not None:
                    # Interpolate energies at t_melt
                    g_fcc_melt = np.interp(t_melt, temps, g_fcc)
                    g_liq_melt = np.interp(t_melt, temps, g_liq)
                    
                    plt.plot(t_melt, g_fcc_melt, 'ko', markersize=8, markerfacecolor='yellow', markeredgecolor='black', label='Melting Point')
                    
                    # Add text box with temperature
                    plt.annotate(f'T_melt = {t_melt:.1f} K', 
                               xy=(t_melt, g_fcc_melt), 
                               xytext=(t_melt + 10, g_fcc_melt + 0.1),
                               bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.8),
                               fontsize=10, ha='left')
                
                plt.xlabel('Temperature (K)')
                plt.ylabel('Gibbs Free Energy (G_min)')
                plt.title(f'Melting Transition for xB={xb:g}, n={n:g}\nFile: {os.path.basename(file_path)}')
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                
                # Save the plot
                plot_filename = f'melting_transition_xB_{xb:g}_n_{n:g}_{os.path.splitext(os.path.basename(file_path))[0]}.png'
                plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
                print(f"  Plot saved as: {plot_filename}")
                plt.close()

if __name__ == "__main__":
    find_melting_transitions()