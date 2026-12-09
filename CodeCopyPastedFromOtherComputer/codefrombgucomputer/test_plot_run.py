import csv
import os

# prepare sample CSV
os.makedirs('CodeCopyPastedFromOtherComputer/codefrombgucomputer/Results', exist_ok=True)
fn='CodeCopyPastedFromOtherComputer/codefrombgucomputer/Results/test_small.csv'
cols=['n_total','xB_total','T','Geometry','PhaseAlpha','PhaseBeta','HasSkin','xB_skin','n_alpha','n_beta','G_min']
rows=[
    [1.0, 0.0, 1000, 'SinglePhase','FCC','None', False, '', 1.0, '', 0.1],
    [1.0, 0.25, 900, 'Janus','FCC','Liquid', False, '', 0.6, 0.4, 0.05],
    [1.0, 0.5, 800, 'Core_Shell','Liquid','FCC', True, 0.6, 0.2, 0.8, 0.02],
    [1.0, 0.75, 700, 'Janus','Liquid','FCC', False, '', 0.4, 0.6, 0.03],
    [1.0, 1.0, 600, 'SinglePhase','Liquid','None', False, '', 1.0, '', 0.2]
]
with open(fn,'w',newline='') as f:
    w=csv.writer(f)
    w.writerow(cols)
    for r in rows:
        w.writerow(r)
print('Wrote',fn)

# run the plotting class headless
import importlib.util, sys
spec = importlib.util.spec_from_file_location('plotter','CodeCopyPastedFromOtherComputer/codefrombgucomputer/plotting_3_phase.py')
mod = importlib.util.module_from_spec(spec)
# force Agg backend
import matplotlib
matplotlib.use('Agg')
spec.loader.exec_module(mod)
# instantiate (auto_show False to avoid GUI)
mod.PhaseDiagramPlotting3Phase(fn, material_A='Ni', material_B='Cu', auto_show=False)
print('Plotter executed, output saved in Results')
