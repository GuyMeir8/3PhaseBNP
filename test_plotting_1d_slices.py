import matplotlib
matplotlib.use("Agg")

import pandas as pd
import plotting_1d_slices as plotting


def test_material_labels_are_used(monkeypatch, tmp_path):
    df = pd.DataFrame(
        [
            {
                "Geometry": "SinglePhase",
                "PhaseAlpha": "FCC",
                "PhaseBeta": "Liquid",
                "HasSkin": False,
                "xB_total": 0.2,
                "T": 800,
                "G_min": 0.5,
                "n_total": 100,
                "n_alpha": 100,
                "n_beta": 0,
                "xB_alpha": 0.2,
                "xB_beta": 0.2,
                "xB_skin": None,
            }
        ]
    )
    csv_path = tmp_path / "sample.csv"
    df.to_csv(csv_path, index=False)

    monkeypatch.setattr(plotting.pd, "read_csv", lambda path: df)
    monkeypatch.setattr(plotting.plt, "show", lambda: None)

    plotter = plotting.PhaseSlicePlotter(
        file_name=str(csv_path),
        independent_var="composition",
        constant_val=800,
        n_total=100,
        save_dir=str(tmp_path),
        show_transitions=False,
        material_a="Cu",
        material_b="Ni",
    )

    assert plotter.material_a == "Cu"
    assert plotter.material_b == "Ni"
    assert plotter.composition_label == "x_Ni"
    assert "Cu-Ni" in plotter.title_prefix
