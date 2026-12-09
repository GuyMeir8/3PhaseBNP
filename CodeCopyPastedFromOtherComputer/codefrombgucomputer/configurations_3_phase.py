from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Union, Callable, Optional
import numpy as np

@dataclass
class ThreePhaseConfiguration:
    """
    Configuration for the 3-Phase BNP simulation.
    
    Attributes:
        base_file_name: Prefix for output files.
        materials: List of material names (e.g., ["Ag", "Cu"]).
        phases: List of available phases (e.g., ["FCC", "Liquid"]).
        geometries: List of available geometries (e.g., ["Core_Shell", "Janus"]).
        
        surface_energy_overrides: 
            A dictionary to override specific surface energy values from the database.
            Key: A tuple representing the path to the value.
                 e.g. ("Ag", "FCC", "Cu", "Liquid") or ("Ag", "FCC", "Vacuum")
            Value: Either a float (constant energy) or a function (T -> energy).
    """
    base_file_name: str = "3Phase_Simulation"
    
    # System Definition
    materials: Tuple[str, str] = ("Ni", "Cu") # Material A, Material B
    phases: Tuple[str, ...] = ("FCC", "Liquid")
    geometries: Tuple[str, ...] = ("Core Shell", "Janus")

    # Simulation Grid
    xb_step: float = 0.01
    t_min: float = 1300.0
    t_max: float = 1800.0
    t_step: float = 10.0
    n_total_values: List[float] = field(default_factory=lambda: [5e-19])

    @property
    def xb_values(self) -> List[float]:
        """Generates xB (composition) values."""
        epsilon = self.xb_step / 1000.0
        values = np.arange(self.xb_step, 1.0 - self.xb_step + epsilon, self.xb_step)
        return [float(round(x, 6)) for x in values]

    @property
    def temperature_values(self) -> List[float]:
        """Generates Temperature values."""
        epsilon = self.t_step / 1000.0
        values = np.arange(self.t_min, self.t_max + epsilon, self.t_step)
        return [float(round(x, 6)) for x in values]

# --- Pre-defined Configuration Instances ---

# 1. Standard / High Resolution (Default)
standard_configuration = ThreePhaseConfiguration(
    materials=("Cu", "Ni"),
    t_min=1200.0,
    t_max=1700.0,
    n_total_values=[5e-19]
)

# 2. Low Resolution (Faster, good for general trends)
low_res_configuration = ThreePhaseConfiguration(
    base_file_name="3Phase_LowRes",
    t_min = 1100.0,
    t_max = 1800.0,
    n_total_values=[5e-21]
)   

# 3. Debugging (Very fast, minimal points to check if code runs)
debug_configuration = ThreePhaseConfiguration(
    base_file_name="3Phase_Debug",
    xb_step=0.2,
    t_step=200.0,
    n_total_values=[5e-19]
)