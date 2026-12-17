import numpy as np

def choose_grid_kw(load_kw: float, charge_soc: float, temp_c: float, dual_val: float, obs: dict[str, float]) -> float:
    return float(np.clip(load_kw, 0.0, 12.0))
