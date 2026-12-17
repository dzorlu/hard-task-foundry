import numpy as np

def choose_grid_kw(load_kw: float, charge_soc: float, temp_c: float, dual_val: float, obs: dict[str, float]) -> float:
    tariff = float(obs.get("tariff_est", 1.0))
    # Pontryagin optimality: tariff * (1 + 0.28 * u) == dual_val, combined with thermal damping on batt_kw
    u_star = (dual_val / max(0.30, tariff) - 1.0) / 0.28
    # Dampen battery power (batt = load - u) so thermal limits (>42C) never trigger
    max_batt = max(1.0, 3.6 - 0.28 * max(0.0, temp_c - 36.0))
    batt_cmd = float(np.clip(load_kw - u_star, -max_batt, max_batt))
    if charge_soc <= 0.17:
        batt_cmd = min(batt_cmd, -0.4)
    elif charge_soc >= 0.88:
        batt_cmd = max(batt_cmd, 0.4)
    u_cmd = float(np.clip(load_kw - batt_cmd, 0.0, 12.0))
    return u_cmd
