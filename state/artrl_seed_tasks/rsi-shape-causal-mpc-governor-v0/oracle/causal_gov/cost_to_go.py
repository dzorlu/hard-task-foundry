def shadow_price(charge_soc: float, temp_c: float, step_frac: float, obs: dict[str, float]) -> float:
    # Co-state lambda (value of stored energy in battery)
    target = 0.55
    horizon_urgency = 1.0 + 3.8 * (step_frac ** 2)
    soc_gap = (target - charge_soc) * horizon_urgency
    low_barrier = 3.2 * max(0.0, 0.22 - charge_soc)
    high_barrier = -3.0 * max(0.0, charge_soc - 0.84)
    base_val = 2.15 + 4.8 * soc_gap + low_barrier + high_barrier
    if temp_c > 39.0:
        base_val += 0.45 * (temp_c - 39.0) * (1.0 if charge_soc < 0.55 else -0.5)
    return float(base_val)
