def shadow_price(charge_soc: float, temp_c: float, step_frac: float, obs: dict[str, float]) -> float:
    return 2.0 * (0.55 - charge_soc)
