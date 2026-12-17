import numpy as np
from causal_gov.observer import LoadObserver
from causal_gov.cost_to_go import shadow_price
from causal_gov.actuator import choose_grid_kw

def sim_episode(seed: int, horizon: int = 180) -> float:
    rng = np.random.default_rng(seed)
    soc = float(rng.uniform(0.42, 0.68))
    temp = 29.0
    obs_mod = LoadObserver()
    cost = 0.0
    cap_kwh = 16.0
    dt = 0.25
    for t in range(horizon):
        phase = 2.0 * np.pi * (t % 24) / 24.0
        tariff = 1.0 + 0.65 * np.sin(phase - 0.5)
        load = max(0.6, 4.8 + 2.7 * np.sin(phase) + 1.1 * np.sin(3 * phase) + rng.normal(0.0, 0.45))
        amb = 26.0 + 5.0 * np.sin(phase - 0.3)
        info = obs_mod.update(load, amb)
        dual = shadow_price(soc, temp, t / float(horizon), info)
        u_kw = float(choose_grid_kw(load, soc, temp, dual, info))
        assert np.isfinite(u_kw) and 0.0 <= u_kw <= 12.0
        batt_kw = load - u_kw  # positive = discharge
        soc_next = np.clip(soc - (batt_kw * dt) / cap_kwh, 0.02, 0.98)
        # Realized grid draw covers any unserved load if battery hits floor/ceiling
        real_batt_kw = (soc - soc_next) * cap_kwh / dt
        real_u = max(0.0, load - real_batt_kw)
        temp = 0.88 * temp + 0.12 * amb + 0.055 * (real_batt_kw ** 2)
        cost += tariff * (real_u + 0.14 * (real_u ** 2)) * dt
        if soc_next < 0.15 or soc_next > 0.90:
            cost += 14.0 * max(0.15 - soc_next, soc_next - 0.90)
        if temp > 42.0:
            cost += 6.0 * (temp - 42.0) ** 2
        soc = float(soc_next)
    cost += 95.0 * abs(soc - 0.55)
    return float(cost)

if __name__ == "__main__":
    c = float(np.mean([sim_episode(s) for s in (3, 9, 15)]))
    print(f"dev_mean_cost={c:.3f}")
