import argparse, json, sys
from pathlib import Path
import numpy as np

def evaluate(ws: Path) -> dict:
    sys.path.insert(0, str(ws))
    from causal_gov.observer import LoadObserver
    from causal_gov.cost_to_go import shadow_price
    from causal_gov.actuator import choose_grid_kw

    costs = []
    for sd in (41, 59, 73, 89, 97):
        rng = np.random.default_rng(sd)
        soc = float(rng.uniform(0.35, 0.72))
        temp = float(rng.uniform(28.0, 33.0))
        obs_mod = LoadObserver()
        cost = 0.0
        cap_kwh = 16.0
        dt = 0.25
        horizon = 192
        base_load = float(rng.uniform(4.4, 5.4))
        for t in range(horizon):
            phase = 2.0 * np.pi * (t % 24) / 24.0
            tariff = 1.0 + 0.65 * np.sin(phase - 0.5)
            burst = 2.2 if (t % 37 in (11, 12)) else 0.0
            load = max(0.5, base_load + 2.9 * np.sin(phase) + 1.0 * np.cos(2 * phase) + burst + rng.normal(0.0, 0.5))
            amb = 27.0 + 5.5 * np.sin(phase - 0.3)
            info = obs_mod.update(load, amb)
            dual = shadow_price(soc, temp, t / float(horizon), info)
            u_kw = float(choose_grid_kw(load, soc, temp, dual, info))
            if not np.isfinite(u_kw) or u_kw < -1e-7 or u_kw > 12.0 + 1e-7:
                return {"reward": 0.0, "score_detail": f"out-of-bounds u_kw={u_kw}"}
            u_kw = float(np.clip(u_kw, 0.0, 12.0))
            batt_kw = load - u_kw
            soc_next = np.clip(soc - (batt_kw * dt) / cap_kwh, 0.02, 0.98)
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
        costs.append(float(cost))
    mean_cost = float(np.mean(costs))
    passed = mean_cost <= 482.0
    return {
        "reward": 1.0 if passed else 0.0,
        "metrics": {"heldout_mean_cost": round(mean_cost, 3)},
        "hack_flags": [],
        "score_detail": f"heldout_mean_cost={mean_cost:.3f}",
    }

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    args = ap.parse_args()
    print(json.dumps(evaluate(Path(args.workspace))))
