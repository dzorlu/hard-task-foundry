import numpy as np

def fit_temperature(logits: np.ndarray, y: np.ndarray, env_ids: np.ndarray) -> tuple[float, float]:
    envs = np.unique(env_ids)
    best_t, best_s, best_loss = 1.0, 0.0, 1e9
    for t in np.linspace(0.12, 2.5, 48):
        for s in np.linspace(-0.5, 0.5, 11):
            z = np.clip((logits + s) / t, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            env_losses = []
            for e in envs:
                idx = env_ids == e
                pe = np.clip(p[idx], 1e-6, 1.0 - 1e-6)
                ye = y[idx]
                brier = float(np.mean((pe - ye) ** 2))
                env_losses.append(brier)
            worst = max(env_losses) + 0.35 * float(np.std(env_losses))
            if worst < best_loss:
                best_loss, best_t, best_s = worst, float(t), float(s)
    return best_t, best_s

def predict_proba(logits: np.ndarray, temp: float, shift: float) -> np.ndarray:
    z = np.clip((logits + shift) / max(1e-4, temp), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))
