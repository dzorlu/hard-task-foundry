import numpy as np

def propose_batch(center: np.ndarray, grad: np.ndarray, hess_diag: np.ndarray, radius: float, rng: np.random.Generator, n: int = 4) -> tuple[np.ndarray, float]:
    if hess_diag.ndim == 2:
        step = -np.linalg.solve(hess_diag + 0.15 * np.eye(len(center)), grad)
        eigvals, eigvecs = np.linalg.eigh(hess_diag)
        cov_half = eigvecs @ np.diag(1.0 / np.sqrt(np.maximum(0.65, eigvals))) @ eigvecs.T
        cov_half = cov_half / max(1e-6, np.mean(np.diag(cov_half)))
    else:
        step = -grad / np.maximum(0.5, hess_diag)
        cov_half = np.eye(len(center))
    snorm = float(np.linalg.norm(step))
    if snorm > radius:
        step = step * (radius / (snorm + 1e-12))
    newton_pt = np.clip(center + step, -4.0, 4.0)
    cands = [newton_pt]
    for k in range(1, n):
        scale = radius * (0.35 if k == 1 else 0.70)
        base = newton_pt if k == 1 else center
        jitter = (cov_half @ rng.normal(0.0, scale, size=center.shape[0]))
        cands.append(np.clip(base + jitter, -4.0, 4.0))
    next_radius = max(0.20, min(1.30, radius * (0.88 if snorm < 0.7 * radius else 0.96)))
    return np.vstack(cands), next_radius
