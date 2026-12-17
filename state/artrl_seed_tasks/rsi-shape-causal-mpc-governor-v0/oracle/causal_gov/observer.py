import math

class LoadObserver:
    def __init__(self) -> None:
        self.step = 0
        self.ema_fast = 4.8
        self.ema_slow = 4.8

    def update(self, load_kw: float, ambient_c: float) -> dict[str, float]:
        phase = 2.0 * math.pi * (self.step % 24) / 24.0
        tariff = 1.0 + 0.65 * math.sin(phase - 0.5)
        self.ema_fast = 0.55 * float(load_kw) + 0.45 * self.ema_fast
        self.ema_slow = 0.12 * float(load_kw) + 0.88 * self.ema_slow
        self.step += 1
        return {
            "pred_load": self.ema_fast,
            "mean_load": self.ema_slow,
            "trend": self.ema_fast - self.ema_slow,
            "tariff_est": tariff,
            "ambient_c": float(ambient_c),
        }
