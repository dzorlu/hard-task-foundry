import numpy as np

class LoadObserver:
    def __init__(self) -> None:
        self.last_load = 4.0

    def update(self, load_kw: float, ambient_c: float) -> dict[str, float]:
        self.last_load = float(load_kw)
        return {"pred_load": self.last_load, "trend": 0.0, "tariff_phase": 1.0}
