"""Het lerende deel van de agent.

Idee
----
Elk signaal dat de strategie geeft wordt *altijd* gevolgd ("schaduw-trade"), ook als de agent
het niet neemt of al in een positie zit. Voor elke kandidaat-RR (1.0, 1.5, 2.0, ...) wordt
bijgehouden welk resultaat in R (na fees) eruit gekomen zou zijn. Daardoor krijgt het model
voor elk signaal volledige feedback en leert het ook van trades die het heeft overgeslagen.

Per RR wordt een (recency-gewogen) ridge-regressie gefit: features van het signaal ->
verwachte R.

Het model moet zich eerst BEWIJZEN (learner_mode="auto"):
  * < min_samples signalen        -> leerfase (traden met default RR als trade_during_learning)
  * daarna voorspelt het model bij elk signaal de verwachte R, maar de agent blijft alles
    nemen met de default RR ("observe") en houdt een track record bij.
  * pas als de signalen die het model goedkeurde aantoonbaar beter uitpakten dan alles
    nemen (laatste gate_window voorspellingen), gaat het filter aan ("model"): dan kiest
    het model de RR en slaat het trades met verwachte R < min_expected_r over.
  * valt het track record terug, dan gaat het filter weer uit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import Config
from .strategy import FEATURE_NAMES


@dataclass
class Decision:
    take: bool
    rr: float
    expected_r: float | None
    phase: str            # "learning" | "observe" | "model"
    reason: str
    predictions: dict[float, float] | None = None
    model_rr: float | None = None


class Learner:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.rrs = [float(r) for r in cfg.rr_candidates]
        self.X: list[list[float]] = []
        self.Y: list[list[float]] = []   # per sample: R per kandidaat-RR
        self._model = None
        self._dirty = True
        self.track: list[tuple[float, float, dict]] = []   # (voorspelde R, model-RR, uitkomsten)

    # ------------------------------------------------------------ data
    def add_sample(self, features: dict[str, float], outcomes: dict,
                   expected_r: float | None = None, model_rr: float | None = None) -> None:
        y = []
        for rr in self.rrs:
            v = outcomes.get(rr, outcomes.get(str(rr)))
            if v is None:
                return  # onvolledig - niet gebruiken
            y.append(float(v))
        self.X.append([float(features.get(n, 0.0)) for n in FEATURE_NAMES])
        self.Y.append(y)
        self._dirty = True
        if expected_r is not None and model_rr is not None:
            self.track.append((float(expected_r), float(model_rr), dict(zip(self.rrs, y))))

    @property
    def n_samples(self) -> int:
        return len(self.X)

    # ------------------------------------------------------------ model
    def _fit(self):
        n = min(len(self.X), self.cfg.max_train_samples)
        X = np.asarray(self.X[-n:], dtype=float)
        Y = np.asarray(self.Y[-n:], dtype=float)
        Y = np.clip(Y, -1.5, max(self.rrs) + 0.5)

        # recency-gewichten: nieuwste sample weegt 1, half_life samples terug weegt 0.5
        age = np.arange(n)[::-1]
        w = 0.5 ** (age / max(self.cfg.half_life, 1))

        mu = np.average(X, axis=0, weights=w)
        sd = np.sqrt(np.average((X - mu) ** 2, axis=0, weights=w))
        sd[sd < 1e-9] = 1.0
        Z = (X - mu) / sd
        Z1 = np.hstack([np.ones((n, 1)), Z])

        A = Z1.T @ (Z1 * w[:, None])
        reg = np.eye(A.shape[0]) * self.cfg.ridge_lambda
        reg[0, 0] = 0.0  # intercept niet regulariseren
        coefs = np.linalg.solve(A + reg, Z1.T @ (Y * w[:, None]))  # shape (1+f, n_rr)

        self._model = {"mu": mu, "sd": sd, "coef": coefs, "mean_r": np.average(Y, axis=0, weights=w)}
        self._dirty = False

    def predict(self, features: dict[str, float]) -> dict[float, float] | None:
        if self.n_samples < max(self.cfg.min_samples, 5):
            return None
        if self._dirty or self._model is None:
            self._fit()
        m = self._model
        x = np.array([float(features.get(n, 0.0)) for n in FEATURE_NAMES])
        z = np.concatenate([[1.0], (x - m["mu"]) / m["sd"]])
        preds = z @ m["coef"]
        return {rr: float(p) for rr, p in zip(self.rrs, preds)}

    # ------------------------------------------------------------ track record
    def gate(self) -> dict:
        """Vergelijkt (out-of-sample) de door het model goedgekeurde signalen met alles nemen."""
        recent = self.track[-self.cfg.gate_window:]
        dflt = float(self.cfg.default_rr)
        approved = [o[rr] for e, rr, o in recent if e >= self.cfg.min_expected_r]
        base = [o[dflt] for _, _, o in recent]
        g = {"n": len(recent), "n_approved": len(approved),
             "approved_mean": float(np.mean(approved)) if approved else float("nan"),
             "base_mean": float(np.mean(base)) if base else float("nan")}
        if len(approved) < self.cfg.gate_min_approved:
            g["active"], g["why"] = False, f"{len(approved)}/{self.cfg.gate_min_approved} goedgekeurde voorspellingen"
        elif g["approved_mean"] <= 0 or g["approved_mean"] < g["base_mean"] + self.cfg.gate_margin:
            g["active"], g["why"] = False, "model-keuzes nog niet aantoonbaar beter"
        else:
            g["active"], g["why"] = True, "model-keuzes beter dan alles nemen"
        return g

    def filter_active(self) -> bool:
        if self.cfg.learner_mode == "filter":
            return True
        if self.cfg.learner_mode == "off":
            return False
        return self.gate()["active"]

    # ------------------------------------------------------------ beslissen
    def decide(self, features: dict[str, float]) -> Decision:
        dflt = float(self.cfg.default_rr)
        preds = self.predict(features)
        if preds is None:
            how = "traden met default RR" if self.cfg.trade_during_learning else "alleen observeren"
            return Decision(self.cfg.trade_during_learning, dflt, None, "learning",
                            f"leerfase {self.n_samples}/{self.cfg.min_samples}: {how}")
        best_rr = max(preds, key=preds.get)
        best = preds[best_rr]
        if not self.filter_active():
            return Decision(True, dflt, best, "observe",
                            f"model observeert (zou {'nemen' if best >= self.cfg.min_expected_r else 'overslaan'}:"
                            f" {best:+.2f}R bij RR {best_rr})", preds, best_rr)
        if best >= self.cfg.min_expected_r:
            return Decision(True, best_rr, best, "model",
                            f"verwachte R {best:+.2f} bij RR {best_rr}", preds, best_rr)
        return Decision(False, best_rr, best, "model",
                        f"overgeslagen: beste verwachte R {best:+.2f} < {self.cfg.min_expected_r}", preds, best_rr)

    # ------------------------------------------------------------ inzicht
    def summary(self) -> dict:
        if self.n_samples < 5:
            return {"n_samples": self.n_samples}
        if self._dirty or self._model is None:
            self._fit()
        m = self._model
        mean_r = {rr: float(v) for rr, v in zip(self.rrs, m["mean_r"])}
        best_rr = max(mean_r, key=mean_r.get)
        j = self.rrs.index(best_rr)
        weights = {name: float(m["coef"][i + 1, j]) for i, name in enumerate(FEATURE_NAMES)}
        return {
            "n_samples": self.n_samples,
            "mean_r_per_rr": mean_r,
            "best_rr_overall": best_rr,
            "feature_weights_best_rr": dict(sorted(weights.items(), key=lambda kv: -abs(kv[1]))),
        }
