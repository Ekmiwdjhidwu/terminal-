"""Monte-Carlo-Engine: 6 Modelle (GBM, Historical Bootstrap, Block Bootstrap, Student-t, Regime Switching, GARCH).

Alle Simulationen arbeiten auf Monatsschritten (21 Handelstage). Die erwartete Rendite wird NICHT blind aus der Historie
übernommen, sondern wahlweise (a) konservativ per Bayes-Shrinkage zur langfristigen Prior-Annahme, (b) historisch,
(c) manuell. Alle Annahmen sind in `MCResult.assumptions` dokumentiert. Eine Simulation ist keine Prognose.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
import pandas as pd
from scipy import stats

MODELS = {
    "gbm": "Geometric Brownian Motion",
    "bootstrap": "Historical Bootstrap",
    "block": "Block Bootstrap",
    "student_t": "Student-t-Verteilung",
    "regime": "Regime Switching (2 Zustände)",
    "garch": "GARCH(1,1) mit t-Innovationen",
}
SCENARIOS = [("Extrem pessimistisch", 1), ("Pessimistisch", 10), ("Basis", 50), ("Optimistisch", 90), ("Extrem optimistisch", 99)]
PCTS = [1, 5, 10, 25, 50, 75, 90, 95, 99]
MIN_OBS = {"gbm": 24, "bootstrap": 36, "block": 48, "student_t": 48, "regime": 60, "garch": 1000}  # garch: Tagesbeobachtungen
DAYS_PER_MONTH = 21


# ------------------------------------------------------------------------------------------- Rendite-Annahme
def shrunk_expected_return(hist_mean_arith: float, hist_vol: float, years: float, prior_mean: float, prior_sd: float) -> dict:
    """Bayes-Shrinkage (Normal-Normal): kombiniert Historien-Mittelwert (Standardfehler σ/√T) mit Prior N(prior_mean, prior_sd²)."""
    se2 = (hist_vol ** 2) / max(years, 1e-9)
    w_data = (1 / se2) / (1 / se2 + 1 / prior_sd ** 2)
    post_mean = w_data * hist_mean_arith + (1 - w_data) * prior_mean
    post_sd = float(np.sqrt(1 / (1 / se2 + 1 / prior_sd ** 2)))
    return {"mean": float(post_mean), "sd": post_sd, "w_data": float(w_data), "se_hist": float(np.sqrt(se2))}


@dataclass
class Fit:
    model: str
    ok: bool
    reason: str = ""
    n_obs: int = 0
    params: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def to_monthly_log(total: pd.Series) -> pd.Series:
    m = total.resample("ME").last().dropna()
    return np.log(m).diff().dropna()


def fit_model(model: str, total: pd.Series, block_len: int = 6) -> Fit:
    """Schätzt Modellparameter aus der Gesamtrenditeserie (Tageswerte). Meldet offen, wenn Daten nicht reichen."""
    mlog = to_monthly_log(total)
    n = len(mlog)
    f = Fit(model=model, ok=True, n_obs=n)
    need = MIN_OBS[model]
    if model == "garch":
        dl = np.log(total).diff().dropna()
        f.n_obs = len(dl)
        if len(dl) < need:
            f.ok = False
            f.reason = f"GARCH benötigt mindestens {need} Tagesbeobachtungen (≈ 4 Jahre); vorhanden: {len(dl)}."
            return f
        return _fit_garch(f, dl)
    if n < need:
        f.ok = False
        f.reason = f"{MODELS[model]} benötigt mindestens {need} Monatsrenditen (≈ {need/12:.0f} Jahre); vorhanden: {n}."
        return f
    f.params["monthly_log"] = mlog.values
    f.params["mu_m"] = float(mlog.mean())
    f.params["sigma_m"] = float(mlog.std(ddof=1))
    if n < 60:
        f.warnings.append(f"Nur {n} Monatsrenditen – Parameterschätzung unsicher.")
    if model == "student_t":
        df_, loc, scale = stats.t.fit(mlog.values - mlog.mean(), f0=None)
        df_ = float(np.clip(df_, 2.5, 60))
        f.params["df"] = df_
        f.params["sigma_t"] = f.params["sigma_m"]
        f.params["scale"] = f.params["sigma_m"] * np.sqrt((df_ - 2) / df_)
        if df_ > 30:
            f.warnings.append("Geschätzte Freiheitsgrade > 30 – Verteilung praktisch normal.")
    elif model == "block":
        f.params["block"] = int(min(max(block_len, 2), max(n // 4, 2)))
    elif model == "regime":
        f = _fit_regime(f, mlog)
    return f


def _fit_regime(f: Fit, mlog: pd.Series) -> Fit:
    """2-Zustands-Markov-Switching (Mittelwert & Varianz) via statsmodels; Fallback: Gauss-Mischung + empirische Übergänge."""
    r = mlog.values
    try:
        import warnings

        import statsmodels.api as sm
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mod = sm.tsa.MarkovRegression(r, k_regimes=2, trend="c", switching_variance=True)
            res = mod.fit(disp=False, maxiter=200)
        mus = np.array([res.params[f"const[{i}]"] for i in range(2)])
        sig = np.sqrt(np.array([res.params[f"sigma2[{i}]"] for i in range(2)]))
        P = np.array(res.regime_transition).squeeze()
        P = np.array([[P[0, 0], P[1, 0]], [P[0, 1], P[1, 1]]]) if P.shape == (2, 2) else None
        # statsmodels: regime_transition[i, j] = P(j->i); wir brauchen Zeilen = von-Zustand
        T = np.asarray(res.regime_transition)[:, :, 0] if np.asarray(res.regime_transition).ndim == 3 else np.asarray(res.regime_transition)
        P = T.T
        if not np.all(np.isfinite(P)) or not np.all(np.isfinite(mus)) or np.any(sig <= 0):
            raise ValueError("Schätzung nicht konvergiert")
        f.params.update(method="MarkovRegression (statsmodels)")
    except Exception as e:  # Fallback
        from sklearn.mixture import GaussianMixture
        gm = GaussianMixture(2, random_state=0, n_init=3).fit(r.reshape(-1, 1))
        lab = gm.predict(r.reshape(-1, 1))
        mus, sig = gm.means_.ravel(), np.sqrt(gm.covariances_.ravel())
        P = np.full((2, 2), 1e-3)
        for a, b in zip(lab[:-1], lab[1:]):
            P[a, b] += 1
        P = P / P.sum(axis=1, keepdims=True)
        f.params.update(method=f"Gauss-Mischung (Fallback: {type(e).__name__})")
        f.warnings.append("Markov-Regression nicht konvergiert – Fallback auf Gauss-Mischung mit empirischen Übergängen.")
    order = np.argsort(sig)  # Zustand 0 = ruhig, 1 = turbulent
    mus, sig, P = mus[order], sig[order], P[np.ix_(order, order)]
    pi = np.linalg.matrix_power(P, 200)[0]
    f.params.update(mus=mus, sigs=sig, P=P, pi=pi)
    if P[1, 1] > 0.98 or P[0, 0] > 0.995:
        f.warnings.append("Sehr persistente Zustände – Regimewechsel in der Stichprobe selten.")
    return f


def _fit_garch(f: Fit, dl: pd.Series) -> Fit:
    from arch import arch_model
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        am = arch_model(dl.values * 100, mean="Constant", vol="GARCH", p=1, q=1, dist="t")
        res = am.fit(disp="off", show_warning=False)
    p = res.params
    omega, alpha, beta, nu = float(p["omega"]), float(p["alpha[1]"]), float(p["beta[1]"]), float(p["nu"])
    persist = alpha + beta
    if persist >= 0.9995:
        f.warnings.append(f"GARCH-Persistenz α+β = {persist:.4f} ≈ 1 (nahezu integriert) – langfristige Varianz unsicher.")
        persist = min(persist, 0.9995)
    lr_var = omega / (1 - persist) if persist < 1 else float(dl.var() * 1e4)
    f.params.update(omega=omega, alpha=alpha, beta=beta, nu=float(np.clip(nu, 2.5, 60)), lr_var_d=lr_var / 1e4,
                    last_var=float(res.conditional_volatility[-1] ** 2) / 1e4, mu_d=float(dl.mean()),
                    sigma_d=float(dl.std()), persistence=alpha + beta)
    if alpha + beta >= 1:
        f.warnings.append("α+β ≥ 1: Varianzprozess nicht stationär; Langfristvarianz = Stichprobenvarianz.")
    return f


# ------------------------------------------------------------------------------------------- Simulation
@dataclass
class MCSettings:
    model: str = "gbm"
    n_sims: int = 10_000
    years: float = 10
    seed: int | None = 42
    return_mode: str = "shrink"        # shrink | hist | manual
    manual_return: float = 0.06        # arithmetisch p.a.
    basis: str = "arithmetisch"        # arithmetisch | geometrisch  (Bedeutung von manual_return)
    prior_mean: float = 0.07
    prior_sd: float = 0.03
    vol_override: float | None = None  # jährliche Volatilität (Log-Rendite) – None = aus Historie
    param_uncertainty: bool = True
    block_len: int = 6
    rf: float = 0.01
    record_every: int | None = None
    chunk: int = 20_000


@dataclass
class MCResult:
    settings: MCSettings
    fit: Fit
    months: int
    record_months: np.ndarray
    wealth_rec: np.ndarray            # (n_sims, len(record_months)) Vielfaches des Startkapitals
    final: np.ndarray
    mdd: np.ndarray
    vol_ann: np.ndarray
    sample_paths: np.ndarray          # (<=200, months+1)
    pooled: dict
    assumptions: dict
    n_sims: int

    @property
    def years(self) -> float:
        return self.months / 12


def _resolve_drift(st: MCSettings, hist_mean_arith: float, hist_vol: float, hist_years: float) -> dict:
    """Zielrendite arithmetisch p.a. und Unsicherheit der Drift."""
    info: dict = {"mode": st.return_mode}
    if st.return_mode == "hist":
        mu, sd = hist_mean_arith, 0.0
        if st.param_uncertainty:
            sd = hist_vol / np.sqrt(max(hist_years, 1))
        info.update(note="Unbereinigte historische Rendite (kann stark überhöht sein).")
    elif st.return_mode == "manual":
        mu, sd = st.manual_return, (st.prior_sd if st.param_uncertainty else 0.0)
    else:
        sh = shrunk_expected_return(hist_mean_arith, hist_vol, hist_years, st.prior_mean, st.prior_sd)
        mu, sd = sh["mean"], (sh["sd"] if st.param_uncertainty else 0.0)
        info.update(w_data=sh["w_data"], se_hist=sh["se_hist"],
                    note=f"Shrinkage: {sh['w_data']:.0%} Historie / {1-sh['w_data']:.0%} Prior ({st.prior_mean:.1%}).")
    info.update(mu_arith=mu, sd_mu=sd)
    return info


def simulate(total: pd.Series, st: MCSettings, fit: Fit | None = None) -> MCResult:
    """Führt die Simulation aus. total = Gesamtrendite-Index in der Berichtswährung (tägliche Werte)."""
    fit = fit or fit_model(st.model, total, st.block_len)
    if not fit.ok:
        raise ValueError(fit.reason)
    months = int(round(st.years * 12))
    if months < 1:
        raise ValueError("Anlagehorizont muss mindestens 1 Monat betragen")
    rng = np.random.default_rng(st.seed)
    mlog = to_monthly_log(total)
    hist_years = len(mlog) / 12
    hist_mean_arith = float(np.exp(mlog.mean() * 12 + mlog.var(ddof=1) * 12 / 2) - 1)
    hist_sigma_a = float(mlog.std(ddof=1) * np.sqrt(12))
    sigma_a = st.vol_override if st.vol_override else hist_sigma_a
    vol_scale = sigma_a / hist_sigma_a if hist_sigma_a > 0 else 1.0
    drift = _resolve_drift(st, hist_mean_arith, sigma_a, hist_years)
    # monatliche Log-Drift aus Zielrendite
    sd_log_m = drift["sd_mu"] / 12  # Unsicherheit der monatlichen Log-Drift (annualisiert σ/12)
    if st.return_mode == "manual" and st.basis == "geometrisch":
        # Mittelwert der (zentrierten) Log-Renditen = ln(1+g)/12 -> mediane Wachstumsrate = g
        mu_log_m = np.log1p(drift["mu_arith"]) / 12
        target_arith = None
    else:
        target_arith = drift["mu_arith"]
        mu_log_m = _calibrate_drift(fit, st, months, vol_scale, hist_sigma_a, target_arith)
    # Erwartungswert trotz Parameterunsicherheit erhalten (Jensen-Korrektur): E[exp(T·δ)] = 1
    if sd_log_m > 0:
        mu_log_m -= months * sd_log_m ** 2 / 2

    rec_every = st.record_every or max(1, months // 120)
    rec_months = np.unique(np.r_[0, np.arange(rec_every, months + 1, rec_every), months])
    n = st.n_sims
    wealth_rec = np.empty((n, len(rec_months)), dtype=np.float32)
    final = np.empty(n)
    mdd = np.empty(n)
    vol_ann = np.empty(n)
    keep = min(200, n)
    sample = np.empty((keep, months + 1), dtype=np.float32)
    pooled_sum = pooled_sq = pooled_n = 0.0
    down_sq = 0.0
    rf_m = (1 + st.rf) ** (1 / 12) - 1
    pos = 0
    for r_log in _return_chunks(fit, st, rng, months, mu_log_m, vol_scale, sd_log_m, hist_sigma_a):
        k = r_log.shape[0]
        cum = np.cumsum(r_log, axis=1)
        w = np.empty((k, months + 1))
        w[:, 0] = 1.0
        np.exp(cum, out=w[:, 1:])
        wealth_rec[pos:pos + k] = w[:, rec_months].astype(np.float32)
        final[pos:pos + k] = w[:, -1]
        peak = np.maximum.accumulate(w, axis=1)
        mdd[pos:pos + k] = (w / peak - 1).min(axis=1)
        simple = np.expm1(r_log)
        vol_ann[pos:pos + k] = simple.std(axis=1, ddof=1) * np.sqrt(12) if months > 1 else 0.0
        pooled_sum += simple.sum()
        pooled_sq += (simple ** 2).sum()
        pooled_n += simple.size
        ex = simple - rf_m
        down_sq += (np.minimum(ex, 0) ** 2).sum()
        if pos < keep:
            take = min(keep - pos, k)
            sample[pos:pos + take] = w[:take].astype(np.float32)
        pos += k
    mean_m = pooled_sum / pooled_n
    var_m = pooled_sq / pooled_n - mean_m ** 2
    pooled = {"mean_m": mean_m, "std_m": float(np.sqrt(max(var_m, 0))), "downside_m": float(np.sqrt(down_sq / pooled_n)), "rf_m": rf_m}
    assumptions = {
        "Modell": MODELS[st.model], "Simulationen": n, "Horizont (Jahre)": st.years, "Schritt": "Monat (21 Handelstage)",
        "Rendite-Modus": {"shrink": "Konservativ (Bayes-Shrinkage zur Prior-Annahme)", "hist": "Historisch (unbereinigt)",
                          "manual": f"Manuell ({st.basis})"}[st.return_mode],
        "Erwartete Rendite p.a. (arithmetisch)": target_arith if target_arith is not None else float("nan"),
        "Historische Rendite p.a. (arithm., Stichprobe)": hist_mean_arith,
        "Historische Beobachtungen (Monate)": len(mlog),
        "Volatilität p.a. (Annahme)": sigma_a, "Volatilität p.a. (historisch)": hist_sigma_a,
        "Parameterunsicherheit Rendite (σ p.a.)": drift["sd_mu"], "Drift-Hinweis": drift.get("note", ""),
        "Prior-Rendite": st.prior_mean if st.return_mode == "shrink" else None,
        "Risikoloser Zins p.a.": st.rf, "Zufallsstartwert": st.seed,
    }
    return MCResult(st, fit, months, rec_months, wealth_rec, final, mdd, vol_ann, sample[:keep], pooled, assumptions, n)


def _calibrate_drift(fit: Fit, st: MCSettings, months: int, vol_scale: float, hist_sigma_a: float, target_arith: float) -> float:
    """Bestimmt die monatliche Log-Drift so, dass E[Jahresvermögen] = 1 + Zielrendite (arithmetisch) gilt – modellübergreifend
    per Pilot-Simulation über 12 Monate (nullte Drift, ohne Parameterunsicherheit)."""
    pilot = MCSettings(**{**st.__dict__, "n_sims": 40_000, "chunk": 40_000})
    rng = np.random.default_rng(12345)
    gen = _return_chunks(fit, pilot, rng, 12, 0.0, vol_scale, 0.0, hist_sigma_a)
    r = next(gen)
    m = float(np.exp(r.sum(axis=1)).mean())
    return (np.log1p(target_arith) - np.log(m)) / 12


def _return_chunks(fit: Fit, st: MCSettings, rng: np.random.Generator, months: int, mu_log_m: float, vol_scale: float,
                   sd_log_m: float, hist_sigma_a: float) -> Iterator[np.ndarray]:
    """Erzeugt monatliche Log-Renditen in Blöcken (Sims × Monate)."""
    n = st.n_sims
    p = fit.params
    done = 0
    while done < n:
        k = min(st.chunk, n - done)
        offs = rng.normal(0.0, sd_log_m, size=(k, 1)) if sd_log_m > 0 else 0.0
        m = fit.model
        if m == "gbm":
            sig = p["sigma_m"] * vol_scale
            r = mu_log_m + sig * rng.standard_normal((k, months))
        elif m == "student_t":
            nu = p["df"]
            z = rng.standard_t(nu, size=(k, months)) * np.sqrt((nu - 2) / nu)  # Einheitsvarianz
            r = mu_log_m + p["sigma_m"] * vol_scale * z
        elif m == "bootstrap":
            hist = p["monthly_log"]
            dm = hist - hist.mean()
            idx = rng.integers(0, len(hist), size=(k, months))
            r = mu_log_m + vol_scale * dm[idx]
        elif m == "block":
            hist = p["monthly_log"]
            dm = hist - hist.mean()
            L = p["block"]
            nb = int(np.ceil(months / L))
            starts = rng.integers(0, len(hist) - L + 1, size=(k, nb))
            idx = (starts[:, :, None] + np.arange(L)[None, None, :]).reshape(k, nb * L)[:, :months]
            r = mu_log_m + vol_scale * dm[idx]
        elif m == "regime":
            r = _regime_returns(p, rng, k, months, mu_log_m, vol_scale)
        elif m == "garch":
            r = _garch_returns(p, rng, k, months, mu_log_m, vol_scale)
        else:
            raise ValueError(m)
        r = r + offs
        yield r
        done += k


def _regime_returns(p: dict, rng, k: int, months: int, mu_log_m: float, vol_scale: float) -> np.ndarray:
    P, mus, sigs, pi = p["P"], p["mus"], p["sigs"], p["pi"]
    stat_mean = float(pi @ mus)
    shift = mu_log_m - stat_mean   # gesamte Drift auf Zielrendite ausrichten; Abstand der Regime bleibt erhalten
    state = (rng.random(k) > pi[0]).astype(int)
    out = np.empty((k, months))
    for t in range(months):
        mu_t, sg_t = mus[state], sigs[state] * vol_scale
        out[:, t] = mu_t + shift + sg_t * rng.standard_normal(k)
        u = rng.random(k)
        state = np.where(u < P[state, 0], 0, 1)
    return out


def _garch_returns(p: dict, rng, k: int, months: int, mu_log_m: float, vol_scale: float) -> np.ndarray:
    """Tägliche GARCH(1,1)-Simulation (21 Tage/Monat), Aufsummierung zu Monats-Log-Renditen."""
    omega, alpha, beta, nu = p["omega"] / 1e4, p["alpha"], p["beta"], p["nu"]
    lr = p["lr_var_d"]
    mu_d = mu_log_m / DAYS_PER_MONTH
    scale = np.sqrt((nu - 2) / nu)
    h = np.full(k, lr)  # Start bei Langfristvarianz (konservativ & unabhängig vom letzten Marktzustand)
    out = np.zeros((k, months))
    vs = vol_scale
    for t in range(months):
        acc = np.zeros(k)
        for _ in range(DAYS_PER_MONTH):
            z = rng.standard_t(nu, size=k) * scale
            eps = np.sqrt(h) * z
            acc += eps * vs
            h = omega + alpha * eps ** 2 + beta * h
        out[:, t] = mu_d * DAYS_PER_MONTH + acc
    return out


# ------------------------------------------------------------------------------------------- Auswertung
def percentile_table(res: MCResult, months: int | None = None, amount: float = 1.0) -> pd.DataFrame:
    """Perzentile des Endvermögens für einen Zeitpunkt (Standard: Ende)."""
    col = _col(res, months)
    w = res.wealth_rec[:, col].astype(float) * amount
    return pd.DataFrame({"Perzentil": [f"{p}." for p in PCTS], "Wert": np.percentile(w, PCTS)}).set_index("Perzentil")


def _col(res: MCResult, months: int | None) -> int:
    if months is None:
        return len(res.record_months) - 1
    idx = np.where(res.record_months == months)[0]
    if len(idx) == 0:
        idx = [int(np.abs(res.record_months - months).argmin())]
    return int(idx[0])


def probabilities(res: MCResult, months: int | None = None) -> dict:
    w = res.wealth_rec[:, _col(res, months)]
    return {"Verlust": float((w < 1).mean()), "Gewinn": float((w > 1).mean()), "Verdoppelung": float((w >= 2).mean()),
            "Verdreifachung": float((w >= 3).mean()), "Vervierfachung": float((w >= 4).mean())}


def summary(res: MCResult, months: int | None = None) -> dict:
    col = _col(res, months)
    m = int(res.record_months[col])
    w = res.wealth_rec[:, col].astype(float)
    yrs = m / 12
    cagr = w ** (1 / yrs) - 1 if yrs > 0 else np.zeros_like(w)
    pl = res.pooled
    ann_ret_mean = pl["mean_m"] * 12
    ann_vol = pl["std_m"] * np.sqrt(12)
    sharpe = (ann_ret_mean - res.settings.rf) / ann_vol if ann_vol > 0 else np.nan
    dd = pl["downside_m"] * np.sqrt(12)
    sortino = (ann_ret_mean - res.settings.rf) / dd if dd > 0 else np.nan
    return {"Erwarteter Endwert (Mittel)": float(w.mean()), "Median Endwert": float(np.median(w)),
            "Erwartete Rendite gesamt": float(w.mean() - 1), "Erwartete Rendite p.a. (aus Erwartungswert)": float(w.mean() ** (1 / yrs) - 1) if yrs > 0 else 0.0,
            "CAGR (Median)": float(np.median(cagr)), "CAGR (Mittel)": float(cagr.mean()),
            "Max. Drawdown (Median)": float(np.median(res.mdd)), "Max. Drawdown (95. Pz., schlimmer)": float(np.percentile(res.mdd, 5)),
            "Volatilität p.a. (Ø Pfade)": float(res.vol_ann.mean()), "Sharpe Ratio": float(sharpe), "Sortino Ratio": float(sortino),
            "Monate": m}


def scenario_table(res: MCResult, amount: float, months: int | None = None) -> pd.DataFrame:
    col = _col(res, months)
    m = int(res.record_months[col])
    w = res.wealth_rec[:, col].astype(float)
    rows = []
    for name, pc in SCENARIOS:
        v = float(np.percentile(w, pc))
        rows.append({"Szenario": name, "Perzentil": f"{pc}.", "Endwert": v * amount, "Gewinn/Verlust": (v - 1) * amount,
                     "Rendite gesamt": v - 1, "CAGR": v ** (12 / m) - 1 if m > 0 else 0.0})
    return pd.DataFrame(rows)


def band(res: MCResult, pcts=(5, 25, 50, 75, 95)) -> pd.DataFrame:
    """Perzentilbänder über die Zeit (für Fan-Chart)."""
    q = np.percentile(res.wealth_rec.astype(float), pcts, axis=0)
    return pd.DataFrame(q.T, index=res.record_months / 12, columns=[f"P{p}" for p in pcts])
