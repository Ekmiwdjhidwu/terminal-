"""Headless-Gesamtanalyse eines Wertpapiers (für Export/Reports und Tests). Die UI verwendet dieselben Bausteine."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config, data, db, search, services as S
from .analytics import montecarlo as mc
from .analytics import returns as R
from .analytics import risk as RK
from .analytics import scenarios as SC
from .analytics import valuation as V
from .models import Instrument


def chf(x: float, d: int = 0, ccy: str = "CHF") -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/v"
    return f"{ccy} {x:,.{d}f}".replace(",", "'")


def pct(x, d: int = 1) -> str:
    if x is None or not np.isfinite(x):
        return "n/v"
    return f"{x * 100:.{d}f} %"


def collect(symbol: str, *, report_ccy: str | None = None, years: float = 10, n_sims: int = 10_000, model: str = "bootstrap",
            amount: float = 10_000, horizons: list[float] | None = None, amounts: list[float] | None = None,
            return_mode: str = "shrink", manual_return: float = 0.06, inflation: float | None = None, seed: int = 42) -> dict:
    report_ccy = report_ccy or config.SETTINGS["reporting_currency"]
    horizons = horizons or SC.HORIZONS
    amounts = amounts or SC.AMOUNTS
    out: dict = {"created": datetime.now(timezone.utc), "warnings": [], "sources": [], "assumptions": {}}
    inst = search.describe(symbol)
    out["inst"] = inst
    info = S.instrument_info(symbol)
    out["info"] = info
    ser_local = data.get_series(symbol, None)
    p = ser_local.prices
    out["prices"] = p
    out["quality"] = p.quality
    out["sources"].append({"Quelle": "Yahoo Finance (Chart-API)", "Inhalt": f"Kurse, Dividenden, Splits {symbol}",
                           "Abruf (UTC)": p.fetched_at, "Cache": p.from_cache, "Veraltet": p.stale})
    for n in ser_local.notes:
        out["warnings"].append(n)
    out["warnings"].extend(p.quality.get("issues", []))
    try:
        ser_rep = data.get_series(symbol, report_ccy) if inst.currency != report_ccy else ser_local
    except Exception as e:
        ser_rep = None
        out["warnings"].append(f"Umrechnung in {report_ccy} nicht möglich: {e}")
    out["ser_local"], out["ser_rep"], out["report_ccy"] = ser_local, ser_rep, report_ccy
    if ser_rep is not None:
        out["warnings"].extend([n for n in ser_rep.notes if n not in out["warnings"]])
        if ser_rep.fx_info:
            out["sources"].append({"Quelle": "Yahoo Finance (FX)", "Inhalt": f"{inst.currency}→{report_ccy} täglich ({ser_rep.fx_info.get('route')})",
                                   "Abruf (UTC)": ser_rep.fx_info.get("fetched_at"), "Cache": None, "Veraltet": ser_rep.fx_info.get("stale")})
            cx = ser_rep.fx_info.get("cross", {})
            if cx and "Abweichung %" in cx:
                out["sources"].append({"Quelle": "EZB (Frankfurter)", "Inhalt": f"FX-Abgleich: Abweichung {cx['Abweichung %']:.2f} % ({cx.get('Bewertung')})",
                                       "Abruf (UTC)": None, "Cache": None, "Veraltet": False})
    base = ser_rep if ser_rep is not None else ser_local
    out["base"] = base
    rf = S.rf_rate(base.currency)
    out["rf"] = rf
    out["assumptions"]["Risikoloser Zins"] = f"{rf['rate']:.2%} ({rf['source']}{', ' + rf['date'] if rf['date'] else ''})"
    out["hist_local"] = R.summarize(ser_local.total, ser_local.price, rf["rate"])
    out["hist_rep"] = R.summarize(base.total, base.price, rf["rate"])
    # ------------------------------------------------------------ Fundamentaldaten / Bewertung
    out["fund"] = None
    out["dcf"] = None
    if inst.type in ("EQUITY",):
        fb = S.fundamentals_bundle(symbol, inst.currency, p.df["Close"])
        out["fund"] = fb
        out["sources"].extend({"Quelle": s.split(" (")[0], "Inhalt": s, "Abruf (UTC)": None, "Cache": None, "Veraltet": None} for s in fb.sources)
        out["warnings"].extend(fb.notes)
        try:
            frf = S.rf_rate(fb.financial_ccy or inst.currency)["rate"]
            price = float(p.df["Close"].iloc[-1])
            inp, meta = S.default_dcf(fb, price, frf)
            res = V.dcf(inp)
            conv = 1.0
            if fb.financial_ccy and fb.financial_ccy != inst.currency:
                try:
                    from . import fx
                    s_, _ = fx.fx_series(fb.financial_ccy, inst.currency)
                    conv = float(s_.iloc[-1])
                    out["warnings"].append(f"DCF in {fb.financial_ccy} gerechnet, Wert je Aktie mit aktuellem Kurs {conv:.4f} in {inst.currency} umgerechnet.")
                except Exception as e:
                    conv = float("nan")
                    out["warnings"].append(f"Berichtswährung ≠ Handelswährung, Umrechnung fehlgeschlagen: {e}")
            out["dcf"] = {"inputs": inp, "meta": meta, "result": res, "per_share_trading": res["per_share"] * conv, "price": price,
                          "tornado": V.tornado(inp), "reverse": V.reverse_dcf(price / conv if conv and np.isfinite(conv) else price, inp)}
        except Exception as e:
            out["warnings"].append(f"DCF nicht berechenbar: {e}")
    elif inst.is_fund:
        from .analytics import etf as E
        try:
            funds, fm = __import__("invterm.sources.yahoo", fromlist=["x"]).funds_data(symbol)
            out["funds"] = funds
            out["sources"].append({"Quelle": "Yahoo Finance (Fondsdaten)", "Inhalt": "Holdings, Sektoren, Vermögensaufteilung",
                                   "Abruf (UTC)": fm["fetched_at"], "Cache": fm["from_cache"], "Veraltet": fm["stale"]})
        except Exception as e:
            out["funds"] = None
            out["warnings"].append(f"ETF-Holdings nicht verfügbar: {e} – CSV-/Factsheet-Import im ETF-Bereich möglich.")
        out["etf_meta"] = E.build_metadata(info, out.get("funds"), inst, db.load_user_meta(symbol, "etf_meta"))
    # ------------------------------------------------------------ Monte-Carlo
    infl = inflation if inflation is not None else S.inflation_default(report_ccy)[0]
    out["inflation"] = infl
    prior = S.prior_for(inst, info)
    st = mc.MCSettings(model=model, n_sims=n_sims, years=years, seed=seed, return_mode=return_mode, manual_return=manual_return,
                       prior_mean=prior, prior_sd=config.SETTINGS["prior_sd"], rf=rf["rate"])
    out["mc_settings"] = st
    out["mc"], out["mc_error"] = None, None
    fit = mc.fit_model(model, base.total, st.block_len)
    if not fit.ok:
        out["mc_error"] = fit.reason
        out["warnings"].append(fit.reason)
        # Rückfall auf GBM, wenn möglich – offen gekennzeichnet
        fit2 = mc.fit_model("gbm", base.total)
        if fit2.ok:
            st = mc.MCSettings(**{**st.__dict__, "model": "gbm"})
            out["mc_settings"] = st
            out["warnings"].append("Es wird ersatzweise das GBM-Modell verwendet.")
            fit = fit2
    if fit.ok:
        res = mc.simulate(base.total, st, fit)
        out["mc"] = res
        out["mc_summary"] = mc.summary(res)
        out["mc_pct"] = mc.percentile_table(res, amount=amount)
        out["mc_scen"] = mc.scenario_table(res, amount)
        out["mc_prob"] = mc.probabilities(res)
        out["lump"] = SC.lump_sum_matrix(res, amounts, [h for h in horizons if h <= years], infl)
        out["warnings"].extend(fit.warnings)
    else:
        out["warnings"].append("Monte-Carlo-Simulation nicht möglich: zu wenig Historie.")
    out["amount"], out["years"] = amount, years
    # ------------------------------------------------------------ Risiko
    tot = base.total
    r = R.daily_returns(tot)
    out["ratios"] = RK.ratios(tot, rf["rate"])
    out["var"] = RK.var_table(r)
    bticker, bname = S.bench_for(inst)
    out["bench"] = (bticker, bname)
    beta = None
    bench_series = None
    try:
        bser = data.get_series(bticker, base.currency)
        bench_series = bser.total
        out["sources"].append({"Quelle": "Yahoo Finance (Benchmark)", "Inhalt": f"{bname} ({bticker})", "Abruf (UTC)": bser.prices.fetched_at,
                               "Cache": bser.prices.from_cache, "Veraltet": bser.prices.stale})
        out["beta"] = RK.beta_stats(tot, bench_series, "W")
        if out["beta"].get("ok"):
            beta = out["beta"]["beta"]
    except Exception as e:
        out["beta"] = {"ok": False, "reason": str(e)}
        out["warnings"].append(f"Benchmark {bticker} nicht verfügbar: {e}")
    # Krisen in Handelswährung (längere Historie als CHF-Reihe, da FX-Daten erst ab 2003 vorliegen)
    try:
        bench_local = data.get_series(bticker, None).total
    except Exception:
        bench_local = None
    out["crises"] = RK.crisis_table(ser_local.total, bench_local, beta)
    fx_exp = 0.0 if inst.currency == report_ccy else 1.0
    out["hypo"] = RK.hypothetical_table(beta, amount, fx_exp)
    out["dd_episodes"] = RK.drawdown_episodes(tot)
    out["conclusion"] = conclusion(out)
    return out


def conclusion(d: dict) -> list[str]:
    """Faktenbasierte Zusammenfassung. Keine Handlungsempfehlung."""
    inst: Instrument = d["inst"]
    h = d["hist_rep"]
    ccy = d["report_ccy"] if d["base"].currency == d["report_ccy"] else d["base"].currency
    L = []
    L.append(f"{inst.name} ({inst.symbol}, {inst.exchange}, Handelswährung {inst.currency}): Historie {h['start']:%d.%m.%Y}–{h['end']:%d.%m.%Y} "
             f"({h['jahre']:.1f} Jahre), Datenstatus «{d['quality']['status']}».")
    L.append(f"Historische Gesamtrendite in {ccy}: CAGR {pct(h['cagr_gesamt'])}, Volatilität {pct(h['vol'])}, maximaler Drawdown {pct(h['mdd']['mdd'])} "
             f"(Tief {h['mdd']['trough']:%d.%m.%Y}).")
    if d.get("mc") is not None:
        s, st = d["mc_summary"], d["mc_settings"]
        sc = d["mc_scen"].set_index("Szenario")
        pr = d["mc_prob"]
        L.append(f"Simulation ({mc.MODELS[st.model]}, {st.n_sims:,} Läufe, {st.years:g} Jahre, Annahme: {d['mc'].assumptions['Rendite-Modus']}; "
                 f"erwartete Rendite {pct(d['mc'].assumptions['Erwartete Rendite p.a. (arithmetisch)'])} p.a.): {chf(d['amount'], 0, ccy)} → Median "
                 f"{chf(sc.loc['Basis', 'Endwert'], 0, ccy)}, pessimistisch (10. Pz.) {chf(sc.loc['Pessimistisch', 'Endwert'], 0, ccy)}, "
                 f"optimistisch (90. Pz.) {chf(sc.loc['Optimistisch', 'Endwert'], 0, ccy)}; Verlustwahrscheinlichkeit {pct(pr['Verlust'])}.")
    if d.get("dcf"):
        x = d["dcf"]
        L.append(f"DCF (Startannahmen aus Daten, siehe Bewertungsabschnitt): Wert je Aktie {chf(x['per_share_trading'], 2, d['inst'].currency)} "
                 f"gegenüber Kurs {chf(x['price'], 2, d['inst'].currency)}; Terminal Value macht {pct(x['result']['tv_share'], 0)} des Unternehmenswerts aus – "
                 f"das Ergebnis reagiert stark auf WACC und Wachstumsannahmen.")
    if d["beta"].get("ok"):
        L.append(f"Beta gegenüber {d['bench'][1]}: {d['beta']['beta']:.2f} (R² {d['beta']['r2']:.2f}, {d['beta']['n']} wöchentliche Beobachtungen).")
    L.append("Dies ist eine datenbasierte Analyse und mathematische Simulation, keine Prognose und keine Anlageberatung. "
             "Historische Renditen sind kein Indikator für künftige Ergebnisse.")
    return L
