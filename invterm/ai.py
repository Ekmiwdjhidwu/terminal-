"""KI-Research-Assistent über die offizielle Anthropic-API (nur mit eigenem Schlüssel). Ohne Schlüssel: kein KI-Text –
stattdessen datenbasierte Zusammenfassung ohne Sprachmodell. Der Assistent erhält ausschliesslich übergebene Daten."""
from __future__ import annotations

import json

from . import config, http
from .http import SourceError

SYSTEM = """Du bist ein Research-Assistent für ein Investment-Terminal. Regeln (verbindlich):
1. Verwende AUSSCHLIESSLICH die im Kontext gelieferten Daten und Dokumente. Erfinde keine Zahlen, Nachrichten, Analystenschätzungen oder Quellen.
2. Fehlt eine Information, schreibe ausdrücklich «nicht in den gelieferten Daten».
3. Gliedere jede Antwort in: **Fakten** (mit Quellenangabe in Klammern), **Interpretation** (deine Einordnung, klar als solche gekennzeichnet), **Annahmen und Unsicherheiten**, **Quellen**.
4. Nenne bei Nachrichten nur gelieferte Titel/URLs. Gib keine Kauf-/Verkaufsempfehlung und keine Kursprognose; Simulationen sind keine Vorhersagen.
5. Antworte auf Deutsch, sachlich und knapp."""

TASKS = {
    "Geschäftsbericht analysieren": "Analysiere den gelieferten Geschäftsberichts-Text: Geschäftsmodell, Segmente, Kennzahlen, Risiken, Ausblick.",
    "Nachrichten zusammenfassen": "Fasse die gelieferten Nachrichten zusammen und trenne Fakten von Einordnung.",
    "Risiken identifizieren": "Identifiziere Risiken anhand der gelieferten Kennzahlen, Dokumente und Nachrichten.",
    "Wachstumstreiber & Chancen": "Benenne Wachstumstreiber und Chancen, soweit sie aus den gelieferten Daten/Dokumenten belegbar sind.",
    "Kennzahlen erklären": "Erkläre die wichtigsten gelieferten Kennzahlen verständlich und ordne sie anhand der Historie ein.",
    "Bewertungen vergleichen": "Vergleiche die Bewertungskennzahlen (inkl. Peers, falls geliefert) und nenne Grenzen der Vergleichbarkeit.",
    "Modellergebnisse interpretieren": "Interpretiere DCF-, Monte-Carlo- und Risikoergebnisse; nenne Annahmen, die das Ergebnis am stärksten treiben.",
    "Freie Frage": "Beantworte die Frage des Nutzers ausschliesslich auf Basis des Kontexts.",
}


def available() -> bool:
    return bool(config.get_key("anthropic"))


def pdf_text(raw: bytes, max_chars: int = 80_000) -> str:
    import io
    from pypdf import PdfReader
    rd = PdfReader(io.BytesIO(raw))
    parts = []
    n = 0
    for pg in rd.pages:
        t = pg.extract_text() or ""
        parts.append(t)
        n += len(t)
        if n > max_chars:
            break
    return "\n".join(parts)[:max_chars]


def build_context(facts: dict, news: list[dict] | None, doc_text: str | None) -> str:
    ctx = ["## Daten aus dem Terminal (JSON)\n" + json.dumps(facts, ensure_ascii=False, default=str, indent=1)[:40_000]]
    if news:
        ctx.append("## Nachrichten (Yahoo Finance; nur Titel/URL/Datum geliefert)\n" + "\n".join(
            f"- {n.get('title')} ({n.get('publisher')}, {n.get('date')}) {n.get('url')}" for n in news[:15]))
    if doc_text:
        ctx.append("## Hochgeladenes Dokument (Textauszug)\n" + doc_text)
    return "\n\n".join(ctx)


def ask(task: str, question: str, context: str) -> dict:
    key = config.get_key("anthropic")
    if not key:
        raise SourceError("Kein Anthropic-API-Schlüssel hinterlegt")
    cfg = config.SETTINGS["ai"]
    user = f"Aufgabe: {TASKS.get(task, task)}\n\nFrage/Auftrag des Nutzers: {question or '(keine zusätzliche Frage)'}\n\n--- KONTEXT ---\n{context}"
    js = http.request("Anthropic API", cfg["endpoint"], method="POST", retries=1, timeout=120,
                      headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
                      json_body={"model": cfg["model"], "max_tokens": cfg["max_tokens"], "system": SYSTEM,
                                 "messages": [{"role": "user", "content": user}]})
    txt = "".join(b.get("text", "") for b in js.get("content", []) if b.get("type") == "text")
    if not txt:
        raise SourceError("Leere Antwort der API")
    return {"text": txt, "model": js.get("model"), "usage": js.get("usage")}
