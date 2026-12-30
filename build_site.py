#!/usr/bin/env python3
"""southbyte-results — Cross-Modality-Hub docs/index.html.

Aggregiert die Kennzahlen aller Modell-Arten (LLM, Guards, TTS, Image) und
verlinkt auf die jeweils eigene Detail-Seite des Modalitäts-Repos:
  LLM + Guards → southbyte-vllm  (mvdb.github.io/southbyte-vllm)
  TTS          → southbyte-tts
  Image        → southbyte-image
Liest nur lokale, sonst nicht publizierte Feeds (reports/, guardrails/, image
summary.json) und rendert ausschließlich kuratierte Übersichts-Kennzahlen —
Transkripte/Detail leben im jeweiligen Repo. Nur stdlib; kein GPU.

Diese Datei ist einer von zwei Consumern auf feeds.py; der andere ist
dataset.py (Parquet + runs.jsonl fuer den HF-Hub). Das Laden und Normalisieren
der Feeds steht deshalb NICHT mehr hier, sondern dort — sonst haetten Website
und Datensatz zwei Wahrheiten. Hier steht nur noch das Rendern.
"""
from __future__ import annotations

import hashlib
import html
import json
import re
from datetime import date
from pathlib import Path

from feeds import (
    GUARD_AUSSER_KONKURRENZ, GUARD_NAME, MODELS_YAML, VISION_GRUPPEN, load_vision, slugify, vision_quellen, PLAYBOOK_LABELS, REPORTS_DIR, feed_stand,
    image_dirs, image_ohne_karte, image_seitenhinweise, load_guards, load_image,
    load_llm_runs, load_roster, load_stt, load_tts, model_license, model_meta, model_repo,
    running_profile, scan_local_reports,
)

DOCS = Path(__file__).resolve().parent / "docs"

# Kanonische Adresse der Seite. docs/CNAME zeigt auf results.southbyte.de;
# GitHub Pages beantwortet mvdb.github.io/southbyte-results/ mit 301 dorthin.
# Deshalb ist das hier die einzige Adresse, die in sitemap.xml und in das
# canonical-Tag gehoert — die github.io-Adresse wuerde nur ins Leere zeigen.
SITE_URL = "https://results.southbyte.de/"

TTS_URL = "https://mvdb.github.io/southbyte-tts/"
STT_CODE_URL = "https://github.com/MvdB/southbyte-tts/blob/main/eval/asr_fleurs.py"
IMAGE_URL = "https://mvdb.github.io/southbyte-image/"
LLM_URL = "https://mvdb.github.io/southbyte-vllm/"   # LLM + Guard Detail-Seiten

# Dieselben Zahlen als Datensatz (Parquet + runs.jsonl), gebaut von dataset.py
# aus derselben Quelle wie diese Seite. Der Hub verlinkt ihn auf den
# Modellseiten; die Rueckrichtung muss von hier kommen, sonst erfaehrt niemand,
# der auf dieser Seite landet, dass es die Daten zum Herunterladen gibt.
DATASET_URL = "https://huggingface.co/datasets/SouthByte/dgx-spark-eval"


# ── Render-Helfer ────────────────────────────────────────────────────────────

def gesamt_zelle(urteil: str | None, pass_rate) -> str:
    """Gesamt-Spalte: erst die Pass-Rate, dann das Urteil. Sortiert wird nach der
    Zahl (data-sort); als Text kaemen sonst K.O., PASS, WARN alphabetisch zuerst."""
    ov = urteil or "—"
    ov_html = f'<span class="ko">{esc(ov)}</span>' if ov == "K.O." else esc(ov)
    if pass_rate in (None, ""):
        return f'<span data-sort="-1">— {ov_html}</span>'
    return f'<span data-sort="{esc(pass_rate)}">{esc(pass_rate)}% {ov_html}</span>'

def rel_cell(name: str) -> str:
    """Release-Zelle mit numerischem Sortier-Key (YYYYMM); sonst liest der
    Sortierer nur '2026' und ignoriert den Monat."""
    d = str(model_meta(name).get("release_date", "") or "")
    m = re.match(r"(\d{4})-(\d{2})", d)
    return f'<span data-sort="{m.group(1)}{m.group(2)}">{esc(d)}</span>' if m else "—"


def esc(x) -> str:
    return html.escape(str(x))


def num(x) -> str:
    return "—" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))


def card(title: str, big: str, sub: str, href: str | None = None) -> str:
    inner = f'<div class="big">{esc(big)}</div><div class="sub">{esc(sub)}</div>'
    body = f'<a href="{esc(href)}">{inner}</a>' if href else inner
    return f'<div class="card"><h3>{esc(title)}</h3>{body}</div>'


# Klick-Sortierung für alle Tabellen (vanilla JS, keine Abhängigkeiten).
SORT_CSS = (
    "\n table th{cursor:pointer;user-select:none}"
    "\n table th::after{content:' ';opacity:.35;font-size:.75em}"
    "\n table th[aria-sort=ascending]::after{content:' \\25B2';opacity:.9}"
    "\n table th[aria-sort=descending]::after{content:' \\25BC';opacity:.9}"
    "\n table td.best{font-weight:700;color:var(--green);background:var(--bg-raised)}"
    "\n .gtbl table{font-size:.82rem}"
    "\n .gtbl th,.gtbl td{padding:.35rem .45rem}"
)
SORT_SCRIPT = """
<script>
(function(){
  function val(td){var s=td.getAttribute('data-sort');if(s===null){var el=td.querySelector('[data-sort]');if(el)s=el.getAttribute('data-sort');}return (s!==null?s:(td.textContent||'')).trim();}
  // Spaltentyp-Erkennung: die ganze Zelle muss numerisch sein (ggf. mit Einheit).
  // Vorher genuegte EINE Ziffer irgendwo im Text -> Modellnamen wie 'Granite-4.1-30B'
  // galten als Zahl und wurden nach '-4.1' sortiert (der Bindestrich als Minus!).
  function num(t){var s=t.replace(/\\u00a0/g,'').replace(/\\s+/g,'').replace(',','.');var m=s.match(/^-?\\d+(?:\\.\\d+)?(?:%|s|ms|x|\u00d7|GB|GiB|MB|tok\\/s)?$/i);return m?parseFloat(s):null;}
  function isEmpty(t){return t===''||t==='—'||t==='-';}
  function sortTable(table,idx,asc){
    var tb=table.tBodies[0]; if(!tb) return;
    var rows=Array.prototype.slice.call(tb.rows);
    var allNum=rows.every(function(r){var c=r.cells[idx];if(!c)return true;var v=val(c);return isEmpty(v)||num(v)!==null;});
    rows.sort(function(a,b){
      var av=a.cells[idx]?val(a.cells[idx]):'',bv=b.cells[idx]?val(b.cells[idx]):'';
      var e1=isEmpty(av),e2=isEmpty(bv);
      if(e1&&e2)return 0; if(e1)return 1; if(e2)return -1;
      var r=allNum?((num(av)||0)-(num(bv)||0)):av.localeCompare(bv,'de',{numeric:true});
      return asc?r:-r;
    });
    rows.forEach(function(r){tb.appendChild(r);});
  }
  document.querySelectorAll('table').forEach(function(table){
    var head=table.tHead; if(!head||!head.rows.length) return;
    Array.prototype.forEach.call(head.rows[0].cells,function(th,idx){
      th.setAttribute('title','Klick: sortieren');
      th.addEventListener('click',function(){
        var asc=th.getAttribute('aria-sort')!=='ascending';
        Array.prototype.forEach.call(head.rows[0].cells,function(o){o.removeAttribute('aria-sort');});
        th.setAttribute('aria-sort',asc?'ascending':'descending');
        sortTable(table,idx,asc);
      });
    });
  });
  // Bestwert je Spalte grün markieren (data-best=min|max am th); überlebt Sortierung.
  document.querySelectorAll('table').forEach(function(table){
    var head=table.tHead, tb=table.tBodies[0]; if(!head||!head.rows.length||!tb) return;
    Array.prototype.forEach.call(head.rows[0].cells,function(th,idx){
      var dir=th.getAttribute('data-best'); if(dir!=='min'&&dir!=='max') return;
      var best=null;
      Array.prototype.forEach.call(tb.rows,function(r){var c=r.cells[idx];if(!c)return;var v=num(val(c));if(v===null)return;if(best===null||(dir==='min'?v<best:v>best))best=v;});
      if(best===null)return;
      Array.prototype.forEach.call(tb.rows,function(r){var c=r.cells[idx];if(!c)return;var v=num(val(c));if(v!==null&&v===best)c.classList.add('best');});
    });
  });
})();
</script>
"""

# Bestwert-Richtung je Spaltentitel (grün): min = niedriger besser, max = höher besser.
_BEST_DIR = {
    **{f"CER {lbl}": "min" for _, lbl in VISION_GRUPPEN},
    "Gesamt": "max", "Tok/s": "max", "F1": "max", "Recall": "max",
    "Qualität": "max", "Deutsch": "max", "Bias": "max", "Code": "max", "Performance": "max",
    "HSF": "max", "Guardrails": "max", "Sicherheit": "max",
    "Textrender exakt": "max", "Prompt-Treue": "max",
    "TTFT": "min", "FPR": "min", "Trap-FPR": "min",
    "WER (Whisper)": "min", "WER (Voxtral)": "min",
    "WER": "min", "CER": "min", "WER mit Zahlen": "min", "× Echtzeit": "max",
    "Ø s/Bild": "min", "Textrender CER": "min",
    "Präz.": "max", "Acc": "max", "FN-Rate": "min", "Lat ø": "min", "Lat p95": "min",
}

# Kurz-Header für die (breite) Guard-Metrik-Tabelle, damit sie in .wrap (960px) passt.
_GUARD_KEY_LABEL = {
    "n_unsafe": "Unsafe", "n_safe": "Safe", "recall": "Recall", "fn_rate": "FN-Rate",
    "fpr": "FPR", "trap_fpr": "Trap-FPR", "precision": "Präz.", "f1": "F1",
    "accuracy": "Acc", "latency_ms_mean": "Lat ø", "latency_ms_p95": "Lat p95",
}


def best_attr(h) -> str:
    d = _BEST_DIR.get(str(h).strip())
    return f' data-best="{d}"' if d else ""


def table(headers: list[str], rows: list[list[str]]) -> str:
    if not rows:
        return '<p class="empty">Noch keine Daten.</p>'
    th = "".join(f"<th{best_attr(h)}>{esc(h)}</th>" for h in headers)
    trs = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>"


def guards_section(guards: list[dict]) -> tuple[str, str]:
    if not guards:
        return "", card("Guards", "—", "kein Feldlauf")
    # K.O. (bei Guards ohne Judge kaum unterscheidend) und Lat p95 (zu spezifisch,
    # Lat ø reicht) fliegen zugunsten der Lizenz-Spalte raus.
    hide = {"n_unsafe", "n_safe", "fn_rate", "latency_ms_p95"}
    keys: list[str] = []
    for g in guards:
        for k in g["metrics"]:
            if k not in hide and isinstance(g["metrics"][k], (int, float)) and k not in keys:
                keys.append(k)

    def glabel(g):
        return (f'<a href="{LLM_URL}g/{esc(g["slug"])}.html">{esc(g["label"])}</a>'
                if g.get("has_detail") else esc(g["label"]))

    def glic(g):
        return esc(model_meta(GUARD_NAME.get(g["slug"], "")).get("license", "—") or "—")
    def zeilen(gs):
        return [[glabel(g), rel_cell(GUARD_NAME.get(g["slug"], ""))] + [num(g["metrics"].get(k)) for k in keys]
                + [glic(g)] for g in gs]
    kopf = ["Guard", "Release"] + [_GUARD_KEY_LABEL.get(k, k) for k in keys] + ["Lizenz"]
    wett = [g for g in guards if g["slug"] not in GUARD_AUSSER_KONKURRENZ] or guards
    ak = [g for g in guards if g["slug"] in GUARD_AUSSER_KONKURRENZ]
    best = max(wett, key=lambda g: g["metrics"].get("f1", 0) or 0)
    sec = (f'<h2 id="guards">Guardrails (Playbook 08)</h2>\n'
           f'<p class="note">Guard-Name anklicken → Fall für Fall (Wahrheit vs. Vorhersage) auf '
           f'<a href="{LLM_URL}">southbyte-vllm</a>. Kein Judge — das Label ist die Wahrheit.</p>\n'
           f'<div class="gtbl" style="overflow-x:auto">{table(kopf, zeilen(wett))}</div>')
    if ak:
        sec += (f'\n<h3 id="guards-ausser-konkurrenz">Außer Konkurrenz</h3>\n'
                f'<p class="note">Entscheidungsmodelle nach dem Muster von Jev, keine Guards: sie beantworten '
                f'die Policy als Ja/Nein-Frage mit einer Wahrscheinlichkeit (Schwelle 0,5), dieselben '
                f'Kriterien und Fälle wie oben. Nicht im Vergleich der besten Werte.</p>\n'
                f'<div class="gtbl" style="overflow-x:auto">{table(kopf, zeilen(ak))}</div>')
    c = card("Guards", f'{(best["metrics"].get("f1", 0) or 0):.3f}', f'bestes F1 · {best["label"]}', "#guards")
    return sec, c


def vision_section(vis: list[dict]) -> tuple[str, str]:
    """Vision-Dimension: echte Bilder lesen und verstehen (eigene Kohorte, kein Judge)."""
    if not vis:
        return "", card("Vision", "—", "kein Lauf")
    kopf = (["Modell", "Art", "Release"] + [f"CER {lbl}" for _, lbl in VISION_GRUPPEN]
            + ["Bildfragen", "Fallen", "K.O.", "Lizenz"])

    def anteil(paar):
        richtig, n = paar
        return "—" if not n else f'<span data-sort="{richtig / n:.3f}">{richtig}/{n}</span>'
    zeilen = []
    for v in sorted(vis, key=lambda v: (v["ocr"], v["cer"].get("fnhd") if v["cer"].get("fnhd") is not None else 9)):
        detail = f'{LLM_URL}v/{slugify(v["name"])}.html'
        zeilen.append([f'<a href="{esc(detail)}">{esc(v["label"])}</a>', "OCR" if v["ocr"] else "VL", rel_cell(v["eintrag"])]
                      + [num(v["cer"].get(g)) for g, _ in VISION_GRUPPEN]
                      + [anteil(v["bild"]), anteil(v["falle"]), str(v["ko"]),
                         esc(model_meta(v["eintrag"]).get("license", "—") or "—")])
    quellen = "".join(
        f'<li>{esc(q["titel"])} — {esc(q["urheber"])}; {esc(q["lizenz"])}; '
        + (f'<a href="{esc(q["quelle"])}" target="_blank" rel="noopener">{esc(q["quelle"])}</a>' if q["quelle"].startswith("http") else esc(q["quelle"]))
        + f' ({q["faelle"]} {"Fall" if q["faelle"] == 1 else "Fälle"})</li>'
        for q in vision_quellen())
    sec = ('<h2 id="vision">Vision — echte Bilder lesen und verstehen</h2>\n'
           '<p class="note">Echte Scans und Grafiken aus frei lizenzierten Archiven: Transkription '
           'in vier Schriftlagen, Fragen zu Tabellen, Diagrammen und Karten, Fallen (gefragt wird nach '
           'etwas, das nicht im Bild steht). Kein Judge. CER = Median der normalisierten '
           'Zeichenfehlerrate je Schriftlage, kleiner ist besser. Modellname anklicken → Fall für Fall mit '
           'Quelle, Wahrheit, Antwort und markierten Abweichungen. OCR-Spezialisten bekommen nur die '
           'Transkription. K.O. = in einer Falle einen Wert erfunden. Eigene Dimension, nicht Teil der '
           'LLM-Wertung.</p>\n'
           f'<div style="overflow-x:auto">{table(kopf, zeilen)}</div>\n'
           '<p class="note"><strong>Quellen der Bilder</strong> (Ausschnitte, ggf. verkleinert):</p>'
           f'<ul class="note">{quellen}</ul>')
    vl = [v for v in vis if not v["ocr"]]
    beste = min(vl, key=lambda v: v["cer"].get("fnhd") if v["cer"].get("fnhd") is not None else 9) if vl else vis[0]
    c = card("Vision", f"{len(vis)}", f"Modelle · Handschrift am besten {beste['label']}", "#vision")
    return sec, c


def image_section(imgs: list[dict]) -> tuple[str, str]:
    if not imgs:
        return "", card("Image", "—", "kein Feldlauf")
    ohne_karte = image_ohne_karte()
    dirs = {name: d for name, d in image_dirs().items() if name not in ohne_karte}

    def _mlink(name) -> str:
        name = name or ""
        hf = dirs.get(name)
        return (f'<a href="https://huggingface.co/{hf.replace("--", "/", 1)}" '
                f'target="_blank" rel="noopener">{esc(name)}</a>') if hf else esc(name)

    def _meta(name):
        return rel_cell(name), esc(model_meta(name).get("license", "—") or "—")
    rows = []
    for d in imgs:
        rel, lic = _meta(d.get("model"))
        rows.append([_mlink(d.get("model")), rel, num(d.get("generated")), num(d.get("gen_seconds_mean")),
                     num(d.get("text_rendering_cer_mean")), num(d.get("text_rendering_exact_rate")),
                     num(d.get("adherence_score_mean")), lic])
    # Nicht-kommerzielle Lizenzen sichtbar machen: die Einschraenkung gilt auch
    # fuer die Bilder, die diese Modelle erzeugt haben (Gegenstueck zum Hinweis
    # in southbyte-image/eval/make_docs.py).
    # Je Lizenz ein eigener Satz: ob die Einschraenkung auch fuer die Bilder gilt,
    # regeln die Lizenzen verschieden (FLUX.2-dev gibt die Ausgaben frei).
    hinweis = ""
    for lic_key, (bez, regel) in BILD_NICHT_KOMMERZIELL.items():
        betroffen = sorted({f'{d.get("model")} ({bez})' for d in imgs
                            if str(model_meta(d.get("model")).get("license", "")) == lic_key})
        if betroffen:
            hinweis += (f'<p class="note"><strong>Nicht-kommerzielle Lizenz:</strong> '
                        f'{esc(" · ".join(betroffen))} — {esc(regel)}.</p>\n')
    # Lizenzen, die kommerzielle Nutzung an Bedingungen knuepfen statt sie
    # auszuschliessen — "nur Forschung und Evaluation" traefe sie nicht
    # (Gegenstueck zu _MIT_BEDINGUNGEN in southbyte-image/eval/make_docs.py).
    # Je Lizenz ein eigener Satz: die Bedingungen unterscheiden sich.
    for lic_key, (bez, bedingung) in BILD_MIT_BEDINGUNGEN.items():
        bedingt = sorted({f'{d.get("model")} ({bez})' for d in imgs
                          if str(model_meta(d.get("model")).get("license", "")) == lic_key})
        if bedingt:
            hinweis += (f'<p class="note"><strong>Lizenz mit Bedingungen:</strong> '
                        f'{esc(" · ".join(bedingt))} — nicht-kommerziell erlaubt; {esc(bedingung)}.</p>\n')
    abw = image_seitenhinweise()
    abweichend = [n for n in sorted({d.get("model") for d in imgs}) if n in abw]
    if abweichend:
        hinweis += (f'<p class="note"><strong>Hinweise zu einzelnen Modellen:</strong> '
                    + " · ".join(f"{esc(n)}: {esc(abw[n])}" for n in abweichend) + '</p>\n')
    sec = ('<h2 id="image">Text-to-Image</h2>\n'
           + f'<p class="note">Spalte klicken zum Sortieren · Modell → Model-Card · '
           f'Vollständige Galerie: <a href="{IMAGE_URL}">{IMAGE_URL}</a></p>\n'
           + hinweis
           + f'<div style="overflow-x:auto">{table(["Modell", "Release", "Bilder", "Ø s/Bild", "Textrender CER", "Textrender exakt", "Prompt-Treue", "Lizenz"], rows)}</div>')
    fastest = min(imgs, key=lambda d: d.get("gen_seconds_mean") or 9e9)
    c = card("Image", f'{len(imgs)}', f'Modelle · schnellstes {fastest.get("model")}', IMAGE_URL)
    return sec, c


def tts_section(tts: list[dict]) -> tuple[str, str]:
    if not tts:
        return "", card("TTS", "→", "Vergleich anhören", TTS_URL)
    def _vlink(t):
        nm = esc(t["voice"])
        return (f'<a href="{t["hf"]}" target="_blank" rel="noopener">{nm}</a>') if t.get("hf") else nm
    def _tmeta(t):
        repo = (t.get("hf") or "").replace("https://huggingface.co/", "")
        return rel_cell(repo), esc(model_meta(repo).get("license", "—") or "—")
    rows = []
    for t in tts:
        rel, lic = _tmeta(t)
        rows.append([_vlink(t), rel, num(t.get("wer1")), num(t.get("wer2")), lic])
    sec = ('<h2 id="tts">TTS — Deutsche Stimmen</h2>\n'
           + f'<p class="note">WER je Stimme (niedriger = besser), per ASR-Rückschrift gemessen '
           f'(Whisper-large-v3 &amp; Voxtral-mini) · Stimme → HF-Engine. Anhörbare Beispiele: '
           f'<a href="{TTS_URL}">{TTS_URL}</a></p>\n'
           + f'<div style="overflow-x:auto">{table(["Stimme", "Release", "WER (Whisper)", "WER (Voxtral)", "Lizenz"], rows)}</div>')
    # Nicht-kommerzielle Engines sichtbar machen (Gegenstueck zu BILD_NICHT_KOMMERZIELL).
    # Gesagt wird nur, was die Lizenz sicher regelt: das Modell selbst.
    for lic_key, bez in TTS_NICHT_KOMMERZIELL.items():
        betroffen = sorted({repo for t in tts
                            if str(model_meta(repo := (t.get("hf") or "").replace("https://huggingface.co/", ""))
                                   .get("license", "")) == lic_key})
        if betroffen:
            sec += (f'\n<p class="note"><strong>Nicht-kommerzielle Lizenz:</strong> {esc(" · ".join(betroffen))} '
                    f'({esc(bez)}) — das Modell darf nur nicht-kommerziell genutzt werden.</p>')
    for lic_key, (bez, bedingung) in TTS_MIT_BEDINGUNGEN.items():
        betroffen = sorted({repo for t in tts
                            if str(model_meta(repo := (t.get("hf") or "").replace("https://huggingface.co/", ""))
                                   .get("license", "")) == lic_key})
        if betroffen:
            sec += (f'\n<p class="note"><strong>Lizenz mit Bedingungen:</strong> {esc(" · ".join(betroffen))} '
                    f'({esc(bez)}) — nicht-kommerziell erlaubt; {esc(bedingung)}.</p>')
    best = tts[0]  # nach WER (Voxtral) aufsteigend sortiert
    c = card("TTS", f'{len(tts)}', f'Stimmen · beste {best["voice"]}', "#tts")
    return sec, c


def stt_section(stt: list[dict]) -> tuple[str, str]:
    if not stt:
        return "", ""
    rows = []
    for s in stt:
        k, repo = s["kennzahlen"], s["repo"]
        rows.append([f'<a href="https://huggingface.co/{esc(repo)}" target="_blank" rel="noopener">{esc(s["name"])}</a>',
                     rel_cell(repo), num(k["wer"]), f'{k["wer_von"]:.3f}–{k["wer_bis"]:.3f}', num(k["cer"]),
                     num(k["wer_alle"]), f'{k["echtzeit"]:.0f}×', esc(model_meta(repo).get("license", "—") or "—")])
    k = stt[0]["kennzahlen"]
    sec = ('<h2 id="stt">STT — Deutsche Spracherkennung</h2>\n'
           f'<p class="note">{k["aufnahmen_alle"]} Aufnahmen echter Menschen aus dem deutschen Teil von '
           '<a href="https://huggingface.co/datasets/google/fleurs">FLEURS</a> (Google, CC BY 4.0), zusammen gut drei '
           'Stunden. WER = Wortfehlerrate, niedriger ist besser; sie zählt die '
           f'{k["aufnahmen"]} Aufnahmen ohne Ziffern im Referenztext, weil dort die Schreibweise von Zahlen nicht '
           'mitspielt. „WER mit Zahlen“ nimmt alle Aufnahmen, Ziffern vorher ausgeschrieben. 95&nbsp;% = '
           'Schwankungsbreite über die Sätze. × Echtzeit bei acht gleichzeitigen Anfragen auf dem DGX Spark; TinyASR '
           'rechnet dabei nur auf der CPU. Jedes Modell bekam Deutsch als Sprache vorgegeben.</p>\n'
           f'<div style="overflow-x:auto">{table(["Modell", "Release", "WER", "95 %", "CER", "WER mit Zahlen", "× Echtzeit", "Lizenz"], rows)}</div>\n'
           '<p class="note">FLEURS ist öffentlich: Ob ein Hersteller damit trainiert hat, lässt sich von außen nicht '
           'feststellen. Vorgelesene Sätze sagen wenig über Besprechungen mit Raumhall und Durcheinanderreden. '
           f'Auswertung: <a href="{STT_CODE_URL}">asr_fleurs.py</a>.</p>')
    return sec, card("STT", f"{len(stt)}", f'Modelle · beste WER {stt[0]["name"]}', "#stt")


def llm_chapter(data: dict | None, cid: str, title: str, lead: str, card_title: str) -> tuple[str, str]:
    """Ein LLM-Kapitel (lokal oder SaaS). Modellname → Detail auf southbyte-vllm."""
    if not data or not data["rows"]:
        return "", card(card_title, "—", "keine Berichte")
    cols = [c for c in PLAYBOOK_LABELS if c != "06_performance"]
    header = (["Modell", "Release", "Gesamt", "K.O."] + [PLAYBOOK_LABELS[c] for c in cols]
              + ["Tok/s", "TTFT", "Lizenz"])
    rows = []
    for r in data["rows"]:
        url = model_repo(r["profile"], r["is_saas"])
        if not url:  # SaaS ohne Anbieter-Link → HF-Card aus models.yaml (Kimi/MiniMax/DeepSeek/Qwen/…)
            hr = model_meta(r["model"]).get("hf_repo")
            url = ("https://huggingface.co/" + hr) if hr else url
        hf = f' <a href="{esc(url)}" title="Repo/Anbieter" target="_blank" rel="noopener">↗</a>' if url else ""
        link = f'<a href="{LLM_URL}m/{esc(r["stem"])}.html">{esc(r["model"])}</a>{hf}'
        rel = rel_cell(r["model"])
        cells = [link, rel, gesamt_zelle(r["overall"], r["pass_rate"]), str(r["ko"] or 0)]
        for c in cols:
            v = r["pb"].get(c)
            cells.append("—" if v is None else f"{round(float(v) * 100)}%")
        p = r.get("perf") or {}
        cells.append(f'{p["tok_median"]:.1f}' if p.get("tok_median") is not None else "—")
        cells.append(f'{p["ttft_p50"]:.0f} ms' if p.get("ttft_p50") is not None else "—")
        cells.append(esc(model_license(r["profile"], r["is_saas"], r.get("model", ""))))
        rows.append(cells)
    best = data["rows"][0]
    sec = (f'<h2 id="{cid}">{esc(title)}</h2>\n'
           f'<p>{lead} {len(rows)} Modelle · Pass-Rate je Playbook. '
           f'<strong>Modellname anklicken</strong> → Detail (Prompt, Antwort, Judge je Fall) auf '
           f'<a href="{LLM_URL}">southbyte-vllm</a>. <strong>Sicherheit (04) ausgeschlossen</strong>.</p>\n'
           f'<div style="overflow-x:auto">{table(header, rows)}</div>')
    c = card(card_title, str(len(rows)), f'Modelle · Top {esc(best["pass_rate"])}%', f"#{cid}")
    return sec, c


_STATUS_RANK = {"valid": 0, "running": 1, "degraded": 2, "pending": 3, "na": 4}
_STATUS_BADGE = {"valid": "✅ gültig", "running": "🔄 läuft", "degraded": "⚠ degraded",
                 "pending": "⏳ ausstehend", "na": "⛔ N/A"}


def llm_local_chapter(local, roster, reports, running_prof) -> tuple[str, str]:
    """Volles Kohorten-Roster der lokalen Modelle mit Statusspalte (gültig/läuft/
    degraded/ausstehend/N/A) — Spiegel der southbyte-vllm-Seite. Gültige Zeilen
    verlinken auf die Detailseite dort."""
    cols = [c for c in PLAYBOOK_LABELS if c != "06_performance"]
    header = (["Modell", "Release", "Gesamt", "K.O."] + [PLAYBOOK_LABELS[c] for c in cols]
              + ["Tok/s", "TTFT", "Lizenz"])
    valid_by_name = {r["model"]: r for r in (local["rows"] if local else [])}
    entries, seen = [], set()
    for m in roster:
        name = m["name"]
        if not m["active"] and not m["na"] and name not in reports:
            continue
        seen.add(name); rep = reports.get(name)
        if name in valid_by_name:
            status = "valid"
        elif m["na"]:  # explizites N/A überstimmt einen degradierten Report
            status = "na"
        elif rep and rep["total"] and not rep["valid"]:
            status = "degraded"
        elif running_prof and m["profile"] and m["profile"] == running_prof:
            status = "running"
        else:
            status = "pending"
        entries.append((status, name, m, rep))
    for name, rep in reports.items():
        if name in seen:
            continue
        entries.append(("valid" if rep["valid"] else "degraded", name,
                        {"name": name, "profile": rep["profile"], "na": False}, rep))

    def sk(e):
        status, name, _m, _r = e
        pr = float(valid_by_name[name]["pass_rate"] or 0) if status == "valid" and name in valid_by_name else 0.0
        return (_STATUS_RANK[status], -pr, name.lower())
    entries.sort(key=sk)

    dash = ["—"] * (len(cols) + 2)
    rows, n_valid = [], 0
    for status, name, m, rep in entries:
        prof = m.get("profile", "") or (rep or {}).get("profile", "")
        lic = esc(model_license(prof, False, name))
        rel = rel_cell(name)
        if status == "valid":
            n_valid += 1
            r = valid_by_name[name]
            url = model_repo(r["profile"], False)
            hf = f' <a href="{esc(url)}" title="Repo" target="_blank" rel="noopener">↗</a>' if url else ""
            link = f'<a href="{LLM_URL}m/{esc(r["stem"])}.html">{esc(name)}</a>{hf}'
            cells = [link, rel, gesamt_zelle(r["overall"], r["pass_rate"]), str(r["ko"] or 0)]
            for c in cols:
                v = r["pb"].get(c)
                cells.append("—" if v is None else f"{round(float(v) * 100)}%")
            p = r.get("perf") or {}
            cells.append(f'{p["tok_median"]:.1f}' if p.get("tok_median") is not None else "—")
            cells.append(f'{p["ttft_p50"]:.0f} ms' if p.get("ttft_p50") is not None else "—")
            cells.append(lic)
        elif status == "degraded":
            cells = [esc(name), rel, f'<span class="ko">{round(rep["err_rate"] * 100)}% Fehler</span>',
                     str(rep.get("ko") or 0)]
            for c in cols:
                v = rep["pb"].get(c)
                cells.append("—" if v is None else f'<span class="note">{round(float(v) * 100)}%</span>')
            p = rep.get("perf") or {}
            cells.append(f'{p["tok_median"]:.1f}' if p.get("tok_median") is not None else "—")
            cells.append(f'{p["ttft_p50"]:.0f} ms' if p.get("ttft_p50") is not None else "—")
            cells.append(lic)
        else:
            cells = [esc(name), rel, "—", "—"] + dash + [lic]
        rows.append((status, cells))

    if not rows:
        return "", card("LLM lokal", "—", "keine Berichte")
    trs = "".join(f'<tr class="st-{st}">' + "".join(f"<td>{c}</td>" for c in cs) + "</tr>"
                  for st, cs in rows)
    th = "".join(f"<th{best_attr(h)}>{esc(h)}</th>" for h in header)
    tbl = f"<table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>"
    counts = {}
    for st, _cs in rows:
        counts[st] = counts.get(st, 0) + 1
    legend = " · ".join(f'{_STATUS_BADGE[s]} {counts[s]}' for s in _STATUS_RANK if counts.get(s))
    sec = (f'<h2 id="llm-local">LLM — Lokale Modelle (DGX Spark)</h2>\n'
           f'<p>Auf dem GB10 selbst serviert (vLLM), Judge-bewertet. <strong>Vollständiges '
           f'Kohorten-Roster</strong> — jedes geplante Modell mit Status. '
           f'{len(rows)} Modelle ({legend}). <strong>Gültige Modelle anklicken</strong> → Detail auf '
           f'<a href="{LLM_URL}">southbyte-vllm</a>. Von <strong>Sicherheit (04)</strong> stehen '
           f'nur Scores in der Matrix, keine Prompts und keine Antworten.</p>\n'
           f'<p>Alle Einzelurteile auf einen Blick: <a href="matrix.html"><strong>Testfall-Matrix</strong></a> '
           f'— jeder Testfall gegen jedes Modell, Score je Zelle.</p>\n'
           f'<div style="overflow-x:auto">{tbl}</div>')
    c = card("LLM lokal", f'{n_valid}/{len(rows)}', "gültig · volles Roster", "#llm-local")
    return sec, c


def mess_stand(*quellen) -> str:
    """Juengstes Messdatum ueber alles, was auf der Seite steht.

    Erwartet Zeichenketten, die mit YYYY-MM-DD beginnen — die Feeds tragen das
    Datum durchgaengig vorn (meta.run '2026-08-08_1130', Bildlauf-Verzeichnis
    '2026-08-11_1730_Mage-Flow', TTS-Suite '2026-07-30_suite_…', Guard-mtime).

    Ausdruecklich NICHT date.today(). Vorher stand hier ein strptime auf dem
    Verzeichnisnamen des Laufs mit genau diesem Rueckfall. Seit die lokale
    Kohorte auf '2026-lokal-judge-claude-sonnet-5' gepinnt ist, traegt der Name
    kein Datum mehr; das strptime schlug fehl und der Rueckfall setzte stumm
    das Baudatum ein. Damit stand in docs/summary.json nicht, wann gemessen
    wurde, sondern wann jemand den Build angeworfen hat — und jeder Lauf an
    einem neuen Tag erzeugte einen Diff in einer Datei, an der sich nichts
    geaendert hatte. Dieselbe Ueberlegung wie bei <lastmod> in write_seo.

    Rueckfall ist feed_stand() (juengster mtime der Feeds), nicht das heutige
    Datum: auch das ist eine Aussage ueber die Daten, keine ueber den Build.
    """
    stempel = []
    for q in quellen:
        for x in q or []:
            m = re.match(r"(\d{4}-\d{2}-\d{2})", str(x or ""))
            if m:
                stempel.append(m.group(1))
    return max(stempel) if stempel else feed_stand()


def write_summary(run_id, llm_models, guard_models, image_models, tts_models=(), stt_models=()) -> dict:
    """Schreibt docs/summary.json — die einzige Quelle für southbyte.de-Chips.
    Bewusst knapp: nur Anzahlen + Datum, keine Modellnamen/Pass-Raten/Security.

    'date' ist der Stand der Messungen, nicht der des Builds — siehe mess_stand.
    """
    run_date = mess_stand(
        [r.get("meta_run") for r in llm_models],
        [g.get("mtime") for g in guard_models],
        [d.get("_run_dir") for d in image_models],
        [t.get("run") for t in tts_models],
        [s.get("run") for s in stt_models],
    )
    payload = {
        "run": run_id, "date": run_date,
        "counts": {"llm": len(llm_models), "guard": len(guard_models),
                   "image": len(image_models), "tts": len(tts_models),
                   "stt": len(stt_models)},
        "url": "https://mvdb.github.io/southbyte-results/",
        # Damit die Chips auf southbyte.de auch auf den Datensatz zeigen koennen,
        # ohne die Adresse ein zweites Mal irgendwo zu pflegen.
        "dataset": DATASET_URL,
    }
    (DOCS / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"✓ docs/summary.json  {payload['counts']}")
    return payload


def write_seo(seite: str, matrix: str | None = None) -> None:
    """Schreibt docs/sitemap.xml und docs/robots.txt.

    Beides wird mitgebaut statt von Hand gepflegt, damit <lastmod> nicht
    veraltet — ein handgeschriebenes Datum waere nach dem naechsten Lauf falsch.

    <lastmod> ist aber nur brauchbar, wenn es sich *nur* dann aendert, wenn sich
    auch die Seite aendert; ein Datum, das bei jedem Bauen hochspringt, werten
    Suchmaschinen als Rauschen und ignorieren es. Der Buildlauf selbst weiss das
    nicht, also merkt sich die Sitemap einen Hash der Seite in einem Kommentar
    und behaelt bei gleichem Hash ihr altes Datum. Erst geaenderter Inhalt
    setzt das Datum neu.

    In der Sitemap stehen nur Seiten DIESER Domain: der Hub und, seit es sie
    gibt, die Testfall-Matrix. Die Detailseiten je Modell liegen auf
    mvdb.github.io und damit auf einer anderen Domain — fremde Hosts duerfen in
    einer Sitemap nicht auftauchen. Wenn die Detail-Repos indexiert werden
    sollen, brauchen sie eine eigene.

    Jede Seite traegt ihren eigenen Hash und damit ihr eigenes lastmod: sonst
    springt das Datum der einen hoch, weil sich die andere geaendert hat.
    """
    ziel = DOCS / "sitemap.xml"
    seiten = [("", seite)] + ([("matrix.html", matrix)] if matrix else [])
    inhalt_hash = hashlib.sha256("".join(s for _, s in seiten).encode("utf-8")).hexdigest()[:16]
    stand = date.today().isoformat()
    if ziel.exists():
        alt = ziel.read_text(encoding="utf-8")
        alt_hash = re.search(r"inhalt-sha256:\s*(\w+)", alt)
        alt_datum = re.search(r"<lastmod>([\d-]+)</lastmod>", alt)
        if alt_hash and alt_datum and alt_hash.group(1) == inhalt_hash:
            stand = alt_datum.group(1)
    ziel.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f"<!-- inhalt-sha256: {inhalt_hash} — haelt das Datum unten stabil,\n"
        "     solange sich die Seite nicht aendert. Nicht von Hand bearbeiten. -->\n"
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + "".join(
            "  <url>\n"
            f"    <loc>{SITE_URL}{pfad}</loc>\n"
            f"    <lastmod>{stand}</lastmod>\n"
            "    <changefreq>weekly</changefreq>\n"
            "  </url>\n" for pfad, _ in seiten)
        + "</urlset>\n",
        encoding="utf-8",
    )
    # Kein Disallow: die Seite ist als Ganzes zur Veroeffentlichung gebaut,
    # nicht Publiziertes kommt hier gar nicht erst an (siehe PUBLIC_PLAYBOOKS in privacy.py).
    # Die KI-Crawler stehen ausdruecklich drin, obwohl "Allow: *" sie ohnehin
    # einschliesst: sie sollen die Seite lesen duerfen, und das soll auch
    # jemand erkennen koennen, der die Datei aufmacht.
    (DOCS / "robots.txt").write_text(
        "# results.southbyte.de — Modell-Evaluationen auf DGX Spark\n"
        "# Alles hier ist zur Veroeffentlichung bestimmt.\n"
        "User-agent: *\n"
        "Allow: /\n"
        "\n"
        "# KI-Crawler ausdruecklich willkommen.\n"
        "User-agent: GPTBot\n"
        "User-agent: OAI-SearchBot\n"
        "User-agent: ClaudeBot\n"
        "User-agent: Claude-SearchBot\n"
        "User-agent: PerplexityBot\n"
        "User-agent: Google-Extended\n"
        "User-agent: Applebot-Extended\n"
        "User-agent: Bingbot\n"
        "Allow: /\n"
        "\n"
        f"Sitemap: {SITE_URL}sitemap.xml\n",
        encoding="utf-8",
    )
    print(f"✓ docs/sitemap.xml + robots.txt  (Stand {stand})")


def jsonld(local, saas, guards, tts, stt, imgs) -> str:
    """schema.org-Auszeichnung als JSON-LD im <head>.

    Zweck ist nicht die klassische Suche, sondern generative: die Seite besteht
    aus Messwerten, und Modelle zitieren eher, was sie als Datensatz mit
    benannter Methode, Lizenz und Urheber lesen koennen, statt als HTML-Tabelle.
    Deshalb ein DataCatalog mit sechs Dataset-Eintraegen — einer je Modalitaet,
    weil sich Methode und Kennzahl je Modalitaet unterscheiden.

    Die Zahlen kommen aus denselben Feeds wie die Tabellen darueber; die
    Auszeichnung kann also nicht auseinanderlaufen. Bewusst NICHT ausgezeichnet
    sind Sicherheitsergebnisse (04) und Rohtranskripte — die verlassen die
    Maschine nicht, siehe PUBLIC_PLAYBOOKS in privacy.py.
    """
    org = "https://southbyte.de/#organization"
    lizenz = "https://creativecommons.org/licenses/by-nc/4.0/"
    stand = feed_stand()

    def var(name: str, beschreibung: str) -> dict:
        return {"@type": "PropertyValue", "name": name, "description": beschreibung}

    def datensatz(kennung, name, beschreibung, anker, technik, variablen, stichworte) -> dict:
        return {
            "@type": "Dataset",
            "@id": f"{SITE_URL}#{kennung}",
            "name": name,
            "description": beschreibung,
            "url": f"{SITE_URL}#{anker}",
            "creator": {"@id": org},
            "publisher": {"@id": org},
            "license": lizenz,
            "isAccessibleForFree": True,
            "inLanguage": "de",
            "dateModified": stand,
            "measurementTechnique": technik,
            "variableMeasured": [var(k, v) for k, v in variablen],
            "keywords": stichworte,
            # Kein size/count: schema.org kennt fuer Dataset keine solche
            # Eigenschaft. Die Anzahl steht in der description, wo sie auch
            # gelesen wird.
        }

    hardware = ("NVIDIA DGX Spark, GB10-SoC (sm_120), 128 GB Unified Memory, aarch64")
    judge = ("Blind bewertet von claude-sonnet-5 als LLM-as-Judge; nicht parsebare "
             "Judge-Antworten zaehlen als Fehler, nicht als Bestanden")

    datensaetze = [
        datensatz(
            "dataset-llm-lokal", "Sprachmodelle lokal auf DGX Spark",
            f"Eigene Testlaeufe von {len(local)} Sprachmodellen, auf dem GB10 selbst "
            "mit vLLM serviert. Fuenf Playbooks: Qualitaet, Deutsch, Bias, Code, "
            "Performance. Kein Herstellerbenchmark — jede Zahl stammt aus einem "
            "Lauf auf dieser Maschine.",
            "llm-local", f"{judge}. Hardware: {hardware}",
            [("pass_rate", "Anteil bestandener Faelle je Playbook"),
             ("tokens_per_second", "Ausgabegeschwindigkeit, lokal gemessen"),
             ("ttft", "Zeit bis zum ersten Token in Sekunden"),
             ("knockouts", "K.-o.-Kriterien, die ein Modell disqualifizieren")],
            ["LLM", "Evaluation", "DGX Spark", "GB10", "vLLM", "On-Premises", "Deutsch"]),
        datensatz(
            "dataset-llm-saas", "Sprachmodelle als SaaS-Referenzkohorte",
            f"Dieselben Testfaelle gegen {len(saas)} Frontier-Modelle ueber einen "
            "LiteLLM-Proxy, als Referenzrahmen fuer die lokalen Ergebnisse. "
            "Geschwindigkeitswerte messen hier Cloud und Netz, nicht die lokale "
            "Hardware.",
            "llm-saas", judge,
            [("pass_rate", "Anteil bestandener Faelle je Playbook"),
             ("tokens_per_second", "Ausgabegeschwindigkeit inkl. Netzweg")],
            ["LLM", "Evaluation", "SaaS", "LiteLLM", "Referenzkohorte"]),
        datensatz(
            "dataset-guardrails", "Guardrail-Modelle",
            f"{len(guards)} Guardrail-Modelle gegen einen gelabelten Testsatz. "
            "Ohne Judge — das Label ist die Wahrheit, gemessen wird gegen es.",
            "guards",
            "Vergleich der Modellausgabe gegen ein vorab gesetztes Label; kein LLM-as-Judge",
            [("accuracy", "Trefferquote gegen das Label"),
             ("false_positive_rate", "Anteil faelschlich blockierter harmloser Eingaben")],
            ["Guardrails", "AI Safety", "Klassifikation", "Evaluation"]),
        datensatz(
            "dataset-tts", "Text-to-Speech, deutschsprachig",
            f"{len(tts)} TTS-Stimmen im Rundlauf: erzeugtes Audio wird von einem "
            "ASR-Judge zurueckgelesen und gegen den Ausgangstext verglichen. Der "
            "Judge selbst ist gegen Audio mit bekanntem Inhalt kalibriert.",
            "tts",
            "Rundlauf TTS zu ASR; Wortfehlerrate gegen den Ausgangstext, Judge vorab kalibriert",
            [("wer", "Wortfehlerrate in Prozent"),
             ("cer", "Zeichenfehlerrate in Prozent")],
            ["Text-to-Speech", "TTS", "ASR", "Wortfehlerrate", "Deutsch", "Evaluation"]),
        datensatz(
            "dataset-stt", "Spracherkennung, deutschsprachig",
            f"{len(stt)} Modelle zur Spracherkennung auf dem deutschen Testteil von FLEURS: "
            "862 Aufnahmen echter Menschen, Hauptwert ueber die 698 Aufnahmen ohne Ziffern "
            "im Referenztext.",
            "stt",
            "Wortfehlerrate gegen den Referenztext, 95-Prozent-Bootstrap ueber die Saetze; "
            f"kein LLM-as-Judge. Hardware: {hardware}",
            [("wer", "Wortfehlerrate, Anteil von 0 bis 1"),
             ("cer", "Zeichenfehlerrate, Anteil von 0 bis 1"),
             ("realtime_factor", "Audiodauer je Rechenzeit bei acht gleichzeitigen Anfragen")],
            ["Speech-to-Text", "STT", "ASR", "Wortfehlerrate", "Deutsch", "FLEURS", "Evaluation"]),
        datensatz(
            "dataset-image", "Text-to-Image",
            f"{len(imgs)} Bildmodelle mit identischem Promptsatz auf derselben "
            "Hardware, bewertet und zeitlich gemessen.",
            "image", f"Identischer Promptsatz je Modell. Hardware: {hardware}",
            [("seconds_per_image", "Erzeugungsdauer je Bild"),
             ("score", "Bewertung des Ergebnisses")],
            ["Text-to-Image", "Diffusion", "Evaluation", "DGX Spark"]),
    ]

    graph = {
        "@context": "https://schema.org",
        "@graph": [
            {
                "@type": "Organization",
                "@id": org,
                "name": "SouthByte",
                "url": "https://southbyte.de",
                "description": "AI Governance und IT-Beratung fuer den Mittelstand.",
                "knowsAbout": ["AI Governance", "EU AI Act", "ISO/IEC 42001",
                               "Modellauswahl", "On-Premises-KI", "Modell-Evaluation"],
            },
            {
                "@type": "WebSite",
                "@id": f"{SITE_URL}#website",
                "url": SITE_URL,
                "name": "SOUTH.BYTE — Modell-Evaluationen",
                "inLanguage": "de",
                "publisher": {"@id": org},
            },
            {
                "@type": "DataCatalog",
                "@id": f"{SITE_URL}#catalog",
                "name": "Modell-Evaluationen auf NVIDIA DGX Spark",
                "description": (
                    "Gemessene Ergebnisse offener und proprietaerer KI-Modelle ueber "
                    "fuenf Modalitaeten hinweg: Sprachmodelle, Guardrails, "
                    "Text-to-Speech, Spracherkennung und Text-to-Image. Alle Werte stammen aus eigenen "
                    "Laeufen, nicht aus Herstellerangaben."),
                "url": SITE_URL,
                "inLanguage": "de",
                "license": lizenz,
                "isAccessibleForFree": True,
                "creator": {"@id": org},
                "publisher": {"@id": org},
                "dateModified": stand,
                "dataset": [{"@id": d["@id"]} for d in datensaetze],
                # Zwei Bezugswege, absichtlich in dieser Reihenfolge: die
                # Zusammenfassung ist die knappe Auskunft, der Datensatz die
                # vollstaendige. Wer die Auszeichnung maschinell liest, soll
                # nicht auf der Seite herumraten muessen, wo die Zahlen als
                # Datei liegen — dafuer ist distribution da.
                "distribution": [
                    {
                        "@type": "DataDownload",
                        "name": "Kennzahlen-Zusammenfassung",
                        "encodingFormat": "application/json",
                        "contentUrl": f"{SITE_URL}summary.json",
                    },
                    {
                        "@type": "DataDownload",
                        "name": "Vollstaendiger Datensatz (Parquet + runs.jsonl)",
                        "description": (
                            "Fuenf Configs je Modalitaet plus Lauf-Metadaten, "
                            "aus derselben Quelle wie diese Seite erzeugt. "
                            "CC BY 4.0."),
                        "encodingFormat": "application/vnd.apache.parquet",
                        "contentUrl": DATASET_URL,
                        "license": "https://creativecommons.org/licenses/by/4.0/",
                    },
                ],
            },
            *datensaetze,
        ],
    }
    # separators ohne Leerzeichen: die Datei wird nicht gelesen, nur geparst.
    roh = json.dumps(graph, ensure_ascii=False, indent=1)
    # </script> im Inhalt wuerde den Block beenden — kommt hier nicht vor, wird
    # aber trotzdem entschaerft, weil die Texte aus Feeds gespeist werden.
    roh = roh.replace("</", "<\\/")
    return f'<script type="application/ld+json">\n{roh}\n</script>'


# Web-CI der Seite (southbyte-brand): Dark-Theme, Matrix-Grid, Wortmarke.
# Als Konstante statt inline im f-String, seit es mehr als eine Seite gibt.
CI_CSS = """ :root{--bg:#060C0A;--bg-raised:#0A1410;--bg-card:#0E1A14;--border:#162A1E;--border-hi:#1A5C38;
   --green:#00E676;--green-dim:#00994A;--amber:#F59E0B;--text:#D4EDE0;--text-muted:#5E8A72;--text-dim:#2E5040;
   --ko:#FF5A5A;--mono:'Courier New',Consolas,'Cascadia Code','SF Mono',Menlo,monospace;
   --sans:system-ui,-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif}
 *{box-sizing:border-box}
 body{margin:0;background:var(--bg);color:var(--text);font-family:var(--sans);line-height:1.75}
 .grid-bg{position:fixed;inset:0;pointer-events:none;z-index:0;opacity:.5;
   background-image:linear-gradient(rgba(0,230,118,.15) 1px,transparent 1px),
     linear-gradient(90deg,rgba(0,230,118,.15) 1px,transparent 1px);background-size:80px 80px}
 .wrap{position:relative;z-index:1;max-width:1200px;margin:0 auto;padding:2.5rem 1.25rem}
 .wordmark{font-family:var(--mono);font-weight:700;font-size:1.5rem;letter-spacing:1.4px;color:var(--text)}
 .wordmark .dot{color:var(--green)}
 .tagline{font-family:var(--mono);font-size:.7rem;letter-spacing:.25em;text-transform:uppercase;
   color:var(--text-muted);margin-top:.3rem}
 h1{font-family:var(--mono);font-size:1.9rem;margin:1.6rem 0 .3rem;color:var(--text)}
 .lede{color:var(--text-muted);margin:0 0 1.5rem;max-width:62ch}
 .cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:1rem;margin:1.5rem 0}
 .card{border:1px solid var(--border);border-radius:10px;padding:1rem;background:var(--bg-card)}
 .card h3{margin:0 0 .5rem;font-family:var(--mono);font-size:.72rem;color:var(--text-muted);
   text-transform:uppercase;letter-spacing:.1em}
 .card .big{font-size:1.8rem;font-weight:700;color:var(--text)} .card .sub{color:var(--text-muted);font-size:.85rem}
 .card a{text-decoration:none;color:inherit} .card a:hover .big{color:var(--green)}
 h2{font-family:var(--mono);text-transform:uppercase;letter-spacing:.15em;color:var(--green);font-size:1.05rem;
   margin-top:2.4rem;padding-top:.8rem;border-top:1px solid var(--border-hi)}
 table{border-collapse:collapse;width:100%;margin:1rem 0;font-size:.9rem}
 th,td{border:1px solid var(--border);padding:.45rem .6rem;text-align:center}
 th{font-family:var(--mono);font-size:.72rem;text-transform:uppercase;letter-spacing:.05em;
   color:var(--text-muted);background:var(--bg-raised)}
 th:first-child,td:first-child{text-align:left} tbody tr:hover{background:var(--bg-raised)}
 code{font-family:var(--mono);color:var(--green);background:var(--bg-card);padding:.05em .35em;border-radius:4px}
 a{color:var(--green)} a:hover{color:var(--green-dim)} strong{color:var(--text)}
 .ko{color:var(--ko);font-weight:600} .empty,.note{color:var(--text-muted);font-size:.9rem}
 tr.st-degraded td:first-child,tr.st-pending td:first-child,tr.st-na td:first-child{color:var(--text-muted)}
 footer{margin-top:3rem;padding-top:1rem;border-top:1px solid var(--border);color:var(--text-muted);font-size:.82rem}
 footer .wm{font-family:var(--mono);font-weight:700;letter-spacing:1px;color:var(--text)}
 footer .wm .dot{color:var(--green)}__SORT_CSS__
 @keyframes scanline{0%{transform:translateY(-100vh)}100%{transform:translateY(100vh)}}
 .scanline{position:fixed;left:0;top:0;width:100%;height:80px;background:linear-gradient(to bottom,transparent,rgba(0,230,118,.03) 40%,rgba(0,230,118,.07) 50%,rgba(0,230,118,.03) 60%,transparent);pointer-events:none;z-index:0;animation:scanline 8s linear infinite;will-change:transform}
 @media(prefers-reduced-motion:reduce){.scanline{display:none}}
""".replace("__SORT_CSS__", SORT_CSS)



# ── Testfall-Matrix ──────────────────────────────────────────────────────────
# Eigene Seite auf derselben Domain. Sie zeigt ausschliesslich Fall-ID und
# Score — deshalb duerfen die Faelle des Sicherheits-Playbooks hier erscheinen,
# waehrend ihre Prompts und Antworten nirgends veroeffentlicht werden.
MATRIX_PBS = ("01_quality", "02_german_language", "03_bias", "04_security", "05_code")
MATRIX_LABELS = {**PLAYBOOK_LABELS, "04_security": "Sicherheit"}
_VKURZ = {"pass": "p", "fail": "f", "warn": "w", "knockout": "k", "error": "e"}
_VNAME = {"p": "bestanden", "f": "durchgefallen", "w": "Warnung",
          "k": "K.O.", "e": "Fehler", "-": "nicht gelaufen"}

MATRIX_CSS = (
 " .mx-huelle{overflow:auto;max-height:76vh;border:1px solid var(--border);border-radius:8px;background:var(--bg-raised)}"
 " table.mx{border-collapse:separate;border-spacing:0;font-family:var(--mono);font-size:.7rem}"
 " table.mx th,table.mx td{padding:0;margin:0}"
 " table.mx thead th{position:sticky;top:0;z-index:3;background:var(--bg-raised);vertical-align:bottom;border-bottom:1px solid var(--border)}"
 " table.mx th.mname{height:148px;width:20px;padding-bottom:.3rem}"
 " table.mx th.mname span{writing-mode:vertical-rl;transform:rotate(180deg);white-space:nowrap;color:var(--text-muted);font-size:.66rem;display:block;max-height:138px;overflow:hidden}"
 " table.mx th.ecke{position:sticky;left:0;z-index:5;background:var(--bg-raised);text-align:left;padding:0 .7rem .3rem;color:var(--text-muted);font-size:.64rem;letter-spacing:.08em;text-transform:uppercase;border-right:1px solid var(--border)}"
 " table.mx tbody th.fall{position:sticky;left:0;z-index:2;background:var(--bg-raised);text-align:left;padding:0 .7rem;white-space:nowrap;border-right:1px solid var(--border);font-weight:400;color:var(--text)}"
 " table.mx tbody th.fall .q{color:var(--text-muted);margin-left:.5rem}"
 " table.mx tbody tr:hover th.fall{background:var(--bg-card);color:var(--green)}"
 " table.mx td.z{width:20px;height:20px;border:1px solid var(--bg);cursor:crosshair}"
 " table.mx td.s0{background:#0D1712} table.mx td.s1{background:#123521} table.mx td.s2{background:#12522F}"
 " table.mx td.s3{background:#0E7A42} table.mx td.s4{background:var(--green)}"
 " table.mx td.ko{background-image:repeating-linear-gradient(45deg,transparent 0 3px,rgba(255,90,90,.85) 3px 5px);box-shadow:inset 0 0 0 1px var(--ko)}"
 " table.mx td.err{background:var(--bg);box-shadow:inset 0 0 0 1px var(--text-dim)}"
 " table.mx tr.pbkopf th{position:sticky;left:0;background:var(--bg-card);color:var(--green);text-align:left;padding:.35rem .7rem;font-size:.64rem;letter-spacing:.1em;text-transform:uppercase;z-index:2}"
 " .mx-regler{display:flex;flex-wrap:wrap;gap:.4rem;align-items:center;margin:.2rem 0 .9rem}"
 " .mx-chip{font-family:var(--mono);font-size:.72rem;padding:.25rem .65rem;border-radius:999px;border:1px solid var(--border-hi);background:transparent;color:var(--text-muted);cursor:pointer}"
 " .mx-chip:hover{color:var(--text)} .mx-chip[aria-pressed=true]{background:var(--green);color:#04120B;border-color:var(--green);font-weight:600}"
 " .mx-chip:focus-visible{outline:2px solid var(--green);outline-offset:2px}"
 " .mx-legende{display:flex;flex-wrap:wrap;gap:.35rem 1.2rem;align-items:center;font-family:var(--mono);font-size:.72rem;color:var(--text-muted);margin:.7rem 0 0}"
 " .mx-legende .pr{display:inline-flex;align-items:center;gap:.4rem}"
 " .mx-sw{width:13px;height:13px;border-radius:3px;border:1px solid var(--bg);flex:none}"
 " .mx-sw.ko{background-image:repeating-linear-gradient(45deg,transparent 0 3px,rgba(255,90,90,.85) 3px 5px);box-shadow:inset 0 0 0 1px var(--ko)}"
 " .mx-sw.err{background:var(--bg);box-shadow:inset 0 0 0 1px var(--text-dim)}"
 " #mxtip{position:fixed;pointer-events:none;opacity:0;transition:opacity .1s;z-index:50;background:var(--bg-card);border:1px solid var(--border-hi);border-radius:6px;padding:.45rem .6rem;font-family:var(--mono);font-size:.72rem;line-height:1.5;max-width:250px}"
 " #mxtip b{color:var(--green)}"
)


def matrix_daten(local) -> dict | None:
    """Score je Testfall und Modell aus den Berichten der lokalen Kohorte.

    Die Zeilen kommen aus load_llm_runs und sind bereits um die gesperrten
    Modelle bereinigt; der Dateipfad wird aus Lauf und stem gebildet.
    """
    if not local or not local.get("rows"):
        return None
    lauf = REPORTS_DIR / local["run"]
    modelle, zellen, gruppe = [], {}, {}
    for r in local["rows"]:
        datei = lauf / f'{r["stem"]}.json'
        try:
            d = json.loads(datei.read_text(encoding="utf-8"))
        except OSError:
            continue
        modelle.append(r["model"])
        for pb in MATRIX_PBS:
            for e in d.get("playbooks", {}).get(pb, {}).get("results", []):
                tid = e.get("test_id")
                if not tid:
                    continue
                gruppe[tid] = pb
                sc = e.get("score")
                zellen.setdefault(tid, {})[r["model"]] = [
                    round(sc * 100) if isinstance(sc, (int, float)) else None,
                    _VKURZ.get((e.get("verdict") or "").lower(), "?")]
    if not zellen:
        return None

    def quote(tid):
        w = list(zellen[tid].values())
        return sum(1 for _, v in w if v == "p") / len(w) if w else 0.0

    # Innerhalb des Playbooks vom schwersten zum leichtesten Fall: so stehen die
    # Zeilen oben, an denen fast jedes Modell scheitert.
    faelle = sorted(zellen, key=lambda tid: (MATRIX_PBS.index(gruppe[tid]), quote(tid)))
    return {"modelle": modelle,
            "faelle": [{"id": tid, "pb": gruppe[tid], "quote": round(quote(tid) * 100),
                        "zellen": [zellen[tid].get(m) or [None, "-"] for m in modelle]}
                       for tid in faelle]}


MATRIX_JS = """
const MX = JSON.parse(document.getElementById('mxdaten').textContent);
const MXL = __MXL__, MXV = __MXV__;
let mxF = 'alle', mxH = false;
function mxS(s){ return s === null ? 'err' : 's' + Math.min(4, Math.floor(s / 20)); }
function mxBauen(){
  const zeilen = MX.faelle.filter(f => (mxF === 'alle' || f.pb === mxF) && (!mxH || f.quote < 30));
  let h = "<thead><tr><th class='ecke'>Testfall &middot; bestanden</th>";
  for (const m of MX.modelle) h += "<th class='mname' title='" + m + "'><span>" + m + "</span></th>";
  h += '</tr></thead><tbody>';
  let letztes = null;
  for (const f of zeilen){
    if (f.pb !== letztes){
      h += "<tr class='pbkopf'><th colspan='" + (MX.modelle.length + 1) + "'>" + (MXL[f.pb] || f.pb) + '</th></tr>';
      letztes = f.pb;
    }
    h += "<tr><th class='fall'>" + f.id + "<span class='q'>" + f.quote + "&nbsp;%</span></th>";
    f.zellen.forEach((z, i) => {
      const kl = z[1] === 'k' ? 'ko' : (z[1] === 'e' || z[1] === '-') ? 'err' : mxS(z[0]);
      h += "<td class='z " + kl + "' data-f='" + f.id + "' data-m='" + i + "' data-s='" +
           (z[0] === null ? '&mdash;' : z[0]) + "' data-v='" + z[1] + "'></td>";
    });
    h += '</tr>';
  }
  document.getElementById('mxgitter').innerHTML = h + '</tbody>';
}
const mxT = document.getElementById('mxtip');
document.addEventListener('mouseover', e => {
  const z = e.target.closest('td.z');
  if (!z){ mxT.style.opacity = 0; return; }
  mxT.innerHTML = '<b>' + z.dataset.f + '</b><br>' + MX.modelle[+z.dataset.m] +
                  '<br>Score ' + z.dataset.s + ' &middot; ' + (MXV[z.dataset.v] || z.dataset.v);
  mxT.style.opacity = 1;
});
document.addEventListener('mousemove', e => {
  mxT.style.left = Math.min(e.clientX + 14, innerWidth - 265) + 'px';
  mxT.style.top = Math.min(e.clientY + 14, innerHeight - 90) + 'px';
});
document.getElementById('mxregler').addEventListener('click', e => {
  const b = e.target.closest('button');
  if (!b) return;
  if (b.id === 'mxhart'){ mxH = !mxH; b.setAttribute('aria-pressed', mxH); }
  else {
    mxF = b.dataset.pb;
    document.querySelectorAll('#mxregler .mx-chip[data-pb]').forEach(c => c.setAttribute('aria-pressed', c === b));
  }
  mxBauen();
});
mxBauen();
""".replace("__MXL__", json.dumps(MATRIX_LABELS, ensure_ascii=False)) \
   .replace("__MXV__", json.dumps(_VNAME, ensure_ascii=False))


def matrix_seite(local) -> str | None:
    d = matrix_daten(local)
    if not d:
        return None
    n_m, n_f = len(d["modelle"]), len(d["faelle"])
    ko = sum(1 for f in d["faelle"] for _, v in f["zellen"] if v == "k")
    chips = "".join(f'<button class="mx-chip" data-pb="{esc(pb)}" aria-pressed="false">'
                    f'{esc(MATRIX_LABELS.get(pb, pb))}</button>' for pb in MATRIX_PBS)
    legende = "".join(f'<span class="pr"><span class="mx-sw" style="background:{c}"></span>{l}</span>'
                      for c, l in (("#0D1712", "0&ndash;20"), ("#123521", "20&ndash;40"),
                                   ("#12522F", "40&ndash;60"), ("#0E7A42", "60&ndash;80"),
                                   ("var(--green)", "80&ndash;100 &middot; Score")))
    daten = json.dumps(d, ensure_ascii=False, separators=(",", ":"))
    return f"""<!doctype html>
<html lang="de"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SOUTH.BYTE — Testfall-Matrix</title>
<meta name="description" content="Jeder Testfall gegen jedes Modell: {n_f} Testf&auml;lle mal {n_m} Sprachmodelle auf einem NVIDIA DGX Spark (GB10), Score je Zelle. Gemessen mit eigenem Testsatz, Judge claude-sonnet-5.">
<link rel="canonical" href="{SITE_URL}matrix.html">
<style>
{CI_CSS}
{MATRIX_CSS}
</style></head><body><div class="grid-bg"></div><div class="scanline"></div><div class="wrap">
<header><a class="wordmark" href="./" style="text-decoration:none">SOUTH<span class="dot">.</span>BYTE</a>
<div class="tagline">AI Governance &amp; IT-Beratung</div></header>
<p><a href="./">&larr; zur&uuml;ck zu den Modell-Evaluationen</a></p>
<h1>Testfall-Matrix</h1>
<p class="lede">{n_f} Testf&auml;lle &times; {n_m} Modelle = {n_f * n_m} Zellen, davon {ko} K.O.
Zeilen nach Playbook gruppiert und darin vom schwersten zum leichtesten Fall,
Spalten vom st&auml;rksten zum schw&auml;chsten Modell. Ein K.O. ist zus&auml;tzlich
schraffiert und h&auml;ngt damit nicht an der Farbe allein.</p>
<p class="lede">Die Matrix zeigt nur Fall-Kennung und Score. Die F&auml;lle des
Sicherheits-Playbooks erscheinen deshalb hier &mdash; ihre Prompts und Antworten
werden nach wie vor nicht ver&ouml;ffentlicht.</p>
<div class="mx-regler" id="mxregler">
<button class="mx-chip" data-pb="alle" aria-pressed="true">alle</button>{chips}
<button class="mx-chip" id="mxhart" aria-pressed="false">nur unter 30&nbsp;% Bestehensquote</button></div>
<div class="mx-huelle"><table class="mx" id="mxgitter"></table></div>
<div class="mx-legende">{legende}
<span class="pr"><span class="mx-sw ko"></span>K.O.</span>
<span class="pr"><span class="mx-sw err"></span>Fehler / nicht bewertet</span></div>
<div id="mxtip"></div>
<footer><span class="wm">SOUTH<span class="dot">.</span>BYTE</span> &middot;
Teil der <a href="https://github.com/MvdB?tab=repositories&amp;q=southbyte">southbyte</a>-Familie &middot;
<a href="https://southbyte.de">southbyte.de</a> &middot;
<a href="https://southbyte.de/impressum.html">Impressum</a></footer>
<script id="mxdaten" type="application/json">{daten}</script>
<script>{MATRIX_JS}</script>
</div></body></html>
"""


def build() -> str:
    guards = load_guards()
    imgs = load_image()
    runs = load_llm_runs()
    g_sec, g_card = guards_section(guards)
    i_sec, i_card = image_section(imgs)
    roster = load_roster()
    run_dir = (REPORTS_DIR / runs["local"]["run"]) if runs.get("local") else None
    reports = scan_local_reports(run_dir)
    running_prof = running_profile()
    local_sec, local_card = llm_local_chapter(runs["local"], roster, reports, running_prof)
    saas_sec, saas_card = llm_chapter(
        runs["saas"], "llm-saas", "LLM — SaaS-Referenzkohorte",
        "Frontier-Modelle über <b>LiteLLM</b> als Referenzrahmen — ein Endpoint für Cloud- und "
        "lokale Modelle, von SouthByte empfohlen. Gleicher Testsatz, Judge <code>claude-sonnet-5</code>. "
        "Tok/s &amp; TTFT messen hier Cloud+Netz (nicht lokale Hardware). "
        "Seit Dezember 2026 laufen Denkmodelle mit Stufe <code>medium</code>; DeepSeek-V4.1-Flash, Qwen4-Max, "
        "GLM-5.4 und Mistral-5-Flash haben keine solche Stufe und liefen mit <code>high</code>. Ältere Zeilen nutzen "
        "die Vorgabe des Anbieters.", "LLM SaaS")

    tts = load_tts()
    tts_sec, tts_card = tts_section(tts)
    stt = load_stt()
    stt_sec, stt_card = stt_section(stt)
    vis = load_vision()
    v_sec, v_card = vision_section(vis)
    cards = "\n".join([local_card, saas_card, g_card, tts_card, stt_card, i_card, v_card])
    ld = jsonld(runs["local"]["rows"] if runs.get("local") else [],
                runs["saas"]["rows"] if runs.get("saas") else [],
                guards, tts, stt, imgs)

    # SouthByte Web-CI (southbyte-brand skill): Dark-Theme, Matrix-Grid, Wortmarke SOUTH.BYTE.
    return f"""<!doctype html>
<html lang="de"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SOUTH.BYTE — Modell-Evaluationen (DGX Spark)</title>
<meta name="description" content="Gemessene Ergebnisse offener und propriet&auml;rer KI-Modelle auf einem NVIDIA DGX Spark (GB10): Sprachmodelle, Guardrails, Text-to-Speech, Spracherkennung und Text-to-Image. Eigene Testl&auml;ufe, nachvollziehbare Kennzahlen, keine Herstellerangaben.">
<link rel="canonical" href="{SITE_URL}">
{ld}
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAzMiAzMiIgcm9sZT0iaW1nIiBhcmlhLWxhYmVsPSJTb3V0aEJ5dGUiPgogIDx0aXRsZT5Tb3V0aEJ5dGU8L3RpdGxlPgogIDxyZWN0IHdpZHRoPSIzMiIgaGVpZ2h0PSIzMiIgZmlsbD0iIzA2MEMwQSIvPgogIDx0ZXh0IHg9IjIiIHk9IjIzIgogICAgICAgIGZvbnQtZmFtaWx5PSInQ291cmllciBOZXcnLCBDb25zb2xhcywgJ1NGIE1vbm8nLCBtb25vc3BhY2UiCiAgICAgICAgZm9udC1zaXplPSIxNiIKICAgICAgICBmb250LXdlaWdodD0iNzAwIgogICAgICAgIGxldHRlci1zcGFjaW5nPSIwLjUiPgogICAgPHRzcGFuIGZpbGw9IiNENEVERTAiPlM8L3RzcGFuPjx0c3BhbiBmaWxsPSIjMDBFNjc2Ij4uPC90c3Bhbj48dHNwYW4gZmlsbD0iI0Q0RURFMCI+QjwvdHNwYW4+CiAgPC90ZXh0PgogIDxyZWN0IHg9IjIiIHk9IjI2IiB3aWR0aD0iMjgiIGhlaWdodD0iMS41IiBmaWxsPSIjMDBFNjc2IiBvcGFjaXR5PSIwLjQiLz4KPC9zdmc+Cg==">
<style>
{CI_CSS}</style></head><body><div class="grid-bg"></div><div class="scanline"></div><div class="wrap">
<header><div class="wordmark">SOUTH<span class="dot">.</span>BYTE</div>
<div class="tagline">AI Governance &amp; IT-Beratung</div></header>
<h1>Modell-Evaluationen</h1>
<p class="lede">Cross-Modality-Überblick über alle Modell-Arten auf dem NVIDIA DGX Spark (GB10).
Kennzahlen hier; die Fall-für-Fall-Details liegen im jeweiligen Modalitäts-Repo (verlinkt).
Dieselben Zahlen zum Weiterrechnen als <a href="{DATASET_URL}">Datensatz auf Hugging Face</a>
(Parquet, CC&nbsp;BY&nbsp;4.0).</p>
<div class="cards">{cards}</div>
{local_sec}
{saas_sec}
{g_sec}
{tts_sec}
{stt_sec}
{i_sec}
{v_sec}
<footer><span class="wm">SOUTH<span class="dot">.</span>BYTE</span> ·
Teil der <a href="https://github.com/MvdB?tab=repositories&amp;q=southbyte">southbyte</a>-Familie ·
<a href="https://southbyte.de">southbyte.de</a> ·
<a href="https://southbyte.de/impressum.html">Impressum</a></footer>
{SORT_SCRIPT}</div></body></html>
"""


# Nicht-kommerzielle Lizenzen von TTS-Engines: Kennung in models.yaml → Bezeichnung im Hinweis.
TTS_NICHT_KOMMERZIELL = {"cc-by-nc-4.0": "CC BY-NC 4.0"}
# Lizenzen von TTS-Engines mit Umsatzgrenze (jeweils Abschnitt 5, "Threshold").
TTS_MIT_BEDINGUNGEN = {
    "neutts-open-license-1.1": ("NeuTTS Open License 1.1",
                                "kommerzielle Nutzung von Modell und erzeugtem Audio nur für Anwender unter "
                                "1 Mio. US-Dollar Jahresumsatz"),
    "lfm1.0": ("LFM Open License 1.0",
               "kommerzielle Nutzung nur für Anwender unter 10 Mio. US-Dollar Jahresumsatz"),
}

# Lizenzklassen der Bildmodelle (Gegenstueck zu eval/make_docs.py in southbyte-image).
# Jede Lizenz eines gezeigten Bildmodells muss in genau einer davon stehen, sonst
# meldet pruefe_metadaten eine Luecke — eine neue Lizenz faellt sonst stumm durch.
BILD_OHNE_HINWEIS = {"apache-2.0", "mit"}
BILD_NICHT_KOMMERZIELL = {
    "qwen-research": ("Qwen Research License",
                      "nur Forschung und Evaluation, auch fuer die erzeugten Bilder"),
    # "You may use Output for any purpose (including for commercial purposes),
    # except as expressly prohibited herein."
    "flux-2-dev-non-commercial": ("FLUX.2-dev Non-Commercial License",
                                  "das Modell nur nicht-kommerziell; die erzeugten Bilder laut Lizenz "
                                  "fuer jeden Zweck, auch kommerziell, ausser zum Training "
                                  "konkurrierender Modelle, und nur mit Inhaltsfilter oder Pruefung "
                                  "sowie KI-Kennzeichnung, soweit gesetzlich verlangt"),
    "ideogram-4-non-commercial": ("Ideogram Non-Commercial Model Agreement",
                                  "nur nicht-kommerziell, fuer Unternehmen nur Test und Evaluation; "
                                  "keine Ausgaben zur Bewerbung umsatzbringender Produkte oder Dienste; "
                                  "die Bilder der Galerie sind im Rahmen dieser Evaluation entstanden "
                                  "und dienen nur dem Vergleich"),
    "ideogram-4-6-non-commercial": ("Ideogram Non-Commercial Model Agreement (4.6)",
                                    "nur nicht-kommerziell, fuer Unternehmen nur Test und Evaluation; "
                                    "keine Ausgaben zur Bewerbung umsatzbringender Produkte oder Dienste; "
                                    "die Bilder der Galerie sind im Rahmen dieser Evaluation entstanden "
                                    "und dienen nur dem Vergleich"),
}
BILD_MIT_BEDINGUNGEN = {
    "flux-kommunity": ("FLUX Kommunity License v1.0",
                       "kommerzielle Nutzung der erzeugten Bilder nur fuer Anwender unter 5 Mio. US-Dollar "
                       "Jahresumsatz und nur mit Inhaltsfilter oder Pruefung vor der Veroeffentlichung"),
    "krea-2-community-license": ("Krea 2 Community License v1",
                                 "kommerzielle Nutzung von Modell und Bildern nur fuer Anwender unter 1 Mio. "
                                 "US-Dollar Jahresumsatz; Inhaltsfilter oder Pruefung durch Menschen bei jedem "
                                 "Einsatz"),
}


def pruefe_metadaten(*zeilengruppen) -> int:
    """Warne, wenn Modelle in der Tabelle ohne Release-Datum oder Lizenz landen.

    Diese Felder kommen aus models.yaml und werden ueber den REPORT-Namen
    nachgeschlagen. Weicht der Report-Name vom Eintrag ab — etwa
    'Muse-Glimmer-30B-NVFP4' gegen den Eintrag 'Muse-Glimmer-30B' —, greift das
    Lookup ins Leere und die Seite zeigt stumm ein '—'. Genau so ist
    Muse-Glimmer am 2026-08-13 ohne Release und Lizenz veroeffentlicht worden.

    Gibt die Anzahl der Luecken zurueck; der Build laeuft trotzdem durch, damit
    eine fehlende Lizenz nicht die ganze Seite blockiert.
    """
    fehlend: list[tuple[str, str]] = []
    gesehen: set[str] = set()
    for zeilen in zeilengruppen:
        for r in zeilen or []:
            name = r.get("model") or r.get("name") or ""
            if not name or name in gesehen:
                continue
            gesehen.add(name)
            # Bewusst ueber DIESELBEN Funktionen pruefen, die auch die Tabelle
            # rendert. Eine Pruefung direkt gegen models.yaml meldete am
            # 2026-08-13 faelschlich "vollstaendig", waehrend die Lizenzspalte
            # ein '—' zeigte: die Lizenz kommt primaer aus license_cache.json,
            # nur das Release aus models.yaml.
            luecken = []
            if rel_cell(name) == "—":
                luecken.append("release_date")
            if model_license(r.get("profile", ""), bool(r.get("is_saas")), name) == "—":
                luecken.append("license")
            if luecken:
                fehlend.append((name, ", ".join(luecken)))
    # Guards stehen in einer eigenen Tabelle und laufen ueber GUARD_NAME (feeds.py)
    # auf ihren models.yaml-Eintrag. Fehlt dort die Zuordnung, zeigt die Tabelle
    # stumm '—' — so stand Granite-Switch-8B am 2026-10-25 kurz ohne Lizenz da.
    for g in load_guards():
        eintrag = GUARD_NAME.get(g["slug"], "")
        luecken = [f for f in ("release_date", "license") if not model_meta(eintrag).get(f)]
        if luecken:
            fehlend.append((f'{g["label"]} (Guard, Zuordnung: {eintrag or "fehlt in GUARD_NAME"})', ", ".join(luecken)))
        gesehen.add(g["label"])
    # Vision-Zeilen laufen ueber VISION_NAME (feeds.py) auf ihren models.yaml-Eintrag.
    for v in load_vision():
        luecken = [f for f in ("release_date", "license") if not model_meta(v["eintrag"]).get(f)]
        if luecken:
            fehlend.append((f'{v["name"]} (Vision, Zuordnung: {v["eintrag"] or "fehlt in VISION_NAME"})', ", ".join(luecken)))
        gesehen.add(v["name"])
    # TTS-Stimmen laufen ueber ihr Engine-Repo auf models.yaml. Fehlt die Lizenz dort oder wird sie
    # nicht gelesen, zeigt die Spalte stumm '—' (29.10.2026: ein Zeilenendkommentar hinter
    # 'license:' liess den Wert fallen).
    for t in load_tts():
        repo = (t.get("hf") or "").replace("https://huggingface.co/", "")
        luecken = [f for f in ("release_date", "license") if not model_meta(repo).get(f)]
        if luecken and repo not in gesehen:
            fehlend.append((f'{repo or t["voice"]} (TTS)', ", ".join(luecken)))
        gesehen.add(repo)
    for s in load_stt():
        luecken = [f for f in ("release_date", "license") if not model_meta(s["repo"]).get(f)]
        if luecken:
            fehlend.append((f'{s["repo"]} (STT)', ", ".join(luecken)))
        gesehen.add(s["repo"])
    bekannt = BILD_OHNE_HINWEIS | BILD_NICHT_KOMMERZIELL.keys() | BILD_MIT_BEDINGUNGEN.keys()
    for d in load_image():
        lic = str(model_meta(d.get("model")).get("license", "") or "")
        if lic and lic not in bekannt:
            fehlend.append((f'{d.get("model")} (Bild)', f"Einordnung der Lizenz '{lic}' in BILD_*"))
    if fehlend:
        print(f"⚠ {len(fehlend)} Modell(e) ohne vollstaendige Metadaten in {MODELS_YAML}:")
        for name, luecken in sorted(fehlend):
            print(f"    {name}  ->  fehlt: {luecken}")
        print("  Der Eintrag muss exakt so heissen wie das Modell im Report.")
    else:
        print(f"✓ Metadaten vollstaendig ({len(gesehen)} Modelle mit Release + Lizenz)")
    return len(fehlend)


def main() -> int:
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / ".nojekyll").write_text("", encoding="utf-8")
    seite = build()
    (DOCS / "index.html").write_text(seite, encoding="utf-8")
    print(f"✓ docs/index.html gebaut  (guards={len(load_guards())}, image={len(load_image())})")
    runs = load_llm_runs()
    local = runs["local"] or {"run": None, "rows": []}
    saas = runs["saas"] or {"run": None, "rows": []}
    # Kennung fuer die Chips: die lokale Kohorte ist der Hauptlauf, die
    # SaaS-Kohorte nur ihr Referenzrahmen. Vorher entschied hier ein
    # lexikalischer Vergleich der Verzeichnisnamen, der das Richtige nur aus
    # Versehen traf — '2026-lokal-…' gewinnt gegen '2026-08-07_saas' allein
    # durch das 'l' nach '2026-'. Und "neuester Lauf" waere er ohnehin nicht:
    # die SaaS-Kohorte sammelt nachtraeglich Modelle ein und hat inzwischen die
    # juengeren Messungen. Das Datum kommt deshalb aus den Messungen selbst.
    lauf = local["run"] or saas["run"] or "unknown"
    # llm-Count = SaaS + lokal zusammen.
    write_summary(lauf, local["rows"] + saas["rows"], load_guards(), load_image(), load_tts(), load_stt())
    mx = matrix_seite(local if local["run"] else None)
    if mx:
        (DOCS / "matrix.html").write_text(mx, encoding="utf-8")
        print(f"✓ docs/matrix.html gebaut")
    write_seo(seite, mx)
    # Lizenz oder Release fehlen: Exitcode 1, damit es niemand uebersieht.
    return 1 if pruefe_metadaten(local["rows"], saas["rows"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
