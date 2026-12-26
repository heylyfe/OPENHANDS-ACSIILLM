"""Human-facing reports: visual comparisons and a manual review page.

Automated scores cannot decide whether ASCII art is good. These reports put the
source image, the caption and the artwork side by side, and provide a review
page that records accept/reject decisions in the browser and exports them as
JSON so they can be merged back into the dataset.
"""

from __future__ import annotations

import base64
import csv
import html
import io
import json
from pathlib import Path
from typing import Any, Iterable

from PIL import Image

from ..ascii_art import glyph_image
from ..utils import ensure_dir, now_iso

CSS = """
:root { color-scheme: dark; }
body { background:#111417; color:#e6e6e6; font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; margin:0; padding:24px; }
h1,h2,h3 { font-weight:600; margin:0 0 12px; }
h1 { font-size:24px; }
h2 { font-size:19px; margin-top:36px; border-bottom:1px solid #2a2f35; padding-bottom:6px; }
p { color:#b9c0c7; max-width:90ch; }
a { color:#7cc4ff; }
.grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); gap:16px; }
.card { background:#181d22; border:1px solid #262d34; border-radius:10px; padding:14px; }
.card h3 { font-size:15px; color:#9fd3ff; }
.meta { font-size:12px; color:#8b949e; }
pre { background:#0b0e10; color:#d7e0e8; padding:10px; border-radius:6px; overflow:auto; font:10px/1.05 "DejaVu Sans Mono",monospace; max-height:520px; }
table { border-collapse:collapse; width:100%; font-size:13px; }
th,td { border-bottom:1px solid #262d34; padding:5px 8px; text-align:left; }
th { color:#9aa4ad; font-weight:500; }
.good { color:#7ee2a8; } .bad { color:#ff8f8f; } .warn { color:#ffd479; }
img { max-width:100%; border-radius:6px; background:#000; }
.caption { font-style:italic; color:#cfd6dd; }
.badge { display:inline-block; padding:1px 8px; border-radius:999px; background:#233040; color:#9fd3ff; font-size:12px; }
.review { display:flex; gap:8px; margin-top:8px; }
button { background:#22303c; color:#e6e6e6; border:1px solid #34424f; border-radius:6px; padding:5px 10px; cursor:pointer; }
button.active-accept { background:#1f5b3a; border-color:#2f8b5c; }
button.active-reject { background:#5b2323; border-color:#8b3a3a; }
textarea { width:100%; background:#0b0e10; color:#e6e6e6; border:1px solid #2a2f35; border-radius:6px; min-height:44px; }
.summary { display:flex; gap:24px; flex-wrap:wrap; margin:12px 0 4px; }
.summary div { background:#181d22; border:1px solid #262d34; border-radius:8px; padding:10px 14px; }
"""


def image_data_uri(path: str | Path, max_width: int = 420) -> str:
    with Image.open(path) as img:
        img = img.convert("RGB")
        if img.width > max_width:
            img = img.resize((max_width, int(img.height * max_width / img.width)), Image.LANCZOS)
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def ascii_png_data_uri(text: str, size: int = 9, max_width: int = 900) -> str:
    img = glyph_image(text, size=size).convert("RGB")
    if img.width > max_width:
        img = img.resize((max_width, int(img.height * max_width / img.width)), Image.LANCZOS)
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def _metric_rows(metrics: dict[str, Any], keys: Iterable[str]) -> str:
    rows = []
    for key in keys:
        if key in metrics and metrics[key] is not None:
            rows.append(f"<tr><th>{html.escape(key)}</th><td>{html.escape(str(metrics[key]))}</td></tr>")
    return "".join(rows)


def build_report(
    title: str,
    intro: str,
    entries: list[dict[str, Any]],
    out_path: str | Path,
    *,
    metric_keys: Iterable[str] = (
        "composite_score", "tone_spearman", "ssim", "edge_f1", "contrast_ratio",
        "ink_ratio", "face_detected_in_art", "face_iou", "rows", "cols",
    ),
    summary: dict[str, Any] | None = None,
    review: bool = False,
) -> Path:
    out_path = Path(out_path)
    ensure_dir(out_path.parent)
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body>",
        f"<h1>{html.escape(title)}</h1>",
        f"<p>{intro}</p>",
        f"<p class='meta'>generated {now_iso()}</p>",
    ]
    if summary:
        parts.append("<div class='summary'>")
        for key, value in summary.items():
            parts.append(f"<div><div class='meta'>{html.escape(str(key))}</div><strong>{html.escape(str(value))}</strong></div>")
        parts.append("</div>")

    for index, entry in enumerate(entries):
        parts.append(f"<h2>{html.escape(entry['title'])}</h2>")
        if entry.get("caption"):
            parts.append(f"<p class='caption'>&ldquo;{html.escape(entry['caption'])}&rdquo;</p>")
        parts.append("<div class='grid'>")
        if entry.get("image"):
            parts.append(
                "<div class='card'><h3>Source image</h3>"
                f"<img src='{image_data_uri(entry['image'])}' alt='source'></div>"
            )
        for panel in entry.get("panels", []):
            badge = f"<span class='badge'>{html.escape(panel.get('badge', ''))}</span>" if panel.get("badge") else ""
            parts.append("<div class='card'>")
            parts.append(f"<h3>{html.escape(panel['label'])} {badge}</h3>")
            if panel.get("preview", True):
                parts.append(f"<img src='{ascii_png_data_uri(panel['text'])}' alt='ascii preview'>")
            if panel.get("metrics"):
                parts.append("<table>")
                parts.append(_metric_rows(panel["metrics"], metric_keys))
                parts.append("</table>")
            parts.append("</div>")
        parts.append("</div>")
        for panel in entry.get("panels", []):
            parts.append(f"<details><summary>{html.escape(panel['label'])} raw text</summary>")
            parts.append(f"<pre>{html.escape(panel['text'])}</pre></details>")
        if review:
            parts.append(
                "<div class='card'><h3>Manual review</h3>"
                f"<div class='review' data-id='{html.escape(entry.get('id', str(index)))}'>"
                "<button onclick=\"decide(this,'accept')\">Accept</button>"
                "<button onclick=\"decide(this,'reject')\">Reject</button>"
                "<button onclick=\"decide(this,'unclear')\">Unclear</button></div>"
                "<textarea placeholder='notes'></textarea></div>"
            )
        if entry.get("notes"):
            parts.append(f"<p class='meta'>{html.escape(entry['notes'])}</p>")

    if review:
        parts.append(
            "<h2>Export decisions</h2>"
            "<p>Decisions are stored in this browser (localStorage). Download them as JSON, "
            "then merge with <code>asciigpt review --merge decisions.json</code>.</p>"
            "<button onclick='downloadDecisions()'>Download decisions JSON</button>"
            "<pre id='out'></pre>"
        )
        parts.append(
            """<script>
const KEY = 'asciigpt-review-' + document.title;
function state() { return JSON.parse(localStorage.getItem(KEY) || '{}'); }
function decide(btn, value) {
  const card = btn.closest('.review');
  const id = card.dataset.id;
  const notes = card.parentElement.querySelector('textarea').value;
  const s = state(); s[id] = {decision: value, notes, at: new Date().toISOString()};
  localStorage.setItem(KEY, JSON.stringify(s));
  [...card.querySelectorAll('button')].forEach(b => b.className = '');
  btn.className = value === 'accept' ? 'active-accept' : value === 'reject' ? 'active-reject' : 'active-unclear';
}
function downloadDecisions() {
  const blob = new Blob([JSON.stringify({generated: new Date().toISOString(), decisions: state()}, null, 2)], {type: 'application/json'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = 'review_decisions.json'; a.click();
  document.getElementById('out').textContent = JSON.stringify(state(), null, 2);
}
(function restore() {
  const s = state();
  document.querySelectorAll('.review').forEach(card => {
    const rec = s[card.dataset.id]; if (!rec) return;
    const notes = card.parentElement.querySelector('textarea'); if (notes) notes.value = rec.notes || '';
    const btn = [...card.querySelectorAll('button')].find(b => b.textContent.toLowerCase() === rec.decision);
    if (btn) btn.className = rec.decision === 'accept' ? 'active-accept' : rec.decision === 'reject' ? 'active-reject' : 'active-unclear';
  });
})();
</script>"""
        )
    parts.append("</body></html>")
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path


def write_review_csv(rows: list[dict[str, Any]], path: str | Path) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "category", "caption", "converter", "quality_score", "decision", "notes"])
        for row in rows:
            writer.writerow([
                row.get("id", ""), row.get("category", ""), row.get("caption", ""),
                row.get("converter", row.get("source", "")), row.get("quality_score", ""), "", "",
            ])
    return path


def record_id(record: dict[str, Any]) -> str | None:
    # Older rejected files nested the example under "example".
    return record.get("id") or (record.get("example") or {}).get("id")


def apply_decisions(
    decisions: dict[str, Any],
    accepted: dict[str, dict[str, Any]],
    rejected: dict[str, dict[str, Any]],
) -> dict[str, int]:
    """Move examples between accepted and rejected according to manual decisions."""
    moved = {"accepted_to_rejected": 0, "rejected_to_accepted": 0, "annotated": 0}
    for example_id, record in decisions.items():
        decision = (record or {}).get("decision")
        notes = (record or {}).get("notes", "")
        if example_id in accepted:
            accepted[example_id].setdefault("metrics", {})["manual_review"] = {"decision": decision, "notes": notes}
            moved["annotated"] += 1
            if decision == "reject":
                entry = accepted.pop(example_id)
                entry["reasons"] = [f"manual_review: {notes or 'rejected by reviewer'}"]
                rejected[example_id] = entry
                moved["accepted_to_rejected"] += 1
        elif example_id in rejected:
            rejected[example_id].setdefault("metrics", {})["manual_review"] = {"decision": decision, "notes": notes}
            moved["annotated"] += 1
            if decision == "accept":
                entry = rejected.pop(example_id)
                entry = {**(entry.get("example") or entry)}
                entry.setdefault("metrics", {}).pop("findings", None)
                accepted[example_id] = entry
                moved["rejected_to_accepted"] += 1
    return moved


def decisions_path(config=None) -> Path:
    base = Path(config.path("paths.state")) if config is not None else Path("data/state")
    return base / "review_decisions.json"


def load_decisions(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {}
    payload = json.loads(path.read_text())
    return payload.get("decisions", payload)


def merge_decisions(
    decisions_file: str | Path,
    accepted_path: str | Path,
    rejected_path: str | Path,
    store_path: str | Path | None = None,
) -> dict[str, int]:
    """Apply manual review decisions and remember them for future validate runs.

    ``asciigpt validate`` rebuilds both files from the candidate list, so a decision
    that only lived in the CSV/JSON would be lost on the next run. Decisions are
    therefore merged into a persistent store that validate re-applies.
    """
    from ..utils import read_jsonl, write_jsonl

    payload = json.loads(Path(decisions_file).read_text())
    new_decisions = payload.get("decisions", payload)
    store = Path(store_path) if store_path else Path(accepted_path).parent.parent / "state" / "review_decisions.json"
    stored = load_decisions(store)
    stored.update(new_decisions)
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(json.dumps({"updated": payload.get("generated"), "decisions": stored}, indent=2) + "\n")

    accepted = {record_id(r): r for r in read_jsonl(accepted_path)}
    rejected = {record_id(r): r for r in read_jsonl(rejected_path)}
    moved = apply_decisions(new_decisions, accepted, rejected)
    write_jsonl(accepted_path, accepted.values())
    write_jsonl(rejected_path, rejected.values())
    return moved
