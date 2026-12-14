"""Draw the velocity comparison from the saved measurements."""

import csv
import math
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
METHODS = {
    "helstrom": "Helstrom",
    "PascalX Ruben 100d": "Ruben 100d",
    "PascalX Ruben quad": "Ruben quad",
    "PascalX Ruben double": "Ruben double",
    "PascalX Davies": "Davies",
    "momentchi2 HBE": "HBE",
}


def draw() -> str:
    with (ROOT / "benchmarks/results/velocity.csv").open() as source:
        rows = list(csv.DictReader(source))
    by_key = {(r["case"], r["method"]): r for r in rows}
    cases = list(dict.fromkeys(r["case"] for r in rows))
    if len(cases) != 6 or len(by_key) != len(rows):
        raise ValueError("Expected six distinct cases with one record per method")

    parts = [
        """<svg xmlns="http://www.w3.org/2000/svg" width="960" height="486" viewBox="0 0 960 486" role="img" aria-labelledby="title description">
<title id="title">Tail probability accuracy on six RadVel cases</title>
<desc id="description">Each cell shows the number of decimal orders of relative accuracy, capped at fifteen. A zero probability is marked explicitly.</desc>
<style>
text { font: 15px 'Sometype Mono', monospace; fill: #191919 }
.heading { font: 700 29px Archivo, sans-serif }
.label { font: 600 14px Archivo, sans-serif }
.note { font-size: 13px; fill: #4f4e48 }
</style>
<rect width="960" height="486" fill="#e6e4db"/>
<rect x="14" y="14" width="932" height="458" fill="#f3f2ed" stroke="#191919"/>
<path d="M14 15H946" stroke="#191919" stroke-width="3"/>
<path d="M14 15H156" stroke="#c94a1c" stroke-width="3"/>
<text x="38" y="61" class="heading">How close was each probability?</text>
<text x="38" y="91" class="note">Longer bars mean smaller relative errors. A score of 10 means a relative error of 10⁻¹⁰.</text>
<text x="38" y="131" class="label">RadVel series</text>"""
    ]
    for col, method in enumerate(METHODS):
        parts.append(f'<text x="{242 + col * 115}" y="131" class="label">{METHODS[method]}</text>')
    for i, case in enumerate(cases):
        y = 163 + 42 * i
        parts.append(f'<path d="M38 {y - 20}H922" stroke="#d4d1c7"/>')
        parts.append(f'<text x="38" y="{y + 6}">{escape(case)}</text>')
        for col, method in enumerate(METHODS):
            record = by_key[case, method]
            x = 242 + col * 115
            if int(record["status"]) != 0:
                label = "flag " + record["status"]
            elif float(record["result"]) == 0:
                label = "zero"
            elif record["relative_error"] == "NA":
                label = "invalid"
            elif float(record["relative_error"]) >= 1:
                label = "≥100% err"
            else:
                error = float(record["relative_error"])
                score = min(15, max(0, -math.log10(max(error, 1e-15))))
                label = "15+" if score == 15 else f"{score:.1f}"
                color = "#c94a1c" if col == 0 else "#4f4e48"
                parts.append(f'<rect x="{x}" y="{y - 5}" width="64" height="10" fill="#d4d1c7"/>')
                parts.append(
                    f'<rect x="{x}" y="{y - 5}" width="{64 * score / 15:.2f}" height="10" fill="{color}"/>'
                )
                x += 68
            parts.append(f'<text x="{x}" y="{y + 5}" class="note">{escape(label)}</text>')
    parts.append("""<path d="M38 401H922" stroke="#191919"/>
<text x="38" y="427" class="note">Full uses one mean. Visits allow a separate mean after each gap longer than 12 hours.</text>
<text x="38" y="451" class="note">Reference via Cohen inversion. Davies uses double precision. Zero means the method returned 0.</text>
</svg>""")
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    (ROOT / "assets/velocity.svg").write_text(draw())
