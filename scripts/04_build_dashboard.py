"""Step 4: build the results dashboard (dashboard/index.html).

Collects every number from results/ into one JSON blob and drops it into the
HTML template (src/eeg_ica/dashboard_template.html). The page needs no server
and no internet: double-click it, or run

    python scripts/04_build_dashboard.py --open

Figures are linked from ../figures/, so keep the folder layout as it is
(this also makes the page work unchanged on GitHub Pages).
"""
import json
import re
import sys
import webbrowser
from pathlib import Path

import markdown
import pandas as pd

from eeg_ica import config

ROOT = config.PROJECT_ROOT
R = config.RESULTS_DIR
TEMPLATE = ROOT / "src" / "eeg_ica" / "dashboard_template.html"
OUT = ROOT / "dashboard" / "index.html"


# One-line summaries shown on the chapter cards.
BLURBS = {
    "01_background": "EEG, why muscle artefacts are a real scientific problem, and the dataset.",
    "02_mathematics": "X = A S, whitening, non-Gaussianity, the FastICA derivation, removal as a projection.",
    "03_method": "Every processing step, the settings used and the reason for each.",
    "04_results": "All the figures and numbers from the three experiments.",
    "05_limitations": "What this project does not show, and what would come next.",
    "06_explaining_this_project": "Short and long summaries, likely questions with answers, exercises.",
}
SHORT = {"06_explaining_this_project": "Explaining this project"}


def render_docs():
    """Turn docs/*.md into HTML chapters for the dashboard's Write-ups tab.

    Links between chapters (e.g. ``05_limitations.md``) become in-page links;
    links to code, figures and results stay relative (docs/ and dashboard/ sit
    at the same depth, so ``../figures/...`` resolves the same way).
    """
    chapters = []
    for path in sorted((ROOT / "docs").glob("[0-9][0-9]_*.md")):
        text = path.read_text()
        first = text.splitlines()[0].lstrip("# ").strip()          # "2. The mathematics"
        num, _, title = first.partition(". ")
        body = text.split("\n", 1)[1]                              # drop the H1, the page shows it
        html = markdown.markdown(body, extensions=["tables", "fenced_code", "toc", "sane_lists"])
        html = re.sub(r'href="(\d\d_[a-z_]+)\.md"', r'href="#docs/\1" data-doc="\1"', html)
        chapters.append({"id": path.stem, "num": num, "title": title, "html": html,
                         "short": SHORT.get(path.stem, title.split(":")[0]),
                         "blurb": BLURBS.get(path.stem, ""),
                         "minutes": max(1, round(len(text.split()) / 220))})
    return chapters


def records(path):
    return json.loads(pd.read_csv(path).to_json(orient="records", double_precision=4))


payload = {
    "config": {
        "subjects": config.SUBJECTS, "runs": config.RUNS, "n_components": config.N_COMPONENTS,
        "threshold": config.MUSCLE_THRESHOLD, "l_freq": config.L_FREQ, "h_freq": config.H_FREQ,
        "temporal": config.TEMPORAL_CHANNELS, "motor": config.MOTOR_CHANNELS,
    },
    "toy": json.loads((R / "01_toy.json").read_text()),
    "semi": records(R / "02_semisynthetic.csv"),
    "real": records(R / "03_real_eeg_per_subject.csv"),
    "sweep": records(R / "03_threshold_sweep.csv"),
    "detail": json.loads((R / "03_dashboard_data.json").read_text()),
    "docs": render_docs(),
}

# "</" is escaped so that HTML inside the JSON can never close the <script> tag early.
blob = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
html = TEMPLATE.read_text().replace("__DATA__", blob)
OUT.parent.mkdir(exist_ok=True)
OUT.write_text(html)
print(f"Wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")
if "--open" in sys.argv:
    webbrowser.open(Path(OUT).as_uri())
