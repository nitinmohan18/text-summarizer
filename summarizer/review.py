from html import escape
from pathlib import Path

import ipywidgets as widgets
from filelock import FileLock
from IPython.display import display

from .data import read_json, write_json
from .evaluate import DIMENSIONS, review_report


def review_form(run):
    """Open one article at a time and persist the human reviewer's ratings."""
    run = Path(run)
    cases = read_json(run / "review_cases.json")
    path = run / "ratings.json"
    ratings = read_json(path) if path.exists() else {}
    case_select = widgets.Dropdown(options=[(f"{i + 1} / {len(cases)} · {r['id']}", i)
                                            for i, r in enumerate(cases)], description="Article")
    case_select.value = next((i for i, r in enumerate(cases) if r["id"] not in ratings), 0)
    article = widgets.HTML()
    reviewer = widgets.Text(description="Reviewer")
    controls = {d: widgets.Dropdown(options=[("Choose", None), ("1", 1), ("2", 2), ("3", 3)],
                                    description=d.replace("_", " ").title(),
                                    style={"description_width": "initial"}) for d in DIMENSIONS}
    notes = widgets.Textarea(description="Evidence", placeholder="Quote an error or name a missing detail.")
    save = widgets.Button(description="Save review", button_style="primary")
    status = widgets.Label()

    def show_case(*_):
        if path.exists():
            ratings.update(read_json(path))
        case = cases[case_select.value]
        saved = ratings.get(case["id"], {})
        article.value = "".join(
            f"<h4>{label}</h4><p style='white-space:pre-wrap'>{escape(case[key])}</p>"
            for label, key in (("Full article", "article"), ("Generated summary", "summary"),
                               ("Reference summary", "reference")))
        if saved:
            reviewer.value = saved["reviewer"]
        for d, control in controls.items():
            control.value = saved.get(d)
        notes.value = saved.get("notes", "")

    def save_case(_):
        scores = {d: control.value for d, control in controls.items()}
        if not reviewer.value.strip() or None in scores.values():
            status.value = "Enter a reviewer name and choose all three scores."
            return
        if min(scores.values()) < 3 and not notes.value.strip():
            status.value = "Describe the error or omission in the evidence field."
            return
        idx = cases[case_select.value]["id"]
        with FileLock(str(path) + ".lock"):
            latest = read_json(path) if path.exists() else {}
            if latest.get(idx) != ratings.get(idx):
                show_case()
                status.value = "Another reviewer updated this article. The saved ratings are now displayed."
                return
            latest[idx] = {**scores, "reviewer": reviewer.value.strip(), "notes": notes.value.strip()}
            write_json(path, latest)
            ratings.update(latest)
        report = review_report(run)
        status.value = f"Saved {idx}. Reviewed {report['reviewed']} of {report['assigned']} articles."
        pending = next((i for i, case in enumerate(cases) if case["id"] not in ratings), None)
        if pending is not None:
            case_select.value = pending

    case_select.observe(show_case, names="value")
    save.on_click(save_case)
    show_case()
    display(widgets.VBox([case_select, article, reviewer, *controls.values(), notes, save, status]))
