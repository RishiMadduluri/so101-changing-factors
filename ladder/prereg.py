"""Writes docs/PREREGISTRATION.md from its text and the rungs in axes.py.   python -m ladder.prereg   (run once, before the main run)"""
from pathlib import Path
from ladder.axes import AXES
ROOT = Path(__file__).resolve().parent.parent
T = "| Axis | Family | Unit | Rungs (first = unshifted) | What changes |\n|---|---|---|---|---|\n" + "\n".join(f"| {a.name} | {a.family} | {a.unit} | {', '.join(f'{v:g}' for v in a.rungs)} | {a.note} |" for a in AXES)
if __name__ == "__main__": (ROOT / "docs/PREREGISTRATION.md").write_text((ROOT / "ladder/prereg.txt").read_text().replace("{TABLE}", T))
