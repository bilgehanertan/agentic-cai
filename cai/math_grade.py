from __future__ import annotations

import sys
from pathlib import Path

VENDOR = Path(__file__).resolve().parent / "vendor" / "prm800k"


def grade_answer(given_answer: str | None, ground_truth: str) -> bool:
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))
    from grading import grader
    return grader.grade_answer(given_answer, ground_truth)
