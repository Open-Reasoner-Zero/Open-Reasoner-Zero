import asyncio
import runpy
from pathlib import Path

import pytest

# Load the grading helpers without importing the Ray training stack.
grading = runpy.run_path(str(Path(__file__).parents[1] / "orz/ppo/tools/math_utils.py"))


@pytest.mark.parametrize(
    "gold, prediction, expected",
    [
        (None, None, False),
        ("", "", False),
        (" ", "\t\n", False),
        ("=", "", False),
        ("", "=", False),
        ("=", r"\text{ foo}", False),
        ("=", "=", True),
        ("42", "42", True),
        ("x=3", "3", True),
        (r"\frac{1}{2}", "0.5", True),
        ("0", "0", True),
    ],
)
def test_answer_grading(gold, prediction, expected):
    assert grading["is_equiv"](gold, prediction) is expected
    assert asyncio.run(grading["is_equal"](gold, prediction, None)) is expected


def test_empty_box_does_not_reach_verifier():
    prediction = grading["solution2answer"](r"\boxed{}")
    assert not asyncio.run(grading["is_equal"]("=", prediction, None, math_mode="math_verify"))
