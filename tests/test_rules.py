"""House rule: everything in builds/ is NumPy only."""
import pathlib
import re

FORBIDDEN = re.compile(r"^\s*(import|from)\s+(scipy|sklearn|torch|jax|pandas|statsmodels)\b", re.M)


def test_builds_use_numpy_only():
    root = pathlib.Path(__file__).resolve().parents[1] / "builds"
    bad = [p.name for p in root.glob("*.py") if FORBIDDEN.search(p.read_text(encoding="utf-8"))]
    assert not bad, f"these files import a forbidden library: {bad}"
