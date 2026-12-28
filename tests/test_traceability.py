import re
from pathlib import Path

ROOT = Path(__file__).parent.parent


def test_every_requirement_has_a_test_and_every_reference_is_real():
    required = {i for f in (ROOT / "specs").glob("0*.md") for i in re.findall(r"^- \*\*([A-Z]+-\d+)\*\*", f.read_text(), re.M)}
    cited = {i for f in (ROOT / "tests").glob("test_*.py") for args in re.findall(r"mark\.spec\(([^)]*)\)", f.read_text())
             for i in re.findall(r"[A-Z]+-\d+", args)}
    assert required, "no requirements found"
    assert required - cited == set(), "requirements without a test"
    assert cited - required == set(), "tests citing unknown requirements"
