import json
from pathlib import Path


def test_loads_gold():
    path = Path(__file__).resolve().parent.parent / "gold.json"

    with path.open(encoding="utf-8") as f:
        golden = json.load(f)

    assert isinstance(golden, list)
    assert golden
    assert all(isinstance(item, dict) for item in golden)