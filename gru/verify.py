import csv, json, sys
from pathlib import Path
from gru_bridge import frames

root = Path(__file__).resolve().parent


def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def verify(path, model):
    ref = root / "referans" / model
    trace = read(ref / f"iz_{path.stem}.csv")
    cpa = {
        (int(row["ts"]), int(row["track_id"])): row
        for row in read(ref / f"cpa_{path.stem}.csv")
    }
    count = len(cpa)
    previous = None
    for i, frame in enumerate(frames(path, model)):
        json.dumps(frame, allow_nan=False)
        state = frame["state"]
        assert all(
            abs(state[key] - float(expected)) < 1e-7
            for key, expected in trace[i].items()
        ), (path, model, i)
        if previous:
            assert (
                previous["final_cog"] == state["cog"]
                and previous["final_sog"] == state["sog"]
            )
        previous = frame["decision"]
        for target in frame["traffic"]:
            assert target["source_ts"] <= state["ts"]
            row = cpa.pop((state["ts"], target["track_id"]))
            for key in ("cpa_nm", "tcpa_sn"):
                assert abs(target[key] - float(row[key])) < 1e-6
    assert i + 1 == len(trace) and not cpa and frame["arrived"] and previous is None
    print(model, path.stem, len(trace), count, "OK")


paths = sorted((root / "senaryolar").glob("*.json")) + sorted(
    (root / "finaller").glob("*.json")
)
for version in ("v1", "v2"):
    for path in paths:
        verify(path, version)
