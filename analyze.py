"""Recalculate the paper's metrics from the published measurements. Python 3.9+."""
import csv
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parent / "data"


def read_rows(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, label):
    if not condition:
        raise ValueError(label)


def hits(scores):
    return tuple(sum(value >= t for value in scores) for t in (0.25, 0.10))


def check_controls():
    controls = read_rows("controls.csv")
    samples = {k: [r for r in controls if r["id"].startswith(k)] for k in "AB"}
    require(len(controls) == 38, "Expected 38 samples")
    for group, n in (("A", 21), ("B", 17)):
        expected = [f"{group}{i:02}" for i in range(1, n + 1)]
        require([r["id"] for r in samples[group]] == expected, group)
    for row in controls:
        key = row["id"]
        require(abs(float(row["time_s"]) * 60 - int(row["frame"])) < 0.01, key)
        require((float(row["time_s"]) < 987.4) == (key[0] == "A"), key)
        png = (DATA / "crops" / (key + ".png")).read_bytes()
        require(png[:8] == b"\x89PNG\r\n\x1a\n" and png[16:24] == (96).to_bytes(4, "big") * 2, key)
        for axis, side, total in (("x", "width", 1920), ("y", "height", 1080)):
            local = int(row["crop_" + axis])
            size = int(row[side])
            require(0 <= local <= 96 - size and 0 <= int(row[axis]) - local <= total - 96, key)
        for model in ("yolo26m", "yolo26x", "adapted"):
            require(0 <= float(row[model]) <= 1, key)
    return samples


def scale_test(early):
    print("I. Mode | hits at 0.25 / 0.10 | ms")
    results = []
    for row in read_rows("scale.csv"):
        values = [float(row[r["id"]]) for r in early]
        if row["mode"] == "t640@640+full":
            require(values == [float(r["yolo26m"]) for r in early], "YOLO26m scores")
        results.append(hits(values))
        print(row["mode"], results[-1], row["ms"])
    require(results == [(12, 13), (13, 15), (13, 15), (9, 12), (8, 11), (11, 12), (14, 15)], "Table I")


def comparisons(samples):
    print("II. Set | detector | hits at 0.25 / 0.10 | ms | mean score")
    rows = read_rows("models.csv")
    require(len(rows) == 8, "Table II")
    for record in rows:
        group, model = record["sample"], record["model"]
        pair = int(record["hits25"]), int(record["hits10"])
        avg = "aggregate only"
        if model != "ensemble":
            values = [float(r[model]) for r in samples[group]]
            require(hits(values) == pair, (group, model))
            avg = f"{mean(values):.3f}"
        print(group, model, pair, record["ms"], avg)
    for group, records in samples.items():
        changes = [r["id"] for r in records if (float(r["yolo26m"]) >= 0.25)
                   != (float(r["adapted"]) >= 0.25)]
        print(group, "changed at 0.25:", *changes)
    for model in ("yolo26m", "adapted"):
        subset = [float(r[model]) for r in samples["A"] if r["id"] != "A02"]
        print("A excluding A02:", model, f"{hits(subset)[0] / len(subset):.1%}")


def training_metrics():
    rows = read_rows("epochs.csv")
    require([int(r["epoch"]) for r in rows] == list(range(1, 41)), "Epochs")
    best = max(rows, key=lambda row: float(row["map50_95"]))
    require(best["epoch"] == "28", "Selected epoch")
    for row in (rows[0], best, rows[-1]):
        print("Epoch", row["epoch"], "mAP50, mAP50-95:", row["map50"], row["map50_95"])


def event_counts():
    print("III. Mode | crossings | outside | observations | frames per second")
    base, ensemble = read_rows("events.csv")
    for row in (base, ensemble):
        fps = int(row["frames"]) / float(row["seconds"])
        print(row["mode"], row["crossings"], row["outside"], row["observations"], f"{fps:.1f}")
    change = int(ensemble["observations"]) / int(base["observations"]) - 1
    print(f"Change in observations: {change:+.1%}")


if __name__ == "__main__":
    groups = check_controls()
    scale_test(groups["A"])
    comparisons(groups)
    training_metrics()
    event_counts()
