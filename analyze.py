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


def change(label, value, baseline):
    require(baseline > 0, label)
    print(f"{label}: {(value / baseline - 1):+.1%}")


def hits(scores):
    return tuple(sum(value >= t for value in scores) for t in (0.25, 0.10))


def check_controls():
    controls = read_rows("controls.csv")
    samples = {k: [r for r in controls if r["id"].startswith(k)] for k in "AB"}
    require(len(controls) == 38, "Expected 38 samples")
    require(len({int(r["frame"]) for r in controls}) == 38, "Expected 38 distinct frames")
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
    rows = read_rows("scale.csv")
    require([r["mode"] for r in rows] == [
        "full1280", "t640@640", "t640@640", "t640@960", "t640@1280",
        "t640@640+clahe", "t640@640+full"
    ], "Scale modes")
    for row in rows:
        values = [float(row[r["id"]]) for r in early]
        if row["mode"] == "t640@640+full":
            require(values == [float(r["yolo26m"]) for r in early], "YOLO26m scores")
        results.append(hits(values))
        print(row["mode"], results[-1], row["ms"])
    require(results == [(12, 13), (13, 15), (13, 15), (9, 12), (8, 11), (11, 12), (14, 15)], "Table I")
    change("Input 1280 vs 640 at 0.25", results[4][0], results[1][0])
    change("Additional full frame at 0.25", results[-1][0], results[1][0])


def comparisons(samples):
    print("II. Set | detector | hits at 0.25 / 0.10 | ms | mean score")
    rows = read_rows("models.csv")
    require(len(rows) == 8, "Table II")
    counts = {}
    for record in rows:
        group, model = record["sample"], record["model"]
        pair = int(record["hits25"]), int(record["hits10"])
        require(0 <= pair[0] <= pair[1] <= len(samples[group]), (group, model))
        require((group, model) not in counts, (group, model))
        counts[group, model] = pair
        avg = "aggregate only"
        if model != "ensemble":
            values = [float(r[model]) for r in samples[group]]
            require(hits(values) == pair, (group, model))
            avg = f"{mean(values):.3f}"
        print(group, model, pair, record["ms"], avg)
    for group, records in samples.items():
        base = counts[group, "yolo26m"]
        for model in ("adapted", "ensemble"):
            for i, threshold in enumerate((0.25, 0.10)):
                change(f"{group} {model} vs YOLO26m at {threshold:.2f}",
                       counts[group, model][i], base[i])
        changes = [r["id"] for r in records if (float(r["yolo26m"]) >= 0.25)
                   != (float(r["adapted"]) >= 0.25)]
        print(group, "changed at 0.25:", *changes)
    change("Both periods, adapted vs YOLO26m at 0.25",
           sum(counts[g, "adapted"][0] for g in samples),
           sum(counts[g, "yolo26m"][0] for g in samples))
    for model in ("yolo26m", "adapted"):
        subset = [float(r[model]) for r in samples["A"] if r["id"] != "A02"]
        print("A excluding A02:", model, f"{hits(subset)[0] / len(subset):.1%}")


def compare_without_shared_frames(samples):
    """Exclude a whole frame even if only a different part of it was used."""
    used = set()
    totals = {"train": 0, "val": 0}
    for row in read_rows("frame_usage.csv"):
        frame, split, fragments = int(row["frame"]), row["split"], int(row["fragments"])
        require(0 <= frame < 74070 and frame not in used, f"Frame {frame}")
        require(split == ("train" if frame < 987.4 * 60 else "val"), f"Split {frame}")
        require(1 <= fragments <= 8, f"Fragments {frame}")
        used.add(frame)
        totals[split] += fragments
    require(totals == {"train": 2242, "val": 773}, "Training and validation fragments")

    expected = {"A": (["A02", "A10", "A17", "A19"], 13, 11),
                "B": (["B01", "B05", "B10"], 9, 12)}
    for group, records in samples.items():
        excluded = [r["id"] for r in records if int(r["frame"]) in used]
        kept = [r for r in records if int(r["frame"]) not in used]
        ids, before, after = expected[group]
        require(excluded == ids, f"Shared frames in {group}")
        print(group, "excluded samples:", *excluded)
        for model, count in (("yolo26m", before), ("adapted", after)):
            result = hits([float(r[model]) for r in kept])
            require(result[0] == count, f"Hits without shared frames in {group} for {model}")
            print(group, model, "hits at 0.25 / 0.10:", result, "out of", len(kept))


def training_metrics():
    rows = read_rows("epochs.csv")
    require([int(r["epoch"]) for r in rows] == list(range(1, 41)), "Epochs")
    best = max(rows, key=lambda row: float(row["map50_95"]))
    require(best["epoch"] == "28", "Selected epoch")
    change("Final vs best epoch, mAP50-95", float(rows[-1]["map50_95"]), float(best["map50_95"]))
    for row in (rows[0], best, rows[-1]):
        print("Epoch", row["epoch"], "mAP50, mAP50-95:", row["map50"], row["map50_95"])


def event_counts():
    print("III. Mode | crossings | outside | track entries incl. repeats | frames per second")
    base, ensemble = read_rows("events.csv")
    require(base["mode"] == "yolo26m" and ensemble["mode"] == "ensemble", "Event modes")
    require(int(base["frames"]) == int(ensemble["frames"]) > 0, "Frame counts")
    for row in (base, ensemble):
        require(0 <= int(row["outside"]) <= int(row["crossings"]), row["mode"])
        fps = int(row["frames"]) / float(row["seconds"])
        print(row["mode"], row["crossings"], row["outside"], row["observations"], f"{fps:.1f}")
    change("Track entries including repeats", int(ensemble["observations"]), int(base["observations"]))
    change("Frames per second", int(ensemble["frames"]) / float(ensemble["seconds"]),
           int(base["frames"]) / float(base["seconds"]))


def pose_cost():
    times = {row["pose"]: float(row["ms_per_frame"]) for row in read_rows("pose.csv")}
    change("Frame time with pose estimation", times["on"], times["off"])


if __name__ == "__main__":
    groups = check_controls()
    scale_test(groups["A"])
    comparisons(groups)
    compare_without_shared_frames(groups)
    training_metrics()
    event_counts()
    pose_cost()
