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


def check_inputs(samples):
    """Compare full frames and fragments separately, before combining detections."""
    rows = read_rows("inputs.csv")
    expected_ids = [r["id"] for group in ("A", "B") for r in samples[group]]
    require([r["id"] for r in rows] == expected_ids, "Input sample IDs")
    columns = ("yolo26m_full", "yolo26m_fragments", "adapted_full", "adapted_fragments")
    scores = {r["id"]: {k: float(r[k]) for k in columns} for r in rows}
    for key, values in scores.items():
        require(all(0 <= v <= 1 for v in values.values()), key)
    expected_hits = {
        "A": [(12, 13), (13, 15), (12, 12), (11, 12)],
        "B": [(11, 14), (11, 13), (12, 14), (14, 16)],
    }
    for group, records in samples.items():
        counts = [hits([scores[r["id"]][column] for r in records]) for column in columns]
        print("III. Separate inputs", group, dict(zip(columns, counts)))
        require(counts == expected_hits[group], f"Single input counts in {group}")
    for row in read_rows("scale.csv"):
        column = {"full1280": "yolo26m_full", "t640@640": "yolo26m_fragments"}.get(row["mode"])
        if column:
            for r in samples["A"]:
                key = r["id"]
                require(scores[key][column] == float(row[key]), (key, column))

    # These are independent runs. Merging boxes can move their centres.
    for group, view, model, expected in (
        ("A", "full", "yolo26m", ["A09", "A18"]),
        ("B", "fragments", "adapted", ["B14", "B15", "B17"]),
    ):
        other = "adapted" if model == "yolo26m" else "yolo26m"
        changed = [r["id"] for r in samples[group]
                   if float(r[model]) >= 0.25 > float(r[other])]
        require(changed == expected, f"Changed detections in {group}")
        for key in changed:
            first = scores[key][f"{model}_{view}"]
            second = scores[key][f"{other}_{view}"]
            require(first >= 0.25 > second, (key, view))
            print(f"{key} {view} only: {model} {first:.2f}, {other} {second:.2f}")


def check_combinations(samples):
    """Keep the fragment model fixed and change only the full-frame model."""
    modes = {("adapted", "adapted"), ("adapted", "yolo26m"),
             ("adapted", "both"), ("both", "none")}
    runs = {}
    for row in read_rows("combinations.csv"):
        group, fragments, full = row["sample"], row["fragments"], row["full"]
        key = group, fragments, full
        require(group in samples and (fragments, full) in modes and key not in runs, key)
        pair = int(row["hits25"]), int(row["hits10"])
        require(0 <= pair[0] <= pair[1] <= len(samples[group]) and int(row["ms"]) > 0, key)
        runs[key] = pair
    require(len(runs) == len(samples) * len(modes), "Combination runs")
    table = {(r["sample"], r["model"]): (int(r["hits25"]), int(r["hits10"]))
             for r in read_rows("models.csv")}
    for group, expected in (("A", (2, 2)), ("B", (0, 0))):
        before = runs[group, "adapted", "adapted"]
        after = runs[group, "adapted", "yolo26m"]
        require(before == table[group, "adapted"], f"Adapted counts in {group}")
        require(after == table[group, "ensemble"], f"Ensemble counts in {group}")
        require(runs[group, "adapted", "both"] == after, f"Both models on full {group}")
        fragments_only = (13, 15) if group == "A" else (14, 16)
        require(runs[group, "both", "none"] == fragments_only, f"Both on fragments {group}")
        delta = tuple(b - a for a, b in zip(before, after))
        require(delta == expected, f"Full-frame model change in {group}")
        print(group, "adapted fragments, full frame adapted vs original at 0.25 / 0.10:",
              before, "vs", after, "change", delta)


def check_thresholds(samples):
    """Compare the same regions using the scores saved for individual models."""
    for name in ("A", "B"):
        rows = samples[name]
        for r in rows:
            require(all(float(r[k]) not in (0.10, 0.25)
                        for k in ("yolo26m", "adapted", "yolo26x")), r["id"])
        for threshold, counts in ((0.10, ((15, 12), (15, 17))), (0.22, ((14, 12), (14, 14))),
                                  (0.25, ((14, 12), (11, 14))), (0.30, ((13, 11), (11, 14))),
                                  (0.50, ((8, 11), (8, 13)))):
            base, tuned = ({r["id"] for r in rows if float(r[m]) >= threshold}
                           for m in ("yolo26m", "adapted"))
            require((len(base), len(tuned)) == counts["AB".index(name)], (name, threshold))
            if name == "B" and threshold == 0.22:
                require(base == tuned, "Same regions at 0.22 (rounded scores)")
                at_cutoff = {r["id"] for r in rows if float(r["yolo26m"]) == threshold}
                require(at_cutoff == {"B14", "B15", "B17"}, "Rounded scores at 0.22")
            if name == "B" and threshold == 0.25:
                teacher = {r["id"] for r in rows if float(r["yolo26x"]) >= threshold}
                require(teacher - tuned == {"B05"} and tuned - teacher == {"B15"},
                        "Equal counts but different regions at 0.25")
                print("B at 0.25, labelling vs tuned: shared", len(teacher & tuned),
                      "only labelling", sorted(teacher - tuned), "only tuned", sorted(tuned - teacher))
            if name == "B" and threshold in (0.10, 0.25):
                added = {"B02", "B03"} if threshold == 0.10 else {"B14", "B15", "B17"}
                require(tuned - base == added and base <= tuned, threshold)
            print(name, f"at {threshold:.2f}:", len(base), "vs", len(tuned),
                  "only before", sorted(base - tuned), "only after", sorted(tuned - base))
    inputs = read_rows("inputs.csv")
    full, tuned, tiles = ({r["id"] for r in inputs if r["id"].startswith("A") and float(r[col]) >= 0.25}
                          for col in ("yolo26m_full", "adapted_full", "adapted_fragments"))
    require(len(full) == len(tuned) == 12 and full - tuned == {"A09", "A18"}, "Full frame A")
    require(tuned - full == {"A03", "A19"} and tuned - full <= tiles, "Complementary detections")

    used = [int(r["frame"]) for r in read_rows("frame_usage.csv")]
    distances = [min(abs(int(r["frame"]) - f) for f in used) for rows in samples.values() for r in rows]
    other = [d for d in distances if d]
    require(len(other) == 31 and min(other) == 6 and max(other) == 54, "Nearest frame")
    print("Non-identical frames:", len(other), "nearest time range (s):",
          min(other) / 60, max(other) / 60)


def sensitivity(samples):
    """Report differences on the complete grid, using saved two-decimal scores only."""
    excluded = {r["frame"] for r in read_rows("frame_usage.csv")}
    for name in "AB":
        rows = samples[name]
        sets = {
            "all": rows,
            "without shared frames": [r for r in rows if r["frame"] not in excluded],
        }
        for kind, subset in sets.items():
            less, same, more = [], [], []
            for p in range(10, 51):
                base, tuned = ({r["id"] for r in subset if float(r[m]) >= p / 100}
                               for m in ("yolo26m", "adapted"))
                target = less if len(tuned) < len(base) else more if len(tuned) > len(base) else same
                target.append(p)
                if name == "B" and kind == "all" and p in (21, 22):
                    require(base == tuned and len(base) == 14, (name, p))
            print(name, kind, "thresholds in hundredths, less/equal/more:", less, same, more)
            expected = {
                ("A", "all"): (list(range(10, 42)), list(range(42, 49)), [49, 50]),
                ("B", "all"): ([], [21, 22], list(range(10, 21)) + list(range(23, 51))),
                ("A", "without shared frames"): (list(range(10, 49)), [49], [50]),
                ("B", "without shared frames"): ([], list(range(16, 23)), list(range(10, 16)) + list(range(23, 51))),
            }
            require((less, same, more) == expected[name, kind], (name, kind))
        # Descriptive, post hoc check of the rightmost sixth of a 1920-pixel frame.
        right = {r["id"] for r in rows if int(r["x"]) >= 1600}
        require(right == ({"A09", "A10", "A18"} if name == "A" else set()), name)
        require(all(int(r["x"]) + int(r["width"]) <= 1600 for r in rows if r["id"] not in right), name)
        if name == "A":
            for p, expected in ((0.10, right), (0.25, {"A09", "A18"})):
                base, tuned = ({r["id"] for r in rows if float(r[m]) >= p} for m in ("yolo26m", "adapted"))
                require(base - tuned == expected and not tuned - base, ("edge", p))
                print("A", p, "lost at right:", sorted(expected), "other 18 unchanged:", len(base - right))


def check_label_audit():
    """Summarise measured mask coverage of each saved label, including empty tiles."""
    audit = read_rows("label_audit.csv")
    expected = {(r["split"], int(r["frame"])): int(r["fragments"]) for r in read_rows("frame_usage.csv")}
    actual, seen = {}, set()
    tracks = {"train": set(), "val": set()}
    for kind, counts in (("train", (2242, 1888, 56, 2, 1, 73, 52, 7)),
                         ("val", (773, 689, 10, 2, 0, 16, 2, 0))):
        rows = [r for r in audit if r["split"] == kind]
        extra, total, altered = [], [], 0
        for r in rows:
            key = kind, int(r["frame"])
            tile = key, int(r["left"]), int(r["top"])
            require(tile not in seen and 0 <= tile[1] <= 1280 and 0 <= tile[2] <= 440, tile)
            seen.add(tile)
            actual[key] = actual.get(key, 0) + 1
            added = int(r["extra_px"])
            require(0 <= added <= 640 * 640, tile)
            altered += int(added > 0)
            ids = r["label_tracks"].split()
            tracks[kind].update(ids)
            a = list(map(float, r["extra_label_percent"].split()))
            b = list(map(float, r["all_label_percent"].split()))
            require(len(ids) == len(a) == len(b), tile)
            require(all(0 <= x <= y <= 100 and (x == 0 or added) for x, y in zip(a, b)), tile)
            extra.extend(a)
            total.extend(b)
        found = (len(rows), len(total), altered, sum(v > 0 for v in extra), extra.count(100),
                 sum(v > 0 for v in total), sum(v >= 50 for v in total), total.count(100))
        require(found == counts, (kind, found))
        print(kind, "tiles, labels, extra masks, touched/covered by extra, touched/half/full overall:", found)
    require(len(seen) == len(audit) and actual == expected, "Tile counts by frame")
    common = tracks["train"] & tracks["val"]
    require(common == {"2784", "2789"}, "Shared label tracks")
    print("Automatic track IDs represented on both sides of the time split:", sorted(common))



def check_tracked_regions(samples):
    """Match tracked box centres to the controls within the 123-second video run."""
    first, last = 987 * 60, 1110 * 60
    controls = {int(r["frame"]): r for group in samples.values() for r in group
                if first <= int(r["frame"]) <= last}
    require(sorted(r["id"] for r in controls.values()) == [f"B{i:02}" for i in range(1, 15)],
            "Controls in the video run")
    require(all((frame - first) % 2 == 0 for frame in controls), "Detector update frames")
    modes = ("yolo26m", "ensemble")
    boxes = {(mode, f): {} for mode in modes for f in controls}
    empty = set()
    fields = ("x", "y", "width", "height")
    for row in read_rows("tracked_regions.csv"):
        key = row["mode"], int(row["mot_frame"]) - 1  # MOT numbers frames from 1
        require(key in boxes and key not in empty, key)
        if not row["track"]:
            require(not boxes[key] and all(row[k] == "" for k in fields), key)
            empty.add(key)  # No tracks anywhere in this frame
            continue
        track = int(row["track"])
        require(track > 0 and track not in boxes[key], key)
        x, y, w, h = (float(row[k]) for k in fields)
        require(0 <= x < x + w <= 1920 and 0 <= y < y + h <= 1080, key)
        boxes[key][track] = (x + w / 2, y + h / 2)

    require(all(v or k in empty for k, v in boxes.items()), "Missing video frames")
    for mode, count in zip(modes, (60, 65)):
        require(sum(len(boxes[mode, f]) for f in controls) == count, mode)
    for margin in (0, 10, 20, 30):
        hits_by_mode = {mode: {} for mode in modes}
        for (mode, frame), tracks in boxes.items():
            r = controls[frame]
            x, y, w, h = (int(r[k]) for k in fields)
            found = {track for track, (cx, cy) in tracks.items()
                     if x - margin < cx < x + w + margin and y - margin < cy < y + h + margin}
            if found:
                hits_by_mode[mode][r["id"]] = found
        base, joint = (set(hits_by_mode[m]) for m in modes)
        expected = {"B04", "B14"} if margin == 0 else {"B03", "B04", "B14"}
        require(len(base) == (6 if margin == 0 else 9) and base <= joint
                and joint - base == expected, f"Tracked regions at {margin} px")
        print(f"Tracked regions at {margin} px, out of {len(controls)}:",
              len(base), "vs", len(joint), "added:", *sorted(joint - base))
    # All B controls were hits in the joint still-image test. Only for this
    # saturated count can we infer a subset without a per-region joint log.
    summary = next(r for r in read_rows("models.csv") if r["sample"] == "B" and r["model"] == "ensemble")
    require(int(summary["hits10"]) == len(samples["B"]), "Joint stills must cover all B at 0.10")
    still_missing = {r["id"] for r in controls.values() if float(r["yolo26m"]) < 0.10}
    require(still_missing == {"B02", "B03"}, "Additional still-frame hits")
    require(still_missing & (joint - base) == {"B03"}, "Shared extra hit")
    used = {r["frame"] for r in read_rows("frame_usage.csv")}
    reduced = {r["id"] for r in samples["B"] if r["frame"] not in used}
    video = {r["id"] for r in controls.values()}
    require(len(video & reduced) == 11, "Overlap of B subsets")
    print("IV. B01-B14 at 0.10, separate frames:", len(video - still_missing), len(video),
          "video:", len(base), len(joint), "common additional hit:", sorted(still_missing & (joint-base)))
    same_track = [hits_by_mode["ensemble"][k] for k in ("B01", "B06", "B11", "B14")]
    require(len(set.intersection(*same_track)) == 1, "One track shared by four controls")
    for mode, by_region in hits_by_mode.items():
        print(mode, "track IDs at 30 px:", {k: sorted(v) for k, v in by_region.items()})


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
    print("Supplement. Mode | road occupancy episodes | outside | track entries incl. repeats | frames per second")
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
    change("Separate video, outside the article. Frame time with pose estimation", times["on"], times["off"])


if __name__ == "__main__":
    groups = check_controls()
    scale_test(groups["A"])
    comparisons(groups)
    check_inputs(groups)
    check_combinations(groups)
    compare_without_shared_frames(groups)
    check_thresholds(groups)
    sensitivity(groups)
    check_label_audit()
    check_tracked_regions(groups)
    training_metrics()
    event_counts()
    pose_cost()
