"""Reproduce the external checks without video, weights or other dependencies (Python 3.9+)."""

import csv
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
MODES = ("base", "tuned", "joint", "reverse")


def read(name, data=DATA):
    with (data / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def require(ok, label):
    if not ok:
        raise ValueError(label)


def centres(detections):
    """Select reference centres once, independently of the test mode and its cutoff."""
    selected = [
        (x, y)
        for x, y, p in detections
        if p >= 0.25 and 480 <= x < 1440 and 270 <= y < 810
    ]
    isolated = [
        (x, y)
        for i, (x, y) in enumerate(selected)
        if all(
            i == j or max(abs(x - u), abs(y - v)) >= 60
            for j, (u, v) in enumerate(selected)
        )
    ]
    return selected, isolated


def score(boxes, x, y, margin):
    return max(
        (p for bx, by, p in boxes if abs(bx - x) < margin and abs(by - y) < margin),
        default=0.0,
    )


def load_boxes(rows, modes=MODES):
    boxes = defaultdict(list)
    for r in rows:
        mode = r["mode"]
        require(mode in modes, mode)
        key = (r["scene"], int(r["frame"]), mode)
        target = boxes[key]
        if r["score"]:
            x, y, x2, y2, p = (float(r[k]) for k in ("x1", "y1", "x2", "y2", "score"))
            require(0 <= x < x2 <= 1920 and 0 <= y < y2 <= 1080 and 0.05 <= p <= 1, key)
            target.append(((x + x2) / 2, (y + y2) / 2, p))
    return boxes


def match(points, boxes, threshold, radius):
    """Maximum number of one-to-one square/box matches for one frame."""
    edges = [
        [
            j
            for j, (u, v, p) in enumerate(boxes)
            if p >= threshold and max(abs(x - u), abs(y - v)) < radius
        ]
        for x, y in points
    ]
    owner = {}

    def place(i, seen):
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owner or place(owner[j], seen):
                owner[j] = i
                return True
        return False

    return sum(place(i, set()) for i in range(len(points)))


def region_scores(rows, boxes, margin):
    scores = {}
    for r in rows:
        x, y, w, h = [int(r[k]) for k in ("x", "y", "width", "height")]
        for m in MODES:
            scores[r["id"], m] = max(
                (
                    v
                    for bx, by, v in boxes["AB", int(r["frame"]), m]
                    if x - margin < bx < x + w + margin
                    and y - margin < by < y + h + margin
                ),
                default=0.0,
            )
    return scores


def evaluate():
    print("Order of modes:", MODES)
    boxes = load_boxes(read("repeat.csv"))
    reference = load_boxes(read("reference.csv"), ("yolo26x",))
    marks = {(s, f): values for (s, f, _), values in reference.items()}
    controls = read("controls.csv")
    frames = [t * 60 for t in range(30, 1171, 60)]
    require(set(marks) == {(s, f) for s in "CD" for f in frames}, "40 fixed frames")
    want = set(marks) | {("AB", int(r["frame"])) for r in controls}
    require(set(boxes) == {(s, f, m) for s, f in want for m in MODES}, "all runs")
    result = {}
    all_counts = {}
    for s in "CD":
        regions = []
        count = 0
        squares = {}
        for f in frames:
            selected, usable = centres(marks[s, f])
            squares[f] = selected
            count += len(selected)
            regions.extend((f, x, y) for x, y in usable)
        print(
            s,
            "reference:",
            count,
            "isolated:",
            len(regions),
            "represented frames:",
            len({r[0] for r in regions}),
        )
        require(
            (count, len(regions)) == {"C": (87, 26), "D": (67, 26)}[s],
            "square counts",
        )
        for t in (0.25, 0.10):
            for d in (30, 20, 10):
                per_frame = {
                    f: tuple(match(squares[f], boxes[s, f, m], t, d) for m in MODES)
                    for f in frames
                }
                total = tuple(map(sum, zip(*per_frame.values())))
                if t == 0.25 and d == 30:
                    changes = {
                        f // 60: a - c
                        for f, (a, _, c, _) in per_frame.items()
                        if a != c
                    }
                    require(
                        changes
                        == {"C": {870: 2}, "D": {90: 1, 510: 1, 930: 1, 1050: 1}}[s],
                        ("base minus joint by time (s)", s),
                    )
                    print(
                        s,
                        "base minus joint by time (s):",
                        changes,
                        "frames with reference regions:",
                        sum(bool(v) for v in squares.values()),
                    )
                all_counts[s, t, d] = total
                print(s, t, d, "all, without reusing boxes:", total)
                sets = [
                    {
                        (f, x, y)
                        for f, x, y in regions
                        if score(boxes[s, f, m], x, y, d) >= t
                    }
                    for m in MODES
                ]
                a, b, c, _ = sets
                if t == 0.25 and d == 30:
                    require(c == a if s == "C" else c < a, ("isolated areas", s))
                result[s, t, d] = tuple(map(len, sets))
                print(
                    s,
                    t,
                    d,
                    len(regions),
                    result[s, t, d],
                    "lost/gained:",
                    len(a - b),
                    len(b - a),
                    "joint vs base lost/gained:",
                    len(a - c),
                    len(c - a),
                )
    used = {int(r["frame"]) for r in read("frame_usage.csv")}
    for group in "AB":
        rows = [r for r in controls if r["id"][0] == group]
        for margin in (0, 10, 20, 30):
            scores = region_scores(rows, boxes, margin)
            marked = [
                {r["id"] for r in rows if scores[r["id"], m] >= 0.25} for m in MODES
            ]
            counts = tuple(map(len, marked))
            if group == "A":
                totals, extra = {
                    0: ((9, 8, 9, 9), set()),
                    10: ((12, 10, 12, 11), {"A20"}),
                    20: ((14, 11, 14, 12), {"A09", "A20"}),
                    30: ((14, 11, 14, 12), {"A09", "A20"}),
                }[margin]
            else:
                totals = (8, 11, 11, 10) if margin == 0 else (11, 14, 14, 13)
                extra = {"B14"}
            require(counts == totals, ("area margins", group, margin))
            require(
                marked[2] >= marked[3] and marked[2] - marked[3] == extra,
                ("joint vs reverse", group, margin),
            )
            print(
                group,
                "0.25 margin",
                margin,
                counts,
                "joint only vs reverse:",
                sorted(extra),
            )
        scores = region_scores(rows, boxes, 30)
        for (area, m), target in {
            ("A20", "joint"): 0.273,
            ("A20", "reverse"): 0.248,
            ("A20", "tuned"): 0.245,
            ("B02", "tuned"): 0.098,
        }.items():
            if area.startswith(group):
                value = scores[area, m]
                require(round(value, 3) == target, ("reported confidence", area, m))
                print("Score", area, m, value)
        for p in (0.25, 0.10):
            picked = [{r["id"] for r in rows if scores[r["id"], m] >= p} for m in MODES]
            rounded = [
                {r["id"] for r in rows if round(scores[r["id"], m], 2) >= p}
                for m in MODES
            ]
            gained = {
                m: sorted(q - r) for m, q, r in zip(MODES, rounded, picked) if q != r
            }
            expected_rounding = {
                ("A", 0.25): {"tuned": ["A20"], "reverse": ["A20"]},
                ("B", 0.10): {"tuned": ["B02"], "joint": ["B02"]},
            }
            require(
                all(r <= q for q, r in zip(rounded, picked))
                and gained == expected_rounding.get((group, p), {}),
                ("rounding", group, p),
            )
            print(
                group,
                p,
                "after rounding to hundredths:",
                tuple(map(len, rounded)),
                "added:",
                gained,
            )
            a, b, c, reverse = picked
            result[group, p, 30] = tuple(map(len, picked))
            print(
                group,
                "CPU repeat",
                p,
                result[group, p, 30],
                "joint vs base -",
                sorted(a - c),
                "+",
                sorted(c - a),
                "joint vs tuned -",
                sorted(b - c),
                "+",
                sorted(c - b),
                "joint only vs reverse",
                sorted(c - reverse),
                "reverse only vs joint",
                sorted(reverse - c),
            )
            expected_diff = {
                ("A", 0.25): ({"A09", "A20"}, set()),
                ("B", 0.25): ({"B14"}, set()),
                ("A", 0.10): (set(), {"A10"}),
                ("B", 0.10): ({"B03"}, set()),
            }
            require(
                (c - reverse, reverse - c) == expected_diff[group, p],
                ("swapped models", group, p),
            )
            if p == 0.25:
                changed = {
                    r["id"]
                    for r in rows
                    if (float(r["yolo26m"]) >= p) != (float(r["adapted"]) >= p)
                }
                expected_changes = {"A": {"A09", "A18"}, "B": {"B14", "B15", "B17"}}
                require(
                    changed == expected_changes[group], ("first run changes", group)
                )
                require(
                    changed <= c
                    and changed - reverse == {"A": {"A09"}, "B": {"B14"}}[group],
                    ("retained changes", group),
                )
                print(
                    group,
                    "areas changed in first run:",
                    sorted(changed),
                    "joint / reverse hits:",
                    len(changed & c),
                    len(changed & reverse),
                )
                excluded = {r["id"] for r in rows if int(r["frame"]) in used}
                held = tuple(len(ids - excluded) for ids in picked)
                require(
                    held == {"A": (13, 10, 13, 11), "B": (9, 12, 12, 11)}[group],
                    ("excluding shared frames", group),
                )
                print(group, "CPU without shared frames:", held)
                require(c == (a if group == "A" else b), ("matched sets", group))
            for col, q in zip(("yolo26m", "adapted"), (a, b)):
                diff = q ^ {r["id"] for r in rows if float(r[col]) >= p}
                expected = {
                    ("adapted", "A", 0.25): {"A20"},
                    ("adapted", "B", 0.10): {"B02"},
                }
                require(diff == expected.get((col, group, p), set()), (col, group, p))
                print("difference vs original", col, sorted(diff))
    expected = {
        ("A", 0.25, 30): (14, 11, 14, 12),
        ("A", 0.10, 30): (15, 12, 14, 15),
        ("B", 0.25, 30): (11, 14, 14, 13),
        ("B", 0.10, 30): (15, 16, 16, 15),
        ("C", 0.25, 30): (23, 13, 23, 23),
        ("D", 0.25, 30): (23, 18, 22, 21),
    }
    for k, target in expected.items():
        require(result[k] == target, ("repeat or isolated", k))
    for k, target in {
        ("C", 0.25, 30): (82, 39, 80, 81),
        ("D", 0.25, 30): (61, 46, 57, 58),
        ("C", 0.25, 20): (82, 39, 79, 81),
        ("D", 0.25, 20): (61, 45, 57, 57),
        ("C", 0.10, 30): (84, 47, 84, 82),
        ("D", 0.10, 30): (63, 51, 61, 62),
    }.items():
        require(all_counts[k] == target, ("one-to-one", k))
    return result, all_counts


if __name__ == "__main__":
    evaluate()
