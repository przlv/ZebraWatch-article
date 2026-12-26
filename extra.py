"""Reproduce the external checks without video, weights or other dependencies (Python 3.9+)."""

import csv
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
MODES = ("base", "tuned", "joint")


def read(name, data=DATA):
    with (data / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def require(ok, label):
    if not ok:
        raise ValueError(label)


def centres(points):
    """Match mutually closest centres in the same frame and discard overlapping squares."""

    def distance(a, b):
        return max(abs(a[0] - b[0]), abs(a[1] - b[1]))

    def nearest(p, others):
        ds = [distance(p, t) for t in others]
        if ds and min(ds) <= 15 and ds.count(min(ds)) == 1:
            return others[ds.index(min(ds))]
        return None

    a, b = points["one"], points["two"]
    both = []
    for p in a:
        q = nearest(p, b)
        if q is not None and nearest(q, a) == p:
            both.append(((p[0] + q[0]) / 2, (p[1] + q[1]) / 2))
    clean = [
        p
        for i, p in enumerate(both)
        if all(i == j or distance(p, q) >= 60 for j, q in enumerate(both))
    ]
    return both, sorted(clean)


def score(boxes, x, y, margin):
    return max(
        (p for bx, by, p in boxes if abs(bx - x) < margin and abs(by - y) < margin),
        default=0.0,
    )


def load_boxes(rows):
    boxes = defaultdict(list)
    for r in rows:
        mode = r["mode"]
        require(mode in MODES, mode)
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


def evaluate():
    boxes = load_boxes(read("repeat.csv"))
    marks = defaultdict(lambda: {"one": [], "two": []})
    for r in read("marks.csv"):
        key = r["scene"], int(r["frame"])
        points = marks[key][r["pass"]]
        if r["x"]:
            x, y = int(r["x"]), int(r["y"])
            require(480 <= x < 1440 and 270 <= y < 810 and (x, y) not in points, key)
            points.append((x, y))
    controls = read("controls.csv")
    frames = [t * 60 for t in range(30, 1171, 60)]
    require(set(marks) == {(s, f) for s in "CD" for f in frames}, "40 fixed frames")
    want = set(marks) | {("AB", int(r["frame"])) for r in controls}
    require(set(boxes) == {(s, f, m) for s, f in want for m in MODES}, "all runs")
    result = {}
    all_counts = {}
    for s in "CD":
        for v in ("one", "two"):
            print(s, v, sum(len(marks[s, f][v]) for f in frames))
        regions = []
        matched = 0
        squares = {}
        for f in frames:
            both, usable = centres(marks[s, f])
            squares[f] = both
            matched += len(both)
            regions.extend((f, x, y) for x, y in usable)
        print(
            s,
            "agreed:",
            matched,
            "isolated:",
            len(regions),
            "represented frames:",
            len({r[0] for r in regions}),
        )
        require(
            (matched, len(regions)) == {"C": (57, 19), "D": (49, 17)}[s],
            "square counts",
        )
        for t in (0.25, 0.10):
            for d in (30, 20, 10):
                total = tuple(
                    sum(match(squares[f], boxes[s, f, m], t, d) for f in frames)
                    for m in MODES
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
                a, b, c = sets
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
    for group in "AB":
        rows = [r for r in controls if r["id"][0] == group]
        for p in (0.25, 0.10):
            picked = []
            for m in MODES:
                ids = set()
                for r in rows:
                    x, y, w, h = [int(r[k]) for k in ("x", "y", "width", "height")]
                    if any(
                        x - 30 < bx < x + w + 30 and y - 30 < by < y + h + 30 and v >= p
                        for bx, by, v in boxes["AB", int(r["frame"]), m]
                    ):
                        ids.add(r["id"])
                picked.append(ids)
            a, b, c = picked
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
            )
            if p == 0.25:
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
        ("A", 0.25, 30): (14, 11, 14),
        ("A", 0.10, 30): (15, 12, 14),
        ("B", 0.25, 30): (11, 14, 14),
        ("B", 0.10, 30): (15, 16, 16),
        ("C", 0.25, 30): (19, 9, 19),
        ("D", 0.25, 30): (17, 14, 17),
    }
    for k, target in expected.items():
        require(result[k] == target, ("repeat or isolated", k))
    for k, target in {
        ("C", 0.25, 30): (54, 26, 53),
        ("D", 0.25, 30): (46, 34, 43),
        ("C", 0.25, 20): (53, 25, 52),
        ("D", 0.25, 20): (46, 33, 43),
        ("C", 0.10, 30): (55, 32, 55),
        ("D", 0.10, 30): (46, 37, 44),
    }.items():
        require(all_counts[k] == target, ("one-to-one", k))
    return result, all_counts


if __name__ == "__main__":
    evaluate()
