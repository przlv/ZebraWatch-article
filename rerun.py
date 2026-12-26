"""Fixed-schedule extra observations for the two other cameras and a repeat of the original controls.
Run locally on the provided source videos and detector weights. Detection coordinates only.
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO


def predict(det, imgs, side, offset):
    out = []
    results = det.predict(
        imgs,
        imgsz=side,
        classes=[0],
        iou=0.6,
        max_det=300,
        device="cpu",
        conf=0.05,
        verbose=False,
    )
    for result, (dx, dy) in zip(results, offset):
        for x, y, x2, y2, p, c in result.boxes.data.detach().cpu().numpy():
            out.append((x + dx, y + dy, x2 + dx, y2 + dy, p))
    return out


def merge(rows):
    if not rows:
        return []
    a = np.array(sorted(rows, key=lambda r: -r[-1]), dtype=np.float32)
    merged = []
    while len(a):
        top = a[0]
        wh = np.maximum(
            0, np.minimum(a[:, 2:4], top[2:4]) - np.maximum(a[:, :2], top[:2])
        )
        area = np.prod(a[:, 2:4] - a[:, :2], axis=1)
        same = np.prod(wh, axis=1) >= 0.5 * np.minimum(area[0], area)
        assert same[0]
        merged.append((*a[same, :2].min(axis=0), *a[same, 2:4].max(axis=0), top[-1]))
        a = a[~same]
    return merged


OFFSETS = [(x, y) for y in (0, 440) for x in (0, 512, 1024, 1280)]
DAY_FRAMES = [t * 60 for t in range(30, 1171, 60)]


def video_frames(path, frames):
    v = cv2.VideoCapture(str(path))
    try:
        if not v.isOpened() or v.get(cv2.CAP_PROP_FPS) != 60:
            raise ValueError(f"Expected 60 fps: {path}")
        for fid in frames:
            v.set(cv2.CAP_PROP_POS_FRAMES, fid)
            ok, image = v.read()
            if not (
                ok
                and image.shape[:2] == (1080, 1920)
                and v.get(cv2.CAP_PROP_POS_FRAMES) == fid + 1
            ):
                raise ValueError(f"Invalid frame {fid} in {path}")
            tiles = [image[y : y + 640, x : x + 640] for x, y in OFFSETS]
            yield fid, image, tiles
    finally:
        v.release()


def box_writer(stream):
    write = csv.writer(stream, lineterminator="\n")
    write.writerow(["scene", "frame", "mode", "x1", "y1", "x2", "y2", "score"])
    return write


def write_boxes(write, label, fid, mode, merged):
    if not merged:
        write.writerow([label, fid, mode, "", "", "", "", ""])
    for row in merged:
        write.writerow([label, fid, mode, *map(float, row)])


def main():
    parser = argparse.ArgumentParser()
    for name in ("base", "tuned", "night", "day1", "day2", "controls", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    opt = parser.parse_args()
    torch.set_num_threads(5)
    models = [YOLO(str(f)) for f in (opt.base, opt.tuned)]
    assert all(m.names[0] == "person" for m in models)
    with opt.controls.open() as f:
        night = [int(r["frame"]) for r in csv.DictReader(f)]
    with opt.output.open("x") as f:
        write = box_writer(f)
        for label, path, frames in [
            ("C", opt.day1, DAY_FRAMES),
            ("D", opt.day2, DAY_FRAMES),
            ("AB", opt.night, night),
        ]:
            for fid, image, tiles in video_frames(path, frames):
                full = [predict(m, [image], 1280, [(0, 0)]) for m in models]
                pieces = [predict(m, tiles, 640, OFFSETS) for m in models]
                # Keep detections fixed and change only which version supplies each input.
                for mode, i, j in [
                    ("base", 0, 0),
                    ("tuned", 1, 1),
                    ("joint", 1, 0),
                    ("reverse", 0, 1),
                ]:
                    write_boxes(write, label, fid, mode, merge(pieces[i] + full[j]))
                print(label, fid, "complete", flush=True)
                f.flush()


if __name__ == "__main__":
    main()
