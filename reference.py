"""Generate the YOLO26x reference boxes for the daytime comparison."""

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

from rerun import (
    DAY_FRAMES,
    OFFSETS,
    box_writer,
    merge,
    predict,
    video_frames,
    write_boxes,
)


def main():
    parser = argparse.ArgumentParser()
    for name in ("teacher", "day1", "day2", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    opt = parser.parse_args()
    if not opt.teacher.is_file():
        parser.error("Provide a local YOLO26x weights file")
    torch.set_num_threads(5)
    model = YOLO(str(opt.teacher))
    if model.names[0] != "person" or model.model.yaml.get("scale") != "x":
        raise ValueError("Expected YOLO26x with class 0 = person")
    with opt.output.open("x") as stream:
        writer = box_writer(stream)
        for scene, path in [("C", opt.day1), ("D", opt.day2)]:
            for fid, image, tiles in video_frames(path, DAY_FRAMES):
                full = predict(model, [image], 1280, [(0, 0)])
                pieces = predict(model, tiles, 640, OFFSETS)
                write_boxes(writer, scene, fid, "yolo26x", merge(pieces + full))
                stream.flush()
                print(scene, fid, "complete", flush=True)


if __name__ == "__main__":
    main()
