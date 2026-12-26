"""Detection labels from the renderer's id images: boxes, masks, YOLO and COCO files.

Both renderers can say, for every pixel, which object it shows:

* ``renderer.read_instance_ids(scene, camera)`` -> (H, W) uint32. 0 = sky / nothing hit;
  every other value is a STABLE per-object id (the same object keeps its id across frames).
  Pin a specific id with ``renderer.set_instance_id(mesh, id)``.
* ``renderer.read_class_ids(scene, camera)`` -> (H, W) uint32, the 8-bit semantic class set
  with ``renderer.set_class_id(mesh, cls)`` (0 = unset).

These are exact, not estimated: a box computed from them is the tight box around the
VISIBLE pixels of an object (occluded parts are not in it, which is what detection datasets
mean by a box). Both images come from the same frame as the colour image when you read
them with ``renderer.read_aovs_typed(scene, camera, ["rgb", "instance_ids", ...])``, or
right after the same ``render()``.

The Vulkan renderer draws the id images at ``render_scale`` (0.67 by default) of the picture's
size: set ``renderer.render_scale = 1.0`` first and the boxes are in the picture's pixels. A
``Box`` knows the size of the image it was read from. YOLO labels are fractions of it and right
at any scale; ``draw_boxes`` scales the boxes to the picture; ``write_coco`` refuses boxes of
another size than the image it is given.

Box convention (one convention, everywhere in this module)
    ``x0, y0`` = column / row of the left-most / top-most pixel that belongs to the object,
    ``x1, y1`` = one PAST the right-most / bottom-most pixel (exclusive), in PIXEL-EDGE
    coordinates. So ``w = x1 - x0`` and ``h = y1 - y0`` are the pixel extents, a single
    pixel at column 5 has x0 = 5, x1 = 6, and the box drawn on pixel edges encloses exactly
    the object's pixels. This is also COCO's convention (bbox = [x0, y0, w, h] with the
    image's top-left corner at 0) and what YOLO's normalised centre / size refer to.
    To compare with an OpenCV projection (pixel CENTRES on integers) subtract 0.5:
    the projected extreme point of an object lies between x0 - 0.5 and x1 - 0.5.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

__all__ = ["Box", "instance_boxes", "masks", "draw_boxes", "write_yolo", "write_coco",
           "yolo_lines", "DatasetWriter"]


@dataclass
class Box:
    """One visible object. Coordinates: see the module docstring (x1, y1 exclusive)."""
    id: int
    cls: int
    x0: int
    y0: int
    x1: int
    y1: int
    pixels: int
    #: (width, height) of the id image the box was read from; None for a box made by hand.
    image_size: Optional[Tuple[int, int]] = field(default=None, compare=False, repr=False)

    def _check_size(self, width: int, height: int, what: str) -> None:
        if self.image_size is not None and tuple(self.image_size) != (int(width), int(height)):
            raise ValueError(
                f"{what}: box {self.id} was read from a {self.image_size[0]} x {self.image_size[1]} id image, "
                f"not from one of {int(width)} x {int(height)}. Set renderer.render_scale = 1.0 before "
                "rendering to get id images the size of the picture")

    @property
    def w(self) -> int:
        return self.x1 - self.x0

    @property
    def h(self) -> int:
        return self.y1 - self.y0

    def xywh(self):
        """COCO's [x, y, width, height]."""
        return [self.x0, self.y0, self.w, self.h]

    def yolo(self, width: int, height: int):
        """YOLO's normalised (cx, cy, w, h) in [0, 1]. ``width`` and ``height`` are the id image's."""
        self._check_size(width, height, "Box.yolo")
        return ((self.x0 + self.x1) / 2.0 / width, (self.y0 + self.y1) / 2.0 / height,
                self.w / width, self.h / height)


def instance_boxes(instance_ids: np.ndarray, class_ids: Optional[np.ndarray] = None, *,
                   min_pixels: int = 1) -> List[Box]:
    """Tight boxes around every instance id in an id image, sorted by id. Id 0 is skipped.

    ``class_ids`` (same shape) gives each box the class most of its pixels carry (the
    renderer gives an object one class, so this is just that class); without it ``cls`` is
    0. Objects with fewer than ``min_pixels`` visible pixels are dropped (tiny slivers are
    usually not worth a label; 1 keeps everything).

    Vectorised: one pass of ``np.unique`` plus per-id min / max reductions, no loop over
    pixels.
    """
    ids = np.asarray(instance_ids)
    if ids.ndim != 2:
        raise ValueError("instance_boxes: expected an (H, W) id image")
    H, W = ids.shape
    flat = ids.ravel()
    fg = np.flatnonzero(flat)
    if fg.size == 0:
        return []
    vals = flat[fg]
    uniq, inv, counts = np.unique(vals, return_inverse=True, return_counts=True)
    rows, cols = np.divmod(fg, W)
    n = uniq.size
    x0 = np.full(n, W, np.int64); y0 = np.full(n, H, np.int64)
    x1 = np.full(n, -1, np.int64); y1 = np.full(n, -1, np.int64)
    np.minimum.at(x0, inv, cols); np.minimum.at(y0, inv, rows)
    np.maximum.at(x1, inv, cols); np.maximum.at(y1, inv, rows)
    cls = np.zeros(n, np.int64)
    if class_ids is not None:
        cflat = np.asarray(class_ids).ravel()[fg].astype(np.int64)
        # majority class per instance
        pair = inv.astype(np.int64) * 256 + np.clip(cflat, 0, 255)
        pu, pc = np.unique(pair, return_counts=True)
        best = np.full(n, -1, np.int64)
        order = np.argsort(pc, kind="stable")
        for p_, c_ in zip(pu[order], pc[order]):  # loop over (id, class) pairs, not pixels
            best[p_ // 256] = p_ % 256
        cls = best
    out = []
    for k in range(n):
        if counts[k] < min_pixels:
            continue
        out.append(Box(int(uniq[k]), int(cls[k]), int(x0[k]), int(y0[k]),
                       int(x1[k]) + 1, int(y1[k]) + 1, int(counts[k]), (W, H)))
    return out


def masks(instance_ids: np.ndarray, ids: Optional[Iterable[int]] = None) -> Dict[int, np.ndarray]:
    """Boolean (H, W) mask per instance id (default: every non-zero id present)."""
    a = np.asarray(instance_ids)
    if ids is None:
        ids = [int(v) for v in np.unique(a) if v != 0]
    return {int(i): (a == i) for i in ids}


def draw_boxes(rgb: np.ndarray, boxes: Sequence[Box], *, thickness: int = 1,
               palette: Optional[Sequence] = None) -> np.ndarray:
    """A copy of ``rgb`` with each box's outline drawn ON its edge pixels (the outline's
    outer edge is the box's edge), colour by class. Boxes from an id image of another size
    are scaled to the picture. For looking, not for measuring."""
    img = np.array(rgb, np.uint8, copy=True)
    if img.ndim == 2:
        img = np.repeat(img[:, :, None], 3, 2)
    pal = palette or [(255, 64, 64), (64, 255, 64), (64, 160, 255), (255, 220, 0),
                      (255, 0, 255), (0, 255, 255), (255, 140, 0), (255, 255, 255)]
    H, W = img.shape[:2]
    t = int(thickness)
    for b in boxes:
        c = np.array(pal[b.cls % len(pal)], np.uint8)
        sx, sy = (W / b.image_size[0], H / b.image_size[1]) if b.image_size else (1.0, 1.0)
        x0, y0 = max(round(b.x0 * sx), 0), max(round(b.y0 * sy), 0)
        x1, y1 = min(round(b.x1 * sx), W), min(round(b.y1 * sy), H)
        img[y0:min(y0 + t, y1), x0:x1] = c
        img[max(y1 - t, y0):y1, x0:x1] = c
        img[y0:y1, x0:min(x0 + t, x1)] = c
        img[y0:y1, max(x1 - t, x0):x1] = c
    return img


def yolo_lines(boxes: Sequence[Box], width: int, height: int,
               class_map: Optional[Dict[int, int]] = None) -> List[str]:
    """YOLO label lines ``"<class> <cx> <cy> <w> <h>"``, normalised to [0, 1].

    YOLO class indices start at 0 and are contiguous; the renderer's class ids usually
    start at 1 (0 = unset). ``class_map`` maps renderer class -> YOLO index; boxes whose
    class is not in it are skipped. Without it the renderer's class id is written as is.
    """
    lines = []
    for b in boxes:
        c = b.cls if class_map is None else class_map.get(b.cls)
        if c is None:
            continue
        cx, cy, w, h = b.yolo(width, height)
        lines.append(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def write_yolo(path: Union[str, os.PathLike], boxes: Sequence[Box], width: int, height: int,
               class_map: Optional[Dict[int, int]] = None) -> Path:
    """Write one YOLO ``.txt`` label file (one line per box; empty file = no objects)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = yolo_lines(boxes, width, height, class_map)
    p.write_text("\n".join(lines) + ("\n" if lines else ""))
    return p


def write_coco(path: Union[str, os.PathLike], images: Sequence[dict],
               categories: Dict[int, str]) -> Path:
    """Write a COCO detection JSON.

    ``images`` is a list of ``{"file_name": str, "width": int, "height": int,
    "boxes": [Box, ...]}``; ``categories`` maps class id -> name. Each box becomes an
    annotation with ``bbox = [x0, y0, w, h]`` (pixel edges, top-left origin), ``area`` =
    the object's VISIBLE PIXEL COUNT (the segmentation area, as COCO defines it, not
    w * h), ``iscrowd = 0``. Image ids and annotation ids start at 1. Raises ValueError for
    boxes read from an id image of another size than ``width`` x ``height``.
    """
    imgs, anns = [], []
    aid = 1
    for k, im in enumerate(images, start=1):
        imgs.append({"id": k, "file_name": im["file_name"], "width": int(im["width"]),
                     "height": int(im["height"])})
        for b in im["boxes"]:
            if b.cls not in categories:
                continue
            b._check_size(im["width"], im["height"], f"write_coco: {im['file_name']}")
            anns.append({"id": aid, "image_id": k, "category_id": int(b.cls),
                         "bbox": [int(v) for v in b.xywh()], "area": int(b.pixels),
                         "iscrowd": 0, "instance_id": int(b.id)})
            aid += 1
    doc = {"images": imgs, "annotations": anns,
           "categories": [{"id": int(c), "name": n} for c, n in sorted(categories.items())]}
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, indent=1))
    return p


class DatasetWriter:
    """Write an Ultralytics-YOLO dataset folder as frames arrive.

    Layout::

        root/
          images/train/000000.png   images/val/...
          labels/train/000000.txt   labels/val/...
          dataset.yaml              (path, train, val, names)
          classes.txt               (one name per line, YOLO index order)

    ``classes`` maps the RENDERER's class id (what you passed to ``set_class_id``) to a
    name; YOLO indices are assigned in sorted class-id order (``yolo_index``).
    Every ``val_every``-th frame goes to ``val`` (deterministic, so a re-run splits the
    same way). A re-run into the same folder writes over the pictures there, and leaves those a
    longer run had more of; one whose ``val_every`` splits them another way is refused. Train with ``yolo detect train data=root/dataset.yaml``.
    """

    def __init__(self, root: Union[str, os.PathLike], classes: Dict[int, str], *,
                 val_every: int = 5, min_pixels: int = 16):
        self.root = Path(root)
        self.classes = dict(sorted(classes.items()))
        self.yolo_index = {c: i for i, c in enumerate(self.classes)}
        self.val_every = int(val_every)
        self.min_pixels = int(min_pixels)
        self.count = 0
        for split in ("train", "val"):
            (self.root / "images" / split).mkdir(parents=True, exist_ok=True)
            (self.root / "labels" / split).mkdir(parents=True, exist_ok=True)
        self._write_meta()

    def _write_meta(self):
        def quoted(s):                        # a JSON string is a YAML one; bare, `no` or `007` is not a string
            return json.dumps(str(s), ensure_ascii=False)
        names = list(self.classes.values())
        (self.root / "classes.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
        y = ["# Ultralytics YOLO dataset written by threepp.vision.labels.DatasetWriter",
             f"path: {quoted(self.root.resolve().as_posix())}", "train: images/train", "val: images/val",
             "names:"]
        y += [f"  {i}: {quoted(n)}" for i, n in enumerate(names)]
        (self.root / "dataset.yaml").write_text("\n".join(y) + "\n", encoding="utf-8")

    def add(self, rgb: np.ndarray, instance_ids: np.ndarray, class_ids: np.ndarray,
            split: Optional[str] = None) -> List[Box]:
        """Store one frame (PNG + label file). Returns the boxes written."""
        from threepp.capture import write_png  # stdlib + numpy PNG writer

        chosen = split is not None
        if not chosen:
            split = "val" if (self.val_every > 0 and self.count % self.val_every == self.val_every - 1) else "train"
        H, W = np.asarray(instance_ids).shape
        boxes = [b for b in instance_boxes(instance_ids, class_ids, min_pixels=self.min_pixels)
                 if b.cls in self.yolo_index]
        stem = f"{self.count:06d}"
        for other in {"train", "val"} - {split}:
            if not chosen and (self.root / "images" / other / f"{stem}.png").exists():
                raise ValueError(f"DatasetWriter: {self.root} holds {stem}.png in {other!r} from a run that split "
                                 f"its frames another way, and {split!r} would get it too. Delete the folder's "
                                 "images and labels, or write to a new folder")
        write_png(str(self.root / "images" / split / f"{stem}.png"), np.asarray(rgb)[:, :, :3])
        write_yolo(self.root / "labels" / split / f"{stem}.txt", boxes, W, H, self.yolo_index)
        self.count += 1
        return boxes
