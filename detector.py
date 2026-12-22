"""Поиск слонов, зебр и жирафов в одном кадре с помощью YOLOX-S."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

from assets import MODEL_HASH, MODEL_SIZE, verified

LABELS = {20: "elephant", 22: "zebra", 23: "giraffe"}  # Нумерация выходов YOLOX с нуля
TARGETS = tuple(LABELS.values())
SIZE = 640
MAX_PIXELS = 25_000_000


@dataclass(frozen=True)
class Detection:
    species: str
    score: float
    box: tuple[int, int, int, int]


def preprocess(path: Path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 20 * 1024**2:
        raise ValueError("Неподдерживаемый файл или размер более 20 МиБ")
    with Image.open(path, formats=("JPEG", "PNG")) as image:
        if image.width * image.height > MAX_PIXELS:
            raise ValueError("Снимок больше 25 мегапикселей")
        rgb = ImageOps.exif_transpose(image).convert("RGB")
    ratio = SIZE / max(rgb.size)
    size = tuple(max(1, int(side * ratio)) for side in rgb.size)
    thumb = rgb.resize(size, Image.Resampling.BILINEAR)
    # Релиз 0.1.1rc0 ожидает BGR в шкале 0…255, без вычитания среднего.
    batch = np.full((1, 3, SIZE, SIZE), 114, dtype=np.float32)
    batch[0, :, :size[1], :size[0]] = np.asarray(thumb)[:, :, ::-1].transpose(2, 0, 1)
    return batch, ratio, rgb.size


def grid():
    # От грубого положения ячейки переходим к координатам объекта через сдвиг сети.
    cells = [(x, y, stride) for stride in (8, 16, 32)
             for y in range(SIZE // stride) for x in range(SIZE // stride)]
    return np.asarray(cells, dtype=np.float32)


GRID = grid()


def suppress(boxes, scores, threshold=0.45):
    """Оставляем наиболее уверенную рамку в каждой группе дубликатов."""
    order = np.argsort(-scores, kind="stable")
    areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    while order.size:
        first = order[0]
        yield first
        rest = order[1:]
        start = np.maximum(boxes[first, :2], boxes[rest, :2])
        end = np.minimum(boxes[first, 2:], boxes[rest, 2:])
        overlap = np.prod(np.maximum(0, end - start), axis=1)
        union = areas[first] + areas[rest] - overlap
        order = rest[overlap / union <= threshold]


def decode(raw, ratio, size, low):
    if raw.shape != (8400, 85) or not np.isfinite(raw).all():
        raise ValueError("Неожиданный выход сети")
    classes = raw[:, 5:].argmax(axis=1)
    scores = raw[:, 4] * raw[np.arange(len(raw)), 5 + classes]
    indices = np.flatnonzero((scores >= low) & np.isin(classes, list(LABELS)))
    if not len(indices):
        return []

    stride = GRID[indices, 2:3]
    centers = (GRID[indices, :2] + raw[indices, :2]) * stride
    half = np.exp(raw[indices, 2:4]) * stride / 2
    corners = np.column_stack((centers - half, centers + half)) / ratio
    # Отбрасываем рамки, полностью попавшие на поле справа или снизу.
    boxes = np.rint(np.clip(corners, 0, size + size)).astype(int)
    valid = np.all(boxes[:, 2:] > boxes[:, :2], axis=1)
    indices, boxes = indices[valid], boxes[valid]
    return [
        Detection(LABELS[classes[indices[j]]], float(scores[indices[j]]), tuple(boxes[j].tolist()))
        for j in suppress(boxes, scores[indices])
    ]


class Detector:
    def __init__(self, path: Path):
        model = verified(path, MODEL_HASH, MODEL_SIZE)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.runtime = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])
        self.input = self.runtime.get_inputs()[0].name

    def detect(self, path: Path, low: float):
        batch, ratio, size = preprocess(path)
        raw = self.runtime.run(None, {self.input: batch})[0][0]
        return decode(raw, ratio, size, low)
