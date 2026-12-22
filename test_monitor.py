"""Проверки правил, декодирования и отчёта. Тесты не скачивают модель."""
from collections import Counter
from pathlib import Path
import unittest
from unittest.mock import Mock

import numpy as np

from assets import examples, verified
from detector import decode, suppress
from monitor import aggregate, event_id, run, scan
from report import dashboard, safe_cell


def shot(file, scores=(), failed=False):
    return {
        "event": event_id(file), "file": file, "error": "OSError" if failed else None,
        "detections": [{"species": k, "score": p} for k, p in scores]
    }


class DecoderTests(unittest.TestCase):
    def test_positions_and_class_indices(self):
        raw = np.zeros((8400, 85), dtype=np.float32)
        # Первая сетка, шаг 8. Центр (4, 4), размер 8×8, масштаб 1:2.
        raw[0, :5] = [0.5, 0.5, 0, 0, 0.8]
        raw[0, 5 + 20] = 0.75
        detection, = decode(raw, 0.5, (64, 64), 0.2)
        self.assertEqual(detection.species, "elephant")
        self.assertEqual(detection.box, (0, 0, 16, 16))
        self.assertAlmostEqual(detection.score, 0.60)

    def test_unsupported_class_and_threshold(self):
        raw = np.zeros((8400, 85), dtype=np.float32)
        raw[0, 4] = 0.9
        raw[0, 5 + 19] = 0.9
        raw[0, 5 + 20] = 0.7  # Второй по силе класс не должен вытеснять первый.
        raw[1, 4] = 0.25
        raw[1, 5 + 22] = 0.50
        self.assertEqual(decode(raw, 1, (640, 640), 0.2), [])

    def test_bad_output(self):
        with self.assertRaises(ValueError):
            decode(np.zeros((1, 85)), 1, (640, 640), 0.2)

    def test_nms(self):
        boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30]])
        self.assertEqual(list(suppress(boxes, np.array([0.7, 0.9, 0.6]))), [1, 2])


class EventTests(unittest.TestCase):
    def test_grouping_and_separate_files(self):
        self.assertEqual(event_id("cam1__002.jpg"), "cam1")
        self.assertNotEqual(event_id("a.png"), event_id("a.jpg"))

    def test_threshold_and_peak(self):
        a = shot("a__1.jpg", [("elephant", 0.6)] * 2)
        b = shot("a__2.jpg", [("elephant", 0.7)] * 3)
        row, = aggregate([a, b], 0.6)
        self.assertEqual((row["peak"], len(row["alerts"])), (3, 2))
        self.assertEqual(row["best"]["elephant"]["file"], "a__2.jpg")

    def test_low_priority_and_error(self):
        rows = aggregate([shot("a.jpg", [("zebra", 0.59)]), shot("b.jpg"),
                          shot("c.jpg", failed=True)], 0.60)
        self.assertEqual([e["status"] for e in rows], ["review", "none", "error"])

    def test_invalid_image_does_not_abort_batch(self):
        folder, model = Mock(), Mock()
        folder.iterdir.return_value = [Path("a.jpg"), Path("b.jpg"), Path("c.txt")]
        model.detect.side_effect = [OSError("broken"), []]
        rows = scan(folder, model, 0.2)
        self.assertEqual([row["error"] for row in rows], ["OSError", None])

    def test_invalid_threshold(self):
        with self.assertRaises(ValueError):
            run(Path("."), Path("none"), Path("out"), low=0.7, high=0.5)


class SafetyTests(unittest.TestCase):
    def test_external_text(self):
        self.assertEqual(safe_cell("=1+1"), "'=1+1")
        frames = [shot("<script>hi.jpg", [("zebra", 0.91)])]
        html = dashboard({"model": "m", "events": aggregate(frames, 0.6), "frames": frames,
                          "high": 0.6, "low": 0.2})
        self.assertNotIn("<script>", html)
        self.assertIn("&lt;script&gt;", html)
        self.assertNotIn("<img", html)

    def test_integrity(self):
        with self.assertRaises(ValueError):
            verified(Path(__file__), "0" * 64, 1_000_000)

    def test_sample_structure(self):
        rows = list(examples())
        self.assertEqual(len({r["filename"] for r in rows}), 69)
        labels = {event_id(r["filename"]): r["reference"] for r in rows}
        self.assertEqual(len(labels), 25)
        self.assertEqual(set(Counter(labels.values()).values()), {5})


if __name__ == "__main__":
    unittest.main()
