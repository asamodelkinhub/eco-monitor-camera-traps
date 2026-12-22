"""Пакетный поиск животных по сериям фотоловушек."""
import argparse
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
import re
import sys

from PIL import Image

from assets import examples, MODEL, MODEL_HASH, verified
from detector import Detector, TARGETS
from report import save_report

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def event_id(name):
    """Серия задаётся явно. При отсутствии суффикса кадр образует отдельное событие."""
    match = re.fullmatch(r"(.+)__\d+", Path(name).stem)
    return match[1] if match else name


def scan(folder, model, low):
    """Ошибка чтения одного снимка не должна останавливать проверку остальных."""
    if not folder.is_dir():
        raise ValueError("Укажите существующий каталог с кадрами")
    frames = []
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in VALID_EXTENSIONS:
            continue
        row = {"file": path.name, "event": event_id(path.name), "detections": [], "error": None}
        try:
            row["detections"] = [asdict(box) for box in model.detect(path, low)]
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
            row["error"] = type(error).__name__
        frames.append(row)
    if not frames:
        raise ValueError("Нет файлов JPG, JPEG или PNG")
    return frames


def aggregate(frames, high):
    groups = defaultdict(list)
    for frame in frames:
        groups[frame["event"]].append(frame)
    result = []
    for key, shots in groups.items():
        # В одной серии животное часто появляется в нескольких кадрах.
        # Для каждого вида берём лучшую оценку и кадр с этим наблюдением.
        best = {}
        peak = 0
        for shot in shots:
            peak = max(peak, sum(d["score"] >= high for d in shot["detections"]))
            for box in shot["detections"]:
                label, score = box["species"], box["score"]
                if label not in best or score > best[label]["score"]:
                    best[label] = {"score": score, "file": shot["file"]}
        errors = sum(bool(f["error"]) for f in shots)
        confirmed = sorted(label for label, hit in best.items() if hit["score"] >= high)
        status = "high" if confirmed else ("review" if best else "none")
        if errors == len(shots):
            status = "error"
        alerts = []
        if "elephant" in confirmed:
            alerts.append("Проверить появление слона")
        if peak >= 3:
            alerts.append(f"Проверить группу животных, рамок в одном кадре — {peak}")
        if errors:
            alerts.append(f"Проверить нечитаемые файлы, всего {errors}")
        result.append({"event": key, "frames": len(shots), "errors": errors,
                       "best": best, "peak": peak, "status": status, "alerts": alerts})
    return result


def evaluate(events, frames, folder, high, low):
    """Сверяемся с метками только после прогнозов и только на исходных кадрах."""
    rows = list(examples())
    if {r["filename"] for r in rows} != {f["file"] for f in frames} or any(f["error"] for f in frames):
        raise ValueError("Для --demo требуется полный контрольный набор без ошибок")
    truth = {}
    for row in rows:
        verified(folder / row["filename"], row["sha256"], 4 * 1024**2)
        truth[event_id(row["filename"])] = row["reference"]

    # Единица оценки — пара «серия, вид». Ошибка в виде даёт пропуск и ложный вызов.
    metrics = {}
    for name, threshold in (("priority", high), ("queue", low)):
        counts = {}
        for label in TARGETS:
            expected = {k for k, value in truth.items() if value == label}
            found = {e["event"] for e in events if e["best"].get(label, {}).get("score", 0) >= threshold}
            counts[label] = {"tp": len(found & expected), "fp": len(found - expected),
                             "fn": len(expected - found), "missed": sorted(expected - found)}
        total = {k: sum(v[k] for v in counts.values()) for k in ("tp", "fp", "fn")}
        tp, fp, fn = total.values()
        total["precision"] = tp / (tp + fp) if tp + fp else None
        total["recall"] = tp / (tp + fn) if tp + fn else None
        metrics[name] = {"threshold": threshold, "species": counts, "total": total}
    return metrics


def run(folder, model_path, output, low=0.20, high=0.60, demo=False, gallery=False):
    if not 0 < low < high <= 1:
        raise ValueError("Должно выполняться 0 < low < high ≤ 1")
    if output.exists():
        raise FileExistsError("Каталог результата уже существует. Выберите новый путь.")
    model = Detector(model_path)
    frames = scan(folder, model, low)
    events = aggregate(frames, high)
    report = {"model": "YOLOX-S 0.1.1rc0", "model_sha256": MODEL_HASH,
              "low": low, "high": high, "frames": frames, "events": events}
    if demo:
        report["evaluation"] = evaluate(events, frames, folder, high, low)
    save_report(report, output, folder if gallery else None)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True, help="Каталог JPG и PNG")
    cli.add_argument("--model", type=Path, default=Path("assets") / MODEL)
    cli.add_argument("--out", type=Path, required=True, help="Новый каталог для отчёта")
    cli.add_argument("--low", type=float, default=0.20, help="Порог проверки вручную")
    cli.add_argument("--high", type=float, default=0.60, help="Порог высокого приоритета")
    cli.add_argument("--demo", action="store_true", help="Сверить результат с demo.csv")
    cli.add_argument("--gallery", action="store_true", help="Локальные ссылки на кадры с рамками")
    args = cli.parse_args()
    try:
        report = run(args.input, args.model, args.out, args.low, args.high, args.demo, args.gallery)
    except (OSError, ValueError) as error:
        cli.error(str(error))
    print(f"Кадров {len(report['frames'])}, серий {len(report['events'])}")
    for event in report["events"]:
        for alert in event["alerts"]:
            print(f"[!] {ascii(event['event'])} — {alert}", file=sys.stderr)
    print("Отчёт сохранён в", args.out / "index.html")
    if any(f["error"] for f in report["frames"]):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
