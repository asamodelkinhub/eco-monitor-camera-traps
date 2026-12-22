"""Загрузка контрольной выборки и весов. Во время анализа сеть не нужна."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import re
from urllib.request import HTTPRedirectHandler, build_opener
from urllib.parse import urlsplit

MODEL = "yolox_s.onnx"
MODEL_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/" + MODEL
MODEL_HASH = "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063"
MODEL_SIZE = 35_858_002
BASE = "https://lilawildlife.blob.core.windows.net/lila-wildlife/snapshotserengeti-unzipped/"
MANIFEST = Path(__file__).with_name("demo.csv")


class SecureRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise ValueError("Перенаправление без HTTPS отклонено")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def verified(path, expected, limit):
    """Читаем ровно те байты, которые затем проверим и передадим модели."""
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError(f"Проверьте файл {path.name} и запустите assets.py")
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Контрольная сумма {path.name} не совпала")
    return data


def fetch(url, path, expected, limit):
    if path.exists():
        verified(path, expected, limit)
        return
    with build_opener(SecureRedirect).open(url, timeout=75) as response:
        content = response.read(limit + 1)
    if len(content) > limit or sha256(content).hexdigest() != expected:
        raise ValueError(f"Содержимое {path.name} отклонено")
    # Пишем только проверенные файлы, существующие не перезаписываем.
    with path.open("xb") as stream:
        stream.write(content)


def examples():
    with MANIFEST.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if not re.fullmatch(r"E\d{2}__\d{2}\.jpg", row["filename"]):
                raise ValueError("Некорректное имя кадра")
            if not re.fullmatch(r"S1/[A-Z0-9_/]+\.JPG", row["image"]):
                raise ValueError("Некорректный путь в архиве")
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Скачать также 69 кадров")
    parser.add_argument("--directory", type=Path, default=Path("assets"))
    args = parser.parse_args()
    dest = args.directory
    dest.mkdir(parents=True, exist_ok=True)
    fetch(MODEL_URL, dest / MODEL, MODEL_HASH, MODEL_SIZE)
    print("YOLOX-S проверена")
    if args.demo:
        folder = dest / "demo"
        folder.mkdir(exist_ok=True)
        for i, row in enumerate(examples(), 1):
            fetch(BASE + row["image"], folder / row["filename"], row["sha256"], 4 * 1024**2)
            if i % 10 == 0:
                print(f"Готово кадров: {i}")
        print("Набор для проверки готов")


if __name__ == "__main__":
    main()
