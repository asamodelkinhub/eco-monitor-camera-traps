"""Локальный отчёт без исходных фотографий, веб-скриптов и внешних запросов."""
from collections import Counter
import csv
from html import escape
import json
from pathlib import Path
from urllib.parse import quote
import os

from PIL import Image

NAMES = {"elephant": "Слон", "zebra": "Зебра", "giraffe": "Жираф"}
STATUS = {"high": "Приоритет", "review": "На проверку", "none": "Нет сигнала", "error": "Ошибка"}
STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f4f4ee;color:#1d3937;font:16px/1.5 system-ui,sans-serif}
main{max-width:1120px;margin:auto;padding:3rem 5%}header{border-top:5px solid #19483f;padding:1.3rem 0}
small,th{text-transform:uppercase;letter-spacing:.08em;font-size:.74rem}
h1,h2{letter-spacing:-.035em;line-height:1.15}h1{font-size:clamp(2rem,5vw,3.4rem);margin:.6rem 0}
h2{margin:2rem 0 1rem}p{max-width:76ch}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(135px,1fr));gap:.7rem}
article{background:white;padding:1rem;border-bottom:3px solid #a0b1a7}article b{font-size:2.3rem;display:block}
article.high{background:#19483f;color:white}article.review{border-color:#b76118}
aside{padding:.5rem 1rem;background:#ffedcf;border-left:4px solid #b76118;margin:.5rem 0}
div{overflow-x:auto}table{border-collapse:collapse;width:100%;background:white;text-align:left}
td,th{padding:.8rem .9rem;border-bottom:1px solid #dfebe5;vertical-align:top}
th{background:#deebe4}tr.high td:first-child{border-left:4px solid #236a58}
tr.review td:first-child{border-left:4px solid #b76118}tr.none{color:#58706c}
progress{width:7rem;accent-color:#236a58;margin-right:.6rem}code{font-size:.88em;overflow-wrap:anywhere}
summary{cursor:pointer;font-weight:600;padding:1rem 0}footer{margin-top:2rem;font-size:.86rem}
.gallery{display:grid;gap:.8rem;grid-template-columns:repeat(auto-fit,minmax(min(360px,100%),1fr))}
figure{position:relative;margin:0;background:#dde8e0}img{width:100%;display:block}
svg{width:100%;height:100%;position:absolute;inset:0}figcaption{position:absolute;left:0;bottom:0;
background:#153d36;color:white;font-size:.78rem;padding:.2rem .6rem}
@media print{body{background:white}main{padding:0}tr{break-inside:avoid}}
"""


def safe_cell(text):
    """Не позволяем табличному редактору интерпретировать имя файла как формулу."""
    if text.lstrip().startswith(("=", "+", "-", "@")) or text.startswith(("\t", "\n", "\r")):
        return "'" + text
    return text


def evaluation_html(metrics):
    if not metrics:
        return ""
    rows = []
    for data in metrics.values():
        total = data["total"]
        for label, stats in [*data["species"].items(), ("total", total)]:
            name = NAMES.get(label, "Итого")
            rows.append(f'<tr><td>{data["threshold"]:.2f}</td><td>{name}</td>'
                        f'<td>{stats["tp"]}</td><td>{stats["fp"]}</td><td>{stats["fn"]}</td>'
                        f'<td>{", ".join(map(escape, stats.get("missed", []))) or "—"}</td></tr>')
    return """<h2>Сверка с разметкой Snapshot Serengeti</h2>
<p>Каждая серия проверяется отдельно для каждого из трёх видов. Первая группа строк
показывает высокий приоритет, вторая включает все находки для проверки человеком.</p>
<div><table><thead><tr><th>Порог</th><th>Группа</th><th>Найдено верно</th><th>Лишних</th>
<th>Пропусков</th><th>Пропущено</th></tr></thead><tbody>""" + "".join(rows) + """</tbody></table></div>
<p>В демонстрации 25 серий, по пять на группу. Эти числа относятся только к контрольной выборке.</p>"""


def local_gallery(events, frames, folder, output):
    """Не копируем изображения в HTML. Рамки накладываем поверх файла средствами SVG."""
    relative = Path(os.path.relpath(folder.resolve(), output.resolve()))
    if relative.parts.count("..") > 2:
        raise ValueError("Для галереи сохраните отчёт рядом с каталогом снимков")
    by_name = {frame["file"]: frame for frame in frames}
    cards = []
    for event in events:
        files = sorted({b["file"] for b in event["best"].values()})
        for filename in files:
            path = folder / filename
            with Image.open(path, formats=("JPEG", "PNG")) as image:
                w, h = image.size
                if image.getexif().get(274, 1) in (5, 6, 7, 8):
                    w, h = h, w
            href = quote((relative / filename).as_posix(), safe="/")
            markers = []
            for box in by_name[filename]["detections"]:
                x, y, x2, y2 = box["box"]
                tip = f'{NAMES[box["species"]]} · {box["score"]:.3f}'
                markers.append(f'<rect x="{x}" y="{y}" width="{x2-x}" height="{y2-y}" '
                               'fill="none" stroke="#ffdc65" stroke-width="3" '
                               f'vector-effect="non-scaling-stroke"><title>{tip}</title></rect>')
            cards.append(f'<figure><img src="{href}" loading="lazy" alt="{escape(filename)}">'
                         f'<svg viewBox="0 0 {w} {h}">{"".join(markers)}</svg>'
                         f'<figcaption>{escape(filename)}</figcaption></figure>')
    if not cards:
        return ""
    return ('<details><summary>Посмотреть кадры с находками</summary><div class="gallery">'
            + "".join(cards) + '</div></details>')


def dashboard(data, gallery=""):
    events, frames = data["events"], data["frames"]
    low, high = data["low"], data["high"]
    counts = Counter(e["status"] for e in events)
    alerts = [(e["event"], alert) for e in events for alert in e["alerts"]]
    summary = "".join(f'<article class="{key}">{name}<b>{counts[key]}</b></article>'
                      for key, name in STATUS.items())
    messages = "".join(f"<aside><b>{escape(key)}</b> · {escape(note)}</aside>"
                       for key, note in alerts) or "<p>Новых оповещений нет.</p>"
    rows = []
    for event in sorted(events, key=lambda item: (list(STATUS).index(item["status"]), item["event"])):
        status = event["status"]
        details = []
        for label, best in sorted(event["best"].items()):
            score = best["score"]
            details.append(f'<b>{NAMES[label]}</b> · <progress max="1" value="{score}"></progress>'
                           f'{score:.3f} · <code>{escape(best["file"])}</code>')
        rows.append(f'<tr class="{status}"><td>{escape(event["event"])}</td><td>{event["frames"]}</td>'
                    f'<td>{STATUS[status]}</td><td>{"<br>".join(details) or "—"}</td>'
                    f'<td>{event["peak"]}</td></tr>')
    bad = [escape(f["file"]) for f in frames if f["error"]]
    issues = "<p>Не прочитаны файлы " + ", ".join(bad) + ".</p>" if bad else ""
    images = "img-src 'self' file:;" if gallery else ""
    return f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; {images}">
<title>Фотоловушки · Сводка наблюдений</title><style>{STYLE}</style></head><body><main>
<header><small>Полевые наблюдения &nbsp; / &nbsp; {len(frames)} кадров &nbsp; / &nbsp; {len(events)} серий</small>
<h1>Кого заметили фотоловушки</h1>
<p>Слоны, зебры и жирафы. Сначала проверьте оповещения, затем серии с высоким
приоритетом и спорные кадры. Низкая оценка не исключает присутствие животного.</p></header>
<section>{summary}</section>
<h2>Оповещения · {len(alerts)}</h2>{messages}{issues}{gallery}
<h2>Журнал серий</h2>
<p>Оценка от {high:g} даёт высокий приоритет. От {low:g} до {high:g} кадр требует проверки.
Для каждого вида показан лучший кадр. Пик — максимум уверенных рамок на одном снимке.</p>
<div><table><thead><tr><th>Серия</th><th>Кадры</th><th>Статус</th><th>Вид · оценка · файл</th>
<th>Пик</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>
{evaluation_html(data.get("evaluation"))}
<footer>{escape(data["model"])} · Оценки модели не калиброваны. Число рамок и число серий
не дают оценку численности популяции.</footer></main></body></html>"""


def save_report(data, output: Path, folder=None):
    gallery = local_gallery(data["events"], data["frames"], folder, output) if folder else ""
    output.mkdir(parents=True, exist_ok=False)
    (output / "results.json").write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    (output / "index.html").write_text(dashboard(data, gallery), encoding="utf-8")
    with (output / "events.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["event", "frames", "status", "peak", "errors", *NAMES])
        for e in data["events"]:
            writer.writerow([safe_cell(e["event"]), e["frames"], e["status"], e["peak"], e["errors"],
                             *(e["best"].get(k, {}).get("score", "") for k in NAMES)])
    with (output / "alerts.txt").open("w", encoding="utf-8") as stream:
        for e in data["events"]:
            for message in e["alerts"]:
                stream.write(f"{json.dumps(e['event'], ensure_ascii=False)} — {message}\n")
