"""Lõi đếm của TrapCount: bản ghi ảnh -> phát hiện -> lần ghi nhận -> bảng đếm theo camera.

Luật (docs/app-spec.md mục 6):
- 1 lần ghi nhận = 1 sequence có lớp X; ảnh không có seq_id thì gom cùng camera, cách nhau <= 60 giây.
- Số con = số box lớp X nhiều nhất trong 1 frame (không cộng dồn qua frame).
- Các lần ghi nhận cùng camera, cùng lớp, cách nhau < 30 phút được gộp làm một.
- RAI = số lần ghi nhận / ngày hoạt động * 100.
"""
import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["chim", "khi", "chon"]
SEQ_GAP = timedelta(seconds=60)
MERGE_GAP = timedelta(minutes=30)
IMG_EXT = {".jpg", ".jpeg", ".png"}


def stem_of(file_name):
    return file_name.replace("/", "__").rsplit(".", 1)[0]


def parse_time(s):
    return datetime.fromisoformat(s).replace(tzinfo=None)


def file_stamp(path):
    stat = path.stat()
    return str(path.resolve()), stat.st_size, stat.st_mtime_ns


# ---------- bản ghi ảnh ----------

def records_from_manifest(split, data_dir=ROOT / "data"):
    """Bản ghi của một split trong data/manifest.csv. Ảnh có thể chưa tải (nhãn thật vẫn dùng được)."""
    with open(data_dir / "manifest.csv", encoding="utf-8") as f:
        return [{
            "image_id": r["image_id"],
            "path": data_dir / "images" / r["split"] / f"{stem_of(r['file_name'])}.jpg",
            "camera": r["location"],
            "seq": r["seq_id"],
            "time": parse_time(r["datetime"]),
        } for r in csv.DictReader(f) if r["split"] == split]


def records_from_folder(folder):
    """Ảnh mới ngoài dataset: camera = tên thư mục con, thời gian = EXIF, sequence gom theo khoảng cách 60 giây."""
    from PIL import Image

    recs = []
    for p in sorted(Path(folder).rglob("*")):
        if p.suffix.lower() not in IMG_EXT:
            continue
        try:
            with Image.open(p) as im:
                raw = im.getexif().get(306)  # DateTime
            t = datetime.strptime(raw, "%Y:%m:%d %H:%M:%S") if raw else None
        except (OSError, ValueError):
            t = None
        # shortcut: thiếu EXIF thì dùng thời gian sửa file; nếu camera ghi giờ vào tên file thì nên đọc từ đó
        t = t or datetime.fromtimestamp(p.stat().st_mtime)
        recs.append({"image_id": str(p), "path": p, "camera": p.parent.name, "seq": None, "time": t})
    return recs


def fill_sequences(records):
    """Gán seq cho bản ghi chưa có: cùng camera, ảnh liền trước cách <= 60 giây."""
    last = {}
    for r in sorted((r for r in records if r["seq"] is None), key=lambda r: (r["camera"], r["time"])):
        prev = last.get(r["camera"])
        r["seq"] = prev["seq"] if prev and r["time"] - prev["time"] <= SEQ_GAP else f"{r['camera']}@{r['time']:%Y%m%d%H%M%S}"
        last[r["camera"]] = r
    return records


# ---------- nguồn phát hiện ----------

def gt_detections(json_path=ROOT / "data" / "swg_3class.json"):
    """Nhãn thật dưới dạng phát hiện conf=1: chạy app khi chưa có model, và làm số đếm chuẩn khi đo."""
    d = json.loads(Path(json_path).read_text(encoding="utf-8"))
    out = defaultdict(list)
    for a in d["annotations"]:
        x, y, w, h = a["bbox"]
        out[a["image_id"]].append({"cls": a["category_id"], "conf": 1.0, "xyxy": [x, y, x + w, y + h]})
    return out


def yolo_detections(records, weights=ROOT / "models" / "final.pt", min_conf=0.01, imgsz=640, batch=16):
    """Chạy model một lần với ngưỡng thấp; lọc theo ngưỡng app sau, để quét ngưỡng không phải chạy lại."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    todo = [r for r in records if Path(r["path"]).exists()]
    out = {}
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        for r, res in zip(chunk, model.predict([str(r["path"]) for r in chunk], conf=min_conf,
                                               imgsz=imgsz, verbose=False)):
            out[r["image_id"]] = [{"cls": int(c), "conf": float(s), "xyxy": [float(v) for v in b]}
                                  for c, s, b in zip(res.boxes.cls, res.boxes.conf, res.boxes.xyxy)]
    return out, len(records) - len(todo)


def read_conf(path=ROOT / "models" / "conf.txt", default=0.25):
    p = Path(path)
    return float(p.read_text(encoding="utf-8-sig").strip()) if p.exists() else default


# ---------- đếm ----------

def count_events(records, detections, conf):
    """Trả về danh sách lần ghi nhận: {camera, cls, start, end, n, conf, images}."""
    seqs = defaultdict(lambda: {"start": None, "end": None, "n": defaultdict(int),
                                "conf": defaultdict(float), "images": defaultdict(list)})
    for r in records:
        s = seqs[(r["camera"], r["seq"])]
        s["start"] = min(s["start"] or r["time"], r["time"])
        s["end"] = max(s["end"] or r["time"], r["time"])
        per_cls = defaultdict(int)
        for d in detections.get(r["image_id"], []):
            if d["conf"] >= conf:
                per_cls[d["cls"]] += 1
                s["conf"][d["cls"]] = max(s["conf"][d["cls"]], d["conf"])
        for c, n in per_cls.items():
            s["n"][c] = max(s["n"][c], n)
            s["images"][c].append(str(r["path"]))

    by_cam_cls = defaultdict(list)
    for (cam, _), s in seqs.items():
        for c, n in s["n"].items():
            by_cam_cls[(cam, c)].append({"camera": cam, "cls": c, "start": s["start"], "end": s["end"], "n": n,
                                         "conf": s["conf"][c], "images": list(s["images"][c])})

    events = []
    for evs in by_cam_cls.values():
        evs.sort(key=lambda e: e["start"])
        cur = dict(evs[0])
        for e in evs[1:]:
            if e["start"] - cur["end"] < MERGE_GAP:
                cur["end"] = max(cur["end"], e["end"])
                cur["n"] = max(cur["n"], e["n"])
                cur["conf"] = max(cur["conf"], e["conf"])
                cur["images"] = cur["images"] + e["images"]
            else:
                events.append(cur)
                cur = dict(e)
        events.append(cur)
    return sorted(events, key=lambda e: (e["camera"], e["start"]))


def camera_spans(path=ROOT / "data" / "cameras.csv"):
    """Ngày đầu / cuối của mỗi camera trên toàn bộ dữ liệu gốc (do download_data.py ghi)."""
    p = Path(path)
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        return {r["camera"]: (parse_time(r["first"]), parse_time(r["last"])) for r in csv.DictReader(f)}


def summarize(records, events, spans=None):
    """Bảng đếm theo camera: ngày hoạt động, số lần ghi nhận, RAI, số con nhiều nhất.
    spans: ngày đầu / cuối biết trước của camera; thiếu thì lấy từ ảnh đầu / cuối trong records."""
    span = {}
    for r in records:
        lo, hi = span.get(r["camera"], (r["time"], r["time"]))
        span[r["camera"]] = (min(lo, r["time"]), max(hi, r["time"]))
    span.update({k: v for k, v in (spans or {}).items() if k in span})
    rows = []
    for cam in sorted(span):
        days = (span[cam][1].date() - span[cam][0].date()).days + 1
        row = {"camera": cam, "ngay_hoat_dong": days}
        for c, name in enumerate(CLASSES):
            evs = [e for e in events if e["camera"] == cam and e["cls"] == c]
            row[f"{name}_lan"] = len(evs)
            row[f"{name}_rai"] = round(len(evs) / days * 100, 1)
            row[f"{name}_max_con"] = max((e["n"] for e in evs), default=0)
        rows.append(row)
    return rows


def suggestions(summary, events, min_days=30, night_share=0.6):
    out = []
    for r in summary:
        if r["ngay_hoat_dong"] >= min_days and not any(r[f"{n}_lan"] for n in CLASSES):
            out.append(f"Camera {r['camera']} hoạt động {r['ngay_hoat_dong']} ngày nhưng không ghi nhận nhóm nào: cân nhắc dời vị trí.")
    for c, name in enumerate(CLASSES):
        evs = [e for e in events if e["cls"] == c]
        if evs:
            share = sum(not 6 <= e["start"].hour < 18 for e in evs) / len(evs)
            if share >= night_share:
                out.append(f"{share:.0%} lần ghi nhận {name} vào 18h–6h: nhóm hoạt động đêm, kiểm tra đèn hồng ngoại và độ nhạy cảm biến ban đêm.")
    return out


def count_error(app_rows, gt_rows):
    """Sai số đếm gộp: tổng |app - chuẩn| / tổng chuẩn, trên mọi camera × lớp."""
    gt = {r["camera"]: r for r in gt_rows}
    diff = total = 0
    for r in app_rows:
        for name in CLASSES:
            diff += abs(r[f"{name}_lan"] - gt[r["camera"]][f"{name}_lan"])
            total += gt[r["camera"]][f"{name}_lan"]
    return diff / total if total else 0.0


# ---------- nhật ký ghi nhận + bản đồ mô phỏng ----------

SIGHTING_FIELDS = ["id", "nhom", "camera", "lat", "lon", "bat_dau", "ket_thuc", "so_con_toi_thieu",
                   "conf_max", "anh", "trang_thai", "dot"]
STATUSES = ["cho_xac_nhan", "tu_dong", "da_xac_nhan", "sai"]
REVIEW_BAND = 0.2


def fake_coords(camera):
    """Tọa độ MÔ PHỎNG, cố định theo mã camera. SWG không công bố vị trí thật (bảo vệ loài bị đe dọa)."""
    h = hashlib.md5(camera.encode()).digest()
    u, v = int.from_bytes(h[:4], "big") / 2**32, int.from_bytes(h[4:8], "big") / 2**32
    return round(15.5 + 3.0 * u, 5), round(105.5 + 2.0 * v, 5)


def sighting_rows(events, threshold, review_band=REVIEW_BAND):
    """Mỗi lần ghi nhận -> một dòng nhật ký. Conf lớn nhất < ngưỡng + review_band thì cần người xác nhận."""
    rows = []
    for e in events:
        name = CLASSES[e["cls"]]
        lat, lon = fake_coords(e["camera"])
        rows.append({
            "id": f"{e['camera']}·{name}·{e['start']:%Y-%m-%dT%H:%M}",
            "nhom": name, "camera": e["camera"], "lat": lat, "lon": lon,
            "bat_dau": f"{e['start']:%Y-%m-%d %H:%M:%S}", "ket_thuc": f"{e['end']:%Y-%m-%d %H:%M:%S}",
            "so_con_toi_thieu": e["n"], "conf_max": round(e["conf"], 3), "anh": ";".join(map(_rel, e["images"])),
            "trang_thai": "cho_xac_nhan" if e["conf"] < threshold + review_band else "tu_dong",
            "dot": f"{e['start']:%Y-%m}",
        })
    return rows


def _rel(path):
    """Đường dẫn ảnh tương đối với gốc repo nếu được, để nhật ký không gắn với một máy."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def read_sightings(path):
    p = Path(path)
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_sightings(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(path).with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, SIGHTING_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)  # ghi file tạm rồi thay, để lỗi giữa chừng không làm hỏng nhật ký cũ


def update_sightings(path, rows):
    """Thêm lần ghi nhận mới; id đã có thì giữ nguyên dòng cũ (kể cả trạng thái người đã xác nhận).
    Trả về tập id mới thêm (để 'ping' trên bản đồ)."""
    old = read_sightings(path)
    have = {r["id"] for r in old}
    new = [r for r in rows if r["id"] not in have]
    if new:
        write_sightings(path, old + new)
    return {r["id"] for r in new}


def set_statuses(path, changes):
    """changes: {id: trạng thái}. Chỉ nhận trạng thái hợp lệ."""
    rows = read_sightings(path)
    for r in rows:
        if r["id"] in changes and changes[r["id"]] in STATUSES:
            r["trang_thai"] = changes[r["id"]]
    write_sightings(path, rows)


def write_csv(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
