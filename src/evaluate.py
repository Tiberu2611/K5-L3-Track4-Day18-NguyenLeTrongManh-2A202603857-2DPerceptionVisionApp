"""Đo TrapCount.

    python src/evaluate.py --split val --pick-threshold --weights models/baseline.pt   # chọn ngưỡng trên val
    python src/evaluate.py --split test --weights models/final.pt --tag lan2            # đo MỘT lần sau khi chốt
    python src/evaluate.py --split test --gt-as-pred       # tự kiểm pipeline khi chưa có model
    python src/evaluate.py --split test --review           # vẽ nhãn thật lên ảnh để soát tay

Kết quả ghi theo tag (mặc định = tên file weights): docs/val-threshold-<tag>.csv, docs/val-summary-<tag>.json,
models/conf-<tag>.txt, docs/<split>-metrics-<tag>.txt, docs/errors/<split>-<tag>/.
Chỉ số: recall / precision cấp ảnh theo lớp, sai số đếm theo camera (so với đếm từ nhãn thật), mAP (Ultralytics).
"""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import count as C

ROOT = C.ROOT
DOCS = ROOT / "docs"
RECALL_FLOORS = (0.85, 0.80)  # thử mức 0.85 trước, không ngưỡng nào đạt thì hạ xuống 0.80


def image_metrics(records, preds, gts, conf):
    out = {}
    for c, name in enumerate(C.CLASSES):
        tp = fp = fn = 0
        for r in records:
            g = any(d["cls"] == c for d in gts.get(r["image_id"], []))
            p = any(d["cls"] == c and d["conf"] >= conf for d in preds.get(r["image_id"], []))
            tp += g and p
            fp += p and not g
            fn += g and not p
        out[name] = {"recall": tp / (tp + fn) if tp + fn else 0.0,
                     "precision": tp / (tp + fp) if tp + fp else 0.0, "tp": tp, "fp": fp, "fn": fn}
    return out


def evaluate(records, preds, gts, conf):
    spans = C.camera_spans()
    gt_rows = C.summarize(records, C.count_events(records, gts, 1.0), spans)
    app_rows = C.summarize(records, C.count_events(records, preds, conf), spans)
    return image_metrics(records, preds, gts, conf), C.count_error(app_rows, gt_rows)


def pick_threshold(records, preds, gts, floors=RECALL_FLOORS):
    """Ngưỡng có sai số đếm nhỏ nhất trong các ngưỡng giữ recall mọi lớp >= 0.85; không có thì >= 0.80;
    vẫn không có thì lấy ngưỡng có recall nhỏ nhất cao nhất. Trả về (dòng tốt nhất, mức recall đã dùng, bảng quét)."""
    rows = []
    for t in [x / 100 for x in range(5, 91, 5)]:
        m, err = evaluate(records, preds, gts, t)
        rows.append({"conf": t, "count_error": round(err, 4), "min_recall": round(min(v["recall"] for v in m.values()), 4),
                     **{f"{n}_recall": round(m[n]["recall"], 4) for n in C.CLASSES},
                     **{f"{n}_precision": round(m[n]["precision"], 4) for n in C.CLASSES}})
    for floor in floors:
        ok = [r for r in rows if r["min_recall"] >= floor]
        if ok:
            return min(ok, key=lambda r: (r["count_error"], -r["conf"])), floor, rows
    return max(rows, key=lambda r: r["min_recall"]), None, rows


def draw(record, gts, preds, conf, path):
    from PIL import Image, ImageDraw

    im = Image.open(record["path"]).convert("RGB")
    sx = im.width / record.get("orig_w", im.width)
    d = ImageDraw.Draw(im)
    for det, color in [(x, (0, 200, 0)) for x in gts] + [(x, (230, 30, 30)) for x in preds if x["conf"] >= conf]:
        box = [v * sx for v in det["xyxy"]]
        d.rectangle(box, outline=color, width=max(2, im.width // 300))
        label = C.CLASSES[det["cls"]] + ("" if color[1] == 200 else f" {det['conf']:.2f}")
        d.text((box[0] + 4, box[1] + 4), label, fill=color)
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, quality=85)


def save_errors(records, preds, gts, conf, out_dir, limit=12):
    """Ảnh lỗi (xanh = nhãn thật, đỏ = dự đoán) để phân tích ở mục 4 REPORT."""
    n = 0
    for r in records:
        g = {d["cls"] for d in gts.get(r["image_id"], [])}
        p = {d["cls"] for d in preds.get(r["image_id"], []) if d["conf"] >= conf}
        if g != p and Path(r["path"]).exists():
            kind = "bo_sot" if g - p else "bao_nham"
            draw(r, gts.get(r["image_id"], []), preds.get(r["image_id"], []), conf,
                 out_dir / f"{kind}_{Path(r['path']).stem}.jpg")
            n += 1
            if n >= limit:
                break
    return n


def cached_predictions(records, weights, cache):
    inputs = [(r["image_id"], C.file_stamp(r["path"])) for r in records]
    signature = hashlib.sha256(json.dumps([C.file_stamp(weights), inputs]).encode()).hexdigest()
    if cache.is_file():
        with cache.open(encoding="utf-8") as f:
            saved = json.load(f)
        if saved.get("signature") == signature:
            return saved["predictions"]
    preds, missing = C.yolo_detections(records, weights)
    if missing or set(preds) != {r["image_id"] for r in records}:
        raise SystemExit("Một số ảnh chưa có dự đoán. Kiểm tra ảnh rồi chạy lại phép đo.")
    f = NamedTemporaryFile("w", encoding="utf-8", dir=cache.parent, delete=False)
    tmp = Path(f.name)
    try:
        with f:
            json.dump({"signature": signature, "predictions": preds}, f)
        tmp.replace(cache)
    finally:
        tmp.unlink(missing_ok=True)
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--pick-threshold", action="store_true")
    ap.add_argument("--baseline-rule", action="store_true", help="tái lập lần 1: chỉ xét mức recall 0.85")
    ap.add_argument("--gt-as-pred", action="store_true", help="dùng nhãn thật làm dự đoán để tự kiểm code")
    ap.add_argument("--review", action="store_true", help="vẽ nhãn thật lên ảnh vào data/review/<split>/")
    ap.add_argument("--weights", default=ROOT / "models" / "final.pt", type=Path)
    ap.add_argument("--tag", help="tên dùng cho file kết quả, mặc định = tên file weights")
    ap.add_argument("--conf-file", default=ROOT / "models" / "conf.txt", type=Path, help="ngưỡng dùng khi đo")
    args = ap.parse_args()
    if args.pick_threshold and (args.split != "val" or args.gt_as_pred or args.review):
        ap.error("--pick-threshold chỉ dùng với --split val và dự đoán của model.")
    if args.baseline_rule and not args.pick_threshold:
        ap.error("--baseline-rule cần --pick-threshold.")
    tag = args.tag or args.weights.stem

    records = C.records_from_manifest(args.split)
    gts = C.gt_detections()
    sizes = {i["id"]: i["width"] for i in json.loads((ROOT / "data" / "swg_3class.json").read_text(encoding="utf-8"))["images"]}
    for r in records:
        r["orig_w"] = sizes.get(r["image_id"])  # nhãn theo kích thước gốc, ảnh có thể đã thu nhỏ khi tải

    if args.review:
        out = ROOT / "data" / "review" / args.split
        done = [r for r in records if Path(r["path"]).exists()]
        for r in done:
            draw(r, gts.get(r["image_id"], []), [], 1.0, out / Path(r["path"]).name)
        print(f"đã vẽ {len(done)}/{len(records)} ảnh vào {out}")
        return

    if args.gt_as_pred:
        preds = gts
    else:
        available = [r for r in records if r["path"].is_file()]
        if not available:
            raise SystemExit(f"Chưa có ảnh {args.split}. Chạy python src/download_data.py --splits {args.split}.")
        if len(available) < len(records):
            print(f"CẢNH BÁO: {len(records) - len(available)} ảnh chưa tải, bị bỏ khỏi phép đo")
        records = available
        cache = ROOT / "data" / f"preds_{args.split}_{args.weights.stem}.json"
        preds = cached_predictions(records, args.weights, cache)
        # tỷ lệ box YOLO (theo ảnh đã thu nhỏ) về kích thước gốc của nhãn
        for r in records:
            s = r["orig_w"] and Path(r["path"]).exists() and r["orig_w"] / _width(r["path"])
            for d in preds.get(r["image_id"], []):
                if s and not d.get("scaled"):
                    d["xyxy"] = [v * s for v in d["xyxy"]]
                    d["scaled"] = True

    if args.pick_threshold:
        best, floor, rows = pick_threshold(records, preds, gts, (0.85,) if args.baseline_rule else RECALL_FLOORS)
        C.write_csv(rows, DOCS / f"val-threshold-{tag}.csv")
        (DOCS / f"val-summary-{tag}.json").write_text(json.dumps({**best, "recall_floor": floor}, indent=1), encoding="utf-8")
        (ROOT / "models").mkdir(exist_ok=True)
        (ROOT / "models" / f"conf-{tag}.txt").write_text(f"{best['conf']}\n", encoding="utf-8")
        print(f"[{tag}] ngưỡng chọn trên {args.split}: {best['conf']} (mức recall {floor}) · sai số đếm {best['count_error']:.1%}"
              f" · recall nhỏ nhất {best['min_recall']:.3f}")
        print(f"bảng quét: docs/val-threshold-{tag}.csv · ngưỡng: models/conf-{tag}.txt")
        return

    conf = 1.0 if args.gt_as_pred else C.read_conf(args.conf_file)
    metrics, err = evaluate(records, preds, gts, conf)
    lines = [f"weights={args.weights.name} · split={args.split} · {len(records)} ảnh · {len({r['camera'] for r in records})} camera · conf={conf}"]
    lines += [f"{n}: recall={m['recall']:.3f} precision={m['precision']:.3f} (tp={m['tp']} fp={m['fp']} fn={m['fn']})"
              for n, m in metrics.items()]
    lines.append(f"Sai số đếm theo camera = {err:.3f}")
    if not args.gt_as_pred:
        from ultralytics import YOLO

        res = YOLO(str(args.weights)).val(data=str(ROOT / "data" / "data.yaml"), split=args.split, workers=0, verbose=False)
        lines.append(f"mAP50 = {res.box.map50:.3f} · mAP50-95 = {res.box.map:.3f}")
        n_err = save_errors(records, preds, gts, conf, DOCS / "errors" / f"{args.split}-{tag}")
        lines.append(f"ảnh lỗi: docs/errors/{args.split}-{tag}/ ({n_err} ảnh)")
    min_recall = min(m["recall"] for m in metrics.values())
    lines.append(f"Kết quả {args.split}: Recall (nhỏ nhất 3 lớp) = {min_recall:.3f}")
    print("\n".join(lines))
    if not args.gt_as_pred:
        (DOCS / f"{args.split}-metrics-{tag}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _width(path):
    from PIL import Image

    with Image.open(path) as im:
        return im.width


if __name__ == "__main__":
    main()
