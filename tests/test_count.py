from datetime import datetime, timedelta
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import count as C
import evaluate as E

T0 = datetime(2020, 1, 1, 3, 0, 0)


def rec(i, seq, minutes, cam="loc_1"):
    return {"image_id": i, "path": Path(f"{i}.jpg"), "camera": cam, "seq": seq, "time": T0 + timedelta(minutes=minutes)}


def det(cls, conf=0.9):
    return {"cls": cls, "conf": conf, "xyxy": [0, 0, 1, 1]}


class CountTests(unittest.TestCase):
    def test_sequence_counts_once_with_max_individuals(self):
        recs = [rec("a", "s1", 0), rec("b", "s1", 0.01), rec("c", "s1", 0.02)]
        dets = {"a": [det(1)], "b": [det(1), det(1), det(1)], "c": [det(1), det(1)]}
        ev = C.count_events(recs, dets, 0.5)
        self.assertEqual(len(ev), 1)
        self.assertEqual(ev[0]["n"], 3)

    def test_merge_within_30_minutes_split_after(self):
        recs = [rec("a", "s1", 0), rec("b", "s2", 20), rec("c", "s3", 60)]
        dets = {k: [det(2)] for k in "abc"}
        self.assertEqual(len(C.count_events(recs, dets, 0.5)), 2)

    def test_threshold_and_classes_are_separate(self):
        recs = [rec("a", "s1", 0)]
        dets = {"a": [det(0, 0.3), det(1, 0.8)]}
        ev = C.count_events(recs, dets, 0.5)
        self.assertEqual([e["cls"] for e in ev], [1])

    def test_summary_rai_and_count_error(self):
        recs = [rec("a", "s1", 0), rec("z", "s9", 60 * 24 * 9)]  # 10 ngày hoạt động
        rows = C.summarize(recs, C.count_events(recs, {"a": [det(1)]}, 0.5))
        self.assertEqual(rows[0]["ngay_hoat_dong"], 10)
        self.assertEqual(rows[0]["khi_rai"], 10.0)
        empty = C.summarize(recs, [])
        self.assertEqual(C.count_error(empty, rows), 1.0)
        self.assertEqual(C.count_error(rows, rows), 0.0)

    def test_fill_sequences_by_60s_gap(self):
        recs = [rec("a", None, 0), rec("b", None, 0.5), rec("c", None, 5)]
        C.fill_sequences(recs)
        self.assertEqual(recs[0]["seq"], recs[1]["seq"])
        self.assertNotEqual(recs[1]["seq"], recs[2]["seq"])

    def test_night_suggestion(self):
        ev = [{"camera": "loc_1", "cls": 2, "start": T0, "end": T0, "n": 1}]
        self.assertTrue(any("chon" in s for s in C.suggestions([], ev)))

    def test_image_metrics(self):
        recs = [rec("a", "s1", 0), rec("b", "s2", 60)]
        gts = {"a": [det(0, 1.0)], "b": []}
        preds = {"a": [det(0, 0.9)], "b": [det(0, 0.9)]}
        m = E.image_metrics(recs, preds, gts, 0.5)["chim"]
        self.assertEqual((m["recall"], m["precision"]), (1.0, 0.5))

    def test_events_keep_conf_and_images(self):
        recs = [rec("a", "s1", 0), rec("b", "s1", 0.01)]
        ev = C.count_events(recs, {"a": [det(1, 0.6)], "b": [det(1, 0.9)]}, 0.5)
        self.assertEqual(ev[0]["conf"], 0.9)
        self.assertEqual(ev[0]["images"], ["a.jpg", "b.jpg"])

    def test_fake_coords_stable_and_in_box(self):
        self.assertEqual(C.fake_coords("loc_0002"), C.fake_coords("loc_0002"))
        self.assertNotEqual(C.fake_coords("loc_0002"), C.fake_coords("loc_0003"))
        lat, lon = C.fake_coords("loc_0002")
        self.assertTrue(15.5 <= lat <= 18.5 and 105.5 <= lon <= 107.5)

    def test_sighting_log_dedup_keeps_status_and_review_band(self):
        import tempfile
        recs = [rec("a", "s1", 0), rec("b", "s2", 120)]
        ev = C.count_events(recs, {"a": [det(2, 0.95)], "b": [det(2, 0.4)]}, 0.3)
        rows = C.sighting_rows(ev, 0.3)
        self.assertEqual([r["trang_thai"] for r in rows], ["tu_dong", "cho_xac_nhan"])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "sightings.csv"
            self.assertEqual(len(C.update_sightings(path, rows)), 2)
            C.set_statuses(path, {rows[1]["id"]: "da_xac_nhan", rows[0]["id"]: "khong_hop_le"})
            self.assertEqual(C.update_sightings(path, rows), set())  # chạy lại: không trùng
            saved = {r["id"]: r["trang_thai"] for r in C.read_sightings(path)}
            self.assertEqual(saved, {rows[0]["id"]: "tu_dong", rows[1]["id"]: "da_xac_nhan"})

    def test_pick_threshold_falls_back_to_lower_recall_floor(self):
        from unittest.mock import patch

        def fake(records, preds, gts, t):  # recall giảm, sai số đếm giảm khi ngưỡng tăng
            r = 0.84 - t / 2
            return {n: {"recall": r, "precision": 0.5} for n in C.CLASSES}, 1 - t

        with patch.object(E, "evaluate", fake):
            best, floor, rows = E.pick_threshold([], {}, {})
        self.assertEqual(floor, 0.80)  # không ngưỡng nào đạt 0.85
        self.assertTrue(best["min_recall"] >= 0.80)
        self.assertEqual(best["conf"], 0.05)  # ngưỡng cao nhất còn giữ recall >= 0.80

    def test_prediction_cache_tracks_images_and_keeps_empty_detections(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        with TemporaryDirectory() as folder:
            root = Path(folder)
            weights, cache = root / "model.pt", root / "preds.json"
            weights.write_bytes(b"weights")
            records = []
            for name in ("a", "b"):
                path = root / f"{name}.jpg"
                path.write_bytes(b"image")
                records.append({"image_id": name, "path": path})
            with patch.object(C, "yolo_detections", side_effect=[
                ({"a": []}, 0), ({"a": [], "b": []}, 0), ({"a": [det(1)], "b": []}, 0)
            ]) as predict:
                self.assertEqual(E.cached_predictions(records[:1], weights, cache), {"a": []})
                self.assertEqual(E.cached_predictions(records[:1], weights, cache), {"a": []})
                self.assertIn("b", E.cached_predictions(records, weights, cache))
                weights.write_bytes(b"different weights")
                self.assertEqual(E.cached_predictions(records, weights, cache)["a"], [det(1)])
                self.assertEqual(predict.call_count, 3)

    def test_test_split_cannot_select_threshold(self):
        import contextlib
        import io
        from unittest.mock import patch

        with patch.object(sys, "argv", ["evaluate.py", "--split", "test", "--pick-threshold"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                E.main()
        self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
