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


if __name__ == "__main__":
    unittest.main()
