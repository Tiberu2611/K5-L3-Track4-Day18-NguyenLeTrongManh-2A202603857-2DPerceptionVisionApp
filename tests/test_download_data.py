from pathlib import Path
import sys
import unittest
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import download_data as dd


class DownloadDataTests(unittest.TestCase):
    def test_yolo_split_uses_present_images_from_current_manifest(self):
        with TemporaryDirectory() as folder:
            out = Path(folder)
            images = out / "images" / "train"
            images.mkdir(parents=True)
            for name in ("selected", "old_negative"):
                (images / f"{name}.jpg").touch()
            rows = [{"file_name": f"{name}.jpg", "split": "train"} for name in ("selected", "missing")]
            dd.write_yolo_splits(rows, out)
            self.assertEqual((out / "train.txt").read_text(), "./images/train/selected.jpg\n")
            self.assertEqual((out / "val.txt").read_text(), "")
            self.assertIn("train: train.txt", (out / "data.yaml").read_text())

    def test_class_mapping(self):
        self.assertEqual(dd.class_of("silver_pheasant"), 0)
        self.assertEqual(dd.class_of("stump_tailed_macaque"), 1)
        self.assertEqual(dd.class_of("ferret_badger"), 2)
        self.assertEqual(dd.class_of("masked_palm_civet"), 2)
        self.assertIsNone(dd.class_of("eurasian_wild_pig"))

    def test_yolo_line_normalizes_and_clips(self):
        self.assertEqual(dd.yolo_line(1, [0, 0, 50, 100], 100, 200), "1 0.250000 0.250000 0.500000 0.500000")
        self.assertTrue(dd.yolo_line(0, [90, 0, 20, 10], 100, 100).startswith("0 1.000000"))

    def test_split_ratio_and_no_location_leak(self):
        rows = [{"location": f"loc_{i % 40}", "class": dd.CLASSES[i % 3]} for i in range(3000)]
        dd.assign_splits(rows)
        by_loc = {}
        for r in rows:
            self.assertEqual(by_loc.setdefault(r["location"], r["split"]), r["split"])
        for s, ratio in dd.SPLITS.items():
            share = sum(r["split"] == s for r in rows) / len(rows)
            self.assertAlmostEqual(share, ratio, delta=0.03)

if __name__ == "__main__":
    unittest.main()
