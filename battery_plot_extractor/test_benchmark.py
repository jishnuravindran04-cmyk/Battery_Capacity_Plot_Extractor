"""Check synthetic point geometry independently of the fixture generator."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from synthetic_reference import write_fixture


class ReferenceTests(unittest.TestCase):
    def test_reference_coordinates_and_provenance(self):
        with TemporaryDirectory() as tmp:
            reference, _ = write_fixture(Path(tmp))
            data = json.loads(reference.read_bytes())
        self.assertEqual(len(data["panels"]), 9)
        for split, expected in (("development", 152), ("holdout", 16)):
            self.assertEqual(sum(len(s["points"]) for p in data["panels"]
                                 if p["split"] == split for s in p["series"]), expected)
        self.assertTrue(data["provenance"])
        self.assertEqual({p["split"] for p in data["panels"]}, {"development", "holdout"})
        for p in data["panels"]:
            with self.subTest(paper=p["paper"], figure=p["figure"], panel=p["panel"]):
                self.assertRegex(p["sha256"], "^[0-9a-f]{64}$")
                self.assertTrue(p["x_unit"] and p["y_unit"] and p["series"])
                self.assertTrue(all(v > 0 for v in p["uncertainty_xy"]))
                self.assertEqual(len({s["label"] for s in p["series"]}), len(p["series"]))
                for series in p["series"]:
                    points = series["points"]
                    self.assertGreater(len(points), 2)
                    self.assertTrue(all(a[0] < b[0] for a, b in zip(points, points[1:])))
                    for pixel, point in zip(series["pixels"], points, strict=True):
                        for i, name in enumerate(("x_ticks", "y_ticks")):
                            self.assertTrue(p["box"][i] <= pixel[i] <= p["box"][i+2])
                            (a, u), (b, v) = p[name]
                            value = u + (pixel[i] - a) * (v - u) / (b - a)
                            self.assertAlmostEqual(value, point[i], delta=0.000006)
