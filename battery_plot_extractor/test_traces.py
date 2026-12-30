import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

from extract import digitise


class TraceTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (420, 280), "white")
        self.draw = ImageDraw.Draw(self.image)
        self.plot = dict(box=[10, 10, 410, 270], x_calibration=[[10, -20], [410, 380]],
                         y_calibration=[[10, 120], [270, -140]])

    def read(self, **extra):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            result = digitise(self.image, dict(self.plot, **extra), out)
            self.assertGreater(result.get("points", 0), 0, result)
            with (out/"data.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            return rows, json.loads((out/"plot.json").read_text())

    def test_periodic_gaps_split_parallel_strokes(self):
        self.draw.line((20, 40, 400, 78), "red", 3)
        for x in range(20, 390, 16):
            self.draw.line((x, 90+x//10, x+9, 91+x//10), "red", 3)
        rows, plot = self.read()
        styles = {g["group"]: g["line_style"] for g in plot["extracted_groups"]}
        self.assertEqual(set(styles.values()), {"solid", "dashed"})
        for row in rows:
            self.assertEqual(styles[row["curve_group"]],
                             "solid" if float(row["pixel_y"]) < 85 else "dashed")

    def test_unresolved_parallel_strokes(self):
        for y in (40, 85):
            self.draw.line((20, y, 400, y+15), "blue", 3)
        _, plot = self.read()
        self.assertTrue(plot["extracted_groups"][0]["identity_ambiguous"])

    def test_partial_vector_evidence_does_not_discard_other_colours(self):
        for colour,y in [('red',45),('blue',90),('green',130)]:
            self.draw.line((20,y,400,y),colour,3)
        symbols = [dict(rgb=[255,0,0],points=[(40,45),(190,45),(375,45)],
                        marker_shape='open diamond')]
        rows,plot=self.read(_vector_symbols=symbols,exclude=[],legend_exclude=[])
        self.assertEqual({float(r['pixel_y']) for r in rows},{45,90,130})
        self.assertNotIn('_vector_symbols',plot)
        self.assertFalse(any(g.get('marker') for g in plot['extracted_groups']))

    def legend(self, labels):
        return patch("extract.pytesseract.image_to_data", return_value=dict(
            text=labels, conf=[95]*2, left=[180,180], top=[145,170],
            width=[70,70], height=[14,14], block_num=[1,2], par_num=[1,1], line_num=[1,1]))

    def test_aligned_internal_legend_and_labels(self):
        for y, color in [(45, "red"), (78, "blue")]:
            self.draw.line((15, y, 397, y+30), color, 3)
        self.draw.rectangle((136, 144, 264, 202), outline="grey")
        for y, color in [(162, "red"), (187, "blue")]:
            self.draw.line((144, y, 178, y), color, 3)
        with self.legend(["Alpha", "Beta"]):
            rows, plot = self.read(calibration_source="OCR; must be reviewed")
        self.assertEqual({g["series_label"] for g in plot["extracted_groups"]}, {"Alpha","Beta"})
        self.assertLess(max(float(r["pixel_y"]) for r in rows), 115)

    def test_boxed_legend_when_ocr_loses_text(self):
        self.draw.line((30,40,390,70),"blue",3)
        self.draw.rectangle((150,142,312,203),outline="gray")
        for y, color in [(162,"blue"),(186,"red")]:
            self.draw.line((155,y,190,y),color,3)
            self.draw.text((198,y-6),"Test cell",fill="black")
        with patch("extract.pytesseract.image_to_data",return_value={"text":[]}):
            rows,plot=self.read(calibration_source="OCR; must be reviewed")
        self.assertEqual(len(plot["framed_legends"]),1)
        self.assertLess(max(float(row["pixel_y"]) for row in rows),80)

    def test_same_colour_markers_and_fit(self):
        self.draw.ellipse((154,156,166,168), fill="red")
        self.draw.line((144,187,178,187), "red", 3)
        self.draw.line((20,60,395,97), "red", 3)
        for x in (55,155,255,355):
            self.draw.ellipse((x-6,110,x+6,122), fill="red")
        with self.legend(["Measured", "Fitting"]):
            rows, _ = self.read(calibration_source="OCR; must be reviewed")
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(abs(float(r["pixel_y"])-116) < 1 for r in rows))

    def test_symbol_only_legend_prefers_markers_over_smooth_fits(self):
        for y,color in [(162,"blue"),(187,"red")]:
            self.draw.rectangle((154,y-6,166,y+6),fill=color)
            self.draw.line((30,y-130,365,y-130),color,3)
            for x in (40,155,255,355):
                self.draw.rectangle((x-6,y-124,x+6,y-112),fill=color)
        with self.legend(["Sample A","Sample B"]):
            rows, _ = self.read(calibration_source="OCR; must be reviewed")
        self.assertEqual(len(rows),8)
        self.assertEqual({float(row["pixel_y"]) for row in rows}, {44,69})

    def test_fragmented_stroke_without_regular_spacing(self):
        self.draw.line((20,40,400,50),"red",3)
        for x in (15,26,58,83,94,105,116,150,161,200,211,222,233,260,310,321,332,355,371):
            self.draw.line((x,120,x+9,120),"red",3)
        _, plot = self.read()
        self.assertFalse(any(g.get("line_style") for g in plot["extracted_groups"]))

    def test_arrow_and_straight_line(self):
        self.draw.line((20, 58, 397, 58), "blue", 3)
        self.draw.line((210, 115, 294, 115), "blue", 3)
        self.draw.polygon([(292,108),(292,122),(310,115)], fill="blue")
        rows, _ = self.read()
        self.assertGreater(len(rows), 170)
        self.assertEqual({float(r["pixel_y"]) for r in rows}, {58})

    def test_near_vertical_initial_drop(self):
        self.draw.line([(25, 32), (28, 145), (393, 165)], "red", 3)
        self.draw.line((165, 40, 165, 127), "red", 2)
        rows, _ = self.read()
        early = [r for r in rows if float(r["pixel_y"]) < 125]
        self.assertGreater(len(early), 18)
        self.assertTrue(all(float(r["pixel_x"]) <= 30 for r in early))

    def test_unsupported_short_color_does_not_become_a_series(self):
        self.draw.line((35, 35, 389, 95), "blue", 3)
        self.draw.line((155, 163, 180, 173), "red", 3)
        rows, plot = self.read()
        self.assertEqual({row["curve_group"] for row in rows}, {"blue"})
        self.assertIn("red", plot["unsupported_short_colours"])

    def test_interrupted_neutral_grid_and_real_horizontal_stroke(self):
        from traces import suppress_grid
        import numpy as np
        mask = np.zeros((150,300),bool)
        mask[25:120:25,:]=True
        mask[:,::5]=False
        mask[130,25:189]=True
        result=suppress_grid(mask)
        self.assertFalse(result[:120].any())
        self.assertTrue(result[130,25:189].all())

    def test_mask_isolated_title_but_keep_crossing_stroke(self):
        from traces import annotation_boxes
        words=dict(text=["Test","Title"],conf=[95,95],left=[30,150],top=[30,30],
                   width=[50,50],height=[18,18])
        self.draw.text((40,40),"Test",fill="black")
        self.draw.line((135,44,245,44),"blue",width=3)
        self.assertEqual(annotation_boxes(self.image,self.plot["box"],words),[(37,37,93,61)])

    def test_pale_curve_and_grid(self):
        for y in (90, 185):
            self.draw.line((10, y, 409, y), (200, 200, 200), 2)
        self.draw.line((25, 25, 390, 135), (216, 231, 250), 3)
        rows, _ = self.read()
        self.assertGreater(len(rows), 150)
        self.assertTrue(all(abs(float(r["pixel_y"])-25-(float(r["pixel_x"])-25)*110/365) < 2
                            for r in rows))

    def test_explicit_bounds_preserve_negative_data(self):
        self.draw.line((12, 215, 403, 84), "red", 3)
        rows, _ = self.read(x_bounds=[-10, 350], y_bounds=[-80, 100])
        self.assertTrue(all(-10 <= float(r["x"]) <= 350 and -80 <= float(r["capacity"]) <= 100
                            for r in rows))
        self.assertTrue(any(float(r["capacity"]) < 0 for r in rows))


class LineKeyTests(unittest.TestCase):
    def key(self,colors):
        image=Image.new('RGB',(240,150),'white')
        pen=ImageDraw.Draw(image)
        for i,color in enumerate(colors):
            y=18+i*35
            for x in range(12,54,7):
                pen.line((x,y,x+4,y),fill=color,width=2)
            pen.text((65,y-6),'Condition '+str(i),fill='black')
        return image

    def test_same_hue_lines_and_duplicate_ink(self):
        from traces import framed_lines,keyed_palette
        import numpy as np
        colors=[(124,42,148),(250,0,240),(10,165,85),(10,165,85)]
        labels=iter(['Pale','Dark','One','Two'])
        rows=framed_lines(self.key(colors),(0,0,240,150),lambda *args:next(labels))
        self.assertEqual(len(rows),4)
        crop=np.full((120,300,3),255,'uint8')
        for i,color in enumerate(colors):
            crop[10+i*20,20:280]=color
        include=np.ones(crop.shape[:2],bool)
        palette=keyed_palette(rows,crop,include)
        self.assertEqual([q['rgb'] for q in palette],[list(c) for c in colors[:3]])
        self.assertEqual([q['identity_ambiguous'] for q in palette],[False,False,True])
        include[10]=False
        self.assertFalse(keyed_palette(rows,crop,include))

    def test_duplicate_or_missing_text_does_not_establish_a_key(self):
        from traces import framed_lines
        im=self.key(['red','blue','green','purple'])
        for label in ('','same'):
            self.assertFalse(framed_lines(im,(0,0,240,150),lambda *args:label))

    def test_last_muted_or_neutral_row_cannot_disappear(self):
        from traces import framed_lines
        for color,count in [((93,52,83),4),('black',0)]:
            labels=iter(['A','B','C','D'])
            im=self.key(['red','blue','green',color])
            rows=framed_lines(im,(0,0,240,150),lambda *args:next(labels))
            self.assertEqual(len(rows),count)
