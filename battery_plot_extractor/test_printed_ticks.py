"""Independent axis geometries. No PDF, benchmark or OCR engine required."""
import unittest

from PIL import Image, ImageDraw

from extract import fit_axis
from printed_ticks import paired_ticks, refine_fit, refine_local_axes


class PhysicalTicks(unittest.TestCase):
    def setUp(self):
        self.box = (26,32,426,352)
        self.image = Image.new("RGB",(480,410),"white")
        pen = ImageDraw.Draw(self.image)
        l,t,r,b = self.box
        pen.rectangle(self.box,outline="black")
        for x in range(l+40,r,40):
            pen.line((x,t,x,t+6),"black")
            pen.line((x,b,x,b-6),"black")
        for y in range(t+32,b,32):
            pen.line((l,y,l+6,y),"black")
            pen.line((r,y,r-6,y),"black")
        self.x = fit_axis([(l+80*i+6,i*30) for i in range(5)])
        self.y = fit_axis([(t+64*i-4,1.2-.1*i) for i in range(1,5)])

    def test_displaced_labels_and_subdivisions(self):
        p = dict(box=self.box,x_fit=self.x,y_fit=self.y,x_calibration=[],y_calibration=[],
                 cycle_origin_pixel=32)
        refine_local_axes(self.image,p)
        self.assertEqual(p['cycle_origin_pixel'],26)
        self.assertAlmostEqual(p['x_calibration'][1][1],150)
        self.assertAlmostEqual(p['y_calibration'][0][1],1.2)
        self.assertAlmostEqual(p['y_calibration'][1][1],.7)
        self.assertEqual(p['y_fit']['ticks'],4)
        self.assertEqual(p['x_fit']['support'][-1],[346,120])

    def test_zero_can_be_an_interior_tick(self):
        fit=fit_axis([(72,0),(152,5),(312,15),(392,20)])
        refined=refine_fit(self.image,self.box,'x',fit)
        self.assertEqual(refined['support'][0],[66,0])
        self.assertAlmostEqual(refined['slope'],5/80)

    def test_one_sided_or_missing_ticks_cannot_correct_labels(self):
        pen=ImageDraw.Draw(self.image)
        pen.line((66,33,66,40),"white")
        self.assertFalse(paired_ticks(self.image,self.box,'x'))
        self.assertIs(refine_fit(self.image,self.box,'x',self.x),self.x)

    def test_gridlines_never_supply_subdivisions(self):
        pen=ImageDraw.Draw(self.image)
        for x in range(66,426,40):
            pen.line((x,32,x,352),"gray")
        self.assertFalse(paired_ticks(self.image,self.box,'x'))

    def test_unresolved_offset_and_inconsistent_labels(self):
        for xs in ([(26+80*i+1,10*i) for i in range(5)],
                   [(26+40*i+5,10*i) for i in range(8)],
                   [(31,0),(111,10),(191,20),(271,30.2)],
                   [(31,0),(111,10),(191,20),(265,30)],
                   [(40,0),(120,10),(200,20),(280,30)]):
            fit=fit_axis(xs)
            self.assertIsNotNone(fit)
            self.assertIs(refine_fit(self.image,self.box,'x',fit),fit)

    def test_secondary_or_vetoed_axes_unchanged(self):
        for key in ('secondary_y_axis','calibration_failure'):
            p=dict(box=self.box,x_fit=self.x,y_fit=self.y,x_calibration=[],y_calibration=[])
            p[key]={}
            refine_local_axes(self.image,p)
            self.assertIs(p['x_fit'],self.x)
            self.assertIs(p['y_fit'],self.y)

    def test_digitisation_respects_explicit_reviewed_anchors(self):
        import json
        from pathlib import Path
        import tempfile

        from extract import digitise
        ImageDraw.Draw(self.image).line((55,90,390,230),fill='blue',width=3)
        plot=dict(box=self.box,x_calibration=[[32,0],[352,120]],
                  y_calibration=[[92,1.1],[284,.8]],x_fit=self.x,y_fit=self.y,
                  calibration_source='manual',curves=[dict(id='A',rgb=[0,0,255])])
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)
            digitise(self.image,plot,out)
            recorded=json.loads((out/'plot.json').read_text())
        self.assertEqual(recorded['x_calibration'],[[32,0],[352,120]])
        self.assertEqual(recorded['y_calibration'],[[92,1.1],[284,.8]])
