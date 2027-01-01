"""Synthetic panels and PDFs, independent of the reference corpus and its profiles."""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw
import pymupdf

from extract import (describe_capacity_loss, discover, frames, has_vector_frame, horizontal_scales,
                     process_paper, same_panel, secondary_scale)
from panel_evidence import (axis_palettes, calendar_cycle_axes, capacity_soh_evidence,
                            open_frames, soh_key, supported_symbols)


class FrameTests(unittest.TestCase):
    def test_open_axes_need_outward_ticks(self):
        im = Image.new('L', (420,310), 255)
        pen = ImageDraw.Draw(im)
        pen.line([(60,20),(60,260),(385,260)],fill=0,width=2)
        self.assertFalse(list(open_frames(np.asarray(im))))
        for x in range(100,380,45):
            pen.line((x,260,x,269),fill=0,width=2)
        for right in (False,True):
            if right:
                pen.line((385,20,385,260),fill=0,width=2)
            self.assertEqual(sum(same_panel(c,[60,20,385,260]) for c in frames(im)),1)

    def test_nested_key_does_not_hide_faint_frame(self):
        im = Image.new('RGB',(440,350),'white')
        key,outer = [120,160,260,240],[45,40,400,300]
        ImageDraw.Draw(im).rectangle(key,outline='black')
        with patch('extract.light_frames',return_value=[outer]), \
                patch('extract.framed_legends',return_value=[key]):
            self.assertIn(outer,frames(im))

    def test_local_efficiency_axis_overrides_shared_capacity(self):
        im = Image.new('RGB',(840,340),'white')
        boxes = [[120,60,360,225],[560,60,800,225]]
        def title(crop,psm):
            if psm==7:
                return ''
            if crop.height==82:
                return 'Voltage efficiency'
            return 'Cycles' if crop.width>220 else 'Discharge capacity / Ah'
        with patch('extract.frames',return_value=boxes), patch('extract.ocr',side_effect=title), \
                patch('extract.numbers',return_value=[]):
            first,second = discover(im)
        self.assertTrue(first['relevant'])
        self.assertFalse(second['relevant'])
        self.assertEqual(second['y_label_ocr'],'Voltage efficiency')

    def test_filled_rules_on_page_with_raster(self):
        with pymupdf.open() as doc:
            page = doc.new_page(width=300,height=300)
            buf = io.BytesIO()
            Image.new('RGB',(300,240),'white').save(buf,'PNG')
            page.insert_image((0,0,150,120),stream=buf.getvalue())
            page.draw_rect((30,230,190,231),fill=(0,0,0),color=None)
            self.assertFalse(has_vector_frame(page))
            page.draw_rect((30,150,31,230),fill=(0,0,0),color=None)
            self.assertTrue(has_vector_frame(page))


class AxisTests(unittest.TestCase):
    def test_loss_unit_needs_matching_full_title(self):
        im = Image.new('RGB',(500,400),'white')
        original = dict(box=[110,95,450,250],y_label_ocr='rised capacity loss')
        for text in ('Efficiency in %', 'Capacity in %', 'Capacity loss',
                     'Linearized capacity loss in % (trial Z)', 'Linearized capacity loss (%)',
                     'Linearised capacity loss / %'):
            candidate = dict(original)
            with patch('extract.ocr',return_value=text):
                describe_capacity_loss(im,candidate,110)
            if text.startswith(('Linearized', 'Linearised')):
                self.assertEqual(candidate['y_unit'],'percent')
                self.assertEqual(candidate['y_quantity'],'linearized capacity loss')
            else:
                self.assertNotIn('y_unit',candidate)
                self.assertEqual(candidate['y_quantity'],'capacity loss')

    def test_soh_requires_capacity_definition_and_local_support(self):
        self.assertFalse(capacity_soh_evidence('SOH vs cycles and battery capacity'))
        self.assertFalse(capacity_soh_evidence('SOH vs cycles',True))
        self.assertFalse(capacity_soh_evidence('SOH based on internal resistance. Capacity retention.',True))
        definition = capacity_soh_evidence('SOH determined according to the discharge capacity')
        self.assertTrue(definition)
        self.assertTrue(capacity_soh_evidence('Capacity retention under cycling',definition))
        self.assertTrue(capacity_soh_evidence('Capacity fade (expressed as SOH)'))

    def test_soh_axis_alone_does_not_select_plot(self):
        im = Image.new('RGB',(460,300),'white')
        with patch('extract.frames',return_value=[[120,50,380,220]]), \
                patch('extract.ocr',side_effect=lambda crop,psm:'Cycles' if crop.width>265 else 'SOH'), \
                patch('extract.numbers',return_value=[]):
            unknown, = discover(im,'SOH vs cycles')
            capacity, = discover(im,'SOH defined by capacity')
        self.assertEqual(unknown['rejection_reason'],'SOH lacks capacity evidence')
        self.assertTrue(capacity['relevant'])
        self.assertNotIn('y_calibration',capacity)

    def test_reversed_secondary_axis_cannot_override_conflicting_labels(self):
        strip = Image.new('RGB',(65,200),'white')
        native = [(12,y,y/100) for y in (20,100,180)]
        other = [(60,24+3*y,2-v) for _,y,v in native]
        with patch('extract.numbers',side_effect=[native,[],[]]):
            fit,error = secondary_scale(strip,0,(0,200),allow_reversed=True)
        self.assertIsNone(error)
        self.assertGreater(fit['slope'],0)
        with patch('extract.numbers',side_effect=[native,[],other]):
            self.assertEqual(secondary_scale(strip,0,(0,200),allow_reversed=True),
                             (None,'ambiguous tick scales'))

    def test_dual_legends_require_distinct_swatches_and_readable_conditions(self):
        im = Image.new('RGB',(300,200),'white')
        keys = [(0,0,140,100),(150,0,290,100)]
        pen = ImageDraw.Draw(im)
        for x,y,col in [(5,25,'green'),(5,75,'blue'),(155,25,'red'),(155,75,'purple')]:
            pen.rectangle((x,y,x+20,y+4),fill=col)
        def read(crop,psm):
            return ('10% SOC 25°C\n20% SOC 25°C' if crop.getpixel((5,25))[1]
                    else '50% DOD 1C/1C\n90% DOD 2C/1C')
        self.assertEqual(set(axis_palettes(im,keys,read)),{'top','bottom'})
        self.assertFalse(axis_palettes(im,keys,lambda crop,psm:'unknown'))
        pen.rectangle((155,25,175,29),fill='green')
        self.assertFalse(axis_palettes(im,keys,read))

    def test_dual_horizontal_axes_require_confirmed_keys_and_consistent_ticks(self):
        im = Image.new('RGB',(500,380),'white')
        candidate = dict(box=[100,120,400,300],id='a',x_kind='time',x_unit='days',
                         x_calibration=[[100,0],[400,30]])
        context = 'Lower axis for calendar ageing. Upper axis for cyclic ageing.'
        self.assertTrue(calendar_cycle_axes(context))
        self.assertFalse(calendar_cycle_axes('Upper axis for calendar ageing. Lower axis for cyclic ageing.'))
        ticks = [(30,10,0),(180,10,500),(330,10,1000)]
        keys = dict(top=[dict(id='cycle')],bottom=[dict(id='storage')])
        with patch('extract.framed_legends',return_value=[[],[]]), \
                patch('extract.ocr',return_value='Equivalent full cycles'), \
                patch('extract.axis_palettes',return_value=keys), \
                patch('extract.numbers',side_effect=[ticks,[],[],[]]*2+[
                    ticks,[],[],[(3*x,30,v/10) for x,y,v in ticks]]):
            lower,upper = horizontal_scales(im,dict(candidate),context)
            missing, = horizontal_scales(im,dict(candidate),'')
            conflict, = horizontal_scales(im,dict(candidate),context)
        self.assertEqual((lower['x_axis'],upper['x_axis']),('bottom','top'))
        self.assertEqual(lower['x_calibration'],candidate['x_calibration'])
        self.assertAlmostEqual(upper['x_calibration'][1][1],1000)
        self.assertNotIn('x_calibration',missing)
        self.assertNotIn('x_calibration',conflict)
        self.assertIn('ambiguous',conflict['calibration_failure']['horizontal_axes'])


class SymbolTests(unittest.TestCase):
    def test_dual_y_needs_unique_coloured_soh_key(self):
        im = Image.new('RGB',(400,260),'white')
        pen = ImageDraw.Draw(im)
        pen.ellipse((70,124,82,136),fill='blue')
        box = (20,20,380,240)
        words = dict(text=['SOH'],conf=[90],left=[80],top=[100],width=[40],height=[20])
        curves,keys = soh_key(im,box,words,True)
        self.assertEqual(curves[0]['marker_template'][:2],[76,130])
        self.assertLess(keys[0][0],76)
        self.assertGreater(keys[0][2],120)
        self.assertEqual(soh_key(im,box,dict(words,text=['Voltage']),True),([],[]))
        pen.ellipse((48,124,60,136),fill='red')
        self.assertEqual(soh_key(im,box,words,True),([],[]))

    def test_stack_needs_a_box_and_distinct_colours(self):
        im = Image.new('RGB',(420,270),'white')
        pen = ImageDraw.Draw(im)
        box = (20,20,380,240)
        for y,col in zip((100,130,160),('blue','red','green')):
            pen.ellipse((60,y-6,72,y+6),fill=col)
        self.assertEqual(soh_key(im,box,{},False),([],[]))
        pen.rectangle((45,80,175,180),outline='black',width=2)
        self.assertEqual(len(soh_key(im,box,{},False)[0]),3)
        pen.ellipse((60,154,72,166),fill='red')
        self.assertEqual(soh_key(im,box,{},False),([],[]))

    def test_reject_dash_different_ink_and_multiple_ordinates(self):
        rgb = np.full((100,200,3),255,np.uint8)
        rgb[20:22,15:30] = [0,0,255]
        rgb[30:41,50:61] = [255,0,0]
        rgb[65:76,90:101] = rgb[45:56,90:101] = rgb[40:51,140:151] = [0,0,255]
        template = dict(marker_template=[0,0,8],rgb=[0,0,255])
        self.assertEqual(supported_symbols(rgb,template,[(22,21),(55,35),(95,70),(96,50),(145,45)]),
                         [(145,45)])


class SourceTests(unittest.TestCase):
    def test_single_failed_fit_does_not_implicate_both_axes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/'scales.pdf'
            with pymupdf.open() as doc:
                doc.new_page(width=120,height=100)
                doc.save(path)
            candidate = dict(id='a',box=[20,20,300,260],relevant=True,
                             x_fit={'ticks':5},y_fit=None,
                             calibration_failure={'y':'ambiguous tick scales'})
            with patch('extract.discover',return_value=[candidate]), \
                    patch('extract.digitise') as trace, patch('builtins.print'):
                report = process_paper(path,args=SimpleNamespace(ignore_profiles=True,extract_auto=True),
                                       out=root,profiles={})
            trace.assert_not_called()
            item, = report['plots']
            self.assertEqual(item['failure_stage'],'calibration_failed')
            self.assertEqual(item['reason'],'Unverified linear calibration (y ambiguous tick scales)')
            self.assertEqual(candidate['failure_reason'],item['reason'])

    def test_render_retries_only_failed_sibling(self):
        for failure in ('calibration_failed','tracing_failed'):
            with self.subTest(failure=failure), TemporaryDirectory() as tmp:
                root = Path(tmp)
                path = root/'paired.pdf'
                image = io.BytesIO()
                Image.new('RGB',(600,300),'white').save(image,'PNG')
                with pymupdf.open() as doc:
                    page = doc.new_page(width=200,height=100)
                    page.insert_image(page.rect,stream=image.getvalue())
                    doc.save(path)
                first = dict(id='a',box=[20,20,260,280],relevant=True,
                             x_calibration=[[20,0],[260,1]],y_calibration=[[20,1],[280,0]])
                second = dict(first,id='b',box=[320,20,560,280],x_calibration=[[320,0],[560,1]])
                render = [dict(first),dict(second),dict(first,id='c',relevant=False,box=[0,0,30,50])]
                success = dict(status='provisional',points=5)
                results = [success,success]
                if failure=='calibration_failed':
                    del second['y_calibration']
                else:
                    results.insert(1,dict(status='needs_review',reason='missing key'))
                with patch('extract.discover',side_effect=[[first,second],render]), \
                        patch('extract.digitise',side_effect=results) as trace, patch('builtins.print'):
                    report = process_paper(path,args=SimpleNamespace(ignore_profiles=True,extract_auto=True),
                                           out=root,profiles={})
                self.assertEqual(report['status'],'candidates_found',report)
                self.assertEqual(trace.call_count,len(results))
                self.assertEqual([(p['plot'],p['image_index']) for p in report['plots'] if p.get('points')],
                                 [('a',0),('b',-1)])
                self.assertEqual(report['plots'][1]['failure_stage'],failure)
                saved = json.loads(next(root.glob('*/p1_render.candidates.json')).read_text())
                self.assertEqual([c['discovery_status'] for c in saved['candidates']],
                                 ['duplicate_embedded_panel','exported','classification_rejected'])

    def test_caption_forward_pointer_and_no_frame_diagnostics(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/'caption.pdf'
            with pymupdf.open() as doc:
                doc.new_page(width=300,height=150).insert_text((10,35),'Figure 2 (caption on next page)')
                page = doc.new_page(width=300,height=150)
                page.insert_text((10,125),'Figure 3. Unrelated SOH comparison.')
                page.insert_text((10,35),'Figure 2. Capacity retention over cycles.')
                doc.save(path)
            with patch('extract.discover',return_value=[]) as inspect, patch('builtins.print'):
                process_paper(path,args=SimpleNamespace(ignore_profiles=True,extract_auto=True),
                              out=root,profiles={})
            self.assertEqual(inspect.call_count,2)
            self.assertIn('Capacity retention',inspect.call_args_list[0].args[1])
            self.assertNotIn('Unrelated',inspect.call_args_list[0].args[1])
            saved = json.loads(next(root.glob('*/p1_render.candidates.json')).read_text())
            self.assertEqual(saved['discovery_status'],'no_frames')
