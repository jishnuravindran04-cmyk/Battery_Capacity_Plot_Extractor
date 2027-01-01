import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pymupdf
from PIL import Image, ImageDraw

from extract import (classify_x_axis, discover, fit_axis, process_paper,
                     resolve_axis, restore_occluded_frames, retry_readings, retry_ticks,
                     run, secondary_scale, tick_bands)


class DiscoveryTests(unittest.TestCase):
    def test_precedence_and_caption_boundary(self):
        self.assertEqual(classify_x_axis("Full Cycle Equivalents in #\nTime in days"),
                         ("cycles", "equivalent full cycles"))
        self.assertEqual(classify_x_axis("Ageing Time in d\nFigure 8: cycle test"), ("time","days"))
        self.assertEqual(classify_x_axis("0 5 10\nFig. 3. Capacity over cycles"), (None,None))
        self.assertEqual(classify_x_axis("Time (h)\nCycling"), ("time","hours"))

    def test_no_duplicate_tick_votes_or_nonfinite_calibration(self):
        self.assertIsNone(fit_axis([(0,0), (50,1), (50,1), (100,float("nan"))]))
        self.assertIsNone(fit_axis([(0,0), (50,1), (100,3)]))
        fit = fit_axis([(0,0), (50,1), (50,1), (100,2)])
        self.assertEqual(fit["ticks"], 3)

    def test_padded_faint_tick_retry_maps_to_source(self):
        im = Image.new("L", (360,220), 255)
        draw = ImageDraw.Draw(im)
        for x in (70,170,270):
            draw.text((x,170), "12", fill=220)
        def tick_ocr(strip, psm):
            self.assertEqual(strip.getextrema(), (0,255))
            margin = ((strip.width-48)//3-200)//2
            return [(24+3*(margin+x), 37, v) for x,v in [(0,0), (100,1), (200,2)]]
        with patch("extract.numbers", side_effect=tick_ocr):
            fit = retry_ticks(im,(70,10,270,160),"x")
        self.assertAlmostEqual(fit["slope"], .01)
        self.assertAlmostEqual(fit["offset"], -.7)

    def test_conflicting_scales_rejected(self):
        im = Image.new("L", (360,220),255)
        with patch("extract.numbers", side_effect=[
            [(126,40,0), (426,40,1), (726,40,2)], [(126,40,0), (426,40,10), (726,40,20)], [], []
        ]):
            self.assertIsNone(retry_ticks(im,(70,10,270,160),"x"))

    def test_local_resistance_label_wins_and_neighbor_ticks_are_not_secondary(self):
        image = Image.new("RGB",(720,350),"white")
        boxes = [[110,55,350,220],[440,55,680,220]]
        def labels(crop,psm):
            if psm==7:
                return "Relative resistance in %"
            return "Time (days)" if crop.width>200 else "Relative capacity in %"
        def ticks(crop,psm=11):
            if crop.mode=="L" or psm==6:
                return []
            if crop.width>100:
                return [(20,10,0),(100,10,5),(180,10,10)]
            return [(20,10,100),(20,60,95),(20,110,90)]
        with patch("extract.frames",return_value=boxes), patch("extract.ocr",side_effect=labels), \
                patch("extract.numbers",side_effect=ticks):
            left,right=discover(image)
        self.assertTrue(left["relevant"])
        self.assertIn("y_calibration",left)
        self.assertNotIn("secondary_y_axis",left)
        self.assertFalse(right["relevant"])

    def test_recover_partially_hidden_upper_border(self):
        gray = np.full((220,300),255,np.uint8)
        gray[30:201,40]=gray[30:201,280]=0
        gray[30,170:280]=0
        areas = [[40,95,280,200],[52,10,170,76]]
        self.assertEqual(restore_occluded_frames(areas,gray)[0], [40,30,280,200])
        gray[52:64,40]=255
        self.assertEqual(restore_occluded_frames(areas,gray)[0],areas[0])

    def test_mixed_page_rendered_and_raster_duplicate_suppressed(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            pdf=root/"mixed.pdf"
            buf=io.BytesIO()
            Image.new("RGB",(300,240),"white").save(buf,"PNG")
            with pymupdf.open() as doc:
                page=doc.new_page(width=300,height=260)
                page.insert_image((0,0,100,80),stream=buf.getvalue())
                page.draw_rect((10,120,150,190))
                doc.save(pdf)
            embedded = dict(id="native",box=[10,10,280,210],relevant=True)
            vector = dict(id="vector",box=[30,360,450,570],relevant=True)
            with patch("extract.discover",side_effect=[[embedded],[dict(embedded),vector]]):
                report=process_paper(pdf,args=SimpleNamespace(ignore_profiles=True,extract_auto=False),
                                     out=root,profiles={})
            self.assertEqual([p["plot"] for p in report["plots"]], ["native","vector"])

    def test_empty_defaults_and_explicit_profile_file(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "local.json"
            mapping = {"a" * 64: [{"id": "synthetic"}]}
            path.write_text(json.dumps(mapping))
            for file, expected in ((None, {}), (path, mapping)):
                args = SimpleNamespace(input="paper.pdf", output=td, ignore_profiles=False,
                                       profiles=file, jobs=1)
                with self.subTest(file=file), patch("builtins.print"), patch(
                    "extract.process_paper", return_value={"pdf": "paper.pdf", "status": "ok"}
                ) as proc:
                    run(args)
                    self.assertEqual(proc.call_args.kwargs["profiles"], expected)

    def test_ignore_profiles_does_not_open_explicit_file(self):
        with tempfile.TemporaryDirectory() as td:
            args=SimpleNamespace(input="paper.pdf",output=td,ignore_profiles=True,
                                 profiles="missing.json",jobs=1)
            with patch("extract.process_paper",return_value={"pdf":"paper.pdf","status":"ok"}) as proc, \
                    patch("builtins.print"):
                run(args)
            self.assertEqual(proc.call_args.kwargs["profiles"],{})

    def test_two_calibrations_in_one_read_are_order_independent(self):
        primary = [(0,0),(50,1),(100,2),(500,10)]
        for other in ([(0,100),(50,105),(100,110),(500,150)],
                      [(x,y+20) for x,y in primary]):
            self.assertIsNone(fit_axis(primary+other))
            self.assertIsNone(fit_axis(list(reversed(other+primary))))

    def test_independent_ticks_required_to_resolve_calibrations(self):
        linear = [(20*x,x) for x in range(7)]
        incompatible = [(0,100),(60,103),(120,106)]
        for reads in ([linear]*4+[incompatible], [incompatible,linear]):
            self.assertEqual(resolve_axis(reads,(0,120),1),(None,"ambiguous tick scales"))
        self.assertEqual(resolve_axis([linear,linear[:-1]],(0,120),1)[0]["ticks"],7)
        shifted = [(x+.3,y) for x,y in linear]
        self.assertIsNotNone(resolve_axis([linear,shifted],(0,120),1)[0])

    def test_intercept_conflict_across_late_retry_crops(self):
        im = Image.new("L",(360,220),255)
        def ticks(strip,psm):
            margin = ((strip.width-48)//3-200)//2
            return [(24+3*(margin+100*i),40,i+(10 if margin==40 else 0)) for i in range(3)]
        with patch("extract.numbers",side_effect=ticks) as ocr:
            errors = {}
            self.assertIsNone(retry_ticks(im,(70,10,270,160),"x",diagnostics=errors))
            self.assertEqual(errors,{"x":"ambiguous tick scales"})
            self.assertEqual(ocr.call_count,4)

    def test_primary_read_cannot_bypass_conflicting_retries(self):
        im = Image.new("RGB",(440,310),"white")
        def labels(crop,psm):
            return "Time (days)" if crop.width>200 else "Capacity (%)"
        def ticks(crop,psm=11):
            if crop.mode=="L" and crop.width>500:
                margin=((crop.width-48)//3-200)//2
                return [(24+3*(margin+x),40,v) for x,v in [(0,0),(100,10),(200,20)]]
            if crop.mode=="RGB" and crop.width>200 and psm==11:
                return [(20,10,0),(120,10,1),(220,10,2)]
            return []
        with patch("extract.frames",return_value=[[80,40,280,190]]), \
                patch("extract.ocr",side_effect=labels), patch("extract.numbers",side_effect=ticks):
            candidate,=discover(im)
        self.assertEqual(candidate["calibration_failure"]["x"],"ambiguous tick scales")
        self.assertNotIn("x_calibration",candidate)

    def test_adjacent_and_inset_ticks_cannot_establish_main_scale(self):
        for points in ([(210,0),(270,1),(330,2)],[(10,0),(30,1),(50,2)]):
            self.assertIsNone(resolve_axis([points],(0,200),1)[0])
        mixed = [(10,5,0),(110,5,1),(210,40,2)]
        self.assertEqual(list(tick_bands(mixed,"x",0)),[])
        parallel = [(x,y,x+offset) for y,offset in [(5,0),(40,50)] for x in (0,100,200)]
        self.assertIsNone(resolve_axis(tick_bands(parallel,"x",0),(0,200),1)[0])

    def test_ambiguous_secondary_axis_blocks_export(self):
        im = Image.new("RGB",(480,320),"white")
        def ticks(crop,psm=11):
            if crop.mode=="L" or psm==6:
                return []
            if crop.width>200:
                return [(20,10,0),(120,10,1),(220,10,2)]
            offsets = [0,20] if crop.width==67 else [0]
            return [(15,15+i*75,100-i+offset) for offset in offsets for i in range(3)]
        with patch("extract.frames",return_value=[[80,40,280,190]]), \
                patch("extract.ocr",side_effect=["Capacity (%)","Time (days)"]), \
                patch("extract.numbers",side_effect=ticks):
            candidate,=discover(im)
        self.assertEqual(candidate["calibration_failure"],{"secondary_y":"ambiguous tick scales"})
        self.assertNotIn("y_calibration",candidate)

    def test_clipped_decimal_band_cannot_outvote_complete_ticks(self):
        im = Image.new("L",(260,260),255)
        for y in (40,115,190):
            ImageDraw.Draw(im).rectangle((46,y-5,73,y+5),fill=0)
        with patch("extract.numbers",return_value=[(60,24+3*(18+75*i),15-5*i) for i in range(3)]):
            fit = retry_ticks(im,(100,40,240,190),"y",[[(40,.15),(115,.10),(190,.05)]])
        self.assertAlmostEqual(fit["slope"],-.1/150)

    def test_two_local_ticks_can_veto_but_not_calibrate_shared_axis(self):
        from extract import conflicts_with_shared
        fit = fit_axis([(0,100),(50,95),(100,90)])
        self.assertTrue(conflicts_with_shared([(10,0,10),(10,50,5)],"y",0,fit,(0,100)))
        self.assertFalse(conflicts_with_shared([(10,0,100),(10,50,95)],"y",0,fit,(0,100)))
        self.assertIsNone(fit_axis([(0,10),(50,5)]))

    def test_small_parallel_label_shift_is_not_centring_noise(self):
        ticks = [(i,i+v) for i in (0,100,200) for v in (0,1)]
        self.assertIsNone(fit_axis(ticks))

    def test_distant_zero_outside_wide_frame_does_not_distort_fit(self):
        ticks = [(85,0)]+[(100+i*100,i) for i in range(1,7)]
        fit,reason = resolve_axis([ticks],(100,750),1)
        self.assertIsNone(reason)
        self.assertEqual(fit["ticks"],6)
        self.assertAlmostEqual(fit["offset"],-1)

    def test_nearly_coincident_reads_do_not_establish_three_ticks(self):
        self.assertIsNone(fit_axis([(0,0),(1,.01),(100,1)]))

    def test_fragments_veto_but_never_establish_calibration(self):
        primary = [(0,0),(100,1),(200,2)]
        for other in ([(0,0),(100,10),(200,20)],[(0,10),(100,11),(200,12)]):
            halves = [other[:2],other[1:]]
            self.assertIsNone(resolve_axis(halves,(0,200),1)[0])
            for crops in ([primary,*halves],[*halves,primary]):
                self.assertEqual(resolve_axis(crops,(0,200),1),(None,"ambiguous tick scales"))
            self.assertIsNotNone(resolve_axis([primary,halves[0],halves[0]],(0,200),1)[0])

    def test_partial_retry_crops_reach_axis_comparison(self):
        im = Image.new("L",(360,220),255)
        partial = [[(126,40,10),(426,40,11)],[],[],[(444,40,11),(744,40,12)]]
        with patch("extract.numbers",side_effect=partial):
            reason = {}
            fit = retry_ticks(im,(70,10,270,160),"x",[[(70,0),(170,1),(270,2)]],reason)
        self.assertIsNone(fit)
        self.assertEqual(reason,{"x":"ambiguous tick scales"})

    def test_equally_supported_extremes_cannot_hide_behind_middle_fit(self):
        reads = [[(x+shift,x) for x in (0,100,200)] for shift in (0,-4,4)]
        for i in range(3):
            self.assertEqual(resolve_axis(reads[i:]+reads[:i],(0,200),1),
                             (None,"ambiguous tick scales"))
        shifted = [(x+4,y+1) for x,y in reads[0]]
        self.assertIsNone(resolve_axis([reads[0],shifted],(0,200),1)[0])
        self.assertIsNone(fit_axis(reads[0]+shifted))

    def test_more_ticks_cannot_erase_an_independent_scale_in_the_same_band(self):
        primary = [(40*i,i) for i in range(6)]
        for other in ([(0,10),(100,11),(200,12)],[(10,20),(90,22),(170,24)]):
            self.assertEqual(resolve_axis([primary+other],(0,200),1),
                             (None,"ambiguous tick scales"))

    def test_mixed_decimal_loss_needs_independent_confirming_labels(self):
        ticks = [(40*i,1+i/10) for i in range(6)]
        damaged = [(0,10),(80,12),(160,14)]
        self.assertIsNone(resolve_axis([ticks,damaged],(0,200),1)[0])
        fit,reason = resolve_axis([ticks,damaged+[ticks[1],ticks[3]]],(0,200),1)
        self.assertIsNone(reason)
        self.assertEqual(fit["ticks"],6)

    def test_secondary_retries_check_offsets_and_incomplete_evidence(self):
        strip = Image.new("RGB",(67,180),"white")
        native = [(12,15,100),(12,90,95),(12,165,90)]
        retry = [(60,24+3*y,v) for _,y,v in native]
        for first,last,expected in [
            (native,[(x,y,v+10) for x,y,v in retry],"ambiguous tick scales"),
            (native[::2],retry[::2],"insufficient ticks for possible secondary axis"),
            (native,retry,None),
        ]:
            with patch("extract.numbers",side_effect=[first,[],last]):
                fit,reason = secondary_scale(strip,25,(40,190))
            self.assertEqual(reason,expected)
            self.assertEqual(fit is None,expected is not None)

    def test_secondary_conflict_on_late_read_blocks_primary_export(self):
        image = Image.new("RGB",(480,320),"white")
        def ticks(crop,psm=11):
            if crop.mode=="L":
                if crop.width==249 and psm==11:
                    return [(60,24+3*(15+75*i),120-i) for i in range(3)]
                return []
            if crop.width>200:
                return [(20,10,0),(120,10,1),(220,10,2)] if psm==11 else []
            return [(15,15+i*75,100-i) for i in range(3)]
        with patch("extract.frames",return_value=[[80,40,280,190]]), \
                patch("extract.ocr",side_effect=["Capacity (%)","Time (days)"]), \
                patch("extract.numbers",side_effect=ticks):
            candidate,=discover(image)
        self.assertEqual(candidate["calibration_failure"],{"secondary_y":"ambiguous tick scales"})
        self.assertNotIn("y_calibration",candidate)

    def test_off_frame_secondary_retry_cannot_displace_consistent_native_read(self):
        strip = Image.new("RGB",(67,180),"white")
        native = [(12,15,100),(12,65,95),(12,115,90)]
        for last_y,expected in [(168,3),(165,4)]:
            retry = [(60,24+3*y,v) for _,y,v in native+[(12,last_y,85)]]
            with patch("extract.numbers",side_effect=[native,[],retry]):
                fit,reason = secondary_scale(strip,25,(40,190))
            self.assertIsNone(reason)
            self.assertEqual(fit["ticks"],expected)
            self.assertAlmostEqual(fit["slope"],-.1)

    def test_neighbouring_right_scale_cannot_become_local_left_axis(self):
        image = Image.new("RGB",(700,300),"white")
        boxes = [[80,40,280,190],[370,40,570,190]]
        ImageDraw.Draw(image).point((305,25),fill="black")
        def labels(crop,psm):
            if psm==7:
                return ""
            return "Time (days)" if crop.width>200 else "Capacity (%)"
        def ticks(crop,psm=11):
            if crop.mode=="L" or psm==6 or crop.width==67:
                return []
            if crop.width>200:
                return [(20,10,0),(120,10,1),(220,10,2)]
            if crop.getpixel((0,0))==(0,0,0):
                return [(8,15+75*i,50-i) for i in range(3)]
            return [(50,15+75*i,100-i) for i in range(3)]
        with patch("extract.frames",return_value=boxes),patch("extract.ocr",side_effect=labels), \
                patch("extract.numbers",side_effect=ticks):
            left,right = discover(image)
        self.assertNotIn("secondary_y_axis",left)
        self.assertEqual(right["y_fit"]["support"][0][1],100)

    def test_x_retry_crop_stops_above_adjacent_frame(self):
        image = Image.new("L",(360,320),255)
        ImageDraw.Draw(image).rectangle((0,175,359,250),fill=0)
        def inspect(crop,psm):
            self.assertEqual(crop.getextrema(),(255,255))
            return []
        with patch("extract.numbers",side_effect=inspect) as read:
            self.assertEqual(list(retry_readings(image,(70,10,270,160),"x",boundary=175)),[])
        self.assertEqual(read.call_count,4)

    def test_only_retry_local_ticks_veto_shared_x_scale(self):
        image = Image.new("RGB",(450,500),"white")
        boxes = [[80,40,280,190],[80,260,280,410]]
        def labels(crop,psm):
            if crop.height==70:
                return ""
            return "Time (days)" if crop.width>200 else "Capacity (%)"
        def ticks(crop,psm=11):
            if crop.mode=="L" or psm==6 or crop.width==67:
                return []
            if crop.width>200:
                return [(20,10,0),(120,10,1),(220,10,2)]
            return [(50,15+75*i,100-i) for i in range(3)]
        def retries(im,box,axis,**kwargs):
            if axis=="x" and box[3]==190:
                yield [(80,0),(180,10)]
        with patch("extract.frames",return_value=boxes),patch("extract.ocr",side_effect=labels), \
                patch("extract.numbers",side_effect=ticks),patch("extract.retry_readings",side_effect=retries):
            top,bottom = discover(image)
        self.assertEqual(top["calibration_failure"],{"x":"local ticks conflict with shared scale"})
        self.assertNotIn("x_calibration",top)
        self.assertIn("x_calibration",bottom)


class SharedTickEvidence(unittest.TestCase):
    def test_duplicate_digit_needs_two_agreeing_maps(self):
        from extract import corroborates_shared_x
        ticks=[(20*i,i) for i in range(7)]
        shared=fit_axis(ticks)
        duplicate=[(0,0),(20,1),(40,2),(80,2),(100,5)]
        self.assertTrue(corroborates_shared_x([ticks,duplicate],shared,(0,120)))
        for other in ([(0,0),(80,2)], duplicate[:-2]+[(80,3),(100,5)],
                      [(x,v*10) for x,v in ticks]):
            self.assertFalse(corroborates_shared_x([ticks,other],shared,(0,120)))
