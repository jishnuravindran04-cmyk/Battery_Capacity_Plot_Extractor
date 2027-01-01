import csv,json,tempfile,unittest
from types import SimpleNamespace
import pymupdf
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image,ImageDraw
from extract import classify_x_axis, discover, process_paper, profiled_markers, same_panel, sha256, summarize_run
from extract import capacity_square_template,colour_palette,convert,crossed_marker_scores,deduplicate_trace_rows,digitise,fit_axis,frames,is_capacity_label,link_ridges,match_isolated_measurements,numbers,short_colour_legend,steep_trace_samples

class NumericalTests(unittest.TestCase):
 def test_x_axis_quantity_and_units(self):
  labels = {
   '5 17 29 41 53)\nCycle time (days)': ('time', 'days'),
   'Cycle time\n[hours]': ('time', 'hours'),
   'Ageing Time in d': ('time', 'days'),
   'Cycling time': ('time', None),
   '3 18 33\ntidays': ('time', 'days'),
   'Eq. full cycles': ('cycles', 'equivalent full cycles'),
   '6 12 18 24\nEq. full cycles': ('cycles', 'equivalent full cycles'),
   'Cycle Number (N)\nStored for 10 days': ('cycles', None),
   'EFC': ('cycles', 'equivalent full cycles'),
   'Voltage (V)\nCells cycled at 25 C': (None, None),
   'Voltage (V)': (None, None),
  }
  for label, expected in labels.items():
   with self.subTest(label=label):
    self.assertEqual(classify_x_axis(label), expected)

 def test_stacked_panels_use_their_own_x_ticks(self):
  image = Image.new('RGB',(250,340),'white')
  boxes = [[50,10,220,90],[50,180,220,260]]
  # Encode the source row in the crop so the OCR stubs can distinguish it.
  ImageDraw.Draw(image).line((0,90,249,90), fill='red')
  def label(crop,psm):
   if crop.height == 120 or crop.width < 105:
    return 'Capacity'
   return 'Cycle Number' if crop.getpixel((0,0)) == (255,0,0) else 'Time (days)'
  def ticks(crop,psm=11):
   if crop.mode=='L' or psm==6:
    return []
   if crop.width<100:
    return [(20,10,100),(20,30,90),(20,50,80)]
   scale = 100 if crop.getpixel((0,0)) == (255,0,0) else 1
   return [(20,10,0),(70,10,scale),(120,10,2*scale)]
  with patch('extract.frames',return_value=boxes), patch('extract.ocr',side_effect=label), patch('extract.numbers',side_effect=ticks):
   top,bottom = discover(image)
  self.assertEqual((top['x_kind'],bottom['x_kind']),('cycles','time'))
  self.assertAlmostEqual(top['x_fit']['slope']/bottom['x_fit']['slope'],100)

 def test_profile_marker_grid_requires_visible_unmasked_ink(self):
  image=Image.new('RGB',(170,85),'white')
  draw=ImageDraw.Draw(image)
  for x,y in [(10,10),(35,45),(60,50),(110,55)]:
   draw.ellipse((x-4,y-4,x+4,y+4),fill='blue')
  plot={'box':[25,20,140,70],'exclude':[[52,40,67,60]],
        'x_calibration':[[35,0],[135,4]],'measurement_grid':[0,4,1],
        'curves':[{'id':'cell','rgb':[0,0,255],'marker_template':[10,10,5]}]}
  matches=profiled_markers(image,plot)
  self.assertEqual(matches[0][3],[(35,45),(110,55)])

 def test_profile_matching_preserves_inset(self):
  self.assertTrue(same_panel([10,10,200,200],[11,10,201,199]))
  self.assertFalse(same_panel([10,10,200,200],[55,80,105,140]))

 def test_stacked_frames_have_separate_vertical_extents(self):
  image=Image.new('RGB',(400,600),'white')
  draw=ImageDraw.Draw(image)
  for top in (15,205,395):
   draw.rectangle((60,top,350,top+150),outline=(230,230,230),width=2)
  boxes=frames(image)
  self.assertEqual(len(boxes),3)
  self.assertTrue(all(148<=b-t<=152 for _,t,_,b in boxes))

 def test_render_profile_and_discovered_panel_share_a_page(self):
  with tempfile.TemporaryDirectory() as td:
   root=Path(td)
   pdf=root/'paper.pdf'
   with pymupdf.open() as doc:
    page=doc.new_page(width=120,height=80)
    page.draw_line((10,15),(100,25),color=(1,0,0),width=2)
    page.draw_line((10,46),(100,56),color=(1,0,0),width=2)
    doc.save(pdf)
   plot={'id':'reviewed','page':1,'image_index':-1,'box':[20,25,330,100],
         'x_calibration':[[30,0],[300,100]],'y_calibration':[[30,1],[90,0]],
         'curves':[{'id':'red','rgb':[255,0,0]}]}
   other=dict(plot,id='auto_2',box=[20,115,330,200],relevant=True,
              y_calibration=[[120,1],[195,0]])
   candidates=[dict(plot,id='auto_1',relevant=True),other]
   with patch('extract.discover',return_value=candidates):
    report=process_paper(pdf,args=SimpleNamespace(ignore_profiles=False,extract_auto=True),
                         out=root,profiles={sha256(pdf):[plot]})
   summary=summarize_run([report])
   self.assertEqual((summary['profile_exports'],summary['ocr_exports']),(1,1))
   self.assertEqual(summary['selected_without_export'],0)
   for item in report['plots']:
    self.assertTrue((root/('paper_'+sha256(pdf)[:8])/item['directory']/'data.csv').is_file())

 def test_measurement_symbols_omit_matching_fit_lines(self):
  im=Image.new('RGB',(300,170),'white')
  draw=ImageDraw.Draw(im)
  boxes=[(10,y,100,y+16) for y in (10,28,46,64)]
  draw.line((17,18,36,18),fill='blue')
  draw.ellipse((23,32,29,38),fill='blue')
  draw.line((17,54,36,54),fill='red')
  draw.rectangle((23,68,29,74),fill='red')
  draw.line((112,42,283,42),fill='blue')
  draw.line((112,105,283,105),fill='red')
  for x in (130,190,250):
   draw.ellipse((x-3,57,x+3,63),fill='blue')
   draw.rectangle((x-3,122,x+3,128),fill='red')
  with patch('extract.ocr',side_effect=['Blue measured','Red measured']):
   series=match_isolated_measurements(im,{'box':[0,0,299,169],'legend_exclude':boxes})
  self.assertEqual([len(s[3]) for s in series],[3,3])
  self.assertEqual({y for s in series for _,y in s[3]},{60,125})

 def test_abbreviated_capacity_axis_requires_charge_units(self):
  self.assertTrue(is_capacity_label('C / Ah'))
  self.assertTrue(is_capacity_label('C [mAh]'))
  for label in ('C','C / °C','p / kPa','R / Ohm'):
   self.assertFalse(is_capacity_label(label))

 def test_short_legend_uses_aligned_swatches_over_other_ink(self):
  im=Image.new('RGB',(220,110),'white')
  draw=ImageDraw.Draw(im)
  draw.rectangle((76,20,83,27),fill='red')
  draw.ellipse((76,51,83,58),fill='blue')
  draw.rectangle((46,17,68,63),fill='green')
  with patch('extract.legend_regions',return_value=[(45,10,195,39),(45,40,195,72)]):
   masks,palette=short_colour_legend(im,(0,0,220,110))
  self.assertEqual([rgb for _,rgb in palette],[[255,0,0],[0,0,255]])
  self.assertTrue(all(left>68 for left,_,_,_ in masks))

 def test_capacity_axis_marker_requires_square_swatch(self):
  tokens={'text':['Discharge','Capacity'],'conf':[95,95],
          'left':[130,215],'top':[40,40],'width':[80,70],'height':[22,22],
          'block_num':[1,1],'par_num':[1,1],'line_num':[1,1]}
  with patch('extract.pytesseract.image_to_data',return_value=tokens):
   for expected in (True,False):
    im=Image.new('RGB',(300,100),'white')
    draw=ImageDraw.Draw(im)
    draw.line((50,50,75,50),fill='black')
    draw.line((85,50,115,50),fill='black')
    if expected:
     draw.rectangle((75,45,85,55),outline='black')
    else:
     draw.polygon([(80,43),(74,55),(86,55)],outline='black')
    self.assertEqual(capacity_square_template(np.array(im)) is not None,expected)

 def test_crossing_keeps_directions_and_flags_uncertainty(self):
  active={0:{'x':8,'y':18,'velocity':2},1:{'x':8,'y':22,'velocity':-2}}
  links,ambiguous=link_ridges(active,[18,22],10,8,2)
  self.assertEqual(links,{0:1,1:0})
  self.assertEqual(ambiguous,{0,1})
  links,_=link_ridges(active,[33],10,8,2)
  self.assertEqual(links,{})

 def test_deduplicate_same_ridge_without_collapsing_distinct_curves(self):
  common={'curve_group':'grayscale','pixel_x':12,'ambiguous_link':False}
  rows=[dict(common,pixel_y=10.,segment=0),dict(common,pixel_y=10.5,segment=1),
        dict(common,pixel_y=15.,segment=1),dict(common,curve_group='red',pixel_y=10.,segment=0)]
  result=deduplicate_trace_rows(rows)
  self.assertEqual([row['pixel_y'] for row in result],[10.,15.,10.])
  self.assertTrue(result[0]['ambiguous_link'])

 def test_steep_tracing_recovers_ink_and_skips_vertical_bar(self):
  im=Image.new('L',(110,100),0)
  draw=ImageDraw.Draw(im)
  draw.line((20,15,33,82),fill=1,width=2)
  draw.line((80,15,80,82),fill=1)
  mask=np.array(im)
  tracks=steep_trace_samples(mask,np.zeros_like(mask))
  self.assertGreater(sum(len(track) for track in tracks),20)
  self.assertTrue(all(x<40 and mask[y,x] for track in tracks for x,y in track))
  self.assertEqual(steep_trace_samples(mask,mask),[])

 def test_cross_marker_rejects_fit_line_and_error_bar(self):
  im=Image.new('L',(110,85),0)
  draw=ImageDraw.Draw(im)
  draw.line((20,20,36,36),fill=1)
  draw.line((20,36,36,20),fill=1)
  draw.line((78,12,78,46),fill=1,width=2)
  draw.line((70,12,86,12),fill=1)
  draw.line((70,46,86,46),fill=1)
  draw.line((10,57,95,76),fill=1,width=2)
  scores=crossed_marker_scores(np.array(im),5)
  self.assertGreater(scores[28,28],.99)
  self.assertLess(scores[:,55:].max(),.99)
  self.assertLess(scores[55:].max(),.99)

 def test_extract_monochrome_curve_while_excluding_grid(self):
  im=Image.new('RGB',(300,200),'white')
  draw=ImageDraw.Draw(im)
  draw.line((10,145,285,145),fill='black',width=2)
  draw.line((30,40,260,120),fill='black',width=3)
  plot={'box':[10,10,285,185],'x_calibration':[[10,0],[285,100]],
        'y_calibration':[[10,100],[185,0]]}
  with tempfile.TemporaryDirectory() as td:
   out=Path(td)
   digitise(im,plot,out)
   with (out/'data.csv').open() as stream:
    rows=list(csv.DictReader(stream))
   self.assertGreater(len(rows),100)
   self.assertEqual({row['curve_group'] for row in rows},{'grayscale'})
   self.assertTrue(all(float(row['pixel_y'])<125 for row in rows))

 def test_merge_red_hue_wrap_only_for_similar_colours(self):
  im=Image.new('RGB',(100,80),'white')
  draw=ImageDraw.Draw(im)
  draw.line((5,20,95,20),fill=(240,6,4),width=3)
  draw.line((5,40,95,40),fill=(222,24,32),width=3)
  plot={'box':[0,0,100,80]}
  self.assertEqual([group['id'] for group in colour_palette(im,plot)],['red'])
  draw.line((5,60,95,60),fill=(230,25,110),width=9)
  self.assertEqual([group['id'] for group in colour_palette(im,plot)],['red','pink'])

 def test_decimal_comma_ticks(self):
  tokens={'text':['0,95','0,875','1,000','-0,8','1.2'],
          'conf':[95]*5,'left':[0]*5,'top':[0]*5,'width':[10]*5,'height':[10]*5}
  with patch('extract.pytesseract.image_to_data',return_value=tokens):
   self.assertEqual([value for _,_,value in numbers(Image.new('RGB',(20,20)))],
                    [.95,.875,-.8,1.2])

 def test_dual_axis_exports_only_identified_capacity_curves(self):
  im=Image.new('RGB',(240,180),'white')
  draw=ImageDraw.Draw(im)
  draw.line((20,50,215,85),fill='blue',width=3)
  draw.line((20,100,215,130),fill='red',width=3)
  plot={'box':[10,10,225,160],'x_calibration':[[10,0],[225,100]],
        'y_calibration':[[10,21],[160,19]],
        'curves':[{'id':'blue','rgb':[0,0,255]},{'id':'red','rgb':[255,0,0]}],
        'secondary_y_axis':{'primary_hue':120,'secondary_hue':0}}
  with tempfile.TemporaryDirectory() as td:
   out=Path(td)
   digitise(im,plot,out/'identified')
   with (out/'identified'/'data.csv').open() as stream:
    self.assertEqual({row['curve_group'] for row in csv.DictReader(stream)},{'blue'})
   plot['secondary_y_axis']['primary_hue']=None
   self.assertEqual(digitise(im,plot,out/'ambiguous')['status'],'needs_review')
   self.assertFalse((out/'ambiguous'/'data.csv').exists())

 def test_light_frame_with_gap_and_internal_gridline(self):
  im=Image.new('RGB',(500,350),'white')
  draw=ImageDraw.Draw(im)
  for line in [(70,40,440,40),(70,300,440,300),(70,40,70,170),
               (70,185,70,300),(440,40,440,300),(70,150,440,150)]:
   draw.line(line,fill=(231,231,231),width=2)
  boxes=frames(im)
  self.assertEqual(len(boxes),1)
  self.assertTrue(all(abs(a-b)<=2 for a,b in zip(boxes[0],[70,40,440,300])))

 def test_calibration(self):
  self.assertAlmostEqual(convert(50,[[0,0],[100,1000]]),500)
  self.assertAlmostEqual(convert(25,[[0,1],[100,100]],'log'),10**.5)
  self.assertAlmostEqual(convert(50,[[0,100],[100,60]]),80)
 def test_ocr_requires_consistency(self):
  self.assertIsNone(fit_axis([(1,2),(3,4)]))
  self.assertIsNone(fit_axis([(0,0),(0,0),(100,1000)]))
  fit=fit_axis([(0,0),(100,1000),(200,2000),(300,99999)])
  self.assertAlmostEqual(fit['slope'],10)
 def test_raster_curves_and_inset_exclusion(self):
  im=Image.new('RGB',(450,300),'white');d=ImageDraw.Draw(im)
  d.line((20,50,420,150),fill=(255,0,0),width=3)
  d.line((20,190,420,210),fill=(0,0,255),width=3)
  p={'id':'synthetic','box':[20,20,420,260],'x_calibration':[[20,0],[420,1000]],
     'y_calibration':[[20,100],[260,40]],'curves':[{'id':'red','rgb':[255,0,0]},{'id':'blue','rgb':[0,0,255]}],
     'exclude':[[180,20,260,260]]}
  with tempfile.TemporaryDirectory() as td:
   digitise(im,p,Path(td))
   with open(Path(td)/'data.csv') as f:rows=list(csv.DictReader(f))
   self.assertGreater(len(rows),200)
   self.assertEqual(set(r['curve_group'] for r in rows),{'red','blue'})
   for r in rows:
    px=float(r['pixel_x']);self.assertFalse(180<=px<=260)
    true_y=50+(px-20)*.25 if r['curve_group']=='red' else 190+(px-20)*.05
    truth=100-(true_y-20)*.25
    self.assertLess(abs(float(r['capacity'])-truth),.4)

if __name__=='__main__':unittest.main()
