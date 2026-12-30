"""Independent printed figures with known symbols, joins and distractors."""
import unittest

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageDraw

from extract import link_ridges, mark_crossings
from measurements import vector_observations
from symbols import (connected_symbols, dashed_key_boxes, glyph_peaks, grid_keys, grid_observations,
                     mask_color, style_evidence, unique_peaks)
from traces import periodic_fragments


class VectorEvidence(unittest.TestCase):
    def read(self, doc):
        page=doc[0]
        pix=page.get_pixmap(matrix=pymupdf.Matrix(3,3))
        im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
        return vector_observations(page,im,[25,25,570,340],lambda *a:'')

    def test_plain_vertices_are_not_observations(self):
        with pymupdf.open() as doc:
            page=doc.new_page(width=200,height=120)
            page.draw_polyline([(20,30),(45,43),(85,45),(140,60),(170,75)],color=(.2,.3,.7))
            self.assertFalse(self.read(doc))

    def test_repeated_closed_and_crossed_symbols(self):
        for shape in ('open circle','filled circle','open square','open diamond','plus'):
            with self.subTest(shape=shape), pymupdf.open() as doc:
                page=doc.new_page(width=200,height=120)
                color=(.16,.38,.7)
                pts=[(20,40),(50,60),(80,43),(110,55),(140,75),(170,78)]
                page.draw_polyline(pts,color=color,width=.7)
                for x,y in pts:
                    if (x,y)==pts[2]:
                        continue  # a real vertex, but no printed symbol
                    if shape.endswith('circle'):
                        page.draw_circle((x,y),2,color=color,fill=color if shape.startswith('filled') else None)
                    elif shape=='open square':
                        page.draw_rect((x-2,y-2,x+2,y+2),color=color)
                    elif shape=='open diamond':
                        page.draw_polyline([(x-2,y),(x,y-2),(x+2,y),(x,y+2),(x-2,y)],color=color)
                    else:
                        page.draw_line((x-1,y),(x+1,y),color=color)
                        page.draw_line((x,y-1),(x,y+1),color=color)
                found,=self.read(doc)
                self.assertEqual(found['marker_shape'],shape)
                self.assertEqual(len(found['points']),5)
                self.assertNotIn(239.5,[p[0] for p in found['points']])

    def test_hidden_glyph_and_unrelated_shapes(self):
        with pymupdf.open() as doc:
            page=doc.new_page(width=200,height=120)
            color=(.2,.35,.8)
            pts=[(20,40),(50,46),(80,52),(110,58),(140,64),(170,70)]
            page.draw_polyline(pts,color=color)
            for x,y in pts:
                page.draw_circle((x,y),2,color=color)
                page.draw_circle((x,y+25),2,color=color)
            page.draw_rect((76,48,84,56),fill=(1,1,1),color=None)
            found,=self.read(doc)
            self.assertEqual(len(found['points']),5)
            self.assertTrue(all(abs(x-240)>10 for x,y in found['points']))

    def test_two_indistinguishable_connectors_are_withheld(self):
        with pymupdf.open() as doc:
            page=doc.new_page(width=200,height=120)
            for y in (37,53):
                pts=[(x,y+x/10) for x in (20,50,80,110,140,170)]
                page.draw_polyline(pts,color=(.8,0,0))
                for p in pts:
                    page.draw_circle(p,2,color=(.8,0,0))
            self.assertFalse(self.read(doc))


def glyph(draw, centre, radius, shape, color, stroke):
    x,y = centre
    r=radius
    if shape=='diamond':
        draw.line([(x-r,y),(x,y-r),(x+r,y),(x,y+r),(x-r,y)],fill=color,width=stroke)
    elif shape=='triangle':
        draw.polygon([(x,y-r),(x-r,y+r),(x+r,y+r)],fill=color)
    elif shape=='square':
        draw.rectangle((x-r,y-r,x+r,y+r),fill=color)
    else:
        draw.ellipse((x-r,y-r,x+r,y+r),outline=color,width=stroke,
                     fill=color if shape=='filled circle' else None)


class RasterEvidence(unittest.TestCase):
    def fixture(self,shape,radius,color,dashed=False):
        image=Image.new('RGB',(460,190),'white')
        draw=ImageDraw.Draw(image)
        stroke=max(1,radius//3)
        for x in range(20,440,40):
            draw.line((x,0,x,185),fill=(220,220,220))
        for y in range(25,186,40):
            draw.line((0,y,459,y),fill=(210,210,210))
        truth=[(x,35+x//5) for x in (37,114,191,268,345,422)]
        for x in range(14,440):
            if not dashed or x%14<8:
                draw.line((x,35+x//5,x+1,35+(x+1)//5),fill=color,width=stroke)
        # Other curve, disconnected segments, error bars and a bend.
        draw.line([(15,150),(190,136),(238,151),(437,151)],fill=color,width=stroke)
        draw.line((190,183,288,24),fill=(205,56,34),width=2)
        for x,y in truth:
            draw.line((x,y-radius-6,x,y+radius+6),fill=(75,75,75))
            draw.line((x-3,y-radius-6,x+3,y-radius-6),fill=(75,75,75))
            glyph(draw,(x,y),radius,shape,color,stroke)
        key=Image.new('RGB',(2*radius+3,2*radius+3),'white')
        glyph(ImageDraw.Draw(key),(radius+1,radius+1),radius,shape,color,stroke)
        mask=mask_color(np.asarray(image),color,22)
        template=mask_color(np.asarray(key),color,22)
        peaks=unique_peaks(glyph_peaks(mask,template),radius)
        return peaks,truth

    def test_complete_raster_inventories(self):
        for shape in ('open circle','filled circle','square','triangle','diamond'):
            for r,color in [(3,(20,67,184)),(6,(140,193,229)),(10,(150,187,145))]:
                with self.subTest(shape=shape,r=r):
                    observed,expected=self.fixture(shape,r,color,dashed=r==6)
                    self.assertEqual(observed,expected)

    def test_dashed_connector_does_not_count_as_a_circle(self):
        mask=np.zeros((95,390),np.uint8)
        for x in range(5,370,15):
            cv2.line(mask,(x,55),(x+7,55),1,2)
        temp=np.zeros((15,15),np.uint8)
        cv2.circle(temp,(7,7),6,1,2)
        self.assertFalse(glyph_peaks(mask,temp))

    def test_occluded_symbol_keeps_only_supported_centres(self):
        m=np.zeros((100,380),np.uint8)
        for x in (40,130,220,310):
            cv2.circle(m,(x,51),10,1,3)
        template=m[39:64,28:53].copy()
        m[39:50,125:137]=0
        m[:,207:234]=0
        self.assertEqual(unique_peaks(glyph_peaks(m,template),9),[(40,51),(130,51),(310,51)])

    def test_coincident_and_nearby_peaks_are_distinct_only_with_support(self):
        self.assertEqual(unique_peaks([(.92,10,40),(.74,12,41),(.85,19,40)],5),
                         [(10,40),(19,40)])

    def test_shared_key_below_panel(self):
        image=Image.new('RGB',(540,415),'white')
        pen=ImageDraw.Draw(image)
        for row,(shape,color) in enumerate([('open circle','blue'),('filled circle','red'),('square','green')]):
            y=45+65*row
            pen.line((28,y,490,y),fill=color,width=2)
            for x in (38,101,175,258,396,464):
                glyph(pen,(x,y),7,shape,color,2)
            key=272+38*row
            pen.line((90,key,145,key),fill=color,width=2)
            glyph(pen,(118,key),7,shape,color,2)
            pen.text((150,key-5),'Example series',fill='black')
        labels=iter(['Alpha','Beta','Gamma'])
        groups=connected_symbols(np.asarray(image),dict(box=(12,15,510,240)),lambda *a:next(labels),[])
        self.assertEqual([g['series_label'] for g in groups],['Alpha','Beta','Gamma'])
        self.assertEqual([len(g['points']) for g in groups],[6,6,6])

        # The padded text margin contains a real main-plot symbol. The
        # inner frame and a separate annotation mask must still be blank.
        labels=iter(['Alpha','Beta','Gamma'])
        padded=[155,15,295,135]
        plot=dict(box=(12,15,510,240),exclude=[padded,[380,90,415,130]],
                  inset_masks=[(padded,[220,25,287,70])])
        groups=connected_symbols(np.asarray(image),plot,lambda *a:next(labels),[])
        self.assertEqual([len(g['points']) for g in groups],[5,5,6])
        self.assertTrue(any(abs(x-175)<2 for x,y in groups[0]['points']))
        self.assertFalse(any(abs(x-258)<2 for x,y in groups[0]['points']))
        self.assertEqual(plot['exclude'][0],padded)

    def test_key_rejects_unrelated_colours(self):
        image=Image.new('RGB',(500,330),'white')
        pen=ImageDraw.Draw(image)
        for y,color in [(220,'blue'),(250,'green'),(280,'red')]:
            pen.line((80,y,129,y),fill=color,width=2)
            glyph(pen,(104,y),6,'open circle',color,2)
        self.assertFalse(connected_symbols(np.asarray(image),dict(box=(12,10,480,200)),lambda *a:'',[]))

    def test_neutral_error_bar_caps_cannot_form_symbols(self):
        image=Image.new('RGB',(420,235),'white')
        pen=ImageDraw.Draw(image)
        for x in range(25,405,20):
            pen.line((x,70,x,144),fill='black')
            for y in (70,144):
                pen.line((x-4,y,x+4,y),fill='black')
        self.assertFalse(grid_keys(np.asarray(image))[1])
        self.assertFalse(grid_observations(np.asarray(image),[0,0,419,234],lambda *a:'label'))

    def test_boxed_key_with_error_bars_and_a_missing_symbol(self):
        im=Image.new('RGB',(480,325),'white')
        pen=ImageDraw.Draw(im)
        pen.rectangle((80,8,399,82),outline='black')
        truth=[]
        for i,color in enumerate(('red','blue','cyan','yellow')):
            x,y=110+i//2*156,28+i%2*33
            glyph(pen,(x,y),5,'filled circle',color,1)
            pen.text((x+15,y-15),('ALPHA','BETA','GAMMA','DELTA')[i],fill='black',font_size=25)
            row=[]
            for x in range(34,470,60):
                y=116+i*49+x//30
                pen.line((x,y-16,x,y+16),fill='gray')
                for v in (y-16,y+16):
                    pen.line((x-4,v,x+4,v),fill='gray')
                if i==1 and x==154:
                    continue
                glyph(pen,(x,y),5,'filled circle',color,1)
                row.append((x,y))
            truth.append(row)
        glyph(pen,(54,160),5,'filled circle','red',1)  # isolated annotation
        labels=iter(['Alpha','Beta','Gamma','Delta'])
        groups=grid_observations(np.asarray(im),(0,0,479,324),lambda *a:next(labels))
        self.assertEqual([g['points'] for g in groups],truth)


class StrokeEvidence(unittest.TestCase):
    def test_unrelated_and_parallel_ridges_do_not_coast(self):
        active={1:dict(x=0,y=21,velocity=1),2:dict(x=0,y=25,velocity=-1),
                3:dict(x=0,y=60,velocity=-1),4:dict(x=0,y=20,velocity=1)}
        mark_crossings(active,[23],{0:1},{0},2,10,2)
        self.assertEqual([i for i,v in active.items() if v.get('merged')],[2])

    def test_short_merge_uses_motion_but_long_gap_stops_prediction(self):
        active={1:dict(x=0,y=21,velocity=1,merged=True),2:dict(x=0,y=27,velocity=-1,merged=True)}
        matched,ambiguous=link_ridges(active,[21,27],6,10,2)
        self.assertEqual(matched,{0:2,1:1})
        self.assertEqual(ambiguous,{0,1})
        self.assertEqual(link_ridges(active,[21,27],12,10,2)[0],{0:1,1:2})

    def test_style_requires_real_connecting_strokes(self):
        mask=np.zeros((220,410),bool)
        points=[(35,35),(119,35),(203,35),(287,35),(371,35)]
        mask[34:37,35:372]=1
        self.assertTrue(all(v=={'solid'} for v in style_evidence(mask,points,18)))
        mask[:]=False
        for x in range(35,371,14):
            mask[34:37,x:x+7]=True
        self.assertTrue(all(v=={'dashed'} for v in style_evidence(mask,points,18)))
        mask[:]=False
        self.assertFalse(any(style_evidence(mask,points,18)))

    def test_regular_dashes_survive_holes_and_faint_continuous_ink_is_rejected(self):
        m=np.zeros((140,360),bool)
        for x in range(20,340,14):
            if not 120<=x<=160:
                m[45:48,x:x+7]=True
        self.assertGreater(periodic_fragments(m,m).sum(),120)
        faint=m.copy()
        faint[46,10:355]=True
        self.assertFalse(periodic_fragments(m,faint).any())

    def test_regular_short_text_stems_are_not_dashes(self):
        m=np.zeros((120,310),bool)
        for x in range(15,290,15):
            m[50:59,x:x+3]=True
        self.assertFalse(periodic_fragments(m).any())

    def test_three_colour_dashed_legend_exclusion(self):
        im=Image.new('RGB',(400,240),'white')
        pen=ImageDraw.Draw(im)
        for y,color in [(70,'red'),(100,'blue'),(130,'black')]:
            pen.ellipse((59,y-7,73,y+7),fill=color)
            pen.line((48,y,54,y),fill=color,width=2)
            pen.line((79,y,83,y),fill=color,width=2)
            pen.text((87,y-5),'Test legend',fill=color)
        self.assertEqual(len(dashed_key_boxes(np.asarray(im))),3)


class LegendEvidence(unittest.TestCase):
    def vector_key(self,shape,hide=False,duplicate=False):
        from measurements import legend_vectors
        with pymupdf.open() as doc:
            page=doc.new_page(width=200,height=120)
            color=(1,0,0)
            centres=[(20,40),(55,50),(90,60),(140,55),(175,70)]
            def draw(x,y):
                if shape=='cross':
                    page.draw_line((x-2,y+2),(x+2,y-2),color=color,width=1)
                    page.draw_line((x-2,y-2),(x+2,y+2),color=color,width=1)
                elif shape=='filled circle':
                    page.draw_circle((x,y),2,color=None,fill=color)
                else:
                    page.draw_rect((x-2,y-2,x+2,y+2),color=None,fill=color)
            draw(30,15)
            if duplicate:
                draw(44,15)
            for p in centres:
                draw(*p)
            draw(*centres[0])  # Overprinted path must not double-count.
            page.draw_line((15,40),(185,60),color=color,width=.75)
            page.draw_line((65,65),(69,69),color=color,width=1)
            if hide:
                page.draw_rect((171,66,179,74),color=None,fill=(1,1,1))
            pix=page.get_pixmap(matrix=pymupdf.Matrix(3,3))
            rgb=np.asarray(Image.frombytes('RGB',(pix.width,pix.height),pix.samples))
            plot=dict(box=[20,20,570,340],legend_exclude=[[65,30,155,65]])
            style='cross marker' if shape=='cross' else 'isolated marker'
            series=[('A','A',[255,0,0],[(3*x,3*y) for x,y in centres[:3]],style)]
            return legend_vectors(page,rgb,plot,series)

    def test_repeated_legend_paths_without_connector_vertices(self):
        for shape in ('filled square','filled circle','cross'):
            with self.subTest(shape=shape):
                points,kind=self.vector_key(shape)['A']
                self.assertEqual(kind,shape)
                self.assertEqual(len(points),5)
                self.assertEqual(points[-1],(524.5,209.5))

    def test_occluded_paths_and_duplicate_keys(self):
        for shape in ('cross','filled circle'):
            self.assertEqual(len(self.vector_key(shape,hide=True)['A'][0]),4)
            self.assertFalse(self.vector_key(shape,duplicate=True))

    def test_short_dashes_require_a_connected_repeated_pattern(self):
        points=[(20,40),(100,40),(180,40),(215,40),(250,40)]
        mask=np.zeros((90,300),bool)
        for x,_ in points[:2]:
            for offset in (17,33,49):
                mask[39:42,x+offset:x+offset+8]=True
        for x,_ in points[2:4]:
            mask[39:42,x+17:x+25]=True
        self.assertTrue(all(v=={'dashed'} for v in style_evidence(mask,points,20)))
        mask[:,200:210]=False
        self.assertFalse(any(style_evidence(mask,points,20)[-2:]))
        self.assertFalse(any(style_evidence(mask,points[2:],20)))

    def test_visible_core_next_to_competing_ink(self):
        from symbols import partially_covered_symbols
        key=np.zeros((16,16),'uint8')
        cv2.circle(key,(8,8),7,1,-1)
        ink=np.zeros((100,250),'uint8')
        other=np.zeros_like(ink)
        cv2.circle(ink,(100,50),6,1,-1)
        cv2.line(ink,(20,50),(230,50),1,2)
        cv2.line(other,(70,46),(130,46),1,2)
        ink[other>0]=0
        peaks=partially_covered_symbols(ink,other,key)
        self.assertTrue(peaks)
        self.assertTrue(all(np.hypot(x-100,y-50)<3 for _,x,y in peaks))
        ink[:]=0
        cv2.line(ink,(20,50),(230,50),1,2)
        self.assertFalse(partially_covered_symbols(ink,other,key))
