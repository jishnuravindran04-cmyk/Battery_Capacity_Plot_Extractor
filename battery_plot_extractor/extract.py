#!/usr/bin/env python3
"""Batch capacity-plot discovery and reviewable raster digitisation.
See README.md for scope, calibration format and unresolved curve identities.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, re, traceback
from collections import defaultdict
from pathlib import Path
import cv2
import fitz
import numpy as np
import pytesseract
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''): h.update(chunk)
    return h.hexdigest()

def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')

def ocr(im, psm=11):
    if im.width == 0 or im.height == 0:
        return ''
    return pytesseract.image_to_string(im, config=f'--psm {psm}')

def frames(im):
    """Find plot bounds from horizontal rules and supporting vertical edges."""
    a = np.array(im.convert('RGB')); g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    bw = (g < 215).astype('uint8') * 255
    k = max(35, im.width // 28)
    h = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((1,k),np.uint8))
    cs,_ = cv2.findContours(h,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    lines = [cv2.boundingRect(c) for c in cs]
    lines = [(x,y,w,hh) for x,y,w,hh in lines if w > max(70,im.width*.10) and hh < 7]
    out=[]
    for x,y,w,_ in lines:
        for xx,yy,ww,_ in lines:
            height=yy-y
            if not (max(55, im.height*.055)<height<im.height*.93): continue
            if abs(x-xx)>6 or abs(w-ww)>10: continue
            # Both vertical borders must exist; this rejects text/legend swatches.
            strengths=[]
            for border in (x,x+w-1):
                strip=bw[y:yy+1,max(0,border-4):min(im.width,border+5)]
                strengths.append(float(np.mean(np.max(strip,axis=1)>0)))
            if min(strengths)<.97: continue
            b=[x,y,x+w-1,yy]
            if not any(max(abs(u-v) for u,v in zip(b,c))<8 for c in out):out.append(b)
    # Remove rectangles spanning two vertically adjacent panels.
    strict = [b for b in out if not any(abs(b[0]-c[0])<8 and abs(b[2]-c[2])<8 and b[1]<=c[1] and b[3]>=c[3] and (b[3]-b[1])>(c[3]-c[1])*1.04 for c in out)]
    relaxed = sorted(light_frames(g), key=lambda box: -(box[2]-box[0])*(box[3]-box[1]))
    # Preserve the strict result when a fallback box describes the same panel
    # or spans a group of already detected panels.
    for candidate in relaxed:
        l,t,r,b = candidate
        for x,y,u,v in strict:
            overlap = max(0, min(r,u)-max(l,x)) * max(0, min(b,v)-max(t,y))
            if overlap > .65 * min((r-l)*(b-t), (u-x)*(v-y)):
                # A substantially smaller, fully nested panel is an inset.
                inset = (l > x+max(10,.05*(u-x)) and r < u-10
                         and t > y+10 and b < v-10)
                if not inset:
                    break
        else:
            strict.append(candidate)
    return sorted(strict, key=lambda box: (box[1], box[0]))

def light_frames(gray):
    """Recover lighter or interrupted borders without promoting grid lines."""
    height,width = gray.shape
    ink = (gray < 245).astype(np.uint8)
    joined = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((1,5), np.uint8))
    rules = cv2.morphologyEx(joined, cv2.MORPH_OPEN, np.ones((1,max(35,width//28)), np.uint8))
    # Read runs row by row so a trace touching the border cannot turn a
    # straight axis into a thick connected component.
    lines = []
    for y in range(height):
        changes = np.flatnonzero(np.diff(rules[y], prepend=0, append=0))
        for left,end in changes.reshape(-1,2):
            if end-left <= max(70,width*.10):
                continue
            right = end-1
            if not any(y-yy <= 6 and abs(left-l)<12 and abs(right-r)<12
                       for yy,l,r in lines):
                lines.append((y,int(left),int(right)))
    # A short vertical opening removes tick marks and horizontal grid crossings.
    vertical = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((9,1), np.uint8))
    candidates = []
    for i,(top,left,right) in enumerate(lines):
        span = right-left
        margin = max(8, round(span*.035))
        for bottom,lower_left,lower_right in lines[i+1:]:
            if bottom-top < max(55,height*.055) or bottom-top > height*.93:
                continue
            if abs(left-lower_left)>margin or abs(right-lower_right)>margin:
                continue
            edges = []
            for upper,lower in ((left,lower_left),(right,lower_right)):
                start = max(0,min(upper,lower)-margin)
                end = min(width,max(upper,lower)+margin+1)
                column = vertical[top:bottom+1,start:end]
                # Accept small gaps but require support over the whole edge.
                coverage = column.mean(axis=0)
                best = int(coverage.argmax())
                if coverage[best] < .76:
                    break
                edges.append(start+best)
            if len(edges)==2:
                candidates.append([edges[0],top,edges[1],bottom])
    # A horizontal rule inside a continuous frame can form a smaller box
    # with the same left and right edges. Keep the outer vertical extent.
    return [box for box in candidates if not any(
        abs(box[0]-other[0])<=5 and abs(box[2]-other[2])<=5
        and other[1]<=box[1] and other[3]>=box[3]
        and other[3]-other[1]>box[3]-box[1]+8 for other in candidates)]

def render_page(page, dest, page_number):
    path = dest/f'p{page_number}_render.png'
    page.get_pixmap(matrix=fitz.Matrix(3,3)).save(path)
    return -1, Image.open(path).convert('RGB'), path

def numbers(im, psm=11):
    if im.width == 0 or im.height == 0:
        return []
    d=pytesseract.image_to_data(im,config=f'--psm {psm}',output_type=pytesseract.Output.DICT)
    out=[]
    for i,t in enumerate(d['text']):
        t=t.strip().replace('−','-')
        # A trailing group of exactly three digits can be a thousands separator.
        if re.fullmatch(r'-?(?:0,\d+|[1-9]\d*,\d{1,2})',t):
            t=t.replace(',','.')
        if re.fullmatch(r'-?\d+(?:\.\d+)?',t) and float(d['conf'][i])>=45:
            out.append((d['left'][i]+d['width'][i]/2,d['top'][i]+d['height'][i]/2,float(t)))
    return out

def fit_axis(points):
    """Require >=3 mutually consistent OCR ticks; never guess a scale."""
    if len(points)<3:return None
    p=np.array(points,dtype=float); best=None
    for i in range(len(p)):
        for j in range(i):
            if abs(p[i,0]-p[j,0])<15 or p[i,1]==p[j,1]:continue
            slope=(p[i,1]-p[j,1])/(p[i,0]-p[j,0]); offset=p[i,1]-slope*p[i,0]
            residual=abs(p[:,1]-(slope*p[:,0]+offset))
            ok=residual<max(abs(p[i,1]-p[j,1])*.025,1e-5)
            if ok.sum()<3:continue
            if best is None or ok.sum()>best[0]:
                m,b=np.polyfit(p[ok,0],p[ok,1],1)
                best=(int(ok.sum()),float(m),float(b))
    return None if best is None else {'slope':best[1],'offset':best[2],'ticks':best[0]}

def axis_ink_hue(strip):
    """Read the dominant hue when the printed tick labels use coloured ink."""
    hsv = cv2.cvtColor(np.array(strip.convert('RGB')),cv2.COLOR_RGB2HSV)
    hues = hsv[:,:,0][(hsv[:,:,1]>100)&(hsv[:,:,2]>65)]
    if len(hues)<40:
        return None
    counts = np.bincount(hues,minlength=180)
    smoothed = sum(np.roll(counts,n) for n in range(-7,8))
    if smoothed.max()<.65*len(hues):
        return None
    return int(smoothed.argmax())

def hue_distance(first,second):
    separation = abs(first-second)
    return min(separation,180-separation)

def is_capacity_label(text):
    # C with an explicit ampere-hour unit is capacity; C by itself is not.
    return bool(re.search(r'capacit|\bc\s*[/\[(]\s*m?ah\b',text,re.I))

def discover(im):
    boxes=frames(im); result=[]
    for idx,box in enumerate(boxes):
        l,t,r,b=box
        # Shared y labels: use the leftmost frame in the same row.
        row=[c for c in boxes if abs(c[1]-t)<12 and abs(c[3]-b)<12]
        left=min(c[0] for c in row)
        strip=im.crop((max(0,left-120),t,left,b)).rotate(-90,expand=True)
        ylabel=ocr(strip,6)
        # Shared x labels: search lower panels aligned with this column.
        cols=[c for c in boxes if abs(c[0]-l)<12 and abs(c[2]-r)<12 and c[3]>=b]
        bottom=max(c[3] for c in cols)
        xlabel=ocr(im.crop((max(0,l-15),bottom,min(im.width,r+20),min(im.height,bottom+100))),6)
        capacity=is_capacity_label(ylabel)
        xtype='cycles' if re.search(r'cycl',xlabel,re.I) else ('time' if re.search(r'time|days|hours',xlabel,re.I) else None)
        if xtype and not capacity and left >= 40:
            # Read just the title, leaving the tick-label column for numbers().
            title_width = min(160, left)
            tick_gap = max(20, round(title_width * .28))
            title = im.crop((left-title_width,t,left-tick_gap,b))
            for angle in (-90, 90):
                title_text = ocr(title.rotate(angle,expand=True),7)
                if is_capacity_label(title_text):
                    ylabel = title_text
                    capacity = True
                    break
        normalized_capacity = False
        if xtype and not capacity:
            # Read the local axis: adjacent resistance panels can share the
            # row, but their actual-to-baseline ratio starts with R.
            for outer,inner in ((115,68),(145,60)):
                if l <= inner:
                    continue
                title = im.crop((max(0,l-outer),t,l-inner,b)).rotate(-90,expand=True)
                title = title.resize((2*title.width,2*title.height),Image.Resampling.BICUBIC)
                symbolic_label = ocr(title,7)
                if re.search(r'\bc\s*act\s*[/!|]\s*c',symbolic_label,re.I):
                    ylabel = symbolic_label
                    left = l
                    capacity = normalized_capacity = True
                    break
        xnums=numbers(im.crop((max(0,l-20),bottom,min(im.width,r+25),min(im.height,bottom+50))))
        xp=[(x+max(0,l-20),v) for x,y,v in xnums]
        tick_top = max(0,t-15)
        tick_bottom = min(im.height,b+15)
        y_ticks = im.crop((max(0,left-65),tick_top,left,tick_bottom))
        yn=numbers(y_ticks)
        yp=[(y+tick_top,v) for x,y,v in yn]
        xf,yf=fit_axis(xp),fit_axis(yp)
        if capacity and xtype and y_ticks.width and (
                normalized_capacity or re.search(r'\bm?Ah\b',ylabel,re.I)):
            # Decimal points can disappear at native OCR resolution.
            enlarged = y_ticks.resize((3*y_ticks.width,3*y_ticks.height),Image.Resampling.BICUBIC)
            retry = fit_axis([(y/3+tick_top,v) for x,y,v in numbers(enlarged,psm=6)])
            if retry and retry['slope']<0 and (yf is None or retry['ticks']>yf['ticks']):
                yf = retry
        if capacity and xtype and xf is None:
            # Long tick labels can run beyond the first crop at either end.
            # Read the wider strip as a block so OCR sees the complete row.
            tick_left = max(0,l-35)
            tick_strip = im.crop((tick_left,bottom,min(im.width,r+35),
                                  min(im.height,bottom+65)))
            retry = fit_axis([(x+tick_left,v) for x,y,v in numbers(tick_strip,psm=6)])
            if retry and retry['slope'] > 0:
                xf = retry
        candidate={'id':f'auto_{idx+1}','box':box,'x_label_ocr':xlabel.strip(),'y_label_ocr':ylabel.strip(),
                   'relevant':capacity and xtype is not None,'x_kind':xtype,'x_fit':xf,'y_fit':yf,
                   'status':'needs_review','calibration_source':'OCR; must be reviewed','curves':[]}
        if candidate['relevant'] and xf and yf:
            candidate['x_calibration']=[[l,xf['slope']*l+xf['offset']],[r,xf['slope']*r+xf['offset']]]
            candidate['y_calibration']=[[t,yf['slope']*t+yf['offset']],[b,yf['slope']*b+yf['offset']]]
            if normalized_capacity:
                candidate['y_unit']='fraction of baseline capacity'
            elif re.search(r'\bmAh\b',ylabel,re.I):
                candidate['y_unit']='mAh'
            elif re.search(r'\bAh\b',ylabel,re.I):
                candidate['y_unit']='Ah'
            right_start = min(r+3,im.width)
            right_ticks = im.crop((right_start,tick_top,min(r+70,im.width),tick_bottom))
            right_fit = fit_axis([(y+tick_top,v) for x,y,v in numbers(right_ticks)])
            if right_fit and right_fit['slope']<0:
                candidate['secondary_y_axis'] = {
                    'fit':right_fit,
                    'primary_hue':axis_ink_hue(y_ticks),
                    'secondary_hue':axis_ink_hue(right_ticks),
                }
        candidate['exclude'] = [[max(l,cl-65),max(t,ct-10),min(r,cr+8),min(b,cb+65)] for cl,ct,cr,cb in boxes if cl>l+10 and ct>t+5 and cr<=r and cb<b-10]
        result.append(candidate)
    return result

def legend_regions(im, box, *, min_rows=3, include_numbers=False, spacing=3.2, short=False):
    """Locate edge-aligned stacks of legend labels and their swatches."""
    l,t,r,b = box
    width,height = r-l,b-t
    words = pytesseract.image_to_data(im.crop(box), config='--psm 11',
                                     output_type=pytesseract.Output.DICT)
    lines = defaultdict(list)
    for i, token in enumerate(words['text']):
        if float(words['conf'][i]) < 45 or not re.search(r'[A-Za-z0-9]' if include_numbers else r'[A-Za-z]',token):
            continue
        x,y,w,h = (words[key][i] for key in ('left','top','width','height'))
        if 7 <= h <= height*(.14 if short else .09):
            key = tuple(words[k][i] for k in ('block_num','par_num','line_num'))
            lines[key].append((x,y,w,h))
    rows = sorted(lines.values(),key=lambda row: np.median([y+h/2 for x,y,w,h in row]))
    if len(rows) < min_rows:
        return []
    centres = [float(np.median([y+h/2 for x,y,w,h in row])) for row in rows]
    sizes = [float(np.median([h for x,y,w,h in row])) for row in rows]
    regions = {}
    for index,row in enumerate(rows):
        for x,_,_,_ in row:
            if width*.42 < x < width*.58:
                continue
            matched = [index]
            for j in range(index+1,len(rows)):
                gap = centres[j]-centres[matched[-1]]
                size = min(sizes[index],sizes[j])
                if gap > spacing*max(sizes[index],sizes[j]):
                    break
                if gap >= size*.8 and any(abs(x-u)<=size*(.9 if short else .55) for u,_,_,_ in rows[j]):
                    matched.append(j)
            if len(matched) < min_rows:
                continue
            gaps = np.diff([centres[j] for j in matched])
            if max(gaps) > 1.45*min(gaps):
                continue
            if centres[matched[0]] > height*.42 and centres[matched[-1]] < height*.58:
                continue
            size = float(np.median([sizes[j] for j in matched]))
            bounds = [word for j in matched for word in rows[j]]
            # Swatches typically precede the text; leave space for them.
            left = max(l,l+min(u for u,_,_,_ in bounds)-round(2.6*size))
            right = min(r,l+max(u+w for u,_,w,_ in bounds)+round(.35*size))
            if right-left > width*.65:
                continue
            for j in matched:
                top = max(t,t+round(centres[j]-.85*size))
                bottom = min(b,t+round(centres[j]+.85*size))
                region = (left,top,right,bottom)
                if j in regions:
                    x0,y0,x1,y1 = regions[j]
                    region = (min(x0,left),min(y0,top),max(x1,right),max(y1,bottom))
                regions[j] = region
    return [regions[j] for j in sorted(regions)]

def short_colour_legend(im,box):
    """Confirm a two-row legend through distinct coloured swatches."""
    rows = legend_regions(im,box,min_rows=2,include_numbers=True,short=True)
    if len(rows)!=2:
        return [],[]
    swatches = []
    divider = (rows[0][1]+rows[0][3]+rows[1][1]+rows[1][3])//4
    for row,(x0,y0,x1,y1) in enumerate(rows):
        # Use the left half only, where the swatch precedes the text.
        top,bottom = (y0,min(y1,divider)) if row==0 else (max(y0,divider),y1)
        pixels = np.array(im.crop((x0,top,(x0+x1)//2,bottom)).convert('RGB'))
        hsv = cv2.cvtColor(pixels,cv2.COLOR_RGB2HSV)
        ink = ((hsv[:,:,1]>80)&(hsv[:,:,2]>65)).astype(np.uint8)
        _,labels,stats,centres = cv2.connectedComponentsWithStats(ink)
        candidates = []
        for i,(x,y,w,h,area) in enumerate(stats[1:],1):
            if (x==0 or x+w>=ink.shape[1] or y==0 or y+h>=ink.shape[0]
                    or not (4<=w<=22 and 4<=h<=22 and .6<=w/h<=1.7 and area>=20)):
                continue
            color = np.median(pixels[labels==i],axis=0).astype(int).tolist()
            hue = int(cv2.cvtColor(np.array([[color]],np.uint8),cv2.COLOR_RGB2HSV)[0,0,0])
            candidates.append((float(centres[i,0])+x0,int(x)+x0,hue,color))
        swatches.append(candidates)
    pairs = [(a,b) for a in swatches[0] for b in swatches[1]
             if abs(a[0]-b[0])<=3 and hue_distance(a[2],b[2])>=18]
    if len(pairs)!=1:
        return [],[]
    pair = pairs[0]
    masks = [(max(x0,swatch[1]-5),y0,x1,y1) for (x0,y0,x1,y1),swatch in zip(rows,pair)]
    return masks,[(hue,color) for _,_,hue,color in pair]

def colour_palette(im, plot):
    if plot.get('curves'):
        a=np.array(im.convert('RGB'))
        curves=[]
        for c in plot['curves']:
            c=dict(c)
            if 'swatch' in c:
                x,y=c['swatch']; c['rgb']=a[y,x].tolist()
            curves.append(c)
        return curves
    l,t,r,b=plot['box'];a=np.array(im.convert('RGB'))[t:b,l:r]
    hsv=cv2.cvtColor(a,cv2.COLOR_RGB2HSV)
    usable=(hsv[:,:,1]>70)&(hsv[:,:,2]>65)
    for x0,y0,x1,y1 in plot.get('legend_exclude',[]):
        usable[y0-t:y1-t,x0-l:x1-l]=False
    pix=a[usable]
    if len(pix)<30:return []
    # Coarse hue families only. No automatic claim of individual cell identities.
    hp=cv2.cvtColor(pix.reshape(-1,1,3),cv2.COLOR_RGB2HSV)[:,0,0]
    samples = {}
    for name,low,high in [('red',0,12),('orange',12,30),('green',30,90),('blue',90,135),('purple',135,165),('pink',165,180)]:
        q=pix[(hp>=low)&(hp<high)]
        if len(q)>20:
            samples[name] = q
    if 'blue' in samples:
        hue_counts = np.bincount(hp[(hp>=90)&(hp<135)],minlength=135)
        teal_peak = 90+int(hue_counts[90:98].argmax())
        blue_peak = 98+int(hue_counts[98:135].argmax())
        weaker = min(hue_counts[teal_peak],hue_counts[blue_peak])
        if (blue_peak-teal_peak>=8 and weaker>=.15*len(samples['blue'])
                and hue_counts[teal_peak+2:blue_peak-1].min()<.25*weaker):
            split = (teal_peak+blue_peak)//2
            samples['teal'] = pix[(hp>=90)&(hp<split)]
            samples['blue'] = pix[(hp>=split)&(hp<135)]
    if 'red' in samples and 'pink' in samples:
        # OpenCV hue wraps from 179 to 0. Compression and antialiasing
        # can put pixels from the same red stroke on both sides.
        representatives = np.array([[np.median(samples[name],axis=0)
                                     for name in ('red','pink')]],dtype=np.uint8)
        hues = cv2.cvtColor(representatives,cv2.COLOR_RGB2HSV)[0,:,0]
        lab = cv2.cvtColor(representatives.astype(np.float32)/255,cv2.COLOR_RGB2LAB)[0]
        if hue_distance(int(hues[0]),int(hues[1]))<=8 and np.linalg.norm(lab[0]-lab[1])<=18:
            samples['red'] = np.concatenate((samples['red'],samples.pop('pink')))
    return [{'id':name,'rgb':np.median(q,axis=0).astype(int).tolist(),'identity':'colour family only'}
            for name,q in samples.items()]

def convert(v,cal,scale='linear'):
    (p0,v0),(p1,v1)=cal
    if p0==p1:raise ValueError('Calibration pixels must differ')
    f=(v-p0)/(p1-p0)
    if scale=='log':
        if min(v0,v1)<=0:raise ValueError('Log axis calibration values must be positive')
        return float(np.exp(np.log(v0)+f*(np.log(v1)-np.log(v0))))
    if scale!='linear':raise ValueError('Scale must be linear or log')
    return float(v0+f*(v1-v0))

def match_legend_markers(im, plot):
    """Return marker centres when each legend swatch has a distinct template."""
    boxes = plot.get('legend_exclude',[])
    if len(boxes)<2:
        return []
    l,t,r,b = plot['box']
    rgb = np.array(im.crop((l,t,r+1,b+1)).convert('RGB'))
    hsv = cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    templates = []
    for row,(x0,y0,x1,y1) in enumerate(boxes,1):
        swatch = im.crop((x0,y0,x1,y1))
        hue = axis_ink_hue(swatch)
        if hue is None:
            return []
        delta = abs(hsv[:,:,0].astype(np.int16)-hue)
        mask = ((np.minimum(delta,180-delta)<=14)&(hsv[:,:,1]>95)&(hsv[:,:,2]>65)).astype(np.uint8)
        legend = mask[y0-t:y1-t,x0-l:x1-l]
        if not legend.any():
            return []
        distance = cv2.distanceTransform(legend,cv2.DIST_L2,5)
        _,thickness,_,(x,y) = cv2.minMaxLoc(distance)
        radius = max(5,round(1.5*thickness))
        if thickness<3 or not (radius<=x<legend.shape[1]-radius and radius<=y<legend.shape[0]-radius):
            return []
        template = legend[y-radius:y+radius+1,x-radius:x+radius+1].copy()
        occupied = np.flatnonzero(legend.any(axis=0))
        if occupied[-1]-occupied[0] < 2*radius:
            return []
        dashed = bool(np.any(np.diff(occupied)>2))
        px,py = x0-l+x,y0-t+y
        color = np.median(rgb[py-2:py+3,px-2:px+3].reshape(-1,3),axis=0).astype(int).tolist()
        label_start = x0+x+2*radius
        if label_start>=x1:
            return []
        label_image = im.crop((label_start,y0,x1,y1))
        label = ocr(label_image,7).strip()
        if not label or any(label.casefold()==existing[3].casefold() for existing in templates):
            return []
        for a,c,d,e in [*boxes,*plot.get('exclude',[])]:
            mask[max(0,c-t):max(0,e-t),max(0,a-l):max(0,d-l)]=0
        # The swatch line is horizontal, while the data line can slope.
        # Give the marker core more weight than those connecting strokes.
        yy,xx = np.ogrid[-radius:radius+1,-radius:radius+1]
        aperture = (xx*xx+yy*yy <= (.86*radius)**2).astype(np.uint8)
        score = cv2.matchTemplate(mask,template,cv2.TM_SQDIFF,mask=aperture)
        score = 1-score/aperture.sum()
        score = np.pad(score,radius,constant_values=0)
        _,components,stats,_ = cv2.connectedComponentsWithStats(mask)
        spans = stats[:,2:4].max(axis=1)
        span = spans[components]
        # Connected strokes provide independent evidence when marker shapes
        # look similar at this resolution.
        core = cv2.distanceTransform(mask,cv2.DIST_L2,5)
        supported = ((span<4*radius if dashed else span>6*radius)
                     & (components>0) & (core>=.46*thickness))
        score[~supported]=0
        templates.append((hue,radius,score,label,color,row,dashed))
    # Keep the colour tracer for plots without genuinely competing swatches.
    if not any(hue_distance(a[0],c[0])<=20 for i,a in enumerate(templates) for c in templates[i+1:]):
        return []
    results = []
    for hue,radius,score,label,color,row,dashed in templates:
        valid = score>=.77
        for other_hue,_,other_score,_,_,other_row,_ in templates:
            if other_row!=row and hue_distance(hue,other_hue)<=20:
                valid &= score > other_score+.025
        peak = score==cv2.dilate(score,np.ones((2*radius+1,2*radius+1),np.uint8))
        ys,xs = np.nonzero(valid&peak)
        points = []
        for x,y in sorted(zip(xs,ys),key=lambda point: -score[point[1],point[0]]):
            px,py = int(x)+l,int(y)+t
            if all((px-u)**2+(py-v)**2>radius**2 for u,v in points):
                points.append((px,py))
        if len(points)<3:
            return []
        results.append((f'legend_{row:02d}',label,color,sorted(points),'dashed' if dashed else 'solid'))
    return results

def crossed_marker_scores(mask, radius, *, allow_pixel_shift=True):
    """Score four diagonal arms, allowing a pixel of raster alignment error."""
    expanded = cv2.dilate(mask,np.ones((3,3),np.uint8)) if allow_pixel_shift else mask
    scores = []
    for dy,dx in ((-1,-1),(-1,1),(1,-1),(1,1)):
        kernel = np.zeros((2*radius+1,2*radius+1),np.float32)
        for step in range(2,radius+1):
            kernel[radius+dy*step,radius+dx*step] = 1/(radius-1)
        scores.append(cv2.filter2D(expanded,cv2.CV_32F,kernel,borderType=cv2.BORDER_CONSTANT))
    return np.minimum.reduce(scores)*mask

def match_crossed_markers(im, plot):
    """Use a verified crossed legend symbol to sample measurements only."""
    l,t,r,b = plot['box']
    boxes = legend_regions(im,(l,t,r,b),min_rows=2,include_numbers=True)
    if not 2<=len(boxes)<=12:
        return [],[]
    image = np.array(im.crop((l,t,r+1,b+1)).convert('RGB'))
    hsv = cv2.cvtColor(image,cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(image.astype(np.float32)/255,cv2.COLOR_RGB2LAB)
    series = []
    for row,(x0,y0,x1,y1) in enumerate(boxes,1):
        # The left part of the OCR row contains the swatch.
        right = min(x1,x0+round((x1-x0)*.55))
        hue = axis_ink_hue(im.crop((x0,y0,right,y1)))
        if hue is None:
            return [],[]
        delta = abs(hsv[:,:,0].astype(np.int16)-hue)
        mask = ((np.minimum(delta,180-delta)<=12)&(hsv[:,:,1]>75)&(hsv[:,:,2]>70)).astype(np.uint8)
        swatch = mask[y0-t:y1-t,x0-l:right-l]
        radius = max(4,min(8,round((y1-y0)*.22)))
        scores = crossed_marker_scores(swatch,radius)
        _,best,_,(sx,sy) = cv2.minMaxLoc(scores)
        if best<.99:
            return [],[]
        px,py = x0-l+sx,y0-t+sy
        color = image[py,px].tolist()
        mask &= (np.linalg.norm(lab-lab[py,px],axis=2)<=16)
        label = ocr(im.crop((min(x0+sx+radius+5,x1-1),y0,x1,y1)),7).strip()
        if not label:
            return [],[]
        include = np.ones(mask.shape,dtype=bool)
        for a,c,d,e in [*boxes,*plot.get('exclude',[])]:
            include[max(0,c-t):max(0,e-t),max(0,a-l):max(0,d-l)]=False
        mask[~include]=0
        scores = crossed_marker_scores(mask,radius)
        scores[:radius]=scores[-radius:]=0
        scores[:,:radius]=scores[:,-radius:]=0
        ys,xs = np.nonzero(scores>=.99)
        # Merge the small cluster of equally good pixels around each centre.
        hits = np.zeros(mask.shape,np.uint8)
        hits[ys,xs]=1
        _,components,stats,_ = cv2.connectedComponentsWithStats(hits)
        direct = crossed_marker_scores(mask,radius,allow_pixel_shift=False)
        best_pixels = []
        for component,stat in enumerate(stats[1:],1):
            cx,cy,cw,ch,_ = stat
            if max(cw,ch)>radius:
                continue
            py,px = np.nonzero(components[cy:cy+ch,cx:cx+cw]==component)
            px += cx
            py += cy
            best = int(direct[py,px].argmax())
            best_pixels.append((int(px[best]),int(py[best])))
        points = []
        for x,y in sorted(best_pixels,key=lambda point: -direct[point[1],point[0]]):
            if all(abs(x+l-u)>radius for u,v in points):
                points.append((x+l,y+t))
        if len(points)<3 or len({x for x,y in points})<3:
            return [],[]
        series.append((f'legend_{row:02d}',label,color,sorted(points),'cross marker'))
    if len({label.casefold() for _,label,_,_,_ in series})!=len(series):
        return [],[]
    return series,boxes

def match_isolated_measurements(im, plot):
    """Match standalone experimental symbols in a mixed line-and-marker legend."""
    boxes = plot.get('legend_exclude',[])
    if len(boxes)<4:
        return []
    swatches = []
    line_colours = []
    for x0,y0,x1,y1 in boxes:
        # The swatch precedes the text. Limit the search to the region
        # where a full line sample or a single compact symbol can fit.
        label_height = y1-y0
        right = min(x1,x0+max(15,2*label_height))
        pixels = np.array(im.crop((x0,y0,right,y1)).convert('RGB'))
        hsv = cv2.cvtColor(pixels,cv2.COLOR_RGB2HSV)
        ink = ((hsv[:,:,1]>65)&(hsv[:,:,2]>65)).astype(np.uint8)
        _,labels,stats,_ = cv2.connectedComponentsWithStats(ink)
        components = [(i,s) for i,s in enumerate(stats[1:],1) if s[-1]>=8]
        if len(components)!=1:
            continue
        i,(x,y,w,h,area) = components[0]
        color = np.median(pixels[labels==i],axis=0).astype(int).tolist()
        if w>=3*h and w>=.65*label_height:
            line_colours.append(color)
            continue
        if not (4<=w<=label_height and 4<=h<=label_height and .6<=w/h<=1.6):
            continue
        label_left = x0+int(x+w)+4
        if label_left>=x1:
            continue
        label = ocr(im.crop((label_left,y0,x1,y1)),7).strip()
        if not re.search(r'\beach\s+cell\b|\bexperiment\w*\b|\bmeasur\w*\b|\bobserved\b|\braw data\b',label,re.I):
            continue
        swatches.append((label,color,labels[y:y+h,x:x+w]==i))
    if len(line_colours)<2 or len(swatches)<2 or len({label.casefold() for label,_,_ in swatches})!=len(swatches):
        return []
    l,t,r,b = plot['box']
    image = np.array(im.crop((l,t,r+1,b+1)).convert('RGB'))
    lab = cv2.cvtColor(image.astype(np.float32)/255,cv2.COLOR_RGB2LAB)
    refs = cv2.cvtColor(np.array([[color for _,color,_ in swatches]],np.float32)/255,
                        cv2.COLOR_RGB2LAB)[0]
    line_refs = cv2.cvtColor(np.array([line_colours],np.float32)/255,cv2.COLOR_RGB2LAB)[0]
    distance = np.linalg.norm(lab[:,:,None,:]-refs[None,None,:,:],axis=3)
    nearest = distance.argmin(axis=2)
    include = np.ones(image.shape[:2],dtype=bool)
    for x0,y0,x1,y1 in [*boxes,*plot.get('exclude',[])]:
        include[max(0,y0-t):max(0,y1-t),max(0,x0-l):max(0,x1-l)]=False
    include[:3]=include[-3:]=False
    include[:,:3]=include[:,-3:]=False
    series = []
    for row,(label,color,symbol) in enumerate(swatches):
        sh,sw = symbol.shape
        nearest_line = line_refs[np.linalg.norm(line_refs-refs[row],axis=1).argmin()]
        marker_distance = distance[:,:,row]
        ink = (nearest==row)&(marker_distance<=22)&include
        if np.linalg.norm(nearest_line-refs[row])>=6:
            ink &= marker_distance+1 < np.linalg.norm(lab-nearest_line,axis=2)
        mask = ink.astype(np.uint8)
        _,components,stats,centres = cv2.connectedComponentsWithStats(mask)
        points = []
        for i,(x,y,w,h,area) in enumerate(stats[1:],1):
            if not (.6*sw<=w<=1.6*sw and .6*sh<=h<=1.6*sh):
                continue
            candidate = cv2.resize((components[y:y+h,x:x+w]==i).astype(np.uint8),
                                   (sw,sh),interpolation=cv2.INTER_NEAREST).astype(bool)
            if (candidate&symbol).sum()<.55*(candidate|symbol).sum():
                continue
            cx,cy = centres[i]
            points.append((round(cx,2)+l,round(cy,2)+t))
        # A symbol can touch its fitted line and cease to be an isolated
        # component. Match the full swatch shape at those locations.
        nearby = ((nearest==row)&(marker_distance<=30)&include).astype(np.uint8)
        core = symbol.astype(np.uint8)
        reduced = cv2.resize(core,(max(3,sw-2),max(3,sh-2)),interpolation=cv2.INTER_NEAREST)
        matches = []
        for template,threshold in ((core,.64),(np.pad(reduced,1),.72)):
            if not template.any() or template.all():
                continue
            score = cv2.matchTemplate(nearby,template,cv2.TM_CCOEFF_NORMED)
            peak = score==cv2.dilate(score,np.ones((5,5),np.uint8))
            ys,xs = np.nonzero((score>=threshold)&peak)
            for x,y in zip(xs,ys):
                mx = float(x)+(template.shape[1]-1)/2
                my = float(y)+(template.shape[0]-1)/2
                if marker_distance[round(my),round(mx)]<=18:
                    matches.append((float(score[y,x]),mx+l,my+t))
        for _,px,py in sorted(matches,reverse=True):
            if all((px-u)**2+(py-v)**2>9 for u,v in points):
                points.append((px,py))
        if len(points)<3:
            return []
        series.append((f'measured_{row+1:02d}',label,color,sorted(points),'isolated marker'))
    return series

def grayscale_curve_mask(crop, include):
    """Keep dark, neutral components with enough extent to be curve traces."""
    height,width = include.shape
    dark = (crop.max(axis=2)<125) & (np.ptp(crop,axis=2)<=25) & include
    mask = dark.astype(np.uint8)
    edge = 4
    mask[:edge]=mask[-edge:]=0
    mask[:,:edge]=mask[:,-edge:]=0
    # Erase long straight rulers; colour tracing does not use this mask.
    for shape in ((1,max(30,width//5)),(max(30,height//5),1)):
        rules = cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones(shape,np.uint8))
        mask[rules>0]=0
    _,components,stats,_ = cv2.connectedComponentsWithStats(mask)
    keep = (stats[:,cv2.CC_STAT_WIDTH]>=max(30,width*.04)) & (
        stats[:,cv2.CC_STAT_HEIGHT]>=max(8,height*.02))
    keep[0] = False
    return keep[components]

def steep_trace_samples(mask, covered):
    """Sample steep observed strokes by row, keeping gaps and duplicate pixels out."""
    lines = cv2.HoughLinesP(mask.astype(np.uint8),1,np.pi/180,16,
                           minLineLength=24,maxLineGap=3)
    if lines is None:
        return []
    occupied = cv2.dilate(covered,np.ones((5,5),np.uint8)).astype(bool)
    tracks = []
    for x0,y0,x1,y1 in lines.reshape(-1,4):
        if y0>y1:
            x0,y0,x1,y1=x1,y1,x0,y0
        dx,dy = x1-x0,y1-y0
        # Pure vertical strokes may be error bars or plot borders.
        if dy<24 or not 5<=abs(dx)<=.85*dy:
            continue
        hits = []
        for row in range(y0,y1+1,2):
            centre = round(x0+(row-y0)*dx/dy)
            left = max(0,centre-2)
            xs = np.flatnonzero(mask[row,left:centre+3])+left
            if len(xs):
                col = int(xs[np.abs(xs-centre).argmin()])
                hits.append((col,row))
        if len(hits)<.85*(dy//2+1):
            continue
        fresh = [(x,y) for x,y in hits if not occupied[y,x]]
        if len(fresh)<8:
            continue
        for x,y in fresh:
            occupied[max(0,y-2):y+3,max(0,x-2):x+3]=True
        tracks.append(fresh)
    return tracks

def capacity_square_template(crop):
    """Read an open square swatch immediately left of a capacity legend label."""
    data = pytesseract.image_to_data(Image.fromarray(crop),config='--psm 11',
                                     output_type=pytesseract.Output.DICT)
    words = defaultdict(list)
    for i,token in enumerate(data['text']):
        if token.strip() and float(data['conf'][i])>=40:
            key = tuple(data[k][i] for k in ('block_num','par_num','line_num'))
            words[key].append(i)
    gray = cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY)
    for row in words.values():
        if not re.search(r'\b(?:discharge\s+)?capacity\b',' '.join(data['text'][i] for i in row),re.I):
            continue
        # Use the first word's height; OCR can include a descender or a line
        # from a different row in the height of a later word.
        i = row[0]
        x,y,w,h = (data[key][i] for key in ('left','top','width','height'))
        left,top = max(0,x-4*h),max(0,y-h//3)
        swatch = (gray[top:y+h+h//3,left:x]<200).astype(np.uint8)
        if swatch.size==0:
            continue
        contours,hierarchy = cv2.findContours(swatch,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            continue
        for j,contour in enumerate(contours):
            sx,sy,sw,sh = cv2.boundingRect(contour)
            if hierarchy[0,j,3]<0 or not (5<=sw<=h*.55 and 5<=sh<=h*.55 and .8<=sw/sh<=1.3):
                continue
            if cv2.contourArea(contour)<.72*(sw-1)*(sh-1):
                continue
            cy,cx = sy+(sh-1)//2,sx+(sw-1)//2
            # A swatch line extends to both sides of the open square.
            if (sx-sw<0 or sx+2*sw>swatch.shape[1]
                    or not swatch[max(0,cy-2):cy+3,sx-sw:sx].any()
                    or not swatch[max(0,cy-2):cy+3,sx+sw:sx+2*sw].any()):
                continue
            cy,cx = cy+top,cx+left
            radius = max(sw,sh)//2+2
            return (gray[cy-radius:cy+radius+1,cx-radius:cx+radius+1]<200).astype(np.uint8)
    return None

def square_capacity_masks(crop, curves, include):
    """Select long, corroborated traces bearing the capacity legend's square."""
    template = capacity_square_template(crop)
    if template is None or min(template.shape)<5:
        return []
    hsv = cv2.cvtColor(crop,cv2.COLOR_RGB2HSV)
    width = crop.shape[1]
    masks = []
    gray_candidate = None
    gray = {'id':'grayscale','rgb':[0,0,0]}
    for curve in [*curves,gray]:
        if curve is gray:
            ink = (hsv[:,:,1]<75)&(hsv[:,:,2]<200)
        else:
            hue = int(cv2.cvtColor(np.array([[curve['rgb']]],dtype=np.uint8),cv2.COLOR_RGB2HSV)[0,0,0])
            delta = abs(hsv[:,:,0].astype(np.int16)-hue)
            ink = (np.minimum(delta,180-delta)<=13)&(hsv[:,:,1]>75)&(hsv[:,:,2]>60)
        ink = (ink&include).astype(np.uint8)
        ink[:4]=ink[-4:]=0
        ink[:,:4]=ink[:,-4:]=0
        _,labels,stats,_ = cv2.connectedComponentsWithStats(ink)
        votes = defaultdict(set)
        size = template.shape[0]
        for side in sorted({max(5,size-4),max(5,size-2),size}):
            symbol = cv2.resize(template,(side,side),interpolation=cv2.INTER_NEAREST)
            score = cv2.matchTemplate(ink,symbol,cv2.TM_CCOEFF_NORMED)
            ys,xs = np.nonzero((score>=.56)&(score==cv2.dilate(score,np.ones((7,7),np.uint8))))
            for x,y in zip(xs,ys):
                support = labels[y:y+side,x:x+side][symbol>0]
                support = support[support>0]
                if len(support):
                    votes[int(np.bincount(support).argmax())].add(int(x+side//2))
        # A few isolated square-like shapes do not establish curve identity.
        accepted = [i for i,xs in votes.items() if len(xs)>=4 and max(xs)-min(xs)>=.10*width
                    and stats[i,cv2.CC_STAT_WIDTH]>=.18*width
                    and stats[i,cv2.CC_STAT_HEIGHT]>=.10*crop.shape[0]]
        if not accepted:
            continue
        selected = np.isin(labels,accepted)
        if curve is gray:
            gray_candidate = selected
        else:
            masks.append((curve,selected))
    # Require two independently coloured traces to support the association.
    # This also stops monochrome circuit diagrams from seeding capacity rows.
    if len(masks)<2:
        return []
    kernel = np.ones((max(5,crop.shape[0]//9),max(5,width//30)),np.uint8)
    def near(mask,other):
        return (mask & cv2.dilate(other.astype(np.uint8),kernel).astype(bool)).sum() >= .3*mask.sum()
    masks = [(c,mask) for i,(c,mask) in enumerate(masks)
             if any(i!=j and near(mask,other) for j,(_,other) in enumerate(masks))]
    if len(masks)<2:
        return []
    if gray_candidate is not None and any(near(gray_candidate,mask) for _,mask in masks):
        # Keep only gray components that are individually near a verified
        # capacity trace, rather than keeping a connected diagram elsewhere.
        _,labels,stats,_ = cv2.connectedComponentsWithStats(gray_candidate.astype(np.uint8))
        gray_mask = np.zeros(gray_candidate.shape,bool)
        for i in range(1,len(stats)):
            component = labels==i
            if any(near(component,mask) for _,mask in masks):
                gray_mask |= component
        if gray_mask.any():
            masks.append((gray,gray_mask))
    return [(dict(curve,identity='square capacity legend swatch'),mask) for curve,mask in masks]

def link_ridges(active, observations, x, limit, step):
    """Use recent direction to choose among geometrically plausible links."""
    if not active or not observations:
        return {},set()
    ids = list(active)
    last = np.array([active[i]['y'] for i in ids])
    gaps = np.array([x-active[i]['x'] for i in ids])
    velocity = np.array([active[i].get('velocity',0) for i in ids])
    prediction = last+np.where(gaps<=2*step,np.clip(velocity*gaps,-limit,limit),0)
    obs = np.array(observations)
    distance = abs(last[:,None]-obs)
    possible = distance<=limit
    # Keep an observed-motion constraint, and prefer the predicted position
    # when two same-colour ridges cross.
    costs = np.where(possible,abs(prediction[:,None]-obs)+.15*distance,1e6)
    rows,cols = linear_sum_assignment(costs)
    matched = {int(j):ids[i] for i,j in zip(rows,cols) if possible[i,j]}
    ambiguous = {int(j) for i,j in zip(rows,cols) if possible[i,j] and
                 (possible[i].sum()>1 or possible[:,j].sum()>1)}
    return matched,ambiguous

def deduplicate_trace_rows(records):
    """Consolidate repeated pixel samples while retaining distinct y ridges."""
    by_column = defaultdict(list)
    result = []
    for rec in records:
        key = (rec['curve_group'],rec['pixel_x'])
        previous = next((row for row in by_column[key]
                         if abs(row['pixel_y']-rec['pixel_y'])<=.5),None)
        if previous is None:
            row = dict(rec)
            by_column[key].append(row)
            result.append(row)
        elif rec['ambiguous_link'] or previous['segment']!=rec['segment']:
            previous['ambiguous_link'] = True
    return result

def digitise(im,plot,out):
    l,t,r,b=map(int,plot['box']); a=np.array(im.convert('RGB'))
    if not(0<=l<r<im.width and 0<=t<b<im.height):raise ValueError('Invalid plot box')
    legend_colours = []
    if plot.get('calibration_source') == 'OCR; must be reviewed':
        box = (l,t,r,b)
        masks = legend_regions(im,box)
        if not masks:
            spaced = legend_regions(im,box,include_numbers=True,spacing=4.8)
            if len(spaced)>=4:
                # Alternating labels can start at different columns, but
                # the same swatch column serves every row of the stack.
                left_edge = min(x0 for x0,_,_,_ in spaced)
                masks = [(left_edge,y0,x1,y1) for _,y0,x1,y1 in spaced]
            else:
                masks,legend_colours = short_colour_legend(im,box)
        plot = dict(plot,legend_exclude=masks)
    secondary = plot.get('secondary_y_axis')
    crossed_series = []
    isolated_series = []
    if not secondary and not plot.get('curves') and plot.get('calibration_source') == 'OCR; must be reviewed':
        isolated_series = match_isolated_measurements(im,plot)
        if not isolated_series:
            crossed_series,boxes = match_crossed_markers(im,plot)
            if crossed_series:
                plot = dict(plot,legend_exclude=boxes)
    curves=colour_palette(im,plot)
    if legend_colours:
        selected = []
        for hue,_ in legend_colours:
            matches = [c for c in curves if hue_distance(hue,int(cv2.cvtColor(
                np.array([[c['rgb']]],np.uint8),cv2.COLOR_RGB2HSV)[0,0,0]))<=12]
            if len(matches)==1 and matches[0] not in selected:
                selected.extend(matches)
        if len(selected)==len(legend_colours):
            curves = selected
            plot = dict(plot,palette_source='two aligned legend swatches')
    if crossed_series:
        # A partly read legend must not hide an otherwise visible curve.
        marker_colors = np.array([color for _,_,color,_,_ in crossed_series],dtype=float)
        if any(np.linalg.norm(marker_colors-curve['rgb'],axis=1).min()>45 for curve in curves):
            crossed_series = []
    ambiguous_axis = False
    if secondary:
        primary_hue = secondary['primary_hue']
        secondary_hue = secondary['secondary_hue']
        ambiguous_axis = primary_hue is None or secondary_hue is None or hue_distance(primary_hue,secondary_hue)<24
        if not ambiguous_axis:
            curves = [curve for curve in curves if hue_distance(primary_hue,int(
                cv2.cvtColor(np.array([[curve['rgb']]],dtype=np.uint8),cv2.COLOR_RGB2HSV)[0,0,0]))<=14]
            if not curves:
                return {'status':'needs_review','reason':'No curve colour matched the capacity axis'}
    crop=a[t:b+1,l:r+1]
    include=np.ones(crop.shape[:2],dtype=bool)
    # Never sample inset pixels in the main plot.
    for ex in [*plot.get('exclude',[]),*plot.get('legend_exclude',[])]:
        x0,y0,x1,y1=map(int,ex);include[max(0,y0-t):min(b-t+1,y1-t+1),max(0,x0-l):min(r-l+1,x1-l+1)]=False
    include[:2]=False;include[-2:]=False;include[:,:2]=False;include[:,-2:]=False
    marker_series = isolated_series or crossed_series
    if not marker_series and plot.get('legend_exclude') and not secondary and not plot.get('curves'):
        marker_series = match_legend_markers(im,plot)
    trace_masks = []
    if ambiguous_axis:
        trace_masks = square_capacity_masks(crop,curves,include) if not plot.get('curves') else []
        if not trace_masks:
            return {'status':'needs_review','reason':'Two y-axis scales detected; curve-to-axis assignment is ambiguous'}
        plot = dict(plot,axis_assignment='capacity legend square and corroborated traces')
    elif not marker_series:
        grayscale = None
        if not secondary and not plot.get('curves') and not plot.get('palette_source'):
            grayscale = grayscale_curve_mask(crop,include)
        if curves:
            palette=np.array([c['rgb'] for c in curves],dtype=float)
            dist=np.sqrt(((crop[:,:,None,:]-palette[None,None,:,:])**2).sum(axis=3))
            nearest=dist.argmin(axis=2)
            good=include & (dist.min(axis=2)<plot.get('colour_tolerance',42))
            if grayscale is not None:
                good &= ~grayscale
            trace_masks.extend((curve,(nearest==k)&good) for k,curve in enumerate(curves))
        if grayscale is not None and grayscale.any():
            trace_masks.append(({'id':'grayscale','rgb':[0,0,0],
                                 'identity':'dark gray or black traces; individual curves unresolved'},grayscale))
        if not trace_masks:
            return {'status':'needs_review','reason':'No coloured or grayscale curve traces found'}
    overlay=im.copy();draw=ImageDraw.Draw(overlay);draw.rectangle((l,t,r,b),outline='cyan',width=2)
    records=[];segments=[]
    for name,label,color,points,style in marker_series:
        for px,py in points:
            records.append({'curve_group':name,'segment':0,'pixel_x':px,'pixel_y':py,
                            'x':convert(px,plot['x_calibration'],plot.get('x_scale','linear')),
                            'capacity':convert(py,plot['y_calibration'],plot.get('y_scale','linear')),
                            'multiple_ridges_at_x':1,'ambiguous_link':False,'status':'needs_review'})
            draw.ellipse((px-2,py-2,px+2,py+2),fill='cyan')
        group = {'group':name,'rgb':color,'segments':1,'points':len(points),'label_ocr':label}
        if style in ('cross marker','isolated marker'):
            marker = 'cross' if style=='cross marker' else 'isolated swatch'
            group.update(identity='experimental marker matched to legend',marker=marker)
        else:
            group.update(identity='legend marker and line style',line_style=style)
        segments.append(group)
    for curve,mask in trace_masks:
        tracks=[]; active={}; nextid=0
        step = plot.get('step_pixels',2)
        limit = plot.get('max_jump_pixels',14)
        max_gap = plot.get('max_gap_pixels',16)
        for x in range(2,r-l-1,step):
            ys=np.flatnonzero(mask[:,x]); groups=np.split(ys,np.where(np.diff(ys)>1)[0]+1)
            obs=[float(np.median(g)) for g in groups if len(g)]
            active={i:s for i,s in active.items() if x-s['x']<=max_gap}
            matched,ambiguous=link_ridges(active,obs,x,limit,step)
            for j,yy in enumerate(obs):
                if j in matched:tid=matched[j]
                else:tid=nextid;nextid+=1;tracks.append([])
                previous=active.get(tid)
                velocity=0.
                if previous and x-previous['x']<=2*step:
                    velocity=(yy-previous['y'])/(x-previous['x'])
                    # A merged ridge has an uncertain centre. Preserve the
                    # prior direction instead of learning from that column.
                    if j in ambiguous and len(obs)<len(active):
                        velocity=previous['velocity']
                active[tid]={'x':x,'y':yy,'velocity':velocity}
                px,py=l+x,t+yy
                rec={'curve_group':curve['id'],'segment':tid,'pixel_x':px,'pixel_y':round(py,3),
                     'x':convert(px,plot['x_calibration'],plot.get('x_scale','linear')),
                     'capacity':convert(py,plot['y_calibration'],plot.get('y_scale','linear')),
                     'multiple_ridges_at_x':len(obs),'ambiguous_link':j in ambiguous,
                     'status':'needs_review'}
                tracks[tid].append(rec)
        kept=0
        covered = np.zeros(mask.shape,np.uint8)
        for track in tracks:
            # Reject tiny isolated text fragments. This cannot remove all coloured annotations.
            if len(track)<plot.get('min_segment_points',8):continue
            if track[-1]['pixel_x']-track[0]['pixel_x']<plot.get('min_segment_span',18):continue
            kept+=1;records.extend(track)
            for rec in track:
                px,py=rec['pixel_x'],rec['pixel_y'];draw.ellipse((px-1,py-1,px+1,py+1),fill='cyan')
                covered[round(py)-t,int(px)-l]=1
        steep_points = 0
        if plot.get('calibration_source') == 'OCR; must be reviewed':
            for i,steep in enumerate(steep_trace_samples(mask,covered),start=len(tracks)):
                kept+=1
                steep_points+=len(steep)
                for x,y in steep:
                    px,py=l+x,t+y
                    records.append({'curve_group':curve['id'],'segment':i,'pixel_x':px,'pixel_y':py,
                                    'x':convert(px,plot['x_calibration'],plot.get('x_scale','linear')),
                                    'capacity':convert(py,plot['y_calibration'],plot.get('y_scale','linear')),
                                    'multiple_ridges_at_x':1,'ambiguous_link':True,'status':'needs_review'})
                    draw.ellipse((px-1,py-1,px+1,py+1),fill='cyan')
        segments.append({'group':curve['id'],'rgb':curve['rgb'],'segments':kept,'steep_points':steep_points,
                         'identity':curve.get('identity','legend colour; overlaps and annotations may contaminate')})
    raw_count = len(records)
    records = deduplicate_trace_rows(records)
    out.mkdir(parents=True,exist_ok=True)
    fields=['curve_group','segment','x','capacity','pixel_x','pixel_y','multiple_ridges_at_x','ambiguous_link','status']
    with (out/'data.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(records)
    overlay.crop((max(0,l-80),max(0,t-35),min(im.width,r+35),min(im.height,b+70))).save(out/'overlay.png')
    dump(out/'plot.json',dict(plot,extracted_groups=segments,points=len(records),duplicate_samples_removed=raw_count-len(records),
         digitisation_status='provisional; verify overlay and curve identities',
         resolution={'x_per_pixel_at_left':abs(convert(l+1,plot['x_calibration'],plot.get('x_scale','linear'))-convert(l,plot['x_calibration'],plot.get('x_scale','linear'))),
                     'capacity_per_pixel_at_top':abs(convert(t+1,plot['y_calibration'],plot.get('y_scale','linear'))-convert(t,plot['y_calibration'],plot.get('y_scale','linear')))}))
    return {'status':'provisional','points':len(records),'groups':segments}

def run(args):
    src=Path(args.input); out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    pdfs=sorted(src.rglob('*.pdf')) if src.is_dir() else [src]
    if not pdfs:raise SystemExit('No PDF files found')
    profiles=json.loads(Path(args.profiles).read_text()) if args.profiles else {}
    report=[]
    for pdf in pdfs:
        digest=sha256(pdf); dest=out/(pdf.stem+'_'+digest[:8]);dest.mkdir(exist_ok=True)
        print(f'Processing {pdf.name}',flush=True)
        try:
            doc=fitz.open(pdf); specs=profiles.get(digest,[]); found=0;items=[]
            if specs and not args.ignore_profiles:
                # Exact-byte profiles are deliberately distinguished from discovery.
                sources={}
                for spec in specs:
                    key=(spec['page'],spec['image_index'])
                    if key not in sources:
                        page=doc[key[0]-1]; xr=page.get_images()[key[1]][0]
                        data=doc.extract_image(xr)['image']; imagepath=dest/f'p{key[0]}_image{key[1]}.png';imagepath.write_bytes(data)
                        sources[key]=Image.open(imagepath).convert('RGB')
                    result=digitise(sources[key],spec,dest/spec['id']);found+=1
                    items.append({'plot':spec['id'],'selection':'exact-PDF calibrated profile',**result})
            else:
                for pno,page in enumerate(doc,1):
                    # Text gating avoids OCR on clearly irrelevant pages. Scanned pages still analysed.
                    text=page.get_text();
                    if text.strip() and not re.search(r'capacit|cycling|equivalent full',text,re.I):continue
                    images=[]
                    for ii,meta in enumerate(page.get_images()):
                        if meta[2]<200 or meta[3]<160:continue
                        data=doc.extract_image(meta[0])['image']; path=dest/f'p{pno}_image{ii}.png';path.write_bytes(data)
                        images.append((ii,Image.open(path).convert('RGB'),path))
                    if not images:
                        images=[render_page(page,dest,pno)]
                    last_embedded = images[-1][0] if len(images)>1 else None
                    found_before_page = found
                    for ii,im,path in images:
                        candidates=discover(im)
                        dump(path.with_suffix('.candidates.json'),{'page':pno,'image_index':ii,'image':path.name,'candidates':candidates})
                        preview=im.copy();d=ImageDraw.Draw(preview)
                        for c in candidates:
                            d.rectangle(c['box'],outline='red' if c['relevant'] else 'orange',width=3)
                            d.text((c['box'][0]+3,c['box'][1]+3),c['id'],fill='black')
                            if c['relevant']:
                                found+=1
                                result={'status':'needs_calibration'}
                                if 'x_calibration' in c and 'y_calibration' in c and args.extract_auto:
                                    result=digitise(im,c,dest/f'p{pno}_im{ii}_{c["id"]}')
                                items.append({'page':pno,'plot':c['id'],'selection':'OCR heuristic',**result})
                        preview.save(path.with_name(path.stem+'_candidates.png'))
                        # Some PDFs store one chart as several image tiles.
                        if ii == last_embedded and found == found_before_page:
                            images.append(render_page(page,dest,pno))
            doc.close()
            report.append({'pdf':str(pdf),'sha256':digest,'selected_plots':found,
                           'status':'candidates_found' if found else 'no_confirmed_candidate_review_required','plots':items})
        except Exception as e:
            report.append({'pdf':str(pdf),'status':'error','error':str(e)})
            (dest/'error.txt').write_text(traceback.format_exc())
    dump(out/'report.json',report)
    print(json.dumps(report,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',help='PDF or folder (recursive)')
    p.add_argument('-o','--output',default='results')
    p.add_argument('--profiles',default=str(ROOT/'example_profiles.json'))
    p.add_argument('--ignore-profiles',action='store_true',help='Test OCR discovery, including on the supplied examples')
    p.add_argument('--extract-auto',action='store_true',help='Digitise OCR-calibrated candidates; outputs remain provisional')
    args=p.parse_args();run(args)

if __name__=='__main__':main()
