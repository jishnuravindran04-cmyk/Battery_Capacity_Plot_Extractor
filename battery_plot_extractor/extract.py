#!/usr/bin/env python3
"""Batch capacity-plot discovery and reviewable raster digitisation.
See README.md for scope, calibration format and unresolved curve identities.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, re, traceback
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from functools import partial
from itertools import combinations
from collections import defaultdict
from pathlib import Path
import cv2
import pymupdf
import numpy as np
import pytesseract
from PIL import Image, ImageDraw, ImageOps
from scipy.optimize import linear_sum_assignment
from measurements import legend_vectors, vector_observations
from printed_ticks import refine_local_axes
from symbols import connected_symbols, dashed_key_boxes, grid_observations, partially_covered_symbols
from panel_evidence import (axis_palettes, calendar_cycle_axes, capacity_soh_evidence,
                            open_frames, page_context, soh_key, supported_symbols)
from traces import (annotation_boxes, filter_arrows, flat_inks, framed_legends, framed_lines, keyed_palette,
                    periodic_fragments, separate_strokes, suppress_grid, swatch_rows)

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
        keys = None
        for x,y,u,v in strict:
            overlap = max(0, min(r,u)-max(l,x)) * max(0, min(b,v)-max(t,y))
            if overlap > .65 * min((r-l)*(b-t), (u-x)*(v-y)):
                # A substantially smaller, fully nested panel is an inset.
                inset = (l > x+max(10,.05*(u-x)) and r < u-10
                         and t > y+10 and b < v-10)
                if not inset:
                    # A strict, closed legend can sit inside a faint main
                    # frame. Confirm the key independently of the border.
                    if l<x<u<r and t<y<v<b and (u-x)*(v-y)<.25*(r-l)*(b-t):
                        if keys is None:
                            keys=framed_legends(im,candidate)
                        if any(same_panel([x,y,u,v],key) for key in keys):
                            continue
                    break
        else:
            strict.append(candidate)
    result=sorted(restore_occluded_frames(strict,g), key=lambda box: (box[1], box[0]))
    for candidate in open_frames(g):
        l,t,r,b=candidate
        if not any(same_panel(candidate,c) or
                   (abs(c[0]-l)<12 and abs(c[3]-b)<12) for c in result):
            result.append(candidate)
    return result


def restore_occluded_frames(boxes, gray):
    """A legend can cover the upper rule, leaving a gridline as a false top."""
    result = []
    ink = gray < 225
    for l,t,r,b in boxes:
        top = t
        if t > 20 and r-l > 90:
            # Both side rules must continue to the same horizontal level.
            for x in (l,r):
                blank = np.flatnonzero(~ink[:t,max(0,x-4):x+5].any(axis=1))
                start = int(blank[-1]+1) if len(blank) else 0
                top = start if x==l else max(top,start)
            if t-top > 20:
                cover = [c for c in boxes if c[1]<top-4<c[3]<t and
                         c[0]>=l-6 and c[2]<=r+6 and .22<(c[2]-c[0])/(r-l)<.84]
                if cover:
                    visible = ink[top:top+4,l:r].copy()
                    for x,_,u,_ in cover:
                        visible[:,max(0,x-l):u-l] = False
                    if visible.mean(axis=1).max() > .17:
                        t = top
        result.append([l,t,r,b])
    return result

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
    # Dense raster pages can have hundreds of thousands of overlapping
    # tests. Prefix counts give exactly the same binary column means.
    prefix = None
    if len(lines)>150 and vertical.size<=25_000_000:
        prefix=np.zeros((height+1,width),np.int32)
        np.cumsum(vertical,axis=0,dtype=np.int32,out=prefix[1:])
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
                coverage = (column.mean(axis=0) if prefix is None else
                            (prefix[bottom+1,start:end]-prefix[top,start:end])/(bottom+1-top))
                best = int(coverage.argmax())
                if coverage[best] < .76:
                    break
                # Stacked panels may align exactly on both vertical edges.
                # A long blank gutter separates frames even when their total
                # edge coverage exceeds the threshold.
                if coverage[best]<1:
                    supported_rows = np.flatnonzero(column[:,best])
                    if np.diff(supported_rows).max(initial=0) > max(18,min(32,.06*(bottom-top))):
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
    page.get_pixmap(matrix=pymupdf.Matrix(3,3)).save(path)
    return -1, Image.open(path).convert('RGB'), path

def numbers(im, psm=11):
    if im.width == 0 or im.height == 0:
        return []
    d=pytesseract.image_to_data(im,config=f'--psm {psm}',output_type=pytesseract.Output.DICT)
    out=[]
    for i,t in enumerate(d['text']):
        t=t.strip().replace('−','-').rstrip(':')
        # A trailing group of exactly three digits can be a thousands separator.
        if re.fullmatch(r'-?(?:0,\d+|[1-9]\d*,\d{1,2})',t):
            t=t.replace(',','.')
        if re.fullmatch(r'-?\d+(?:\.\d+)?',t) and float(d['conf'][i])>=45:
            out.append((d['left'][i]+d['width'][i]/2,d['top'][i]+d['height'][i]/2,float(t)))
    return out

def axis_hypotheses(points):
    """Enumerate distinct, internally consistent sets of physical tick labels."""
    if len(points)<3:
        return
    p=np.unique(np.asarray(points,dtype=float),axis=0)
    if not np.isfinite(p).all():
        return
    seen=set()
    for i,(x,y) in enumerate(p):
        for j in range(i):
            if x-p[j,0]<15 or y==p[j,1]:
                continue
            slope=(y-p[j,1])/(x-p[j,0])
            residual=abs(p[:,1]-(slope*(p[:,0]-x)+y))
            indices=np.flatnonzero(residual<abs(y-p[j,1])*.025)
            if len(indices)<3:
                continue
            # A repeated reading of a label or pixel is not an independent vote.
            used_x,used_y,keep=set(),set(),[]
            for k in sorted(indices,key=residual.__getitem__):
                u,v=p[k]
                if v not in used_y and all(abs(u-pos)>6 for pos in used_x):
                    used_x.add(u)
                    used_y.add(v)
                    keep.append(k)
            key=tuple(sorted(keep))
            if len(key)<3 or key in seen:
                continue
            seen.add(key)
            support=p[list(key)]
            if np.ptp(support[:,0])<30 or np.any(np.diff(support[:,1])*slope<=0):
                continue
            m,b=np.polyfit(support[:,0],support[:,1],1)
            if np.max(abs(support[:,1]-(m*support[:,0]+b)))<=.025*np.ptp(support[:,1]):
                yield dict(slope=float(m),offset=float(b),ticks=len(key),support=support.tolist())


def competing_maps(first,second,lo,hi):
    """Test the slopes, both frame ends and contradictory printed labels."""
    dm=first['slope']-second['slope']
    db=first['offset']-second['offset']
    slope=min(abs(first['slope']),abs(second['slope']))
    if abs(dm)>.05*slope or max(abs(dm*x+db) for x in (lo,hi))>.025*slope*(hi-lo):
        return True
    # Small but consistent label changes are not centring noise. Match to
    # the nearest tick to avoid counting two close neighbours as one.
    changed=0
    for x,v in second['support']:
        z,w=min(first['support'],key=lambda p:abs(p[0]-x))
        if abs(x-z)<=min(6,max(2,.025*(hi-lo))) and v!=w:
            changed+=1
    return changed>=3


def explained_outliers(best,other,points,span):
    """Require evidence in the competing read itself to dismiss a weaker fit."""
    if best['ticks']<=other['ticks']:
        return False

    def agrees(x,v):
        return any(v==w and abs(x-z)<=.025*span for z,w in best['support'])

    # One independent outlier cannot establish another scale.
    shared=sum(agrees(x,v) for x,v in other['support'])
    if shared>=other['ticks']-1:
        return True
    if best['ticks']<other['ticks']+2:
        return False

    # A mixed decimal read must contain extra labels confirming the better
    # scale, without showing two sets of labels at the same physical ticks.
    corroborating={v for x,v in points if agrees(x,v) and
                   all(abs(x-u)>.025*span for u,_ in other['support'])}
    conflicting=sum(any(abs(x-z)<=6 and v!=w for z,w in points)
                    for x,v in other['support'])
    if len(corroborating)<2 or conflicting>=2:
        return False
    for factor in (10,100,1000):
        losses=sum(v!=0 and any(abs(x-z)<=6 and abs(v-factor*w)<=1e-9
                                for z,w in best['support']) for x,v in other['support'])
        if losses>=2:
            return True
    return False


def resolve_axis(readings, bounds=None, direction=None):
    """Compare entire maps, without adding votes for correlated OCR retries."""
    def candidates(points):
        for fit in axis_hypotheses(points):
            if direction and fit['slope']*direction<=0:
                continue
            if bounds and fit['support'][-1][0]-fit['support'][0][0]<.42*(bounds[1]-bounds[0]):
                continue
            yield fit

    fits,fragments=[],[]
    for points in readings:
        if bounds:
            lo,hi=bounds
            # A label centre well beyond the frame is often an adjacent zero.
            # Limit centring error in source pixels even on very wide panels.
            margin=6
            points=[(x,y) for x,y in points if lo-margin<=x<=hi+margin]
        maps=list(candidates(points))
        fits.extend((fit,points) for fit in maps)
        if not maps and len(points)>=2:
            fragments.append(points)
    if not fits:
        return None,'insufficient consistent ticks'
    fits.sort(key=lambda item:-item[0]['ticks'])
    best=fits[0][0]
    lo,hi=bounds or (best['support'][0][0],best['support'][-1][0])
    leaders=[fit for fit,_ in fits if fit['ticks']==best['ticks']]
    # An incomplete crop cannot establish a calibration. Two incomplete
    # crops that share an anchor can, however, reveal a competing scale.
    for a,b in combinations(fragments,2):
        if not any(v==w and abs(x-z)<=2 for x,v in a for z,w in b):
            continue
        for other in candidates([*a,*b]):
            if any(competing_maps(lead,other,lo,hi) for lead in leaders):
                return None,'ambiguous tick scales'

    # Agreement within tolerance is not transitive. A middle reading
    # must not mask disagreement between two equally supported extremes.
    if any(competing_maps(a,b,lo,hi) for a,b in combinations(leaders,2)):
        return None,'ambiguous tick scales'
    for other,points in fits[len(leaders):]:
        if any(competing_maps(lead,other,lo,hi) and
               not explained_outliers(lead,other,points,hi-lo) for lead in leaders):
            return None,'ambiguous tick scales'
    return best,None


def fit_axis(points):
    """Require three or more distinct ticks and a unique calibration."""
    return resolve_axis([points])[0]


def tick_bands(ticks,axis,origin,scale=1,pad=0,*,minimum=3):
    """Keep separate rows/columns separate, including ticks of nearby insets."""
    values=[((x if axis=='x' else y)-pad, (y if axis=='x' else x),v) for x,y,v in ticks]
    # Tick centres can vary across right-aligned labels of different lengths.
    width=(14 if axis=='x' else 22)*scale
    last_end=-np.inf
    for start in sorted({cross for _,cross,_ in values}):
        band=[(pos,cross,v) for pos,cross,v in values if start<=cross<=start+width]
        end=max(cross for _,cross,_ in band)
        if len(band)>=minimum and end>last_end:
            yield [(pos/scale+origin,v) for pos,_,v in band]
        last_end=end


def conflicts_with_shared(ticks,axis,origin,fit,bounds):
    """Two aligned local labels can veto a shared map but never establish one."""
    return bands_conflict(tick_bands(ticks,axis,origin,minimum=2),fit,bounds)


def bands_conflict(readings,fit,bounds):
    lo,hi=bounds
    for points in readings:
        local=[(x,v) for x,v in points if lo<=x<=hi]
        for x,v in local:
            if (abs(x*fit['slope']+fit['offset']-v)>.025*abs(fit['slope'])*(hi-lo)
                    and any(abs(x-z)>=30 and v!=w for z,w in local)):
                return True
    return False


def corroborates_shared_x(readings, shared, bounds):
    """A repeated OCR digit at two distinct ticks can cause a false veto.

    Require independent, agreeing local and shared maps. Only discount a
    single duplicated value in an otherwise supported band, at a position
    where a complete local read supplies the corroborated tick.
    """
    local,_ = resolve_axis(readings,bounds,1)
    if (not local or min(local['ticks'],shared['ticks'])<4 or
            competing_maps(local,shared,*bounds)):
        return False
    for band in readings:
        if not bands_conflict([band],shared,bounds):
            continue
        bad = [(x,v) for x,v in band if bounds[0]<=x<=bounds[1] and
               abs(x*shared['slope']+shared['offset']-v)>.025*abs(shared['slope'])*(bounds[1]-bounds[0])]
        if len(bad)!=1 or len(band)<4:
            return False
        x,v = bad[0]
        if not (any(abs(x-z)>=30 and v==w for z,w in band) and
                any(abs(x-z)<=3 and v!=w for z,w in local['support'])):
            return False
    return True


def retry_readings(im,box,axis,*,boundary=None):
    """Return every high-contrast crop in source coordinates, even after success."""
    l,t,r,b = box
    if axis=='x':
        bands = [(l-34,b+9,r+34,b+33), (l-40,b+4,r+40,b+44)]
    else:
        bands = [(l-43,t-18,l-5,b+19), (l-47,t-18,l-5,b+19), (l-35,t-18,l-5,b+19)]
    for left,top,right,bottom in bands:
        left,top=max(0,left),max(0,top)
        right,bottom=min(im.width,right),min(im.height,bottom)
        if axis=='x' and boundary is not None:
            bottom=min(bottom,boundary)
        if right<=left or bottom<=top:
            continue
        strip=ImageOps.autocontrast(im.crop((left,top,right,bottom)).convert('L'))
        scale,pad = 3,24
        strip=ImageOps.expand(strip.resize((strip.width*scale,strip.height*scale),
                              Image.Resampling.BICUBIC),pad,fill=255)
        for mode in (6,11):
            ticks=numbers(strip,psm=mode)
            if axis=='y' and left>0:
                # The padded crop may have removed a leading zero, sign or
                # decimal point. Check for ink just beyond its left edge.
                def intact(y):
                    centre=top+round((y-pad)/scale)
                    if not 0<=centre<im.height:
                        return False
                    edge=im.crop((max(0,left-6),max(0,centre-7),left+7,min(im.height,centre+8)))
                    # A clear gutter separates a complete label from title ink.
                    blank=np.asarray(edge.convert('L')).min(axis=0)>=160
                    return any(blank[i:i+6].all() for i in range(len(blank)-5))
                ticks=[(x,y,v) for x,y,v in ticks if intact(y)]
            if axis=='y' and boundary is not None:
                ticks=[(x,y,v) for x,y,v in ticks if left+(x-pad)/scale>=boundary]
            yield from tick_bands(ticks,axis,left if axis=='x' else top,scale,pad,minimum=2)


def retry_ticks(im, box, axis, initial=(), diagnostics=None, *, boundary=None):
    horizontal=axis=='x'
    bounds=(box[0],box[2]) if horizontal else (box[1],box[3])
    readings=[*initial,*retry_readings(im,box,axis,boundary=boundary)]
    fit,reason=resolve_axis(readings,bounds,1 if horizontal else -1)
    if diagnostics is not None and reason:
        diagnostics[axis]=reason
    return fit


def secondary_scale(strip,origin,bounds,*,allow_reversed=False):
    """Compare native and enlarged right-axis labels before assigning curves."""
    if not strip.width or not strip.height:
        return None,None
    native=list(tick_bands(numbers(strip),'y',origin,minimum=2))
    enlarged=ImageOps.autocontrast(strip.convert('L')).resize(
        (3*strip.width,3*strip.height),Image.Resampling.BICUBIC)
    padded=ImageOps.expand(enlarged,24,fill=255)
    retries=[band for mode in (6,11) for band in
             tick_bands(numbers(padded,psm=mode),'y',origin,3,24,minimum=2)]
    direction=None if allow_reversed else -1
    fit,reason=resolve_axis(native+retries,bounds,direction)
    lo,hi=bounds
    if reason=='ambiguous tick scales':
        return None,reason
    if fit:
        # Check the full evidence first. An extra label centred outside
        # the frame can be clipped or merged with an x tick. It should
        # not displace a consistent native fit on the same interior labels.
        if any(not lo<=x<=hi for x,_ in fit['support']):
            original,_=resolve_axis(native,bounds,direction)
            interior={v for x,v in fit['support'] if lo<=x<=hi}
            if original and interior<={v for x,v in original['support'] if lo<=x<=hi}:
                return original,None
        return fit,None
    # A repeated pair may indicate a second scale, but is not a calibration.
    for band in native:
        for retry in retries:
            shared=sorted((x,v) for x,v in band if lo-6<=x<=hi+6 and
                          any(v==w and abs(x-z)<=2 for z,w in retry))
            if any(b-a>=max(30,.42*(hi-lo)) and (v>w or (allow_reversed and v<w))
                   for (a,v),(b,w) in combinations(shared,2)):
                return None,'insufficient ticks for possible secondary axis'
    return None,None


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

def classify_x_axis(text):
    """Return the quantity and readable unit from the first recognised title line."""
    # A parenthesised or bracketed unit may appear below the title.
    text = re.sub(r'\n\s*(?=[(\[])', ' ', text.lower())
    for line in text.splitlines():
        if re.match(r'\s*(?:fig(?:ure)?\.?\s*\d|table\s*\d)',line):
            break
        if re.search(r'\b(?:full|ull)\s+cycle\s+equivalents?\b|\b(?:fec|efc)\b',line):
            return 'cycles','equivalent full cycles'
        # OCR can merge the slash in "t / days" into the surrounding letters.
        if re.search(r'\bdays?\b|\bt[il]days\b', line):
            return 'time', 'days'
        if re.search(r'\bhours?\b', line):
            return 'time', 'hours'
        if re.search(r'\bvoltage\b|\bfrequency\b', line):
            return None, None
        if re.search(r'\btime\b', line):
            unit = re.search(r'(?:\bin\s+|[/\[(]\s*)([dh])\b', line)
            time_unit = {'d': 'days', 'h': 'hours'}[unit[1]] if unit else None
            return 'time', time_unit
        if re.search(r'\b(?:eq\.?|equivalent)\s+full\s+cycles?\b|\bfull\s+cycle\s+equivalents?\b|\b(?:fec|efc)\b', line):
            return 'cycles', 'equivalent full cycles'
        if re.search(r'\bcycl(?:e(?:s)?|ing)\b', line):
            return 'cycles', None
    return None, None

def horizontal_scales(im,candidate,context):
    """Separate storage and cycling only when both labels, ticks and keys agree."""
    l,t,r,b=candidate['box']
    if candidate.get('x_kind')!='time' or t<54 or 'x_calibration' not in candidate:
        return [candidate]
    # Do not interpret the bottom label of another panel as a second axis.
    keys=framed_legends(im,candidate['box'])
    if len(keys)<2 and not re.search(r'\b(?:upper|top) (?:axis|abscissa)|full cycle equivalents',context,re.I):
        return [candidate]
    title=ocr(im.crop((max(0,l-28),max(0,t-155),min(im.width,r+28),t)),6)
    if classify_x_axis(title)!=('cycles','equivalent full cycles'):
        return [candidate]
    reads=[]
    start=max(0,l-30)
    strip=im.crop((start,t-50,min(im.width,r+40),t))
    for scale in (1,3):
        crop=strip if scale==1 else strip.resize((strip.width*scale,strip.height*scale),Image.Resampling.BICUBIC)
        for mode in (6,11):
            reads.extend(tick_bands(numbers(crop,mode),'x',start,scale,minimum=2))
    fit,reason=resolve_axis(reads,(l,r),1)
    palettes=axis_palettes(im,keys,ocr) if calendar_cycle_axes(context) else {}
    if reason or not palettes or candidate.get('x_unit')!='days':
        candidate.pop('x_calibration')
        candidate['calibration_failure']={'horizontal_axes':reason or 'unverified legend-to-axis assignment'}
        return [candidate]
    bottom=dict(candidate,x_axis='bottom',curves=palettes['bottom'],axis_assignment='calendar SOC legend and storage time')
    top=dict(candidate,id=candidate['id']+'_top',x_axis='top',x_kind='cycles',x_label_ocr=title.strip(),
             x_unit='equivalent full cycles',x_fit=fit,curves=palettes['top'],
             axis_assignment='cycling DOD legend and equivalent full cycles',
             x_calibration=[[x,fit['slope']*x+fit['offset']] for x in (l,r)])
    return [bottom,top]


def describe_capacity_loss(im,candidate,left):
    """Keep the printed loss quantity distinct from capacity remaining."""
    label=candidate['y_label_ocr']
    if not re.search(r'\bcapacity\s+loss\b',label,re.I):
        return
    _,t,_,b=candidate['box']
    if 'y_unit' not in candidate and left>=72:
        # Long rotated titles on shallow panels can lose both ends.
        strip=im.crop((left-72,max(0,t-64),left-28,min(b+64,im.height)))
        full=ocr(strip.rotate(-90,expand=True),7).strip()
        if re.search(r'\bcapacity\s+loss\s*(?:in|/|\()?\s*%',full,re.I):
            candidate['y_title_ocr']=label=full
            candidate['y_unit']='percent'
    candidate['y_quantity']=('linearized capacity loss' if
        re.search(r'\blineari[sz]ed capacity loss\b',label,re.I) else 'capacity loss')


def discover(im,context='',soh_definition=''):
    boxes=frames(im); result=[]
    for idx,box in enumerate(boxes):
        l,t,r,b=box
        # Shared y labels: use the leftmost frame in the same row.
        row=[c for c in boxes if abs(c[1]-t)<12 and abs(c[3]-b)<12]
        left=min(c[0] for c in row)
        previous=max((c[2] for c in row if c[2]<l),default=0)
        local_title=''
        if previous and l-previous >= 70:
            # A title between two adjacent frames overrides shared-axis logic.
            title = im.crop((max(previous+3,l-90),max(0,t-50),l-38,min(im.height,b+46)))
            local_title = ocr(title.rotate(-90,expand=True),7).strip()
            if l-previous>=140 and not re.search(r'capacit|resistan|voltage|efficien',local_title,re.I):
                wider=im.crop((l-120,t,l-38,b)).rotate(-90,expand=True)
                alternative=ocr(wider,6).strip()
                if re.search(r'voltage|efficien|resistan|impedance',alternative,re.I):
                    local_title=alternative
            if re.search(r'resistan|impedance|voltage|pressure|temperature|efficien|DCIR',local_title,re.I):
                left = l
            elif is_capacity_label(local_title):
                left = l
        strip=im.crop((max(0,left-120),t,left,b)).rotate(-90,expand=True)
        ylabel=local_title if left==l and local_title and previous else ocr(strip,6)
        # Shared x labels: search lower panels aligned with this column.
        cols=[c for c in boxes if abs(c[0]-l)<12 and abs(c[2]-r)<12 and c[3]>=b]
        bottom=max(c[3] for c in cols)
        xlabel=ocr(im.crop((max(0,l-15),bottom,min(im.width,r+20),min(im.height,bottom+100))),6)
        if bottom != b:
            # Stacked frames can have separately labelled, incompatible scales.
            below = min((c[1] for c in cols if c[1] > b), default=im.height)
            local = ocr(im.crop((max(0,l-15),b,min(im.width,r+20),min(b+100,below))),6)
            if classify_x_axis(local)[0] or re.search(r'\b(?:voltage|frequency)\b',local,re.I):
                xlabel,bottom = local,b
        capacity=is_capacity_label(ylabel)
        reject_axis = bool(re.search(r'resistan|impedance|voltage|pressure|temperature|efficien|DCIR',ylabel,re.I)) and not capacity
        xtype, xunit = classify_x_axis(xlabel)
        if xtype and not capacity and not reject_axis and left >= 40:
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
        if xtype and not capacity and not reject_axis:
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
        if capacity and xtype and not re.search(r'%|\bm?ah\b|\brcd\b',ylabel,re.I) and left>=65:
            # Long vertical titles may extend beyond either end of a small frame.
            title = im.crop((max(0,left-92),max(0,t-50),left-38,min(im.height,b+46)))
            full = ocr(title.rotate(-90,expand=True),7)
            if is_capacity_label(full) and re.search(r'%|\bm?ah\b|\brcd\b',full,re.I):
                ylabel=full
        soh_label=bool(re.search(r'\bSOH(?:[_\s]?Q)?\b',ylabel,re.I))
        evidence=capacity_soh_evidence(context,soh_definition) if soh_label and not reject_axis else ''
        if not capacity and evidence and xtype:
            capacity=True
        selected = capacity and xtype is not None
        xf=yf=None
        failures={}
        tick_top=max(0,t-15)
        tick_bottom=min(im.height,b+15)
        if selected:
            # A neighbouring panel or inset need not share the same borders.
            # Stop x crops before the next frame, even on enlarged retries.
            def lower_boundary(edge):
                return min((y for x,y,u,_ in boxes if y>edge and
                            min(u,r)-max(x,l)>=.42*(r-l)),default=im.height)

            beside=[c for c in boxes if min(c[3],b)-max(c[1],t)>=.42*(b-t)]
            limit=lower_boundary(bottom)
            x_reads=[]
            for margin,height,mode in ((20,50,11),(35,65,6)):
                start=max(0,l-margin)
                strip=im.crop((start,bottom,min(im.width,r+max(25,margin)),min(limit,bottom+height)))
                x_reads.extend(tick_bands(numbers(strip,psm=mode),'x',start,minimum=2))
            xf=retry_ticks(im,(l,t,r,bottom),'x',x_reads,failures,boundary=limit)
            if xf and bottom!=b and lower_boundary(b)>b+4:
                below=lower_boundary(b)
                start=max(0,l-20)
                local_ticks=numbers(im.crop((start,b+2,min(im.width,r+25),min(b+50,below))))
                local_reads=[*tick_bands(local_ticks,'x',start,minimum=2),
                             *retry_readings(im,box,'x',boundary=below)]
                if bands_conflict(local_reads,xf,(l,r)):
                    if corroborates_shared_x(local_reads,xf,(l,r)):
                        xf=dict(xf,local_confirmation='independent fit; repeated OCR digit rejected')
                    else:
                        xf=None
                        failures['x']='local ticks conflict with shared scale'

            def read_y(edge,minimum=0):
                # Reject centres closer to the previous panel's right axis.
                # Keep the full glyphs in the crop to avoid losing a sign.
                prior=max((c[2] for c in beside if c[2]<edge),default=None)
                boundary=(prior+edge)/2 if prior is not None else 0
                start=max(minimum,edge-65)
                ticks=im.crop((start,tick_top,edge,tick_bottom))
                def bands(raw,scale):
                    local=[(x,y,v) for x,y,v in raw if start+x/scale>=boundary]
                    return tick_bands(local,'y',tick_top,scale,minimum=2)
                reads=list(bands(numbers(ticks),1))
                if ticks.width and (normalized_capacity or re.search(r'\bm?Ah\b',ylabel,re.I)):
                    enlarged=ticks.resize((3*ticks.width,3*ticks.height),Image.Resampling.BICUBIC)
                    reads.extend(bands(numbers(enlarged,psm=6),3))
                reads.extend(retry_readings(im,(edge,t,r,b),'y',boundary=boundary))
                if evidence and edge>=48 and start<=edge-48:
                    # Recover weak decimal points from a complete tick column.
                    origin=max(0,t-21)
                    narrow=im.crop((edge-48,origin,edge-5,min(im.height,b+17))).convert('L')
                    large=narrow.resize((3*narrow.width,3*narrow.height),Image.Resampling.BICUBIC)
                    padded=ImageOps.expand(large,24,fill=255).point(lambda v:255 if v>=195 else 0)
                    for mode in (6,11):
                        reads.extend(tick_bands(numbers(padded,mode),'y',origin,3,24,minimum=2))
                fit,reason=resolve_axis(reads,(t,b),-1)
                if reason:
                    failures['y']=reason
                return fit,ticks,reads

            local_ticks=[]
            if previous and l-previous>=55:
                yf,y_ticks,local_ticks=read_y(l,previous+2)
            elif left!=l and previous and l-previous>6:
                raw=numbers(im.crop((previous+2,tick_top,l,tick_bottom)))
                boundary=(previous+l)/2
                local=[(x,y,v) for x,y,v in raw if previous+2+x>=boundary]
                local_ticks=list(tick_bands(local,'y',tick_top,minimum=2))
                local_ticks.extend(retry_readings(im,box,'y',boundary=boundary))
            if yf is None and ('y' not in failures or
                               (left!=l and failures['y']!='ambiguous tick scales')):
                failures.pop('y',None)
                yf,y_ticks,_=read_y(left)
                if yf and bands_conflict(local_ticks,yf,(t,b)):
                    yf=None
                    failures['y']='local ticks conflict with shared scale'
        candidate={'id':f'auto_{idx+1}','box':box,'x_label_ocr':xlabel.strip(),'y_label_ocr':ylabel.strip(),
                   'relevant':capacity and xtype is not None,'x_kind':xtype,'x_fit':xf,'y_fit':yf,
                   'status':'needs_review','calibration_source':'OCR; must be reviewed','curves':[]}
        if failures:
            candidate['calibration_failure']=failures
        if evidence:
            candidate['soh_evidence']=evidence
            if (re.search(r'\b(?:experimental|measured) capacity\b',context,re.I) and
                    re.search(r'\bsimulated capacity\b',context,re.I)):
                candidate['mixed_soh_comparison']=True
        if not selected:
            candidate['rejection_reason']=('SOH lacks capacity evidence' if soh_label and not capacity else
                'no capacity ordinate' if not capacity else 'no time or cycle abscissa')
        if xunit:
            candidate['x_unit'] = xunit
        elif xtype=='cycles' and re.search(r'\bcycles?\b',xlabel,re.I):
            candidate['x_unit'] = 'cycles'
        if candidate['relevant'] and xf and yf and xf['slope']>0 and yf['slope']<0:
            candidate['x_calibration']=[[l,xf['slope']*l+xf['offset']],[r,xf['slope']*r+xf['offset']]]
            candidate['y_calibration']=[[t,yf['slope']*t+yf['offset']],[b,yf['slope']*b+yf['offset']]]
            # The first printed zero is often several pixels inside the
            # frame. Allow for its OCR centring error on counted cycles.
            if (xtype=='cycles' and xf['support'][0][1]==0
                    and abs(xf['support'][0][0]-l) <= .08*(r-l)):
                candidate['cycle_origin_pixel'] = xf['support'][0][0]
            if (evidence and not re.search(r'%|percent',ylabel,re.I)
                    and min(v for _,v in yf['support'])>=0 and .5<=max(v for _,v in yf['support'])<=1.2):
                candidate['y_unit']='fraction of baseline capacity'
            elif normalized_capacity or (re.search(r'(?:normali[zs]ed|relative) (?:discharge )?capacity\b',ylabel,re.I)
                                         and not re.search(r'%|percent|loss|fade|\bm?Ah\b',ylabel,re.I)
                                         and .5<=max(v for _,v in yf['support'])<=1.2):
                candidate['y_unit']='fraction of baseline capacity'
            elif '%' in ylabel or re.search(r'\bpercent\b',ylabel,re.I):
                candidate['y_unit']='percent'
            elif re.search(r'\bRCD\b',ylabel,re.I):
                candidate['y_unit']='RCD'
            elif re.search(r'\bmAh\b',ylabel,re.I):
                candidate['y_unit']='mAh'
            elif re.search(r'\bAh\b',ylabel,re.I):
                candidate['y_unit']='Ah'
            right_start = min(r+3,im.width)
            right_ticks = im.crop((right_start,tick_top,min(r+70,im.width),tick_bottom))
            neighbour = min((c[0] for c in beside if c[0]>r),default=im.width+150)
            right_fit,right_reason=None,None
            if neighbour-r>110:
                right_fit,right_reason=secondary_scale(right_ticks,tick_top,(t,b),allow_reversed=bool(evidence))
            if right_reason:
                candidate['calibration_failure']={'secondary_y':right_reason}
                del candidate['y_calibration']
            elif right_fit:
                candidate['secondary_y_axis'] = {
                    'fit':right_fit,
                    'primary_hue':axis_ink_hue(y_ticks),
                    'secondary_hue':axis_ink_hue(right_ticks),
                }
                if candidate.get('y_unit')=='Ah' and re.search(r'discharge capacity',ylabel,re.I):
                    title=im.crop((right_start,tick_top,min(r+150,neighbour,im.width),tick_bottom))
                    secondary_title=ocr(title.rotate(-90,expand=True),6)
                    if re.search(r'specific\s+discharge capacity\s*[/\[(]?\s*mAh',secondary_title,re.I):
                        candidate['specific_capacity_axis']=secondary_title.strip()
        # Exclude the part of a framed legend that occludes a repaired top.
        occlusions = [[max(l,cl-2),t,min(r,cr+2),cb+2] for cl,ct,cr,cb in boxes
                      if ct<t-4<cb<b and cl>=l-6 and cr<=r+6 and cr-cl < .84*(r-l)]
        insets = [(cl,ct,cr,cb) for cl,ct,cr,cb in boxes if cl>l+10 and ct>t+5 and cr<=r and cb<b-10]
        masks = [[max(l,cl-65),max(t,ct-10),min(r,cr+8),min(b,cb+65)] for cl,ct,cr,cb in insets]
        candidate['exclude'] = occlusions + masks
        if insets:
            candidate['inset_masks'] = list(zip(masks,insets))
        if selected:
            describe_capacity_loss(im,candidate,left)
        scales = horizontal_scales(im,candidate,context)
        if len(scales)==1 and left==l and bottom==b:
            refine_local_axes(im,candidate)
        result.extend(scales)
    return result

def legend_regions(im, box, *, min_rows=3, include_numbers=False, spacing=3.2, short=False, words=None):
    """Locate edge-aligned stacks of legend labels and their swatches."""
    l,t,r,b = box
    width,height = r-l,b-t
    words = words or pytesseract.image_to_data(im.crop(box), config='--psm 11',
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
    for x0,y0,x1,y1 in [*plot.get('legend_exclude',[]),*plot.get('exclude',[])]:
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
        # A short line after the cross can look like a minus sign. Crop
        # past the coloured sample, preserving signs in the printed text.
        end = int(np.flatnonzero(swatch.any(axis=0))[-1])
        label = ocr(im.crop((min(x0+max(sx+radius+5,end+2),x1-1),y0,x1,y1)),7).strip()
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
    if len(boxes)<2:
        return []
    swatches = []
    rows = plot.get('swatches', [])
    symbols_only = bool(rows) and all(row['kind']=='marker' for row in rows)
    line_colours = []
    for index,(x0,y0,x1,y1) in enumerate(boxes):
        # The swatch precedes the text. Limit the search to the region
        # where a full line sample or a single compact symbol can fit.
        label_height = y1-y0
        right = min(x1,x0+max(15,2*label_height))
        if rows:
            right = min(right, x0+rows[index]['sample_width'])
        pixels = np.array(im.crop((x0,y0,right,y1)).convert('RGB'))
        hsv = cv2.cvtColor(pixels,cv2.COLOR_RGB2HSV)
        ink = ((hsv[:,:,1]>65)&(hsv[:,:,2]>65)).astype(np.uint8)
        if rows and max(rows[index]['rgb']) < 100:
            ink = (pixels.max(axis=2) < 100).astype(np.uint8)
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
        label = rows[index]['label'] if rows else ocr(im.crop((label_left,y0,x1,y1)),7).strip()
        if not symbols_only and not re.search(r'\beach\s+cell\b|\bexperiment\w*\b|\bmeasur\w*\b|\bobserved\b|\braw data\b',label,re.I):
            continue
        swatches.append((label,color,labels[y:y+h,x:x+w]==i))
    if ((not line_colours and not symbols_only) or not swatches or len(swatches)+len(line_colours)!=len(boxes)
            or len({label.casefold() for label,_,_ in swatches})!=len(swatches)):

        return []
    l,t,r,b = plot['box']
    image = np.array(im.crop((l,t,r+1,b+1)).convert('RGB'))
    lab = cv2.cvtColor(image.astype(np.float32)/255,cv2.COLOR_RGB2LAB)
    refs = cv2.cvtColor(np.array([[color for _,color,_ in swatches]],np.float32)/255,
                        cv2.COLOR_RGB2LAB)[0]
    line_refs = (refs if symbols_only else
                 cv2.cvtColor(np.array([line_colours],np.float32)/255,cv2.COLOR_RGB2LAB)[0])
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
        core_radius = .29*min(sw,sh) if symbol.mean()>.65 and max(color)<100 else 0
        thickness = cv2.distanceTransform(mask,cv2.DIST_L2,5)
        for i,(x,y,w,h,area) in enumerate(stats[1:],1):
            if not (.6*sw<=w<=1.6*sw and .6*sh<=h<=1.6*sh):
                continue
            candidate = cv2.resize((components[y:y+h,x:x+w]==i).astype(np.uint8),
                                   (sw,sh),interpolation=cv2.INTER_NEAREST).astype(bool)
            if (candidate&symbol).sum()<.55*(candidate|symbol).sum():
                continue
            cx,cy = centres[i]
            if thickness[round(cy),round(cx)] < core_radius:
                continue
            points.append((round(cx,2)+l,round(cy,2)+t))
        # A symbol can touch its fitted line and cease to be an isolated
        # component. Match the full swatch shape at those locations.
        nearby = ((nearest==row)&(marker_distance<=30)&include).astype(np.uint8)
        core = symbol.astype(np.uint8)
        if core.mean() > .9:
            core = np.pad(core,2)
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
                if marker_distance[round(my),round(mx)]<=18 and thickness[round(my),round(mx)]>=core_radius:
                    matches.append((float(score[y,x]),mx+l,my+t))
        for _,px,py in sorted(matches,reverse=True):
            if all((px-u)**2+(py-v)**2>max(3,.48*min(sw,sh))**2 for u,v in points):
                points.append((px,py))
        if symbols_only and len(points)>=3:
            other = ((nearest!=row)&(distance.min(axis=2)<30)&include).astype('uint8')
            for _,x,y in sorted(partially_covered_symbols(nearby,other,symbol),reverse=True):
                if all(np.hypot(x+l-u,y+t-v)>min(sw,sh) for u,v in points):
                    points.append((x+l,y+t))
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
        # A near-vertical initial stroke needs a visible connection to a
        # traced curve. An isolated bar or a ruler is insufficient.
        initial = min(x0,x1) < .13*mask.shape[1] and abs(dx) >= 1 and any(
            occupied[max(0,y-8):y+9,max(0,x-7):x+12].any() for x,y in [(x0,y0),(x1,y1)])
        if dy<24 or not (5<=abs(dx)<=.85*dy or (abs(dx)<5 and initial)):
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
    # Coasting across a short merge preserves the directions of both
    # ridges. Longer blank gaps have no independent identity evidence.
    horizon = np.array([3 if active[i].get('merged') else 2 for i in ids])
    prediction = last+np.where(gaps<=horizon*step,np.clip(velocity*gaps,-limit,limit),0)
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

def mark_crossings(active, observations, matched, ambiguous, x, limit, step):
    """Extend a missing ridge's velocity only at a local, converging pair."""
    if not ambiguous or len(observations)>=len(active):
        return
    missing = active.keys()-set(matched.values())
    for j in ambiguous:
        seen = active[matched[j]]
        for i in missing:
            other = active[i]
            if x-min(seen['x'],other['x'])>2*step:
                continue
            if abs(other['y']-observations[j])>limit:
                continue
            if (other['velocity']*seen['velocity']<0 and
                    (other['y']-seen['y'])*(other['velocity']-seen['velocity'])<0):
                other['merged']=True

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

def profiled_markers(im, plot):
    """Locate visible copies of a reviewed marker, including at frame edges."""
    rgb = np.asarray(im.convert('RGB'))
    l,t,r,b = plot['box']
    series = []
    for curve in plot['curves']:
        x,y,radius = curve['marker_template']
        color = np.array(curve['rgb'], dtype=np.float32)
        def similarity(pixels):
            if curve.get('channel_weights'):
                weights = np.asarray(curve['channel_weights'],dtype=np.float32)
                return np.maximum(0,pixels.astype(np.float32) @ weights / 255)
            distance = np.linalg.norm(pixels.astype(np.float32)-color, axis=2)
            return np.maximum(0, 1-distance/160)
        template = similarity(rgb[y-radius:y+radius+1,x-radius:x+radius+1])
        if template.shape != (2*radius+1,2*radius+1) or template.std() < .02:
            raise ValueError(f"Unusable marker template for {curve['id']}")
        region = np.asarray(im.crop((l-radius,t-radius,r+radius+1,b+radius+1)))
        ink = similarity(region)
        scores = cv2.matchTemplate(ink,template,cv2.TM_CCOEFF_NORMED)
        # Normalised correlation alone can reward tiny variations in blank
        # regions. Require substantial matching ink at the template pixels.
        support = cv2.matchTemplate(ink,template,cv2.TM_CCORR)
        scores[support < curve.get('min_support',.48) * np.sum(template**2)] = -1
        for x0,y0,x1,y1 in plot.get('exclude',[]):
            scores[max(0,y0-t):max(0,y1-t),max(0,x0-l):max(0,x1-l)] = -1
        if 'search_guide' in curve:
            guide = np.asarray(curve['search_guide'])
            centers = np.interp(np.arange(l,r+1),guide[:,0],guide[:,1])
            scores[abs(np.arange(t,b+1)[:,None]-centers)>curve['guide_radius']] = -1
        if 'measurement_grid' in plot:
            # The paper specifies fixed measurement intervals. Search for
            # visible ink near those columns and omit unsupported intervals.
            start, stop, step = plot['measurement_grid']
            (p0,v0),(p1,v1) = plot['x_calibration']
            expected = p0+(np.arange(start,stop+step/2,step)-v0)*(p1-p0)/(v1-v0)
            columns = np.arange(l,r+1)
            for center in expected:
                band = np.flatnonzero(abs(columns-center)<=plot.get('column_tolerance',3))
                if len(band):
                    patch = scores[:,band]
                    iy,ix = np.unravel_index(patch.argmax(),patch.shape)
                    score = patch[iy,ix]
                    scores[:,band] = -1
                    scores[iy,band[ix]] = score
            scores[:,np.min(abs(columns[:,None]-expected),axis=1)>plot.get('column_tolerance',3)] = -1
        local_max = cv2.dilate(scores, np.ones(template.shape,np.uint8))
        ys,xs = np.nonzero((scores == local_max) & (scores >= curve.get('min_score',.7)))
        points = []
        for yy,xx in sorted(zip(ys,xs), key=lambda p: -scores[p]):
            px,py = int(xx)+l,int(yy)+t
            if all((px-u)**2+(py-v)**2>radius**2 for u,v in points):
                points.append((px,py))
        series.append((curve['id'],curve['id'],curve['rgb'],sorted(points),'reviewed marker'))
    return series

def digitise(im,plot,out,*,page=None):
    vectors = plot.get('_vector_symbols',[])
    if '_vector_symbols' in plot:
        plot = {k:v for k,v in plot.items() if k!='_vector_symbols'}
    l,t,r,b=map(int,plot['box']); a=np.array(im.convert('RGB'))
    if not(0<=l<r<im.width and 0<=t<b<im.height):raise ValueError('Invalid plot box')
    legend_colours = []
    if plot.get('calibration_source') == 'OCR; must be reviewed':
        box = (l,t,r,b)
        words = pytesseract.image_to_data(im.crop(box),config='--psm 11',
                                         output_type=pytesseract.Output.DICT)
        rows = swatch_rows(im,box,words)
        if rows:
            plot = dict(plot,swatches=rows)
            masks = [row['box'] for row in rows]
        else:
            masks = legend_regions(im,box,words=words)
        if not masks:
            spaced = legend_regions(im,box,include_numbers=True,spacing=4.8,words=words)
            if len(spaced)>=4:
                # Alternating labels can start at different columns, but
                # the same swatch column serves every row of the stack.
                left_edge = min(x0 for x0,_,_,_ in spaced)
                masks = [(left_edge,y0,x1,y1) for _,y0,x1,y1 in spaced]
            else:
                masks,legend_colours = short_colour_legend(im,box)
        framed = framed_legends(im,box)
        annotations = annotation_boxes(im,box,words)
        if not masks and not framed and not plot.get('curves'):
            rows_to_mask = dashed_key_boxes(a[t:b+1,l:r+1])
            annotations.extend([[x+l,y+t,u+l,v+t] for x,y,u,v in rows_to_mask])
        plot = dict(plot,legend_exclude=masks,framed_legends=framed,annotations=annotations,
                    exclude=[*plot.get('exclude',[]), *framed, *annotations])
    secondary = plot.get('secondary_y_axis')
    if secondary and plot.get('specific_capacity_axis') and plot.get('swatches'):
        # The left discharge-capacity ordinate and the right specific
        # discharge-capacity ordinate describe the same test series only
        # when the key distinguishes conditions rather than quantities.
        labels=[s['label'] for s in plot['swatches']]
        if all(re.search(r'\d\s*C\b|°\s*C\b',s,re.I) and not
               re.search(r'capacit|specific|m?Ah\b|efficien|voltage',s,re.I) for s in labels):
            plot=dict(plot,axis_assignment='discharge capacity in Ah, condition-only legend',y_axis='left')
            secondary=None
    crossed_series = []
    isolated_series = []
    if plot.get('soh_evidence'):
        # Never apply the capacity ratio to an arbitrary coloured trace.
        if plot.get('mixed_soh_comparison'):
            return {'status':'needs_review','reason':'Measured and simulated SOH require distinct symbol assignments'}
        templates,keys=soh_key(im,box,words,secondary)
        if not templates:
            return {'status':'needs_review','reason':'No unique SOH marker key for capacity assignment'}
        source=dict(plot,curves=templates,exclude=[*keys,*plot['exclude']])
        symbols=profiled_markers(im,source)
        for template,(name,label,color,points,_) in zip(templates,symbols,strict=True):
            points=supported_symbols(a,template,points)
            if len(points)>=3 and np.ptp([x for x,y in points])>=.25*(r-l):
                isolated_series.append((name,label if secondary else '',color,points,'isolated marker'))
        if not isolated_series:
            return {'status':'needs_review','reason':'Insufficient observed SOH markers outside legend'}
        plot=dict(plot,legend_exclude=keys,axis_assignment='left SOH label and legend markers',
                  marker_templates=templates,y_axis='left')
        secondary=None
    elif not secondary and not plot.get('curves') and plot.get('calibration_source') == 'OCR; must be reviewed':
        isolated_series = match_isolated_measurements(im,plot)
        if not isolated_series:
            crossed_series,boxes = match_crossed_markers(im,plot)
            if crossed_series:
                plot = dict(plot,legend_exclude=boxes)
    curves=colour_palette(im,plot)
    if legend_colours and not plot.get('curves'):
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
    if plot.get('marker_extraction') == 'profile templates':
        marker_series = profiled_markers(im,plot)
    if not marker_series and plot.get('legend_exclude') and not secondary and not plot.get('curves'):
        marker_series = match_legend_markers(im,plot)
    observations = []
    if not marker_series and not ambiguous_axis and vectors:
        for group in vectors:
            if secondary:
                hue=int(cv2.cvtColor(np.uint8([[group['rgb']]]),cv2.COLOR_RGB2HSV)[0,0,0])
                if np.ptp(group['rgb'])<40 or hue_distance(primary_hue,hue)>14:
                    continue
            points = [(x,y) for x,y in group['points'] if not any(
                a<=x<=c and u<=y<=v for a,u,c,v in [*plot['exclude'],*plot['legend_exclude']])]
            if len(points)>=3:
                observations.append(dict(group,points=points))
        # One unambiguous PDF path can sit beside several other colours
        # with overlapping connectors. Do not replace the whole panel with
        # a partial set of symbols and silently drop those series.
        if len(observations)<len(curves) and not secondary:
            observed_rgb = np.array([g['rgb'] for g in observations],dtype=float)
            if observations and any(np.linalg.norm(observed_rgb-c['rgb'],axis=1).min()>45
                                    for c in curves):
                observations = []
    if (not observations and not marker_series and not secondary and not plot.get('curves')
            and len(curves)>=3):
        observations = grid_observations(crop,(l,t,r,b),ocr,plot.get('exclude',[]))
    if not observations and not marker_series and not secondary and curves:
        observations = connected_symbols(a,plot,ocr,curves)
    if observations:
        marker_series = [(f'observed_{i:02d}',g.get('series_label',''),g['rgb'],g['points'],'observed')
                         for i,g in enumerate(observations,1)]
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
            frames = plot.get('framed_legends',[])
            rows = framed_lines(im,frames[0],ocr) if len(frames)==1 else []
            keyed = keyed_palette(rows,crop,include)
            if keyed:
                curves = keyed
                plot = dict(plot,swatches=rows,palette_source='framed line samples',step_pixels=1)
            else:
                curves = flat_inks(crop,include,curves)
        if curves:
            palette=np.array([c['rgb'] for c in curves],dtype=float)
            dist=np.sqrt(((crop[:,:,None,:]-palette[None,None,:,:])**2).sum(axis=3))
            nearest=dist.argmin(axis=2)
            tolerances = np.array([min(36, .65*np.linalg.norm(255-np.array(c['rgb'])))
                                   if c.get('flat_ink') else plot.get('colour_tolerance',42)
                                   for c in curves])
            good=include & (dist.min(axis=2)<tolerances[nearest])
            if grayscale is not None:
                good &= ~grayscale
            for k,curve in enumerate(curves):
                mask = (nearest==k)&good
                if curve.get('flat_ink'):
                    # Eliminate lighter anti-aliased copies of dark strokes.
                    dark = crop.min(axis=2).astype(int) < min(curve['rgb'])-30
                    mask &= cv2.dilate(dark.astype('uint8'),np.ones((3,3),'uint8'))==0
                    mask[:4]=mask[-4:]=False
                    mask[:,:4]=mask[:,-4:]=False
                    if np.ptp(curve['rgb'])<10:
                        mask = suppress_grid(mask,crop)
                trace_masks.append((curve,mask))
        if grayscale is not None and grayscale.any():
            trace_masks.append(({'id':'grayscale','rgb':[0,0,0],
                                 'identity':'dark gray or black traces; individual curves unresolved'},grayscale))
        if grayscale is not None:
            ink = (crop.max(axis=2)<125)&(np.ptp(crop,axis=2)<25)&include
            dashes = periodic_fragments(ink,crop.max(axis=2)<224)
            for _,mask in trace_masks:
                dashes &= ~mask
            if dashes.any():
                trace_masks.append((dict(id='neutral_dashed',rgb=[0,0,0],line_style='dashed',
                                         identity='repeated neutral dash pattern',identity_ambiguous=True),dashes))
        if not trace_masks:
            return {'status':'needs_review','reason':'No coloured or grayscale curve traces found'}
    prepared = []
    for curve,mask in trace_masks:
        if not mask.any():
            continue
        mask = filter_arrows(mask)
        if not mask.any():
            continue
        matches = [row for row in plot.get('swatches',[])
                   if np.linalg.norm(np.array(row['rgb'])-curve['rgb']) < 42]
        if len(matches)==1 and matches[0]['label'] and sum(np.linalg.norm(np.array(c['rgb'])-matches[0]['rgb']) < 42
                                   for c,_ in trace_masks)==1:
            curve = dict(curve,series_label=matches[0]['label'])
        if curve.get('line_style'):
            prepared.append((curve,mask))
        else:
            prepared.extend(separate_strokes(curve,mask))
    trace_masks = prepared

    records=[];segments=[]
    verified = {}
    if page is not None and (isolated_series or crossed_series or plot.get('marker_extraction')=='profile templates') and not plot.get('soh_evidence'):
        verified = legend_vectors(page,a,plot,marker_series)
    for name,label,color,points,style in marker_series:
        if name in verified:
            points = verified[name][0]
        for px,py in points:
            records.append({'curve_group':name,'segment':0,'pixel_x':px,'pixel_y':py,
                            'x':convert(px,plot['x_calibration'],plot.get('x_scale','linear')),
                            'capacity':convert(py,plot['y_calibration'],plot.get('y_scale','linear')),
                            'multiple_ridges_at_x':1,'ambiguous_link':False,'status':'needs_review'})

        group = {'group':name,'rgb':color,'segments':1,'points':len(points),'label_ocr':label}
        if style == 'observed':
            group.pop('label_ocr')
            group.update({k:v for k,v in observations[len(segments)].items() if k!='points'},marker=True)
        elif style == 'reviewed marker':
            group.pop('label_ocr')
            group.update(identity='reviewed profile marker template',segments=int(bool(points)))
        elif style in ('cross marker','isolated marker'):
            marker = 'cross' if style=='cross marker' else 'isolated swatch'
            group.update(identity='experimental marker matched to legend',marker=marker)
        else:
            group.update(identity='legend marker and line style',line_style=style)
        if name in verified:
            group.update(marker=True,marker_shape=verified[name][1],identity='visible vector glyph matched to legend')
        segments.append(group)
    for curve,mask in trace_masks:
        tracks=[]; active={}; nextid=0
        dashed = curve.get('line_style')=='dashed'
        step = 1 if dashed else plot.get('step_pixels',2)
        limit = plot.get('max_jump_pixels',14)
        max_gap = plot.get('max_gap_pixels',16)
        if dashed:
            limit = max(limit, 24)
        for x in range(2,r-l-1,step):
            ys=np.flatnonzero(mask[:,x]); groups=np.split(ys,np.where(np.diff(ys)>1)[0]+1)
            obs=[float(np.median(g)) for g in groups if len(g)]
            if dashed and curve['id']!='neutral_dashed' and len(obs)==2 and obs[1]-obs[0] <= 12:
                # A narrow open marker interrupting a dash.
                obs = [sum(obs)/2]
            active={i:s for i,s in active.items() if x-s['x']<=max_gap}
            matched,ambiguous=link_ridges(active,obs,x,limit,step)
            mark_crossings(active,obs,matched,ambiguous,x,limit,step)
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
            if not dashed and len(track)*step < .36*(track[-1]['pixel_x']-track[0]['pixel_x']):
                continue
            if track[-1]['pixel_x']-track[0]['pixel_x']<plot.get('min_segment_span',18):continue
            kept+=1;records.extend(track)
            for rec in track:
                px,py=rec['pixel_x'],rec['pixel_y']
                covered[round(py)-t,int(px)-l]=1
        steep_points = 0
        if not plot.get('marker_extraction'):
            for i,steep in enumerate(steep_trace_samples(mask,covered),start=len(tracks)):
                kept+=1
                steep_points+=len(steep)
                for x,y in steep:
                    px,py=l+x,t+y
                    records.append({'curve_group':curve['id'],'segment':i,'pixel_x':px,'pixel_y':py,
                                    'x':convert(px,plot['x_calibration'],plot.get('x_scale','linear')),
                                    'capacity':convert(py,plot['y_calibration'],plot.get('y_scale','linear')),
                                    'multiple_ridges_at_x':1,'ambiguous_link':True,'status':'needs_review'})

        if kept:
            meta = {k:curve[k] for k in ('line_style','series_hint','series_label') if k in curve}
            meta['identity_ambiguous'] = bool(curve.get('identity_ambiguous') or
                (not meta.get('line_style') and (plot.get('expected_cell_curves',0)>len(curves)
                or (kept > 1 and any(rec['multiple_ridges_at_x']>1 for tr in tracks for rec in tr)))))
            segments.append({'group':curve['id'],'rgb':curve['rgb'],'segments':kept,'steep_points':steep_points,
                             'identity':curve.get('identity','configured colour'),**meta})
    # A tick pair may be internal to the axes. Only enforce the plot extent
    # and explicitly verified bounds, never an assumed physical minimum.
    def within(rec):
        if not (l <= rec['pixel_x'] <= r and t <= rec['pixel_y'] <= b):
            return False
        for key,axis in [('x','x'),('capacity','y')]:
            bounds = plot.get(axis+'_bounds')
            if bounds and not min(bounds) <= rec[key] <= max(bounds):
                return False
        return True
    if 'cycle_origin_pixel' in plot:
        for row in records:
            if row['x']<0 and abs(row['pixel_x']-plot['cycle_origin_pixel'])<=2:
                row['x']=0.
                row['ambiguous_link']=True
    records = [row for row in records if within(row)]
    by_group = defaultdict(list)
    for row in records:
        by_group[row['curve_group']].append(row)
    rejected = set()
    for group in segments:
        samples = by_group[group['group']]
        # A few pixels of an unsupported colour at a crossing or text label
        # are weak evidence compared to a sustained, independent stroke.
        if (samples and not marker_series and not plot.get('curves') and len(by_group)>1
                and not group.get('series_label') and not group.get('series_hint')
                and np.ptp([row['pixel_x'] for row in samples])<.08*(r-l)
                and np.ptp([row['pixel_y'] for row in samples])<.08*(b-t)):
            rejected.add(group['group'])
            continue
        group.update(points=len(samples),segments=len({row['segment'] for row in samples}))
    if rejected:
        records = [row for row in records if row['curve_group'] not in rejected]
        segments = [group for group in segments if group['group'] not in rejected]
        plot = dict(plot,unsupported_short_colours=sorted(rejected))
    if not records:
        return {'status':'needs_review','reason':'No trace survived segment filtering'}
    raw_count = len(records)
    records = deduplicate_trace_rows(records)
    out.mkdir(parents=True,exist_ok=True)
    fields=['curve_group','segment','x','capacity','pixel_x','pixel_y','multiple_ridges_at_x','ambiguous_link','status']
    with (out/'data.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(records)
    overlay=im.copy()
    draw=ImageDraw.Draw(overlay)
    draw.rectangle((l,t,r,b),outline='cyan',width=2)
    radius = 2 if marker_series else 1
    for rec in records:
        px,py=rec['pixel_x'],rec['pixel_y']
        draw.ellipse((px-radius,py-radius,px+radius,py+radius),fill='cyan')
    overlay.crop((max(0,l-80),max(0,t-35),min(im.width,r+35),min(im.height,b+70))).save(out/'overlay.png')
    dump(out/'plot.json',dict(plot,extracted_groups=segments,points=len(records),duplicate_samples_removed=raw_count-len(records),
         digitisation_status='provisional; verify overlay and curve identities',
         resolution={'x_per_pixel_at_left':abs(convert(l+1,plot['x_calibration'],plot.get('x_scale','linear'))-convert(l,plot['x_calibration'],plot.get('x_scale','linear'))),
                     'capacity_per_pixel_at_top':abs(convert(t+1,plot['y_calibration'],plot.get('y_scale','linear'))-convert(t,plot['y_calibration'],plot.get('y_scale','linear')))}))
    return {'status':'provisional','points':len(records),'groups':segments}

def same_panel(first, second):
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    overlap = max(0, right-left) * max(0, bottom-top)
    area = max((r-l)*(b-t) for l,t,r,b in (first,second))
    return overlap > .8 * area


def has_vector_frame(page):
    """Detect stroked rules and thin filled rectangles, including raster overlays."""
    horizontal,vertical = [],[]
    for drawing in page.get_drawings():
        for item in drawing['items']:
            if item[0]=='re':
                rect=item[1]
                if rect.width>45 and rect.height>35:
                    return True
                if rect.width>45 and rect.height<2:
                    horizontal.append((rect.x0,rect.x1,rect.y0))
                if rect.height>35 and rect.width<2:
                    vertical.append((rect.x0,rect.y0,rect.y1))
            if item[0]!='l':
                continue
            a,b=item[1:3]
            if abs(a.y-b.y)<1 and abs(a.x-b.x)>45:
                horizontal.append((min(a.x,b.x),max(a.x,b.x),a.y))
            if abs(a.x-b.x)<1 and abs(a.y-b.y)>35:
                vertical.append((a.x,min(a.y,b.y),max(a.y,b.y)))
    return any(min(abs(x-l),abs(x-r))<3 and min(abs(y-t),abs(y-b))<3
               for l,r,y in horizontal for x,t,b in vertical)


def on_page_boxes(page, meta, boxes):
    """Map native image boxes to the 216 dpi page for duplicate suppression."""
    for _,transform in page.get_image_rects(meta[0],transform=True):
        for box in boxes:
            rect=pymupdf.Rect(box)*pymupdf.Matrix(1/meta[2],1/meta[3])*transform
            yield list(rect*page.rotation_matrix*pymupdf.Matrix(3,3))


def process_paper(pdf, *, args, out, profiles):
    dest = None
    doc = None
    print(f'Processing {pdf.name}',flush=True)
    try:
        digest = sha256(pdf)
        dest = out / (pdf.stem + '_' + digest[:8])
        dest.mkdir(exist_ok=True)
        doc=pymupdf.open(pdf); specs=profiles.get(digest,[]); found=0;items=[]
        completed_profiles=[]
        if specs and not args.ignore_profiles:
            # Exact-byte profiles are deliberately distinguished from discovery.
            sources={}
            for spec in specs:
                key=(spec['page'],spec['image_index'])
                if key not in sources:
                    page=doc[key[0]-1]
                    if key[1] == -1:
                        _, sources[key], _ = render_page(page,dest,key[0])
                    else:
                        xr=page.get_images()[key[1]][0]
                        data=doc.extract_image(xr)['image']
                        imagepath=dest/f'p{key[0]}_image{key[1]}.png'
                        imagepath.write_bytes(data)
                        sources[key]=Image.open(imagepath).convert('RGB')
                result=digitise(sources[key],spec,dest/spec['id'],page=doc[key[0]-1] if key[1]==-1 else None);found+=1
                if result.get('points'):
                    completed_profiles.append(spec)
                items.append({'page':spec['page'],'image_index':key[1],'plot':spec['id'],
                              'directory':spec['id'] if result.get('points') else None,
                              'selection':'exact-PDF calibrated profile',**result})
        if args.extract_auto or not specs or args.ignore_profiles:
            texts=[' '.join(page.get_text().split()) for page in doc]
            definition=any(capacity_soh_evidence(text) for text in texts)
            for pno,page in enumerate(doc,1):
                # Text gating avoids OCR on clearly irrelevant pages. Scanned pages still analysed.
                text=page_context(texts[pno-1],doc[pno] if pno<len(texts) else None)
                if text and not re.search(r'capacit|cycling|equivalent full|\bSOH\b',text,re.I):continue
                images=[]
                for ii,meta in enumerate(page.get_images()):
                    if meta[2]<200 or meta[3]<160:continue
                    data=doc.extract_image(meta[0])['image']; path=dest/f'p{pno}_image{ii}.png';path.write_bytes(data)
                    images.append((ii,Image.open(path).convert('RGB'),path))
                mixed = bool(images) and has_vector_frame(page)
                if not images or mixed:
                    images.append(render_page(page,dest,pno))
                last_embedded = images[-1][0] if images[-1][0]>=0 else None
                embedded_boxes = []
                retry_page = False
                found_before_page = found
                for ii,im,path in images:
                    reviewed = [s for s in completed_profiles if (s["page"],s["image_index"])==(pno,ii)]
                    candidates=discover(im,text,definition)
                    native=[s['box'] for s in reviewed]
                    for candidate in candidates:
                        candidate['discovery_status']='classified' if candidate['relevant'] else 'classification_rejected'
                        if ii==-1 and any(same_panel(candidate['box'],b) for b in embedded_boxes):
                            candidate['duplicate_embedded_panel']=True
                            candidate['relevant']=False
                            candidate['discovery_status']='duplicate_embedded_panel'
                        if any(same_panel(candidate["box"],s["box"]) for s in reviewed):
                            candidate["replaced_by_profile"] = True
                            candidate["relevant"] = False
                            candidate['discovery_status']='replaced_by_profile'
                    preview=im.copy();d=ImageDraw.Draw(preview)
                    for c in candidates:
                        d.rectangle(c['box'],outline='red' if c['relevant'] else 'orange',width=3)
                        d.text((c['box'][0]+3,c['box'][1]+3),c['id'],fill='black')
                        if c['relevant']:
                            found+=1
                            missing = [axis for axis in ('x','y') if not c.get(axis+'_calibration')]
                            result={'status':'needs_calibration'}
                            if missing:
                                c['discovery_status']='calibration_failed'
                                # One failed fit can withhold both calibration arrays.
                                # Report the actual veto when discovery supplied it.
                                result['reason']='Unverified linear calibration'
                                if c.get('calibration_failure'):
                                    result['reason']+=' ('+', '.join(
                                        f'{k} {v}' for k,v in c['calibration_failure'].items())+')'
                                else:
                                    result['reason']+=' for ' + ' and '.join(missing)
                            directory = f'p{pno}_im{ii}_{c["id"]}'
                            if 'x_calibration' in c and 'y_calibration' in c and args.extract_auto:
                                c.pop('discovery_status')
                                source = c
                                if ii==-1 and not c.get('curves') and not c.get('soh_evidence'):
                                    source = dict(c,_vector_symbols=vector_observations(page,im,c['box'],ocr))
                                result=digitise(im,source,dest/directory,page=page if ii==-1 else None)
                                c['discovery_status']='exported' if result.get('points') else 'tracing_failed'
                            if result.get('points') or not args.extract_auto:
                                native.append(c['box'])
                            else:
                                retry_page=True
                                c['failure_reason']=result.get('reason',result.get('status','no trace'))
                                result['failure_stage']=c['discovery_status']
                            items.append({'page':pno,'image_index':ii,'plot':c['id'],
                                          'directory':directory if result.get('points') else None,
                                          'selection':'OCR heuristic',**result})
                    dump(path.with_suffix('.candidates.json'),{'page':pno,'image_index':ii,'image':path.name,
                         'discovery_status':'frames_found' if candidates else 'no_frames','candidates':candidates})
                    preview.save(path.with_name(path.stem+'_candidates.png'))
                    if ii>=0 and native:
                        embedded_boxes.extend(on_page_boxes(page,page.get_images()[ii],native))
                    # An unsuccessful native panel must never mask a rendered
                    # counterpart, including when a sibling panel exported.
                    tiled=len(images)>1 and found==found_before_page and not embedded_boxes
                    if ii==last_embedded and (retry_page or tiled):
                        images.append(render_page(page,dest,pno))
        result = {'pdf':str(pdf),'sha256':digest,'selected_plots':found,
                  'status':'candidates_found' if found else 'no_confirmed_candidate_review_required','plots':items}
        dump(dest/'paper_report.json',result)
        return result
    except Exception as e:
        if dest is not None:
            (dest/'error.txt').write_text(traceback.format_exc())
        return {'pdf':str(pdf),'status':'error','error':str(e)}
    finally:
        if doc is not None:
            doc.close()

def summarize_run(report):
    papers = []
    for paper in report:
        plots = paper.get('plots', [])
        exports = [plot for plot in plots if plot.get('points', 0) > 0]
        profile_count = sum(plot['selection']=='exact-PDF calibrated profile' for plot in exports)
        papers.append({
            'pdf': Path(paper['pdf']).name,
            'status': paper['status'],
            'exports': len(exports),
            'profile_exports': profile_count,
            'ocr_exports': len(exports)-profile_count,
            'selected_without_export': len(plots)-len(exports),
            'samples': sum(plot['points'] for plot in exports),
        })
    totals = {key: sum(p[key] for p in papers) for key in
              ('exports','profile_exports','ocr_exports','selected_without_export','samples')}
    return {'papers_processed':len(papers),'papers_with_exports':sum(p['exports']>0 for p in papers),
            'paper_errors':sum(p['status']=='error' for p in papers),**totals,'papers':papers}

def run(args):
    src=Path(args.input); out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    pdfs=sorted(p for p in src.rglob('*') if p.is_file() and p.suffix.lower()=='.pdf') if src.is_dir() else [src]
    if not pdfs:raise SystemExit('No PDF files found')
    profiles = {}
    if not args.ignore_profiles:
        paths = [Path(args.profiles)] if args.profiles else [ROOT/'example_profiles.json', ROOT/'reference_profiles.json']
        for path in paths:
            profiles.update(json.loads(path.read_text(encoding='utf-8')))
    process = partial(process_paper, args=args, out=out, profiles=profiles)
    if args.jobs < 1:
        raise SystemExit('--jobs must be positive')
    # Identical basenames may identify duplicate PDFs sharing an output
    # directory. Process these sequentially to avoid concurrent writers.
    repeated_names = len({p.stem for p in pdfs}) != len(pdfs)
    if args.jobs == 1 or repeated_names:
        report = list(map(process, pdfs))
    else:
        os.environ.setdefault('OMP_THREAD_LIMIT', '1')
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context("spawn")) as pool:
            report = list(pool.map(process, pdfs))
    dump(out/'report.json',report)
    dump(out/'summary.json',summarize_run(report))
    print(json.dumps(report,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',help='PDF or folder (recursive)')
    p.add_argument('-o','--output',default='results')
    p.add_argument('--profiles',help='Use this calibration file in place of the bundled profiles')
    p.add_argument('--jobs', type=int, default=1, help='Number of PDFs processed concurrently')
    p.add_argument('--ignore-profiles',action='store_true',help='Test OCR discovery, including on the supplied examples')
    p.add_argument('--extract-auto',action='store_true',help='Digitise OCR-calibrated candidates; outputs remain provisional')
    args=p.parse_args();run(args)

if __name__=='__main__':main()
