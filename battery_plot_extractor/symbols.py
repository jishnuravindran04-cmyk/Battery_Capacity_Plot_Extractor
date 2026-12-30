"""Repeated raster symbols. A connector supplies style evidence only after detection."""
from collections import Counter
import re

import cv2
import numpy as np
from PIL import Image


def swatch_stacks(rgb, bounds):
    """Find aligned line samples with thicker central glyphs and optional gaps."""
    l,t,r,b = bounds
    if b-t<35 or r-l<50:
        return
    crop = rgb[t:b,l:r]
    chroma = np.ptp(crop,axis=2)
    ink = (chroma>50).astype('uint8')
    # Join the short gaps in a key only. Keep the original for style tests.
    joined = cv2.morphologyEx(ink,cv2.MORPH_CLOSE,np.ones((1,9),'uint8'))
    stats = cv2.connectedComponentsWithStats(ink)[2][1:]
    joined_stats = cv2.connectedComponentsWithStats(joined)[2][1:]
    samples = []
    for u,v,w,h,area in [*stats.tolist(),*joined_stats.tolist()]:
        if not (6<=h<=36 and max(20,h*1.7)<=w<=min(145,h*13) and area>30):
            continue
        source = ink[v:v+h,u:u+w]
        left,right = source[:,:w//6],source[:,-w//6:]
        if not left.any() or not right.any():
            continue
        a,z = np.nonzero(left)[0],np.nonzero(right)[0]
        if abs(a.mean()-z.mean())>2 or max(np.ptp(a),np.ptp(z))>=.68*h:
            continue
        if not source[:,w//2-2:w//2+2].any():
            continue
        if any(abs(s['x']-l-u)<4 and abs(s['y']-t-v)<4 for s in samples):
            continue
        pixels = crop[v:v+h,u:u+w][source>0]
        color=np.median(pixels[np.ptp(pixels,axis=1)>=np.median(np.ptp(pixels,axis=1))],axis=0)
        samples.append(dict(x=l+u,y=t+v,w=w,h=h,rgb=color.astype(int).tolist(),
                            dashed=bool((~source.any(axis=0)).sum()>=3)))
    for i,s in enumerate(samples):
        if any(abs(q['x']-s['x'])<=4 and abs(q['w']-s['w'])<=5 for q in samples[:i]):
            continue
        stack = sorted((q for q in samples if abs(q['x']-s['x'])<=4 and abs(q['w']-s['w'])<=5),
                       key=lambda q:q['y'])
        if len(stack)<3:
            continue
        gaps = np.diff([q['y']+q['h']/2 for q in stack])
        if min(gaps)<.9*max(q['h'] for q in stack) or max(gaps)>1.55*min(gaps):
            continue
        yield stack


def key_label(rgb,sample,spacing,ocr):
    x,y,w,h = (sample[k] for k in ('x','y','w','h'))
    start = x+w+2
    cy = y+h//2
    half = round(.45*spacing)
    pixels=rgb[max(0,cy-half):cy+half,start:start+round(11*spacing)]
    if not pixels.size:
        return ''
    ink = pixels.min(axis=2)<165
    xx = np.flatnonzero(ink.any(axis=0))
    if len(xx)<12 or xx[0]>.85*spacing:
        return ''
    gaps = np.flatnonzero(np.diff(xx)>.68*spacing)
    end = xx[gaps[0]]+3 if len(gaps) else xx[-1]+3
    strip = Image.fromarray(pixels[:,:end])
    text = ocr(strip.resize((strip.width*3,strip.height*3)),7).strip()
    if re.search(r'[|!—]',text):
        return ''
    return text if re.search(r'[A-Za-z0-9]',text) else ''


def mask_color(crop, color, tolerance):
    distance = np.zeros(crop.shape[:2],np.float32)
    for i,c in enumerate(color):
        distance += (crop[:,:,i].astype(np.float32)-c)**2
    return distance<tolerance**2


def glyph_peaks(mask, template, *, threshold=.62, scale=1.):
    """Match local ink and clear space, including apertures in a hollow glyph."""
    h,w = template.shape
    if min(h,w)<4 or template.sum()<8 or template.mean()>.95:
        return []
    pad = max(2,round(.17*h))
    core = np.pad(template.astype('uint8'),pad)
    if scale!=1:
        core = cv2.resize(core,None,fx=scale,fy=scale,interpolation=cv2.INTER_NEAREST)
    h,w = core.shape
    binary = np.pad(mask.astype('uint8'),((h//2,h//2),(w//2,w//2)))
    score = cv2.matchTemplate(binary,core,cv2.TM_CCOEFF_NORMED)
    maxima = cv2.dilate(score,np.ones((max(3,h//2),max(3,w//2)),'uint8'))
    ys,xs = np.nonzero((score>=threshold)&(score==maxima))
    peaks = []
    for y,x in zip(ys,xs):
        patch = binary[y:y+h,x:x+w]
        if (patch & core).sum()<.58*core.sum():
            continue
        peaks.append((float(score[y,x]),int(x)-(.5 if w%2==0 else 0),int(y)-(.5 if h%2==0 else 0)))
    return peaks


def unique_peaks(peaks,spacing):
    kept = []
    for score,x,y in sorted(peaks,reverse=True):
        if all((x-u)**2+(y-v)**2>spacing**2 for u,v in kept):
            kept.append((x,y))
    return sorted(kept)


def partially_covered_symbols(ink, other, template):
    """Find filled markers crossed by a fit, using the surrounding whitespace.

    Separate foreground support, occlusion by another known ink and spill
    outside the glyph. A thin line cannot provide a compact interior.
    """
    h,w = template.shape
    if min(h,w)<10 or not .5<=template.mean()<=.95:
        return []
    core = cv2.resize(template.astype('uint8'),(w-2,h-2),interpolation=cv2.INTER_NEAREST)
    core = np.pad(core,round(min(h,w)/4))
    if any(a>b for a,b in zip(core.shape,ink.shape)) or not core.any():
        return []
    area = float(core.sum())
    support = cv2.matchTemplate(ink,core,cv2.TM_CCORR)/area
    spill = cv2.matchTemplate(ink,1-core,cv2.TM_CCORR)/area
    hidden = cv2.matchTemplate(other,core,cv2.TM_CCORR)/area
    score = support-.45*spill+.6*hidden
    accepted = (support>=.60)&(support+hidden>=.75)&(spill<.5)&(score>=.6)
    peaks = score==cv2.dilate(score,np.ones((h//2,w//2),'uint8'))
    radius = cv2.distanceTransform(ink,cv2.DIST_L2,5)
    found = []
    for y,x in zip(*np.nonzero(peaks & accepted)):
        u,v = int(x)+core.shape[1]//2,int(y)+core.shape[0]//2
        if radius[v-2:v+3,u-2:u+3].max()>=.25*min(h,w):
            found.append((float(score[y,x]),float(x)+(core.shape[1]-1)/2,float(y)+(core.shape[0]-1)/2))
    return found


def symbol_template(rgb,s):
    u,v,w,h = (s[k] for k in ('x','y','w','h'))
    half = min(w//2,round(h*.58))
    x = u+w//2
    return mask_color(rgb[v:v+h,x-half:x+half+w%2],s['rgb'],72)


def style_evidence(mask, points, size):
    """Use observed intervening ink, never a guessed y or an extrapolated vertex."""
    votes = [set() for p in points]
    short_links = []
    patterns = []
    for i,(x,y) in enumerate(points):
        for j in range(i+1,len(points)):
            u,v = points[j]
            length = np.hypot(u-x,v-y)
            if length<1.6*size or u-x<.42*size or length>max(10*size,.24*mask.shape[1]):
                continue
            distance = np.arange(.57*size,length-.57*size)
            if len(distance)<10:
                continue
            dx,dy = (u-x)/length,(v-y)/length
            xx = x+distance*dx
            yy = y+distance*dy
            ink = np.zeros(len(xx),bool)
            for k in (-1,0,1):
                a = np.clip(np.rint(xx+k*dy).astype(int),0,mask.shape[1]-1)
                b = np.clip(np.rint(yy-k*dx).astype(int),0,mask.shape[0]-1)
                ink |= mask[b,a]
            occupied = ink.mean()
            changes = np.flatnonzero(np.diff(ink.astype(int),prepend=0,append=0))
            lengths = np.diff(changes)[::2]
            gaps = np.diff(changes)[1::2]
            if occupied>.94:
                style = 'solid'
            elif (.32<=occupied<=.72 and len(lengths)>=2
                  and max(lengths)<=.62*size and min(gaps)>=.17*size and max(gaps)<=.75*size
                  and max(changes[0],len(ink)-changes[-1])<.72*size
                  and (lengths>=.22*size).sum()>=2
                  and (not len(lengths[1:-1]) or min(lengths[1:-1])>=.22*size)):
                style = 'dashed'
                patterns.append((changes[0],lengths[0],np.median(gaps)))
            elif (len(lengths) in (1,2) and .32<=occupied<=.72 and
                  .22*size<=lengths[0]<=.62*size and changes[0]>=.2*size and
                  (len(lengths)==1 or (2<=lengths[1]<.22*size and changes[-1]==len(ink)))):
                # A single dash or a clipped second dash is weak evidence
                # unless several links reproduce the same printed pattern.
                gap = gaps[0] if len(gaps) else len(ink)-changes[-1]
                short_links.append((i,j,changes[0],lengths[0],gap))
                continue
            else:
                continue
            votes[i].add(style)
            votes[j].add(style)
    if len(patterns)>=2:
        start,stroke,gap = np.median(patterns,axis=0)
        links = [(i,j) for i,j,a,d,g in short_links
                 if abs(a-start)<=2 and abs(d-stroke)<=2 and g<=gap+2
                 and 'solid' not in votes[i] and 'solid' not in votes[j]]
        # Require an unbranched run of at least two compatible links
        # attached to a fully observed dash train, in either direction.
        outgoing = Counter(i for i,j in links)
        incoming = Counter(j for i,j in links)
        successor = {i:j for i,j in links if outgoing[i]==incoming[j]==1}
        for first in successor.keys()-set(successor.values()):
            run = [first]
            while run[-1] in successor:
                run.append(successor[run[-1]])
            if len(run)>=3 and (votes[first] or votes[run[-1]]):
                for k in run:
                    votes[k].add('dashed')
    return votes


def stack_observations(rgb,box,exclude,swatches,ocr,assigned=None):
    l,t,r,b = box
    crop = rgb[t:b+1,l:r+1]
    spacing = float(np.median(np.diff([s['y']+s['h']/2 for s in swatches])))
    groups = []
    used = set()
    for idx,s in enumerate(swatches):
        if idx in used:
            continue
        related = [i for i,c in enumerate(swatches) if np.linalg.norm(np.subtract(c['rgb'],s['rgb']))<28]
        if len(related)>2 or len({swatches[i]['dashed'] for i in related})!=len(related):
            continue
        used.update(related)
        color = s['rgb']
        nearest = min([np.linalg.norm(np.subtract(c['rgb'],color)) for i,c in enumerate(swatches)
                       if i not in related]+[130])
        tolerance = min(75,max(22,.56*nearest))
        mask = mask_color(crop,color,tolerance)
        if len(related)>1 and tolerance<75:
            # Compression can move an edge pixel away from its swatch
            # without making it close to any of the competing inks.
            possible = mask_color(crop,color,75)
            for i,c in enumerate(swatches):
                if i not in related:
                    possible &= ~mask_color(crop,c['rgb'],85)
            mask |= possible
        if mask.sum()<50:
            continue
        for x,y,u,v in exclude:
            mask[max(0,y-t):max(0,v-t),max(0,x-l):max(0,u-l)]=False
        peaks = []
        for i in related:
            template = symbol_template(rgb,swatches[i])
            for scale in ((1.,) if len(related)>1 or s['w']>4*s['h'] else (1.,1.3,1.4,1.5)):
                peaks.extend(glyph_peaks(mask,template,scale=scale,
                                         threshold=.54 if len(related)>1 else .60))
        points = unique_peaks(peaks,s['h']*.64)
        if s['w']>4*s['h']:
            # Filled symbols on thin lines must have a substantial core.
            radius = cv2.distanceTransform(mask.astype('uint8'),cv2.DIST_L2,5)
            points = [(x,y) for x,y in points if
                      radius[int(y):int(y)+2,int(x):int(x)+2].max(initial=0)>=.31*s['h']]
        if len(points)<3 or len(points)>300 or np.ptp([y for x,y in points])+np.ptp([x for x,y in points])<.24*(r-l):
            continue
        votes = style_evidence(mask,points,s['h']) if len(related)>1 else None
        assigned_points = set()
        start = len(groups)
        for i in related:
            style = 'dashed' if swatches[i]['dashed'] else 'solid'
            keep = [(x+l,y+t) for j,(x,y) in enumerate(points)
                    if (votes is None or votes[j]=={style}) and 0<=x<=r-l and 0<=y<=b-t]
            if len(keep)<3 or np.ptp([x for x,y in keep])<.12*(r-l):
                continue
            label = (assigned[i].get('series_label',assigned[i]['id']) if assigned else
                     key_label(rgb,swatches[i],spacing,ocr))
            group = dict(points=keep,rgb=color,identity='legend glyph and matching ink',line_style=style,
                         swatch=[swatches[i]['x'],swatches[i]['y'],swatches[i]['w'],swatches[i]['h']])
            if label:
                group['series_label']=label
            assigned_points.update(keep)
            groups.append(group)
        if votes is not None:
            for group in groups[start:]:
                group['unresolved_centres']=len(points)-len(assigned_points)
                group['identity_ambiguous']=bool(group['unresolved_centres'])
            other = [(l+x,t+y) for x,y in points if (l+x,t+y) not in assigned_points and
                     any(x==u and y==v and score>=.62 for score,u,v in peaks)]
            if len(other)>=3:
                groups.append(dict(points=other,rgb=color,identity_ambiguous=True,
                                   identity='observed symbols with unresolved stroke style'))
    labels = [g.get('series_label') for g in groups]
    for g in groups:
        if labels.count(g.get('series_label'))>1 or not g.get('series_label'):
            g.pop('series_label',None)
            g['identity_ambiguous']=True
    return groups


def connected_symbols(rgb,plot,ocr,curves):
    """Accept one corroborated key for this panel. A neighbouring key may be unrelated."""
    l,t,r,b = plot['box']
    excluded = [*plot.get('exclude',[]),*plot.get('legend_exclude',[])]
    # Trace masks include a generous margin for inset titles. For coloured
    # glyphs matched to an external key, keep the frame and actual annotation
    # masks but allow main-panel symbols next to the monochrome tick labels.
    for padded,(x,y,u,v) in plot.get('inset_masks',[]):
        if padded in excluded and not plot.get('curves') and not plot.get('secondary_y_axis'):
            excluded.remove(padded)
            excluded.append([x-4,y-4,u+5,v+5])
    if plot.get('x_axis') and plot.get('axis_assignment'):
        searches = plot.get('framed_legends',[])
    else:
        searches = [(l,max(0,t-(b-t)),r,t),(l,b,r,min(len(rgb),b+b-t))]
    choices = []
    for bounds in searches:
        for stack in swatch_stacks(rgb,bounds):
            if not 3<=len(stack)<=16:
                continue
            assigned = None
            if plot.get('curves'):
                assigned = []
                for s in stack:
                    ranking = sorted((np.linalg.norm(np.subtract(c['rgb'],s['rgb'])),k)
                                     for k,c in enumerate(curves))
                    if ranking[0][0]>=32 or (len(ranking)>1 and ranking[1][0]<ranking[0][0]+8):
                        break
                    assigned.append(curves[ranking[0][1]])
                if len(assigned)!=len(stack) or len(set(c['id'] for c in assigned))!=len(curves):
                    continue
                if len(assigned)!=len(curves):
                    assigned = None  # Multiple styles of the same ink need the full key.
            present = np.asarray([q['rgb'] for q in stack])
            if np.ptp(present,axis=0).max()<55:
                continue
            groups = stack_observations(rgb,plot['box'],excluded,stack,ocr,assigned)
            if len(groups)<max(3,.5*len(stack)):
                continue
            if not assigned and sum('series_label' in g for g in groups)<3:
                continue
            if assigned and len(groups)!=len(assigned):
                continue
            choices.append(groups)
    return choices[0] if len(choices)==1 else []


def grid_keys(crop):
    """A boxed multi-column legend can encode tiny symbols with full-height labels."""
    height,width = crop.shape[:2]
    gray = cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY)
    contours,_ = cv2.findContours((gray<200).astype('uint8'),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x,y,w,h = cv2.boundingRect(contour)
        if not (.42*width<w<.96*width and 40<h<.4*height and cv2.contourArea(contour)>.92*w*h):
            continue
        key = crop[y+2:y+h-2,x+2:x+w-2]
        stats = cv2.connectedComponentsWithStats((key.min(axis=2)<200).astype('uint8'))[2][1:]
        marks = [(x+2+u,y+2+v,a,b) for u,v,a,b,n in stats.tolist()
                 if 6<=min(a,b)<=max(a,b)<=min(.2*h,26) and .74<a/b<1.35 and n>=.25*a*b]
        marks.sort()
        if len(marks)<4 or len(marks)>20 or len(marks)%2:
            continue
        marks = [m for i in range(0,len(marks),2) for m in sorted(marks[i:i+2],key=lambda q:q[1])]
        if any(abs(p[0]-q[0])>3 or q[1]-p[1]<.24*h for p,q in zip(marks[::2],marks[1::2])):
            continue
        if any(np.ptp([v for u,v,a,b in marks[i::2]])>4 for i in (0,1)):
            continue
        spacing = np.diff([u for u,v,a,b in marks[::2]])
        if min(spacing)<.8*h or max(spacing)>1.3*min(spacing):
            continue
        return (x,y,x+w,y+h),marks
    return None,[]


def swatch_ink(crop, rgb):
    """Project the ink against paper white, suppressing neutral bars for coloured keys."""
    ink = 255-crop.astype(np.float32)
    if np.ptp(rgb)<22:
        return (ink.min(axis=2)/255)*(np.ptp(ink,axis=2)<38)
    target = 255-np.asarray(rgb,np.float32)
    target -= target.mean()
    target /= np.linalg.norm(target)
    signal = (ink @ target).clip(0)
    chroma = np.ptp(ink,axis=2)
    return np.minimum(signal/100,1)*(chroma>24)*(signal>.55*chroma)


def grid_observations(crop,box,ocr,exclude=()):
    key,marks = grid_keys(crop)
    if not marks:
        return []
    l,t,r,b = box
    left,top,right,bottom = key
    groups = []
    for i,(x,y,w,h) in enumerate(marks):
        yy = round(y+h/2)
        end = marks[i+2][0] if i+2<len(marks) else right
        half = round((bottom-top)*.18)
        label = crop[yy-half:yy+half,x+w+4:end-4]
        if label.size==0 or (label.min(axis=2)<150).mean()<.045:
            return []
        pixels = crop[y:y+h,x:x+w]
        rgb = np.median(pixels[pixels.min(axis=2)<200],axis=0).astype(int).tolist()
        if any(np.linalg.norm(np.subtract(rgb,g['rgb']))<40 for g in groups):
            return []
        mask = swatch_ink(crop,rgb)
        temp = mask[y-1:y+h+1,x-1:x+w+1].copy()
        mask[max(0,top-2):bottom+2,max(0,left-2):right+2]=0
        for u,v,a,z in exclude:
            mask[max(0,v-t):max(0,z-t),max(0,u-l):max(0,a-l)]=0
        mask[:3]=mask[-3:]=0
        mask[:,:3]=mask[:,-3:]=0
        if temp.std()<.05:
            return []
        score = cv2.matchTemplate(mask,temp,cv2.TM_CCOEFF_NORMED)
        strength = cv2.matchTemplate(mask,temp,cv2.TM_CCORR)
        peaks = score==cv2.dilate(score,np.ones((h,w),'uint8'))
        vs,us = np.nonzero(peaks & (score>.42) & (strength>.48*(temp**2).sum()))
        points = unique_peaks([(float(score[v,u]),u.item()+(w+1)/2,v.item()+(h+1)/2)
                               for v,u in zip(vs,us)],.68*w)
        if len(points)<4 or len(points)>300:
            return []
        text = ocr(Image.fromarray(label).resize((3*label.shape[1],3*label.shape[0])),7).strip()
        groups.append(dict(rgb=rgb,series_label=text,points=points,
                           identity='multi-column legend symbol with repeated column support'))
    if len({g['series_label'] for g in groups if g['series_label']})!=len(groups):
        return []
    # The grid is inferred from independent glyphs. Missing observations
    # are never filled from the spacing, bar ends, or other series.
    result = []
    for g in groups:
        keep=[]
        for x,y in g['points']:
            if sum(abs(x-u)<3 for u,v in g['points'])!=1:
                continue
            if sum(any(abs(x-u)<=2 for u,v in other['points']) for other in groups)<3:
                continue
            keep.append((l+x,t+y))
        if len(keep)<4 or np.ptp([x for x,y in keep])<.35*(r-l):
            return []
        result.append(dict(g,points=keep))
    return result


def dashed_key_boxes(crop):
    """Find evenly stacked coloured symbols flanked by dashes and followed by text."""
    ink = (crop.min(axis=2)<165).astype('uint8')
    _,ids,stats,centres = cv2.connectedComponentsWithStats(ink)
    possible = []
    for i,(x,y,w,h,area) in enumerate(stats[1:].tolist(),1):
        if not (8<=h<=32 and .66<w/h<1.5 and area>.32*w*h and x>h):
            continue
        u,v = centres[i]
        strip = ink[round(v)-2:round(v)+3]
        if not strip[:,max(0,x-h):x-1].any() or not strip[:,x+w+1:x+w+h].any():
            continue
        # Require a separate text run in the same colour.
        rgb = np.median(crop[y:y+h,x:x+w][ids[y:y+h,x:x+w]==i],axis=0)
        a,b = max(0,round(v-h*.8)),round(v+h*.8)
        start = x+w+round(.8*h)
        label = mask_color(crop[a:b,start:start+9*h],rgb,80)
        xx = np.flatnonzero(label.any(axis=0))
        if label.sum()<.25*h*h or len(xx)<1.15*h or xx[0]>.8*h:
            continue
        gaps = np.flatnonzero(np.diff(xx)>.7*h)
        end = xx[gaps[0]] if len(gaps) else xx[-1]
        if end<1.5*h:
            continue
        possible.append((u,v,h,rgb,[max(0,x-h-3),a,int(start+end+4),b]))
    for u,v,h,_,_ in possible:
        rows = sorted((q for q in possible if abs(q[0]-u)<.3*h and .65*h<=q[2]<=1.45*h),
                      key=lambda q:q[1])
        if not 3<=len(rows)<=12:
            continue
        gaps = np.diff([q[1] for q in rows])
        if (min(gaps)>1.3*h and max(gaps)<3.1*h and max(gaps)<1.35*min(gaps)
                and sum(np.ptp(q[3])>55 for q in rows)>=2):
            return [q[-1] for q in rows]
    return []
