"""Frame and legend evidence for automatic axis assignment. No profile inputs."""
import re

import cv2
import numpy as np


def page_context(text, following_page):
    """A continued caption may come last in the PDF's internal reading order."""
    if following_page is not None and re.search(r'caption on (?:the )?next page',text,re.I):
        for block in following_page.get_text('blocks',sort=True):
            caption = ' '.join(block[4].split())
            if re.match(r'fig(?:ure)?\.?\s*\d+',caption,re.I):
                return text+' '+caption
    return text


def open_frames(gray):
    """Find a bottom rule with outward ticks and a long left spine, even without a top."""
    height,width = gray.shape
    dark = (gray<180).astype('uint8')

    def rules(mask):
        length = max(105,mask.shape[1]//5)
        opened = cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((1,length),'uint8'))
        contours,_ = cv2.findContours(opened,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            start,y,w,h = cv2.boundingRect(contour)
            if h<=6:
                yield start,start+w-1,y+h//2

    vertical = list(rules(dark.T))
    for x0,x1,b in rules(dark):
        if b+10>=height or x1-x0<width*.25:
            continue
        # Outward ticks beneath the baseline reject most table rules and gridlines.
        ticks = dark[b+3:b+6,x0:x1].all(axis=0)
        starts = np.flatnonzero(np.diff(ticks.astype(int),prepend=0)==1)
        if len(starts)<4 or np.ptp(starts)<.5*(x1-x0):
            continue
        for t,end,l in vertical:
            if abs(l-x0)>16 or abs(b-end)>16 or b-t<max(95,height*.25) or l<20:
                continue
            right = [x for y,v,x in vertical if abs(x1-x)<=16 and abs(y-t)<10 and abs(v-b)<=16]
            r = right[0] if right else x1
            if r<width and dark[max(0,t-3):t+4,l:r].mean(axis=1).max()<.4:
                yield [l,t,r,b]


def capacity_soh_evidence(text, definition=''):
    """Require an explicit capacity definition, with corroboration on the figure page."""
    text = ' '.join(text.lower().split())
    if re.search(r'\bsoh\b.{0,35}(?:based on|defined by|determined (?:by|according to)) (?:the )?(?:internal )?resistance',text):
        return ''
    if re.search(r'capacity (?:fade|retention|loss)\s*\(?(?:expressed|reported|defined) as soh\b|'
                 r'\bsoh\b.{0,28}(?:determined according to|defined by|based on|in terms of) (?:the )?(?:discharge )?capacity\b',text):
        return 'explicit capacity definition of SOH'
    if definition and re.search(r'\bcapacity retention\b|\bmeasured capacity\b',text):
        return 'document capacity definition and local capacity description'
    return ''


def calendar_cycle_axes(text):
    """Only use a declared lower/calendar and upper/cyclic convention."""
    text = ' '.join(text.lower().split())
    return (bool(re.search(r'(?:lower|bottom) (?:abscissa|axis)[^.]{0,65}calend(?:ar|ric)',text)) and
            bool(re.search(r'(?:upper|top) (?:abscissa|axis)[^.]{0,65}cyclic',text)))


def axis_palettes(im, legends, ocr):
    """Match two disjoint framed keys to storage (SOC) and cycling (DOD + C-rate)."""
    palettes = {}
    for x,y,r,b in legends:
        lines = ocr(im.crop((x,y,r,b)),6).strip().splitlines()
        if len(lines)<2:
            continue
        if all(re.search(r'\bSOC\b',s,re.I) and re.search(r'\d\s*°?\s*C\b',s) for s in lines):
            axis = 'bottom'
        elif all(re.search(r'\bDOD\b',s,re.I) and re.search(r'\dC\s*/',s,re.I) for s in lines):
            axis = 'top'
        else:
            continue
        if axis in palettes:
            return {}
        # Each row must begin with an actual colour sample.
        samples = np.array(im.crop((x,y,x+(r-x)//5,b)).convert('RGB'))
        curves = []
        for i,(row,label) in enumerate(zip(np.array_split(samples,len(lines)),lines),1):
            pixels = row[np.ptp(row,axis=2)>80]
            if len(pixels)<15:
                return {}
            color = np.median(pixels,axis=0).astype(int).tolist()
            curves.append(dict(id=f'{axis}_{i}',rgb=color,series_label=re.sub(r'^.*?(?=\d+%)','',label),
                               identity='OCR legend colour and horizontal axis'))
        palettes[axis] = curves
    colors = [np.array(c['rgb']) for curves in palettes.values() for c in curves]
    if any(np.linalg.norm(color-other)<48 for i,color in enumerate(colors) for other in colors[:i]):
        return {}
    return palettes if len(palettes)==2 else {}


def soh_key(im,box,words,secondary):
    """Find actual marker templates, excluding the key from the measurement area."""
    l,t,r,b = box
    rgb = np.asarray(im.crop(box).convert('RGB'))
    ink = ((rgb.min(axis=2)<125)&((np.ptp(rgb,axis=2)>35)|(rgb.max(axis=2)<65))).astype('uint8')
    symbols = cv2.morphologyEx(ink,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
    _,ids,stats,centres = cv2.connectedComponentsWithStats(symbols)
    marks = []
    for i,((x,y,w,h,area),(cx,cy)) in enumerate(zip(stats,centres)):
        if i and 7<=min(w,h) and max(w,h)<=32 and .72<w/h<1.38 and area>.45*w*h:
            color = np.median(rgb[ids==i],axis=0).astype(int).tolist()
            marks.append((round(cx),round(cy),round(.7*max(w,h)),color))

    def template(name,mark):
        x,y,radius,color = mark
        return dict(id=name,rgb=color,marker_template=[l+x,t+y,radius])

    if secondary:
        # A coloured point against a literal SOH legend label is independent
        # evidence of axis identity. Never export all colours on that scale.
        matches = []
        for i,word in enumerate(words['text']):
            if not re.search(r'\bSOH\b',word,re.I) or float(words['conf'][i])<45:
                continue
            x,y,w,h = (words[k][i] for k in ('left','top','width','height'))
            for mark in marks:
                u,v,radius,color = mark
                if (x-3*h<u<x+w/2 and abs(v-y-h/2)<.5*h and np.ptp(color)>55
                        and max(color)>65 and radius<u<r-l-radius and radius<v<b-t-radius):
                    matches.append((template('SOH',mark),
                                    [l+u-2*radius,t+v-2*radius,l+x+w,t+v+2*radius]))
        if len(matches)==1:
            curve,mask = matches[0]
            return [curve],[mask]
        return [],[]

    # For a single scale require a boxed stack of distinct coloured symbols.
    gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    contours,_ = cv2.findContours((gray<175).astype('uint8'),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x,y,w,h = cv2.boundingRect(contour)
        if not (45<w<.55*(r-l) and 40<h<.94*(b-t) and cv2.contourArea(contour)>.88*w*h):
            continue
        rows = sorted((m for m in marks if x<m[0]<x+.36*w and y<m[1]<y+h),key=lambda m:m[1])
        if len(rows)<3 or np.ptp([m[0] for m in rows])>6:
            continue
        gaps = np.diff([m[1] for m in rows])
        if min(gaps)<10 or max(gaps)>1.5*min(gaps):
            continue
        if any(np.linalg.norm(np.array(m[3])-other[3])<45 for i,m in enumerate(rows) for other in rows[:i]):
            continue
        return ([template(f'legend_{i}',m) for i,m in enumerate(rows,1)],
                [[l+x-3,t+y-3,l+x+w+3,t+y+h+3]])
    return [],[]


def supported_symbols(rgb,template,points):
    """A dash or a different-coloured overlapping symbol can correlate with the template."""
    radius=template['marker_template'][2]
    half=max(2,round(.45*radius))
    color=np.array(template['rgb'])
    confirmed=[]
    for x,y in points:
        core=rgb[max(0,y-half):y+half+1,max(0,x-half):x+half+1]
        if core.size and (np.linalg.norm(core-color,axis=2)<50).mean()>=.5:
            confirmed.append((x,y))
    return [(x,y) for x,y in confirmed if sum(abs(x-u)<radius for u,_ in confirmed)==1]
