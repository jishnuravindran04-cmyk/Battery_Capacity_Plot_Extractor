"""Locate repeated symbols on the original figure, without fitting trajectories."""
from collections import defaultdict
import re

import cv2
import numpy as np
import pymupdf
from PIL import Image


def _ink(path):
    fill = path.get('fill')
    rgb = path.get('color') if fill is None or min(fill)>.96 else fill
    if rgb and len(rgb)==3:
        return tuple(round(255*x) for x in rgb)
    return None


def _glyph(path, rect):
    """Accept only separate compact, closed paths. A polyline bend is never a glyph."""
    if not 3<=min(rect.width,rect.height)<=max(rect.width,rect.height)<=38:
        return
    if not .65<rect.width/rect.height<1.55:
        return
    parts = path['items']
    kind = ''.join(p[0] for p in parts)
    fill = path.get('fill')
    prefix = 'filled ' if fill and min(fill)<.96 else 'open '
    if kind=='cccc' and abs(parts[0][1]-parts[-1][-1])<.1:
        return prefix+'circle'
    if kind=='re' and path.get('color'):
        return prefix+'square'
    if kind=='qu':
        # MuPDF can fold four consecutive edges into one quadrilateral.
        # Require its vertices at the four edge midpoints of the bounds.
        box = path['rect']
        x,y = (box.x0+box.x1)/2,(box.y0+box.y1)/2
        tips = [(box.x0,y),(box.x1,y),(x,box.y0),(x,box.y1)]
        if all(any(abs(p-pymupdf.Point(tip))<.1 for p in parts[0][1]) for tip in tips):
            return prefix+'diamond'
    if kind in ('ll','lll','llll') and (path.get('closePath') or abs(parts[0][1]-parts[-1][-1])<.1):
        pts = [p[1] for p in parts]
        if abs(parts[0][1]-parts[-1][-1])>=.1:
            pts.append(parts[-1][-1])
        if len(pts)==4:
            return prefix+('diamond' if all(abs(a.x-b.x)>.2 and abs(a.y-b.y)>.2
                           for a,b in zip(pts,pts[1:]+pts[:1])) else 'square')
        if len(pts)==3:
            return prefix+('triangle up' if sum(p.y<path['rect'].y0+path['rect'].height/2 for p in pts)==1
                           else 'triangle down')


def _visible(im, color, x, y, size, shape):
    radius = max(2,round(size/2))
    u,v = round(x),round(y)
    patch = np.asarray(im.crop((u-radius-1,v-radius-1,u+radius+2,v+radius+2)))
    close = np.linalg.norm(patch.astype(float)-color,axis=2)<45
    if shape=='open circle':
        yy,xx = np.nonzero(close)
        yy,xx = yy-radius-1, xx-radius-1
        rim = abs(np.hypot(xx,yy)-size/2)<1.6
        # A line running through a hidden centre supplies only two sectors.
        return len(set(np.floor(np.arctan2(yy[rim],xx[rim])*4/np.pi)))>=5
    return close.sum()>=max(3,size)


def vector_observations(page, im, box, read_text):
    """Require both a marker primitive and an independent connector of matching ink."""
    transform = page.rotation_matrix*pymupdf.Matrix(3,3)
    l,t,r,b = box
    bars, keys, symbols, lines = defaultdict(set), [], defaultdict(set), defaultdict(list)
    for path in page.get_drawings():
        color = _ink(path)
        if color is None:
            continue
        rect = path['rect']*transform
        cx,cy = (rect.x0+rect.x1)/2,(rect.y0+rect.y1)/2
        if rect.x1<l-8 or rect.x0>r+8:
            continue
        items = path['items']
        if (len(items)>=3 and all(i[0]=='l' for i in items)
                and rect.width>.2*(r-l) and t-2<=rect.y0<=rect.y1<=b+2):
            if all(abs(a[-1]-z[1])<.1 for a,z in zip(items,items[1:])):
                vertices = [pt*transform for pt in [items[0][1],*(i[-1] for i in items)]]
                if all(a.x<=z.x+.1 for a,z in zip(vertices,vertices[1:])):
                    lines[color].append(vertices)
        shape = _glyph(path,rect)
        size = round(max(rect.width,rect.height))
        if shape:
            symbols[color,shape,size].add((cx,cy))
        elif len(items)==1 and items[0][0]=='l':
            if min(rect.width,rect.height)<.1 and 2<=size<=18:
                bars[color,round(cx,1),round(cy,1),size].add('h' if rect.width>rect.height else 'v')
            if rect.height<.1 and 12<=rect.width<=.15*(r-l):
                keys.append((color,cx,cy,rect))
    for (color,x,y,size),directions in bars.items():
        if len(directions)==2:
            symbols[color,'plus',size].add((x,y))
    result = []
    for (color,shape,size),centres in symbols.items():
        if len(centres)<3 or len(lines[color])!=1:
            continue
        matches = []
        for point in lines[color][0]:
            nearby = [(x,y) for x,y in centres if np.hypot(point.x-x,point.y-y)<1]
            if len(nearby)!=1:
                continue
            # PDF paths are in edge coordinates. Pixel centres are half a pixel in.
            x,y = (round(z-.5,3) for z in nearby[0])
            if l<=x<=r and t<=y<=b and _visible(im,color,x,y,size,shape):
                matches.append((x,y))
        matches = sorted(set(matches))
        if len(matches)<3 or np.ptp([x for x,y in matches])<.25*(r-l):
            continue
        samples = [rect for col,x,y,rect in keys if col==color and
                   any(abs(u-x)<1 and abs(v-y)<1 for u,v in centres)]
        result.append(dict(rgb=list(color),marker_shape=shape,points=matches,
                           key=samples[0] if len(samples)==1 else None))
    if not result or len({tuple(g['rgb']) for g in result})!=len(result):
        return []
    # A shared horizontal key below a stack of plots must reproduce every
    # marker and colour. Do not borrow a lone swatch from another panel.
    if len(result)>1 and all(g['key'] is not None for g in result):
        order = sorted(result,key=lambda g:g['key'].x0)
        positions = [g['key'].x0 for g in order]
        gaps = np.diff(positions)
        if (np.ptp([g['key'].y0 for g in order])<4 and min(gaps)>40
                and max(gaps)<1.2*min(gaps) and .65*(r-l)<sum(gaps)+min(gaps)<1.25*(r-l)):
            labels = []
            for g in order:
                rect = g['key']
                h = min(22,max(8,round(.3*rect.width)))
                crop = im.crop((round(rect.x1)+1,round(rect.y0)-h,
                                round(rect.x0+min(gaps)-.26*rect.width),round(rect.y0)+h))
                labels.append(read_text(crop.resize((3*crop.width,3*crop.height)),7).strip())
            if len(set(labels))==len(labels) and all(re.search('[A-Za-z]',s) for s in labels):
                for g,label in zip(order,labels):
                    g['series_label']=label
    for g in result:
        key = g.pop('key')
        if key and l<key.x0<r and t<key.y0<b:
            words = [(pymupdf.Rect(word[:4])*transform,word[4]) for word in page.get_text('words')]
            label = [s for rect,s in words if 0<=rect.x0-key.x1<10 and rect.y0<=key.y0<=rect.y1]
            if len(label)==1:
                g['series_label']=label[0]
        g['identity']='repeated vector symbols on a matching connector'
    return result


def _key_glyphs(page, box):
    """Independent filled paths and crossed diagonals in render coordinates."""
    transform = page.rotation_matrix*pymupdf.Matrix(3,3)
    l,t,r,b = box
    diagonals = defaultdict(set)
    glyphs = set()
    for path in page.get_drawings():
        color = _ink(path)
        rect = path['rect']*transform
        if (not color or not 5<=rect.width<=32 or
                not .85*rect.width<=rect.height<=1.15*rect.width):
            continue
        x,y = (rect.x0+rect.x1-1)/2,(rect.y0+rect.y1-1)/2
        if not (l<=x<=r and t<=y<=b):
            continue
        key = color,round(x,1),round(y,1),round(rect.width,1)
        items = path['items']
        if len(items)==1 and items[0][0]=='l':
            _,a,z = items[0]
            diagonals[key].add((z.x-a.x)*(z.y-a.y)>0)
        elif path.get('fill') and min(path['fill'])<.96:
            if len(items)==1 and items[0][0]=='re':
                glyphs.add((*key,'filled square'))
            elif _glyph(path,rect)=='filled circle':
                glyphs.add((*key,'filled circle'))
    glyphs.update((*key,'cross') for key,slopes in diagonals.items() if len(slopes)==2)
    return sorted(glyphs)


def _printed(rgb, glyph):
    """Require distributed, visible ink. A fitted stroke alone is insufficient."""
    color,x,y,size,shape = glyph
    radius = round(.5*size)
    i,j = round(x),round(y)
    patch = rgb[max(0,j-radius):j+radius+1,max(0,i-radius):i+radius+1]
    if patch.shape[:2]!=(2*radius+1,)*2:
        return False
    ink = np.linalg.norm(patch.astype(float)-color,axis=2)<45
    yy,xx = np.mgrid[-radius:radius+1,-radius:radius+1]
    if shape=='cross':
        arms = (abs(abs(xx)-abs(yy))<=1)&(abs(xx)>=radius*.5)
        sectors = [arms&(a*xx>0)&(b*yy>0) for a in (-1,1) for b in (-1,1)]
        return sum(ink[sector].mean()>=.4 for sector in sectors)>=3
    core = xx**2+yy**2<=(size*.45)**2 if shape=='filled circle' else np.maximum(abs(xx),abs(yy))<=.45*size
    return ink[core].mean()>=.55


def legend_vectors(page, rgb, plot, series):
    """Confirm independent measurements against their actual legend paths.

    Same-colour fitted curves need not pass through these glyphs. Require
    a unique matching key and repeated agreement with raster observations.
    """
    glyphs = _key_glyphs(page,plot['box'])
    masks = [*plot.get('exclude',[]),*plot.get('legend_exclude',[])]
    def excluded(x,y):
        return any(l<=x<=r and t<=y<=b for l,t,r,b in masks)
    result = {}
    for name,_,color,points,style in series:
        if style=='reviewed marker':
            curve = next(c for c in plot['curves'] if c['id']==name)
            if 'search_guide' in curve or 'measurement_grid' in plot:
                continue
            u,v,_ = curve['marker_template']
            boxes = [(u-2,v-2,u+2,v+2)]
        else:
            boxes = plot.get('legend_exclude',[])
        def in_key(x,y):
            return any(l<=x<=r and t<=y<=b for l,t,r,b in boxes)
        keys = [g for g in glyphs if in_key(g[1],g[2]) and np.linalg.norm(np.subtract(g[0],color))<25
                and (style!='cross marker' or g[-1]=='cross') and _printed(rgb,g)]
        if len(keys)!=1:
            continue
        ink,_,_,size,shape = keys[0]
        matches = [(x,y) for col,x,y,s,kind in glyphs if col==ink and kind==shape
                   and abs(s-size)<=.2*size and not excluded(x,y) and not in_key(x,y)
                   and _printed(rgb,(col,x,y,s,kind))]
        if len(matches)<3 or np.ptp([x for x,y in matches])<.25*(plot['box'][2]-plot['box'][0]):
            continue
        shared = sum(any(np.hypot(x-u,y-v)<.45*size for u,v in points) for x,y in matches)
        if shared>=max(3,.5*len(points),.5*len(matches)):
            result[name] = (matches,shape)
    return result
