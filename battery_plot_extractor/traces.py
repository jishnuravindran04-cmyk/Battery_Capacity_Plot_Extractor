"""Pixel evidence for curve identity. All masks use local plot coordinates."""
import cv2
import numpy as np
from scipy.spatial import cKDTree


def flat_inks(crop, include, curves):
    """Separate recurring, spatially independent ink colours in line art.

    A pale antialiasing fringe follows a darker stroke. A second trace has
    sustained support away from the darker pixels. Do not quantize photos.
    """
    h, w = include.shape
    chroma = np.ptp(crop, axis=2)
    level = crop.max(axis=2)
    possible = include & (((chroma >= 16) & (level > 65)) |
                          ((chroma < 10) & (level >= 130) & (level <= 205)))
    pixels = crop[possible]
    if len(pixels) < 25 or len(pixels) > .18*w*h:
        return curves
    colors, count = np.unique(pixels, axis=0, return_counts=True)
    peaks = []
    for i in np.argsort(-count)[:16]:
        if count[i] < max(25, .18*w):
            break
        color = colors[i]
        ink = np.all(crop == color, axis=2) & possible
        if ink.any(axis=0).sum() < .14*w:
            continue
        darker = (crop.min(axis=2).astype(int) < int(color.min())-28) & include
        near = cv2.dilate(darker.astype('uint8'), np.ones((5, 5), 'uint8'))
        if (ink & (near == 0)).sum() < .4*ink.sum():
            continue
        if np.ptp(color) < 10:
            # Reject neutral rulers and their antialiasing.
            if ink.sum(axis=1).max() > .55*w or ink.sum(axis=0).max() > .55*h:
                continue
        if all(np.linalg.norm(color.astype(int)-c) > 55 for c in peaks):
            peaks.append(color.tolist())

    result = list(curves)
    for color in peaks:
        hsv = cv2.cvtColor(np.uint8([[color]]), cv2.COLOR_RGB2HSV)[0, 0]
        neutral = np.ptp(color) < 10
        if not neutral:
            close = []
            for i, curve in enumerate(result):
                hue = cv2.cvtColor(np.uint8([[curve['rgb']]]), cv2.COLOR_RGB2HSV)[0, 0, 0]
                diff = abs(int(hue)-int(hsv[0]))
                if min(diff, 180-diff) <= 10:
                    close.append(i)
            if any(np.linalg.norm(np.array(color)-result[i]['rgb']) < 52 for i in close):
                continue
            if close and not any(result[i].get('flat_ink') for i in close):
                # Replace an unsupported median between two distinct peaks.
                i = close[0]
                sample = np.array(result[i]['rgb'])
                if np.all(crop == sample, axis=2).sum() < .1*w:
                    result[i] = dict(result[i], rgb=color, flat_ink=True)
                    continue
        name = 'grey' if neutral else 'ink'
        result.append(dict(id=f'{name}_{len(result)+1}', rgb=color,
                           identity='repeated stroke colour', flat_ink=True))
    return result


def arrow_component(xs, ys):
    """A thin straight shaft terminating in a wider tapered head, in any direction."""
    coords = np.column_stack((xs, ys)).astype(float)
    _, axes = cv2.PCACompute(coords, mean=None)
    along, across = ((coords-coords.mean(axis=0)) @ axes.T).T
    length = np.ptp(along)
    if length < 25 or np.ptp(across) > .36*length:
        return False
    position = (along-along.min())/length
    shaft = across[(position > .32) & (position < .68)]
    if len(shaft) < .28*length:
        return False
    width = np.ptp(shaft)+1
    if width > .13*length:
        return False
    for p in (position, 1-position):
        end = p < .32
        peak = np.abs(across-np.median(shaft))
        if peak[p > .32].max() > width*.85:
            continue
        head = end & (peak > .65*width)
        if head.sum() < 3 or np.ptp(across[end])+1 < 1.75*width:
            continue
        base = p[head].max()
        if .035 < base < .31 and np.ptp(across[p < base*.28]) < .8*np.ptp(across[end]):
            return True
    return False


def filter_arrows(mask):
    h, w = mask.shape
    _, ids, stats, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'))
    keep = np.ones(len(stats), bool)
    keep[0] = False
    for i, (x, y, dx, dy, area) in enumerate(stats[1:], 1):
        if area < 28 or not 18 <= max(dx, dy) <= .48*max(w, h):
            continue
        ys, xs = np.where(ids[y:y+dy, x:x+dx] == i)
        if arrow_component(xs, ys):
            keep[i] = False
    return keep[ids]


def separate_strokes(curve, mask):
    """Split only when short components form a repeated dash train next to a long stroke."""
    h, w = mask.shape
    _, ids, stats, centres = cv2.connectedComponentsWithStats(mask.astype('uint8'))
    sizes = stats[:, 2:4]
    spans = np.linalg.norm(sizes, axis=1)
    long = spans >= max(45, .15*w)
    long[0] = False
    short = np.flatnonzero((spans >= 4) & (spans <= min(.12*w, 32)) &
                           (stats[:, 4] >= 4) & ~long)
    if not long.any() or not 5 <= len(short) <= 400 or 0 in short:
        return [(curve, mask)]
    # Find local triples with a consistent direction, period and duty cycle.
    xy = centres[short]
    tree = cKDTree(xy)
    accepted = set()
    for j, pt in enumerate(xy):
        neighbors = tree.query_ball_point(pt, min(.14*w, 40))
        for k in neighbors:
            if k == j:
                continue
            delta = pt-xy[k]
            period = np.linalg.norm(delta)
            if period < 5 or not .18 < spans[short[j]]/period < 1:
                continue
            err, m = tree.query(pt+delta)
            if err > .32*period or not .25 < spans[short[m]]/period < 1.2:
                continue
            if max(spans[short[[j, k, m]]]) > 2*min(spans[short[[j, k, m]]]):
                continue
            accepted.update([j, k, m])
    if len(accepted) < 5 or np.ptp(xy[list(accepted), 0]) < .13*w:
        return [(curve, mask)]
    # Repeated triples alone occur by chance in a crowd of nearby
    # fragments. Verify actual nearest-neighbour period and duty cycle.
    selected = np.array(sorted(accepted))
    periods = tree.query(xy[selected], k=2)[0][:,1]
    duty = spans[short[selected]]/periods
    if (np.median(duty) > .82 or
            np.mean(abs(periods-np.median(periods)) <= .2*np.median(periods)) < .7):
        return [(curve, mask)]
    dashed = np.zeros(len(stats), bool)
    dashed[short[list(accepted)]] = True
    if (sizes[dashed].max(axis=1) >= 1.5*sizes[dashed].min(axis=1)).mean() < .5:
        return [(curve, mask)]  # compact symbols alone are not dashes
    # Include intervening marker components only near the observed dash train.
    distances, _ = cKDTree(centres[dashed]).query(xy)
    dashed[short[distances < 2.8*np.median(spans[dashed])]] = True
    # The same dash pattern can be interrupted by a marker or a crossing.
    # Require comparable dimensions and nearby evidence, also on steep legs.
    length = np.median(spans[dashed])
    fragments = np.flatnonzero((spans > .45*length) & (spans < 3.4*length)
                               & (stats[:, 4] >= 4) & ~long)
    for _ in range(3):
        distances, _ = cKDTree(centres[dashed]).query(centres[fragments])
        dashed[fragments[distances < 3.8*length]] = True
    other = mask & ~(dashed | long)[ids]
    result = []
    for style, pixels in [('solid', long[ids]), ('dashed', dashed[ids])]:
        result.append((dict(curve, id=curve['id']+'_'+style, line_style=style,
                            series_hint=curve['id'], identity='stroke continuity and dash spacing'),
                       pixels))
    if other.any():
        result.append((dict(curve, identity_ambiguous=True), other))
    return result


def swatch_rows(im, box, tokens):
    """Pair aligned OCR labels with compact symbols or short samples just to their left."""
    l, t, r, b = box
    crop = np.asarray(im.crop(box).convert('RGB'))
    ink = (crop.min(axis=2) < 192).astype('uint8')
    _, ids, stats, _ = cv2.connectedComponentsWithStats(ink)
    words = []
    for i, word in enumerate(tokens['text']):
        if float(tokens['conf'][i]) < 20 or not any(c.isalnum() for c in word):
            continue
        x, y, w, h = (tokens[k][i] for k in ('left','top','width','height'))
        if 6 <= h <= .16*(b-t):
            words.append((x, y+h/2, w, h, word if float(tokens['conf'][i])>=50 else ''))
    rows = []
    for x, cy, _, size, _ in sorted(words):
        samples = []
        for i, (u, v, w, h, area) in enumerate(stats[1:], 1):
            if not (0 < x-u-w < 2.5*size and abs(v+h/2-cy) < .34*size):
                continue
            if not (.35*size <= w <= 4*size and h <= size and area >= 8):
                continue
            line = w >= 3*h and w >= size
            if not line and not (.65 < w/h < 1.55 and area >= .40*w*h):
                continue
            color = np.median(crop[v:v+h,u:u+w][ids[v:v+h,u:u+w] == i], axis=0).astype(int)
            samples.append((u+w/2, u, color.tolist(), 'line' if line else 'marker'))
        if not samples:
            continue
        cx, left, color, kind = max(samples, key=lambda sample: sample[0])
        label = sorted(word for word in words if word[0] >= x and abs(word[1]-cy) < .5*size)
        right = x
        parts = []
        for u, _, width, _, word in label:
            if u-right > size:
                break
            parts.append(word)
            right = u+width
        rows.append((cx, cy, x, size, left, right, color, kind, ' '.join(parts)))

    groups = []
    for cx, cy, x, size, *_ in rows:
        group = [row for row in rows if abs(row[0]-cx) <= .38*size and
                 abs(row[2]-x) <= .55*size and abs(row[1]-cy) <= 12*size]
        group.sort(key=lambda row: row[1])
        if sum(bool(row[-1]) for row in group) < 2 or len(set(row[-1].casefold() for row in group)) < len(group):
            continue
        gaps = np.diff([row[1] for row in group])
        if min(gaps) < .85*size or max(gaps) > min(4*size, 1.6*min(gaps)):
            continue
        if not any(np.ptp(row[6]) > 35 or row[7] == 'line' for row in group):
            continue
        groups.append(group)
    if not groups:
        return []
    rows = max(groups, key=len)
    left = max(l, l+min(int(row[4]) for row in rows)-3)
    result = []
    for _, cy, x, size, _, right, color, kind, label in rows:
        bounds = [left, max(t, t+round(cy-.72*size)), min(r, l+right+3),
                  min(b, t+round(cy+.72*size))]
        result.append(dict(box=bounds, sample_width=int(l+x-left-2), rgb=color, kind=kind, label=label))
    return result


def framed_legends(im, box):
    """Confirm a closed legend even if OCR loses text or joins adjacent rows."""
    l,t,r,b = box
    pixels = np.asarray(im.crop(box).convert('RGB'))
    gray = cv2.cvtColor(pixels,cv2.COLOR_RGB2GRAY)
    contours,_ = cv2.findContours((gray < 200).astype('uint8'),cv2.RETR_LIST,
                                 cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for contour in contours:
        x,y,w,h = cv2.boundingRect(contour)
        if not (35 < w < .84*(r-l) and 20 < h < .8*(b-t)):
            continue
        if cv2.contourArea(contour) < .92*w*h:
            continue
        crop = pixels[y+2:y+h-2,x+2:x+w-2]
        colored = np.ptp(crop,axis=2)>55
        text = (crop.max(axis=2)<145) & ~colored
        _,_,stats,_ = cv2.connectedComponentsWithStats(colored.astype('uint8'))
        samples = []
        for u,v,sw,sh,area in stats[1:]:
            if not (u < .27*w and sw >= max(8,.12*w) and sw >= 2*sh and area >= 10):
                continue
            # Repeated text next to each sample distinguishes a key from
            # an inset containing parallel curves.
            mid = int(v+sh//2)
            if text[max(0,mid-6):mid+7,u+sw:].sum() >= 10:
                samples.append((u,mid))
        if not any(abs(a-u)<5 and abs(j-mid)>8 for a,j in samples for u,mid in samples):
            continue
        if not any(abs(x+l-a)<6 and abs(y+t-c)<6 for a,c,_,_ in found):
            found.append([max(l,l+x-2),max(t,t+y-2),min(r,l+x+w+2),min(b,t+y+h+2)])
    return found


def suppress_grid(mask, source=None):
    """Suppress repeated full-width or full-height neutral rules, even at intersections."""
    clean = mask.copy()
    evidence = mask if source is None else (np.ptp(source,axis=2)<20) & (source.max(axis=2)<220)
    for ink, target in ((evidence,clean),(evidence.T,clean.T)):
        size = ink.shape[0]
        joined = cv2.morphologyEx(ink.astype('uint8'),cv2.MORPH_CLOSE,np.ones((1,7),'uint8'))
        rows = np.flatnonzero((joined.mean(axis=1)>.74) & (ink.mean(axis=1)>.48))
        if len(rows) and np.ptp(rows) > .1*size:
            target[rows] = False
    return clean


def annotation_boxes(im, box, tokens):
    """Mask isolated, confidently read words, leaving crossing strokes intact."""
    l,t,r,b = box
    exclusions = []
    for i,word in enumerate(tokens['text']):
        if float(tokens['conf'][i])<85 or sum(c.isalpha() for c in word)<3:
            continue
        x,y,w,h = (tokens[k][i] for k in ('left','top','width','height'))
        if not (7<=h<=.16*(b-t) and 1.1*h<w<.6*(r-l)):
            continue
        if min(x,y,r-l-x-w,b-t-y-h)<4:
            continue
        bounds = (l+x-3,t+y-3,l+x+w+3,t+y+h+3)
        ink = np.asarray(im.crop(bounds).convert('L'))<180
        if (ink[:2].any() or ink[-2:].any() or ink[:,:2].any() or ink[:,-2:].any()):
            continue
        exclusions.append(bounds)
    return exclusions


def periodic_fragments(mask, faint=None):
    """Recover unconnected short strokes only in sustained, regularly spaced runs."""
    height,width = mask.shape
    _,ids,stats,centres = cv2.connectedComponentsWithStats(mask.astype('uint8'))
    x,y,w,h,area = stats.T
    span = np.hypot(w,h)
    valid = (span>=4)&(span<min(32,width*.1))&(area>=4)&(area<=span*5)
    valid &= (x>4)&(y>4)&(x+w<width-4)&(y+h<height-4)
    parts = np.flatnonzero(valid)
    if not 5<=len(parts)<=500:
        return np.zeros_like(mask,dtype=bool)
    positions = centres[parts]
    tree = cKDTree(positions)
    accepted = np.zeros(len(stats),bool)
    for j,pt in enumerate(positions):
        for k in tree.query_ball_point(pt,35):
            delta = positions[k]-pt
            period = np.linalg.norm(delta)
            if delta[0]<3 or period<6 or not .23<max(w[parts[j]],h[parts[j]])/period<.77:
                continue
            run=[j,k]
            for i in range(2,9):
                error,idx = tree.query(pt+i*delta)
                if error>max(1.8,.18*period) or abs(span[parts[idx]]-span[parts[j]])>.28*span[parts[j]]:
                    break
                run.append(idx)
            if len(run)<3:
                continue
            labels = parts[run]
            if np.ptp(span[labels])>.45*span[labels].mean():
                continue
            # Text stems and enclosed letters may be regularly spaced but
            # spread far across the component-to-component direction.
            lateral = []
            for label in labels:
                a,b,u,v,_ = stats[label]
                rows,cols = np.nonzero(ids[b:b+v,a:a+u]==label)
                lateral.append(np.ptp(rows*delta[0]-cols*delta[1])/period)
            if max(lateral)>4.5:
                continue
            if np.median(w[labels])<1.35*np.median(h[labels]) and np.median(h[labels])<1.35*np.median(w[labels]):
                continue
            # Crossbars extending perpendicular to the run are not dashes.
            if (abs(delta[0])>abs(delta[1]))!=(np.median(w[labels])>np.median(h[labels])):
                continue
            if faint is not None:
                # A faint, antialiased continuous rule (or annotation ellipse)
                # can look dashed under a single intensity threshold.
                mid = np.rint((positions[run[1:]]+positions[run[:-1]])/2).astype(int)
                if any(faint[y-1:y+2,x-1:x+2].any() for x,y in mid):
                    continue
            accepted[labels]=True
    if accepted.sum()<5 or np.ptp(centres[accepted,0])<.12*width:
        return np.zeros_like(mask,dtype=bool)
    return accepted[ids]


def framed_lines(im, bounds, ocr):
    """Read a regular stack of thin line samples, including broken strokes.

    A connected component can be a single dot of a dotted line. Measure
    the entire chromatic row, requiring aligned ends and adjacent text.
    """
    l,t,r,b = bounds
    key = im.crop(bounds).convert('RGB')
    pixels = np.asarray(key)
    chroma = np.ptp(pixels,axis=2)
    # Include muted line samples. An incomplete stack can otherwise look
    # regular while dropping the first or last colour of a real legend.
    ink = chroma > 35
    ys = np.flatnonzero(ink.sum(axis=1)>=max(5,.025*key.width))
    if not len(ys):
        return []
    bands = np.split(ys,np.flatnonzero(np.diff(ys)>1)+1)
    if not 3<=len(bands)<=16:
        return []
    pitch = np.diff([band.mean() for band in bands])
    if (min(pitch)<12 or max(pitch)>1.25*min(pitch) or
            max(bands[0].mean(),key.height-bands[-1].mean())>min(pitch)):
        return []
    half = round(.42*min(pitch))
    samples = []
    for band in bands:
        xs = np.flatnonzero(ink[band].any(axis=0))
        x,u = int(xs[0]),int(xs[-1])+1
        y = round(float(band.mean()))
        if (x>.22*key.width or u>.48*key.width or u-x<max(12,5*len(band))
                or len(xs)<.35*(u-x) or y<half or y+half>key.height):
            return []
        text = pixels[y-half:y+half,u+2:-4]
        if (text.max(axis=2)<135).sum()<15:
            return []
        levels = chroma[band]
        core = pixels[band][levels>=np.percentile(levels[ink[band]],75)]
        samples.append((x,u,y,np.median(core,axis=0).astype(int).tolist()))
    if any(np.ptp([s[i] for s in samples])>4 for i in (0,1)):
        return []
    rows = []
    for x,u,y,color in samples:
        strip = key.crop((u+2,y-half,key.width-4,y+half))
        label = ocr(strip.resize((strip.width*3,strip.height*3)),7).strip()
        if not any(c.isalnum() for c in label):
            return []
        rows.append(dict(box=[l+x,t+y-half,r-4,t+y+half],sample_width=u-x,
                         rgb=color,kind='line',label=label))
    if len({row['label'].casefold() for row in rows})!=len(rows):
        return []
    return rows


def keyed_palette(rows, crop, include):
    """Use the key only if each ink recurs independently outside it."""
    colors = []
    for row in rows:
        color = row['rgb']
        if any(np.linalg.norm(np.subtract(color,c))<42 for c in colors):
            continue
        colors.append(color)
    if len(colors)<3:
        return []
    ys,xs = np.nonzero(include & (np.ptp(crop,axis=2)>35))
    pixels = crop[ys,xs].astype(float)
    curves = []
    for color in colors:
        present = np.linalg.norm(pixels-color,axis=1)<42
        if (present.sum()<.15*crop.shape[1] or
                np.ptp(xs[present])<.2*crop.shape[1]):
            return []
        repeated = sum(np.linalg.norm(np.subtract(row['rgb'],color))<42 for row in rows)>1
        curves.append(dict(id=f'line_{len(curves)+1:02d}',rgb=color,
                           identity='framed line swatch',identity_ambiguous=repeated))
    return curves
