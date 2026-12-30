"""Locate physical tick marks independently of the typography of their labels."""
import numpy as np


def paired_ticks(image, box, axis):
    """Return a complete regular run of short, mirrored, inward tick marks.

    Require both end spines on the same pitch. A frame edge by itself is
    never evidence for a zero. Continuous gridlines cannot count as ticks.
    """
    l,t,r,b = box
    if min(r-l,b-t)<48:
        return []
    if axis=='x':
        strips = [image.crop((l,t,r+1,t+12)),image.crop((l,b-11,r+1,b+1))]
        lo,hi = l,r
    else:
        strips = [image.crop((l,t,l+12,b+1)),image.crop((r-11,t,r+1,b+1))]
        lo,hi = t,b
    marks = []
    for i,strip in enumerate(strips):
        rgb = np.asarray(strip.convert('RGB'))
        ink = (rgb.max(axis=2)<200)&(np.ptp(rgb,axis=2)<32)
        if axis=='y':
            ink = ink.T
        if i:
            ink = ink[::-1]
        if ink[:2].mean(axis=1).max()<.8:
            return []
        # Allow a pixel of compression noise at a stem or a frame edge.
        stem = (ink[2:6].sum(axis=0)>=3)&(ink[7:11].sum(axis=0)<=1)
        positions = np.flatnonzero(stem[6:-6])+6+lo
        marks.append([float(a.mean()) for a in np.split(positions,np.flatnonzero(
            np.diff(positions)>1)+1) if 1<=len(a)<=4])
    centres = []
    for x in marks[0]:
        opposite = [u for u in marks[1] if abs(x-u)<=1]
        if len(opposite)==1:
            centres.append((x+opposite[0])/2)
    if len(centres)<5:
        return []
    ticks = [float(lo),*centres,float(hi)]
    if min(np.diff(ticks))<12 or max(abs(np.linspace(lo,hi,len(ticks))-ticks))>1.5:
        return []
    return ticks


def refine_fit(image, box, axis, fit):
    """Relocate labels only for a systematic bias on a subdivided linear axis.

    Preserve every validated OCR value. Reject missing, ambiguous, or irregular
    assignments and changes in scale beyond the existing calibration tolerance.
    """
    ticks = paired_ticks(image,box,axis)
    if not ticks:
        return fit
    support = np.asarray(fit['support'],float)
    pixels,values = support.T
    if len(values)<3 or np.ptp(pixels)<.5*(ticks[-1]-ticks[0]):
        return fit
    distance = np.abs(pixels[:,None]-ticks)
    indices = distance.argmin(axis=1)
    positions = np.asarray(ticks)[indices]
    shift = positions-pixels
    if (max(abs(shift))>min(12,.2*min(np.diff(ticks))) or
            abs(np.median(shift))<3 or not (np.all(shift>0) or np.all(shift<0))):
        return fit
    # At least one unlabelled subdivision must corroborate each major
    # interval. Missing OCR labels are OK if the value step agrees.
    if min(np.diff(indices))<2 or not np.allclose(
            np.diff(values)/np.diff(indices), (values[-1]-values[0])/(indices[-1]-indices[0])):
        return fit
    slope,offset = np.polyfit(positions,values,1)
    if (abs(slope/fit['slope']-1)>.025 or
            max(abs((values-offset)/slope-positions))>1):
        return fit
    return dict(fit,slope=float(slope),offset=float(offset),
                support=np.column_stack([positions,values]).tolist())


def refine_local_axes(image, candidate):
    """Run only after discovery has resolved all scales and vetoes."""
    if ('secondary_y_axis' in candidate or 'calibration_failure' in candidate or
            not all(k in candidate for k in ('x_calibration','y_calibration'))):
        return
    box = candidate['box']
    for i,axis in enumerate(('x','y')):
        fit = candidate[axis+'_fit']
        updated = refine_fit(image,box,axis,fit)
        if updated is fit:
            continue
        candidate[axis+'_fit'] = updated
        candidate[axis+'_calibration'] = [
            [x,x*updated['slope']+updated['offset']] for x in (box[i],box[i+2])]
        if axis=='x' and 'cycle_origin_pixel' in candidate:
            candidate['cycle_origin_pixel'] = updated['support'][0][0]
