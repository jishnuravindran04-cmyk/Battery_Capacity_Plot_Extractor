#!/usr/bin/env python3
"""Evaluate an extractor run without using reference ordinates to choose a curve."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def annotated_references(reference, annotations):
    """Join by source and label. Never import coordinates from the sidecar."""
    refs = read(reference)['panels']
    if annotations is None:
        return refs
    manifest = read(annotations)
    if manifest['version'] != 1 or manifest['benchmark_sha256'] != hashlib.sha256(reference.read_bytes()).hexdigest():
        raise ValueError('Annotation version or benchmark checksum mismatch')
    def key(p):
        return p['sha256'],p['page'],p['figure'],p['panel']
    index = {key(p):p for p in manifest['panels']}
    if len(index)!=len(manifest['panels']) or index.keys()!={key(p) for p in refs}:
        raise ValueError('Duplicate, missing or unknown annotated panel')
    for p in refs:
        a = index[key(p)]
        if any(a[k]!=p[k] for k in ('paper','x_unit','y_unit')):
            raise ValueError('Annotation source or units disagree with benchmark')
        labels = {s['label']:s for s in a['series']}
        if len(labels)!=len(a['series']) or labels.keys()!={s['label'] for s in p['series']}:
            raise ValueError('Duplicate, missing or unknown annotated series')
        p.update(x_axis=a['x_axis'],y_axis=a['y_axis'])
        for target in p['series']:
            note = labels[target['label']]
            marker = note['score']=='marker'
            representations = (('discrete_markers','connected_markers','markers_with_fit','markers_with_curve')
                               if marker else ('continuous_curve','fitted_curve'))
            if (note['score'] not in ('marker','curve') or note['representation'] not in representations
                    or marker==(note['marker_shape']=='none')
                    or (target.get('marker') and not marker)
                    or target.get('line_style',note['line_style'])!=note['line_style']):
                raise ValueError('Inconsistent marker or style annotation')
            target.update(marker=marker,annotation=note)
    return refs


def inventory(root):
    """Read only candidates and exports belonging to the requested run."""
    papers = read(root / 'report.json')
    counts = Counter(dict.fromkeys(('papers_processed', 'paper_errors', 'papers_with_exports',
                     'candidates', 'selected', 'exported_panels', 'selected_without_export',
                     'ocr_exports', 'profile_exports', 'csv_files', 'groups', 'segments', 'samples'), 0))
    pending, exports, files = [], [], set()
    for paper in papers:
        counts['papers_processed'] += 1
        name = Path(paper['pdf'])
        if paper['status'] == 'error':
            counts['paper_errors'] += 1
            pending.append(dict(paper=name.name, reason=paper['error']))
            continue
        digest = paper['sha256']
        folder = root / (name.stem + '_' + digest[:8])
        counts['candidates'] += sum(len(read(f)['candidates']) for f in folder.glob('*.candidates.json'))
        counts['selected'] += len(paper['plots'])
        before = len(exports)
        for item in paper['plots']:
            if not item.get('points'):
                counts['selected_without_export'] += 1
                pending.append(dict(paper=name.name, page=item['page'], image_index=item['image_index'],
                                    plot=item['plot'], reason=item.get('reason', item['status'])))
                continue
            directory = folder / item['directory']
            path = directory / 'data.csv'
            files.add(path)
            plot = read(directory / 'plot.json')
            with path.open(encoding='utf-8', newline='') as stream:
                rows = list(csv.DictReader(stream))
            if len(rows) != item['points'] or len(rows) != plot['points']:
                raise ValueError(f'Inconsistent CSV sample count in {directory}')
            counts['exported_panels'] += 1
            manual = item['selection'] == 'exact-PDF calibrated profile'
            counts['profile_exports' if manual else 'ocr_exports'] += 1
            counts['samples'] += len(rows)
            counts['segments'] += len({(r['curve_group'], r['segment']) for r in rows})
            grouped = defaultdict(list)
            for row in rows:
                grouped[row['curve_group']].append(row)
            counts['groups'] += len(grouped)
            groups = []
            for g in plot['extracted_groups']:
                if g['group'] in grouped:
                    label = g.get('series_label') or g.get('label_ocr') or (g['group'] if manual else '')
                    groups.append(dict(g, label=label, rows=grouped[g['group']]))
            exports.append(dict(sha256=digest, paper=name.name, page=item['page'],
                                image_index=item['image_index'], plot=plot, groups=groups,
                                directory=item['directory']))
        counts['papers_with_exports'] += len(exports) > before
    counts['csv_files'] = len(files)
    return dict(counts), pending, exports


def iou(a, b):
    def area(box):
        return max(0, box[2]-box[0])*max(0, box[3]-box[1])
    overlap = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return overlap / (area(a)+area(b)-overlap)


def units(plot):
    """Explicit units only. Legacy output sometimes stores them just in the title."""
    x, y = plot.get('x_unit'), plot.get('y_unit', '')
    if not x and plot.get('x_kind') == 'cycles':
        title = plot.get('x_label_ocr', '').lower()
        if re.search(r'equivalent|full cycl|\b(?:efc|fec)\b', title):
            x = 'equivalent full cycles'
        elif re.search(r'\bcycles?\b', title):
            x = 'cycles'
    lower = y.lower()
    if 'percent' in lower:
        y = 'percent'
    elif 'fraction' in lower:
        y = 'fraction'
    elif not y and re.search(r'\bRCD\b', plot.get('y_label_ocr', ''), re.I):
        y = 'RCD'
    return x, y


def normalized(text):
    return re.sub(r'[\s_:,°]+', '', text.lower().replace('−','-'))


def is_marker(group):
    return bool(group.get('marker') or group.get('marker_template') or
                group.get('identity','').lower() in ('reviewed profile marker template',
                    'experimental marker matched to legend','legend marker and line style'))


def identity_cost(ref, group):
    """Lower is better. Ineligible pairings cost more than the missing-series option."""
    if ref.get('line_style') and group.get('line_style') != ref['line_style']:
        return 1000
    if ref.get('marker') and not is_marker(group):
        return 1000
    if 'annotation' in ref:
        note = ref['annotation']
        if is_marker(group) != (note['score']=='marker'):
            return 1000
        shape = group.get('marker_shape')
        # The extractor records crosses directly in "marker". A generic
        # swatch match has no independently determined shape.
        if not shape and isinstance(group.get('marker'),str) and group['marker']!='isolated swatch':
            shape = group['marker']
        if shape and shape!=note['marker_shape']:
            return 1000
        if group.get('line_style') and group['line_style']!=note['line_style']:
            return 1000
    if ref.get('label') and normalized(ref['label']) == normalized(group['label']):
        return 0
    if 'rgb' not in ref or 'rgb' not in group:
        return 1000
    source = np.asarray(ref['rgb'], float)
    ink = np.asarray(group['rgb'], float)
    if (np.ptp(source) < 24) != (np.ptp(ink) < 24):
        return 1000
    distance = np.linalg.norm(source-ink)
    # A thin saturated stroke can be blended with a white page.
    if np.ptp(source) > 100:
        direction = 255-source
        alpha = np.clip(np.dot(255-ink,direction)/np.dot(direction,direction), .5, 1)
        distance = min(distance, np.linalg.norm(255-alpha*direction-ink)+90*(1-alpha))
    return float(1+distance) if distance <= 80 else 1000


def assign(refs, groups, ambiguous=None):
    """Match one group at most once. Do not pick the lowest-error trajectory."""
    cost = np.array([[identity_cost(r, g) for g in groups] for r in refs])
    def copies(j, k):
        a,b = groups[j],groups[k]
        return (bool(a.get('rows')) and a['rows']==b.get('rows') and
                is_marker(a)==is_marker(b) and a.get('line_style')==b.get('line_style'))

    # Near-ties between indistinguishable targets have no defensible attribution.
    if ambiguous is None:
        ambiguous = set()
    for col in cost.T:
        if len(col)>1 and col.min()<100 and np.sort(col)[1]-col.min() < 5:
            ambiguous.update(np.flatnonzero(col < col.min()+5))
            col[:] = 1000
    # Also withhold a target if several different groups fit it equally well.
    # Identical copies of one export remain detectable as duplicates.
    for i,row in enumerate(cost):
        tied = np.flatnonzero(row < min(100,row.min()+5)) if len(row) else []
        if len(tied)>1 and any(not copies(j,tied[0]) for j in tied[1:]):
            ambiguous.add(i)
            row[:] = 1000
    # Two permutations can tie even when every row and column has a
    # distinct minimum. Test the cost of changing each target's partner,
    # including changing a missing target to a real match.
    matrix = np.column_stack((cost, np.full((len(refs),len(refs)), 100)))
    rows, cols = linear_sum_assignment(matrix)
    optimum = matrix[rows,cols].sum()
    pairs = {}
    for i,j in zip(rows,cols):
        if not (cost[i]<100).any():
            continue
        alternative = matrix.copy()
        if j<len(groups):
            alternative[i,j] = 1000
            for k in np.flatnonzero(cost[i]<100):
                if k!=j and copies(j,k):
                    alternative[i,k] = 1000
        else:
            alternative[i,len(groups):] = 1000
        if alternative[linear_sum_assignment(alternative)].sum() < optimum+5:
            ambiguous.add(int(i))
        elif j<len(groups):
            pairs[int(i)] = int(j)
    extra = []
    for j,g in enumerate(groups):
        if j not in pairs.values():
            duplicate = any(cost[i,j] < 100 and
                            (normalized(g['label']) == normalized(groups[k]['label']) != '' or
                             ('rgb' in g and 'rgb' in groups[k] and
                              np.linalg.norm(np.array(g['rgb'])-groups[k]['rgb']) <= 12))
                            for i,k in pairs.items())
            extra.append(dict(group=g['group'], kind='possible_duplicate' if duplicate else 'unmatched'))
    return pairs, extra


def intervals(rows, plot, tolerance, conflicts=None):
    """Keep separate segments separate, including gaps and multivalued columns."""
    segments = defaultdict(lambda: defaultdict(list))
    for row in rows:
        x, y = float(row['x']), float(row['capacity'])
        pixel = float(row['pixel_x'])
        if not np.isfinite([x, y, pixel]).all():
            raise ValueError('Non-finite sample')
        segments[row['segment']][x].append((y,pixel))
    for columns in segments.values():
        chunk = []
        previous = None
        for x, values in sorted(columns.items()):
            ys, pixels = zip(*values)
            px = float(np.median(pixels))
            ambiguous = np.ptp(ys) > tolerance
            if ambiguous and conflicts is not None:
                conflicts.add(x)
            if ambiguous or (previous is not None and abs(px-previous)>plot.get('max_gap_pixels',16)):
                if chunk:
                    yield np.array(chunk).T
                chunk = []
            if not ambiguous:
                chunk.append((x,float(np.median(ys))))
            previous = px
        if chunk:
            yield np.array(chunk).T


def error_stats(errors):
    if not errors:
        return None
    a = np.array(errors)
    return dict(mae=float(np.abs(a).mean()), rmse=float(np.sqrt(np.mean(a*a))),
                max_abs=float(np.abs(a).max()))


def supported_length(pieces, x0, x1, tolerance):
    """Integrate where at least one segment exists and all overlapping lines agree."""
    events = defaultdict(list)
    for xs,ys in pieces:
        for a,b,u,v in zip(xs,xs[1:],ys,ys[1:]):
            if b<=x0 or a>=x1:
                continue
            line = (a,u,(v-u)/(b-a))
            events[max(a,x0)].append((1,line))
            events[min(b,x1)].append((-1,line))
    active = Counter()
    length = 0.
    left = x0
    for right,changes in sorted(events.items()):
        # Within adjacent knots every pairwise difference is linear.
        lo,hi = 0.,right-left
        lines = [(u+(left-a)*m,m) for a,u,m in active]
        for i,(u,m) in enumerate(lines):
            for v,n in lines[:i]:
                if m==n:
                    if abs(u-v)>tolerance:
                        hi = 0.
                else:
                    start,stop = sorted(((v-u-tolerance)/(m-n),(v-u+tolerance)/(m-n)))
                    lo,hi = max(lo,start),min(hi,stop)
        if active:
            length += max(0.,hi-lo)
        for delta,line in changes:
            active[line] += delta
            if not active[line]:
                del active[line]
        left = right
    return float(length)


def marker_matches(points, rows, radius):
    """Match by x alone. An observation or reference with competing partners is unsafe."""
    samples = sorted(set((float(r['x']),float(r['capacity'])) for r in rows))
    if not np.isfinite(samples).all():
        raise ValueError('Non-finite sample')
    # Inclusive tolerance even for decimal coordinates such as 1.1 - 1.0.
    candidates = [[s for s in samples if abs(s[0]-x)<=radius or
                   (radius>0 and abs(s[0]-x)-radius<=np.spacing(max(abs(x),abs(s[0]))))]
                  for x,_ in points]
    uses = Counter(s for choices in candidates for s in choices)
    for choices in candidates:
        if not choices:
            yield None,'no observed marker'
        elif len(choices)>1 or uses[choices[0]]>1:
            yield None,'ambiguous marker'
        else:
            yield choices[0],None


def numerical(points, group, plot, x_uncertainty=0):
    x0,x1 = points[0][0],points[-1][0]
    if x1 <= x0:
        raise ValueError('Reference points must span an increasing x interval')
    # Resolution is itself a difference of converted coordinates. Absorb
    # roundoff at the inclusive two-pixel boundary in both support and scoring.
    tol = max(1e-9,2*abs(plot.get('resolution',{}).get('capacity_per_pixel_at_top',0)))
    tol += 16*np.spacing(max(1.,max(abs(y) for _,y in points)))
    tol = float(tol)
    markers = is_marker(group)
    xs = [float(r['x']) for r in group['rows']]
    geometry = max(0,min(x1,max(xs))-max(x0,min(xs)))/(x1-x0) if xs else 0
    if markers:
        matches = marker_matches(points,group['rows'],x_uncertainty)
        coverage = 0.  # isolated observations support no continuous interval
        unique = {(float(row['x']),float(row['capacity'])) for row in group['rows']}
        details = dict(marker_rows=len(xs),duplicate_observations=len(xs)-len(unique))
    else:
        conflicts = set()
        pieces = list(intervals(group['rows'],plot,tol,conflicts))
        coverage = min(1.,supported_length(pieces,x0,x1,tol)/(x1-x0))
        # Report gaps between actual supported spans, independently of
        # marker recall and of unsupported leading or trailing regions.
        spans = sorted((max(x0,a[0]),min(x1,a[-1])) for a,_ in pieces
                       if len(a)>1 and a[-1]>x0 and a[0]<x1)
        gaps = []
        end = None
        for lo,hi in spans:
            if end is not None and lo>end:
                gaps.append([float(end),float(lo)])
            end = hi if end is None else max(hi,end)
        details = dict(trace_pieces=len(spans),interior_gaps=gaps,
                       conflicting_columns=len(conflicts))
    errors, missed, predictions = [], [], []
    for x,y in points:
        if markers:
            sample,reason = next(matches)
            if sample is not None:
                observed_x,pred = sample
                method = 'observed_marker'
        else:
            active = [(a,b) for a,b in pieces if a[0]<=x<=a[-1]]
            values = [float(np.interp(x,a,b)) for a,b in active]
            reason = ('ambiguous column' if x in conflicts else
                      'outside support' if not values else
                      'conflicting segments' if np.ptp(values)>tol else None)
            if not reason:
                pred = float(np.median(values))
                method = 'sampled_curve' if all(x in a for a,_ in active) else 'interpolated_curve'
        if reason:
            missed.append(dict(point=[x,y],reason=reason))
            continue
        errors.append(pred-y)
        predictions.append(dict(x=x,reference=y,prediction=pred,error=pred-y,method=method))
        if markers:
            predictions[-1]['observed_x'] = observed_x
    fraction = len(errors)/len(points)
    sufficient = len(errors)>=3 and fraction>=.5 and (fraction if markers else coverage)>=.6
    return dict(matched_points=len(errors),point_fraction=fraction,geometric_span_fraction=geometry,
                observation_type='marker' if markers else 'curve',
                observed_marker_recall=fraction if markers else None,
                span_fraction=coverage,eligible=sufficient,predictions=predictions,missed=missed,
                coverage_status='eligible' if sufficient else 'insufficient coverage',
                errors=error_stats(errors) if sufficient else None,
                partial_errors=None if sufficient else error_stats(errors),**details)


def evaluate(refs, exports):
    results = []
    for ref in refs:
        matches = [e for e in exports if e['sha256']==ref['sha256'] and e['page']==ref['page']
                   and e['image_index']==ref['image_index'] and iou(e['plot']['box'],ref['box'])>=.7]
        panel = {key:ref[key] for key in ('paper','page','figure','panel','split','x_unit','y_unit')}
        compatible = [m for m in matches if units(m['plot']) == (ref['x_unit'],ref['y_unit'])
                      and all(k not in ref or m['plot'].get(k,default)==ref[k]
                              for k,default in [('x_axis','bottom'),('y_axis','left')])]
        groups = []
        reason = 'no matching panel' if not matches else 'unit mismatch or missing units'
        if not compatible and any(units(m['plot'])==(ref['x_unit'],ref['y_unit']) for m in matches):
            reason = 'axis assignment mismatch'
        if len(compatible)==1:
            groups = compatible[0]['groups']
            panel['directory'] = compatible[0]['directory']
            reason = 'no unique identity match'
        elif len(compatible)>1:
            reason = 'multiple compatible panels'
        ambiguous = set()
        pairs, extra = assign(ref['series'],groups,ambiguous)
        if not groups:
            extra = [dict(group=g['group'],kind='unmatched') for m in matches for g in m['groups']]
        panel.update(extra=extra,series=[])
        for i,target in enumerate(ref['series']):
            points = target['points']
            label = target.get('label','')
            item = dict(label=label,reference_points=len(points),group=None,label_correct=None)
            item['marker_reference'] = bool(target.get('marker'))
            if 'annotation' in target:
                item['annotation'] = target['annotation']
            if i in pairs:
                group = groups[pairs[i]]
                item.update(group=group['group'],extracted_label=group['label'],
                            identity_ambiguous=group.get('identity_ambiguous',False),
                            label_correct=(normalized(label)==normalized(group['label'])) if label else None)
                item.update(numerical(points,group,compatible[0]['plot'],ref.get('uncertainty_xy',[0])[0]))
            else:
                cause = 'ambiguous series assignment' if i in ambiguous else reason
                if 'annotation' in target and target.get('marker') and groups and not any(map(is_marker,groups)):
                    cause = 'no observed marker group'
                item.update(reason=cause,geometric_span_fraction=0,coverage_status='unmatched',
                            observed_marker_recall=0 if target.get('marker') else None,
                            observation_type=None,matched_points=0,point_fraction=0,span_fraction=0,
                            eligible=False,errors=None,partial_errors=None,predictions=[],
                            missed=[dict(point=point,reason=cause) for point in points])
            if item['marker_reference']:
                complete = target.get('complete_marker_inventory',False) is True
                count = item.get('marker_rows',0)
                item.update(complete_marker_inventory=complete,
                            marker_precision=item['matched_points']/count if complete and count else None)
            panel['series'].append(item)
        results.append(panel)
    return results


def summarize(panels):
    series = [s for p in panels for s in p['series']]
    labels = [s['label_correct'] for s in series if s['label_correct'] is not None]
    total = sum(s['reference_points'] for s in series)
    matched = sum(s['matched_points'] for s in series)
    extras = Counter(g['kind'] for p in panels for g in p['extra'])
    markers = [s for s in series if s['marker_reference']]
    observed = sum(s['matched_points'] for s in markers)
    expected = sum(s['reference_points'] for s in markers)
    complete = [s for s in markers if s.get('complete_marker_inventory')]
    counted = sum(s.get('marker_rows',0) for s in complete)
    methods = Counter(p['method'] for s in series for p in s['predictions'])
    curve_points = methods['sampled_curve'] + methods['interpolated_curve']
    misses = Counter(m['reason'] for s in series for m in s['missed'])
    return dict(reference_markers=expected,observed_markers=observed,
                missing_markers=expected-observed,
                duplicate_observations=sum(s.get('duplicate_observations',0) for s in markers),
                complete_marker_series=len(complete),
                marker_precision=sum(s['matched_points'] for s in complete)/counted if counted else None,
                reference_curve_points=total-expected,
                review_series=sum(s.get('annotation',{}).get('needs_review',False) for s in series),
                observed_marker_recall=observed/expected if expected else None,
                all_marker_matches=methods['observed_marker'],
                sampled_curve_points=methods['sampled_curve'],
                interpolated_curve_points=methods['interpolated_curve'],
                curve_point_fraction=curve_points/(total-expected) if total>expected else None,
                miss_reasons=dict(misses),
                ambiguous_assignments=sum(s.get('reason') in ('ambiguous series assignment',
                                          'multiple compatible panels') for s in series),
                flagged_identities=sum(s.get('identity_ambiguous',False) for s in series),
                insufficient_coverage=sum(s['coverage_status']=='insufficient coverage' for s in series),
                mean_geometric_span_fraction=sum(s['geometric_span_fraction'] for s in series)/len(series) if series else 0,
                reference_series=len(series),matched_series=sum(s['group'] is not None for s in series),
                missing_series=sum(s['group'] is None for s in series),
                eligible_series=sum(s['eligible'] for s in series),
                possible_duplicates=extras['possible_duplicate'],unmatched=extras['unmatched'],
                labels_correct=sum(labels),labels_scored=len(labels),
                label_accuracy=sum(labels)/len(labels) if labels else None,
                reference_points=total,matched_points=matched,unmatched_points=total-matched,
                point_fraction=matched/total if total else 0,
                mean_span_fraction=sum(s['span_fraction'] for s in series)/len(series) if series else 0)


def confidence_summary(panels):
    """Partition the same assignments after matching, never reassign within a stratum."""
    categories = defaultdict(list)
    for panel in panels:
        for series in panel['series']:
            note = series.get('annotation')
            if note:
                key = ('high' if note.get('confidence')=='high' and not note.get('needs_review')
                       else 'provisional')
                categories[key].append(series)
    results = {}
    for key,items in categories.items():
        summary = summarize([dict(series=items,extra=[])])
        # Extra groups have no reference annotation to stratify.
        for field in ('unmatched','possible_duplicates'):
            summary.pop(field)
        results[key] = summary
    return results


def compare(before, after):
    """Compare the same reference points in both runs, separately for each series."""
    old = {}
    for panel in before:
        for s in panel['series']:
            key = (panel['paper'],panel['page'],panel['figure'],panel['panel'],s['label'])
            old[key] = {p['x']:p['error'] for p in s['predictions']}
    rows = []
    for panel in after:
        for s in panel['series']:
            key = (panel['paper'],panel['page'],panel['figure'],panel['panel'],s['label'])
            a = old[key]
            b = {p['x']:p['error'] for p in s['predictions']}
            both = sorted(a.keys() & b.keys())
            rows.append(dict(paper=key[0],page=key[1],figure=key[2],panel=key[3],label=key[4],
                             x_unit=panel['x_unit'],y_unit=panel['y_unit'],common=len(both),
                             gained_x=sorted(b.keys()-a.keys()),lost_x=sorted(a.keys()-b.keys()),
                             common_before=error_stats([a[x] for x in both]),
                             common_after=error_stats([b[x] for x in both])))
    return rows


def report_text(report):
    i,s = report['inventory'],report['summary']
    curve_total = s['reference_points']-s['reference_markers']
    curve_matches = s['sampled_curve_points']+s['interpolated_curve_points']
    lines = [
        f"Papers with exports  {i['papers_with_exports']}/{i['papers_processed']}  "
        f"Errors {i['paper_errors']}",
        f"Frames {i['candidates']}  Selected {i['selected']}  Exported {i['exported_panels']}  "
        f"OCR {i['ocr_exports']}  Profiles {i['profile_exports']}  Pending {i['selected_without_export']}",
        f"CSV files {i['csv_files']}  Groups {i['groups']}  Segments {i['segments']}  Samples {i['samples']}",
        f"Series matched {s['matched_series']}/{s['reference_series']}  Missing {s['missing_series']}  "
        f"Eligible {s['eligible_series']}  Unmatched {s['unmatched']}  Possible duplicates {s['possible_duplicates']}",
        f"Labels correct {s['labels_correct']}/{s['labels_scored']}  "
        f"Points {s['matched_points']}/{s['reference_points']} ({s['point_fraction']:.1%})  "
        f"Mean geometric span {s['mean_geometric_span_fraction']:.1%}  "
        f"Mean continuous supported span {s['mean_span_fraction']:.1%}",
        f"Observed reference markers {s['observed_markers']}/{s['reference_markers']}  "
        f"All direct marker matches {s['all_marker_matches']}",
        f"Curve coverage on other targets {curve_matches}/{curve_total}  "
        f"Sampled {s['sampled_curve_points']}  Interpolated {s['interpolated_curve_points']}",
        f"Ambiguous assignments {s['ambiguous_assignments']}  Flagged identities {s['flagged_identities']}  "
        f"Insufficient coverage {s['insufficient_coverage']}",
        f"Unmatched points {s['unmatched_points']}  {s['miss_reasons']}",
    ]
    if 'annotations_sha256' in report:
        lines.append(f"Series annotations  {report['annotations_sha256']}  Review flags {s['review_series']}")
        for key,stats in report.get('by_confidence',{}).items():
            lines.append(f"{key.capitalize()} confidence group  {stats['matched_series']}/{stats['reference_series']} series  "
                         f"{stats['matched_points']}/{stats['reference_points']} points  "
                         f"{stats['observed_markers']}/{stats['reference_markers']} observed markers")
    precision = s.get('marker_precision')
    lines.append(f"Missing markers {s['missing_markers']}  Duplicate observations {s['duplicate_observations']}  "
                 + (f"Marker precision on complete inventories {precision:.1%}" if precision is not None
                    else "Marker precision unavailable without complete, populated inventories"))
    for key,stats in report['splits'].items():
        lines.append(f"{key.capitalize()}  {stats['matched_series']}/{stats['reference_series']} series  "
                     f"{stats['matched_points']}/{stats['reference_points']} points")
    for failure in report['pending']:
        lines.append('Pending  '+json.dumps(failure))
    for p in report['panels']:
        lines.append(f"{p['paper']} p{p['page']} Fig {p['figure']} {p['panel']} ({p['split']})"
                     f"  {p['x_unit']} / {p['y_unit']}")
        for s in p['series']:
            stats = s['errors'] or s['partial_errors']
            result = s['group'] or s['reason']
            if s.get('identity_ambiguous'):
                result += ' IDENTITY FLAGGED'
            if s['observed_marker_recall'] is not None:
                result += f" marker recall {s['observed_marker_recall']:.1%}"
            if s['coverage_status']=='insufficient coverage':
                result += ' INSUFFICIENT COVERAGE'
            if stats:
                result += (f"  MAE {stats['mae']:.5g}  RMSE {stats['rmse']:.5g}"
                           f"  max {stats['max_abs']:.5g}")
            lines.append(f"  {s['label']}  {s['matched_points']}/{s['reference_points']}"
                         f" geometric {s['geometric_span_fraction']:.1%} continuous {s['span_fraction']:.1%}  {result}")
            if s['missed']:
                lines.append('    Missing x  '+', '.join(str(m['point'][0]) for m in s['missed']))
        if p['extra']:
            lines.append('  Other groups  '+', '.join(g['group']+' ('+g['kind']+')' for g in p['extra']))
    if 'comparison' in report:
        lines.append('Common point comparison (descriptive, including partial series)')
        for row in report['comparison']:
            label = f"{row['paper']} Fig {row['figure']} {row['panel']}  {row['label']}"
            line = (f"{label}  common {row['common']}  gained {len(row['gained_x'])}  "
                    f"lost {len(row['lost_x'])}")
            if row['common']:
                line += (f"  MAE {row['common_before']['mae']:.5g} to "
                         f"{row['common_after']['mae']:.5g} {row['y_unit']}")
            lines.append(line)
    return '\n'.join(lines)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--reference',type=Path,default=Path(__file__).with_name('benchmark.json'))
    options = parser.add_mutually_exclusive_group()
    options.add_argument('--annotations',type=Path,help='Series annotation manifest for the selected benchmark')
    options.add_argument('--no-annotations',action='store_true',help='Use only the original inline flags')
    parser.add_argument('--compare',type=Path,help='Earlier extraction directory for a paired comparison')
    parser.add_argument('--split', choices=['development','holdout','all'],default='all')
    parser.add_argument('-o','--output',type=Path,help='New directory for JSON and text summaries')
    args = parser.parse_args()
    manifest = args.annotations
    if not args.no_annotations and manifest is None and args.reference.resolve()==Path(__file__).resolve().with_name('benchmark.json'):
        manifest = Path(__file__).with_name('benchmark_annotations.json')
    refs = [p for p in annotated_references(args.reference,manifest) if args.split in ('all',p['split'])]
    counts,pending,exports = inventory(args.run)
    panels = evaluate(refs,exports)
    splits = {key:summarize([p for p in panels if p['split']==key]) for key in sorted({p['split'] for p in panels})}
    report = dict(inventory=counts,pending=pending,summary=summarize(panels),splits=splits,panels=panels)
    report['benchmark_sha256'] = hashlib.sha256(args.reference.read_bytes()).hexdigest()
    if manifest:
        report['annotations_sha256'] = hashlib.sha256(manifest.read_bytes()).hexdigest()
        report['by_confidence'] = confidence_summary(panels)
    if args.compare:
        previous,_,sources = inventory(args.compare)
        before = evaluate(refs,sources)
        report.update(previous_inventory=previous,previous_summary=summarize(before),
                      comparison=compare(before,panels))
    text = report_text(report)
    dest = args.output or args.run / 'evaluation'
    dest.mkdir(parents=True, exist_ok=True)
    (dest/'evaluation.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    (dest/'evaluation.txt').write_text(text,encoding='utf-8')
    print(text,end='')


if __name__=='__main__':
    main()
