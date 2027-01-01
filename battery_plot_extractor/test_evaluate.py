import math
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from synthetic_reference import write_fixture
from evaluate import annotated_references, assign, compare, confidence_summary, evaluate, numerical, summarize


def series(samples, name="A", label="Alpha", color=(220,10,10)):
    return dict(group=name,label=label,rgb=color,rows=[
        dict(x=x, capacity=y, segment=seg, pixel_x=x) for x,y,seg in samples])


class EvaluationTests(unittest.TestCase):
    def test_manifest_complete_and_bound_to_frozen_references(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        reference, manifest = write_fixture(Path(folder.name))
        refs = annotated_references(reference,manifest)
        targets = [s for p in refs for s in p['series']]
        self.assertEqual(len(targets),20)
        self.assertEqual(sum(len(s['points']) for s in targets if s['marker']),154)
        self.assertEqual(sum(len(s['points']) for s in targets if not s['marker']),14)
        self.assertEqual(summarize(evaluate(refs,[]))['review_series'],13)
        self.assertEqual(summarize(evaluate(annotated_references(reference,None),[]))['reference_markers'],55)
        frozen = reference.read_bytes()
        reference.write_bytes(frozen + b" ")
        with self.assertRaisesRegex(ValueError, "checksum"):
            annotated_references(reference, manifest)
        reference.write_bytes(frozen)
        data = json.loads(manifest.read_text())
        self.assertFalse(data['human_verified'])
        for s in targets:
            self.assertTrue(s['annotation']['identity_evidence'])
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'invalid.json'
            for broken in [dict(data,benchmark_sha256='bad'),dict(data,panels=data['panels'][1:]),
                           dict(data,panels=data['panels']+[data['panels'][0]])]:
                path.write_text(json.dumps(broken))
                with self.assertRaises(ValueError):
                    annotated_references(reference,path)
            data['panels'][0]['series'].reverse()
            self.assertNotEqual(data['panels'][0]['series'][0]['label'], targets[0]['label'])
            path.write_text(json.dumps(data))
            self.assertEqual(annotated_references(reference,path),refs)
            data['panels'][0]['series'].pop()
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                annotated_references(reference,path)

    def test_connected_markers_require_symbol_evidence_and_correct_axis(self):
        note = dict(score='marker',marker_shape='open circle',line_style='solid')
        self.reference.update(y_axis='left',x_axis='bottom')
        self.reference['series'][0].update(marker=True,annotation=note)
        self.assertEqual(summarize(evaluate([self.reference],[self.panel]))['observed_markers'],0)
        self.group.update(marker=True,marker_shape='open circle')
        self.assertEqual(summarize(evaluate([self.reference],[self.panel]))['observed_markers'],2)
        self.panel['plot']['x_axis']='top'
        self.assertEqual(summarize(evaluate([self.reference],[self.panel]))['miss_reasons'],
                         {'axis assignment mismatch':5})
        self.panel['plot']['x_axis']='bottom'
        self.group['marker_shape']='cross'
        self.assertEqual(summarize(evaluate([self.reference],[self.panel]))['observed_markers'],0)

    def test_marker_word_in_connector_description_is_not_a_measurement(self):
        note = dict(score='marker',marker_shape='open circle',line_style='solid')
        self.reference['series'][0].update(marker=True,annotation=note)
        self.group['identity']='continuous line connecting markers'
        self.assertEqual(summarize(evaluate([self.reference],[self.panel]))['observed_markers'],0)
        self.group['marker']='cross'
        self.assertEqual(summarize(evaluate([self.reference],[self.panel]))['observed_markers'],0)
        self.group['marker']='isolated swatch'
        self.assertEqual(summarize(evaluate([self.reference],[self.panel]))['observed_markers'],2)

    def test_continuous_series_does_not_take_a_marker_group(self):
        note = dict(score='curve',marker_shape='none',line_style='solid')
        self.reference['series'][0].update(marker=False,annotation=note)
        self.group['marker']='cross'
        self.assertEqual(summarize(evaluate([self.reference],[self.panel]))['matched_points'],0)
        del self.group['marker']
        stats = summarize(evaluate([self.reference],[self.panel]))
        self.assertEqual((stats['sampled_curve_points'],stats['interpolated_curve_points']),(2,3))

    def setUp(self):
        self.points = [(x,2*x) for x in range(5)]
        self.group = series([(0,0,0),(4,8,0)])
        self.reference = dict(paper="fixture.pdf",sha256="test",page=1,image_index=0,
                              figure=1,panel="a",box=[0,0,200,100],split="development",
                              x_unit="cycles",y_unit="Ah",series=[
                                  dict(label="Alpha",rgb=[220,10,10],points=self.points)])
        self.panel = dict(sha256="test",page=1,image_index=0,directory="plot",
                          plot=dict(box=[1,0,201,100],x_unit="cycles",y_unit="Ah"),
                          groups=[self.group])

    def test_exact_interpolation(self):
        result = evaluate([self.reference],[self.panel])
        s = result[0]["series"][0]
        self.assertEqual(s["errors"], dict(mae=0,rmse=0,max_abs=0))
        self.assertEqual((s["span_fraction"],s["matched_points"]),(1,5))
        self.assertEqual(summarize(result)["label_accuracy"],1)

    def test_marker_precision_requires_complete_inventory(self):
        target = self.reference['series'][0]
        target.update(marker=True, annotation=dict(score='marker'))
        self.group.update(marker=True)
        self.group['rows'] += series([(6,9,0),(6,9,0)])['rows']
        stats = summarize(evaluate([self.reference],[self.panel]))
        self.assertIsNone(stats['marker_precision'])
        self.assertEqual((stats['duplicate_observations'],stats['missing_markers']),(1,3))
        target['complete_marker_inventory'] = True
        stats = summarize(evaluate([self.reference],[self.panel]))
        self.assertEqual(stats['marker_precision'],.5)

    def test_confidence_preserves_existing_assignment(self):
        targets = self.reference['series']
        targets[0]['annotation'] = dict(score='curve',confidence='high')
        targets.append(dict(targets[0],label='Beta',rgb=[0,0,250],
                            annotation=dict(score='curve',confidence='high',needs_review=True)))
        scores = confidence_summary(evaluate([self.reference],[self.panel]))
        self.assertEqual(scores['high']['matched_points'],5)
        self.assertEqual(scores['provisional']['matched_points'],0)
        self.assertEqual(scores['provisional']['review_series'],1)
        self.assertNotIn('unmatched',scores['high'])

    def test_report_unsupported_interval_between_segments(self):
        group = series([(0,0,0),(1,2,0),(3,6,1),(4,8,1)])
        stats = numerical(self.points,group,{})
        self.assertEqual(stats['trace_pieces'],2)
        self.assertEqual(stats['interior_gaps'],[[1,3]])
        self.assertEqual(stats['span_fraction'],.5)

    def test_known_error(self):
        result = numerical(self.points,series([(0,-2,0),(4,10,0)]),{})
        self.assertAlmostEqual(result["errors"]["mae"],1.2)
        self.assertAlmostEqual(result["errors"]["rmse"],math.sqrt(2))
        self.assertEqual(result["errors"]["max_abs"],2)

    def test_partial_does_not_extrapolate(self):
        result = numerical(self.points,series([(1,2,0),(3,6,0)]),{})
        self.assertEqual(result["matched_points"],3)
        self.assertEqual(result["point_fraction"],.6)
        self.assertEqual(result["span_fraction"],.5)
        self.assertIsNone(result["errors"])
        self.assertEqual(result["partial_errors"]["mae"],0)
        self.assertEqual([m["point"][0] for m in result["missed"]],[0,4])

    def test_missing_panel_and_series_remain_in_denominator(self):
        for exports in ([],[dict(self.panel,groups=[])]):
            with self.subTest(exports=exports):
                result = evaluate([self.reference],exports)
                stats = summarize(result)
                self.assertEqual(stats["missing_series"],1)
                self.assertEqual(stats["reference_points"],5)
                self.assertEqual(stats["point_fraction"],0)
                self.assertEqual(len(result[0]["series"][0]["missed"]),5)

    def test_duplicate_and_unmatched(self):
        extras = [dict(self.group,group="copy"),series([(1,2,0)],"other","Beta",(10,10,219))]
        result=evaluate([self.reference],[dict(self.panel,groups=[self.group,*extras])])
        stats=summarize(result)
        self.assertEqual(stats["possible_duplicates"],1)
        self.assertEqual(stats["unmatched"],1)
        self.assertEqual(stats["matched_points"],5)

    def test_multiple_segments_do_not_bridge_or_average(self):
        a = numerical(self.points,series([(0,0,1),(1,2,1),(3,6,2),(4,8,2)]),{})
        self.assertEqual(a["span_fraction"],.5)
        self.assertEqual(a["matched_points"],4)
        b = numerical(self.points,series([(0,0,1),(4,8,1),(2,20,2),(3,21,2)]),{})
        self.assertEqual(b["matched_points"],3)
        self.assertEqual(b["missed"][0]["reason"],"conflicting segments")

    def test_units_must_agree(self):
        for unit in [dict(y_unit="mAh"),dict(x_unit="equivalent full cycles"),dict(y_unit="")]:
            bad = dict(self.panel,plot=dict(self.panel["plot"],**unit))
            self.assertEqual(summarize(evaluate([self.reference],[bad]))["matched_points"],0)

    def test_line_styles_and_markers_are_not_interchangeable(self):
        target = self.reference["series"][0]
        for typ in [dict(line_style="solid"),dict(marker=True)]:
            self.assertEqual(assign([dict(target,**typ)],[self.group])[0],{})
        refs = [dict(target,line_style=s) for s in ("solid","dashed")]
        groups = [dict(self.group,line_style=s) for s in ("dashed","solid")]
        self.assertEqual(assign(refs,groups)[0],{0:1,1:0})

    def test_identity_assignment_does_not_use_numerical_error(self):
        exact_but_wrong = series([(0,0,0),(4,8,0)],"B","Beta",(20,20,230))
        labeled = series([(0,12,0),(4,20,0)])
        self.assertEqual(assign(self.reference["series"],[exact_but_wrong,labeled])[0],{0:1})

    def test_comparison_only_scores_intersection(self):
        before = evaluate([self.reference],[dict(self.panel,groups=[series([(0,2,0),(3,8,0)])])])
        after = evaluate([self.reference],[dict(self.panel,groups=[series([(1,3,0),(4,9,0)])])])
        paired = compare(before, after)[0]
        self.assertEqual((paired["common"],paired["gained_x"],paired["lost_x"]),(3,[4],[0]))
        self.assertAlmostEqual(paired["common_before"]["mae"],2)
        self.assertAlmostEqual(paired["common_after"]["mae"],1)

    def test_ambiguous_color_does_not_choose_between_targets(self):
        refs = [dict(rgb=[220,10,10],label=s) for s in ("one","two")]
        self.assertEqual(assign(refs,[self.group])[0],{})

    def test_sparse_marker_endpoints_are_not_a_curve(self):
        points = [(0,0),(100,200),(200,400)]
        group = dict(series([(0,0,1),(200,400,1)]),marker="cross")
        result = numerical(points,group,{})
        self.assertEqual(result["geometric_span_fraction"],1)
        self.assertEqual(result["span_fraction"],0)
        self.assertEqual(result["observed_marker_recall"],2/3)
        self.assertEqual(result["missed"],[dict(point=[100,200],reason="no observed marker")])
        self.assertFalse(result["eligible"])

    def test_nearby_marker_missing_and_recall_includes_absent_series(self):
        self.reference["uncertainty_xy"] = [.2,.5]
        self.reference["series"][0]["marker"] = True
        group = dict(series([(0,0,1),(1.1,3,1),(3,6,1),(4,8,1)]),
                     identity="reviewed profile marker template")
        panels = evaluate([self.reference],[dict(self.panel,groups=[group])])
        s = panels[0]["series"][0]
        self.assertEqual(s["matched_points"],4)
        self.assertEqual(s["errors"]["mae"],.25)
        self.assertEqual(s["predictions"][1]["observed_x"],1.1)
        self.assertEqual(s["missed"][0]["point"][0],2)
        missing = evaluate([self.reference],[])
        self.assertEqual(summarize(panels+missing)["observed_marker_recall"],.4)

    def test_marker_ambiguity_does_not_reuse_or_choose_best_y(self):
        group = dict(series([(.5,1,1),(3,6,1),(3,20,2)]),marker=True)
        result = numerical(self.points,group,{},.6)
        self.assertEqual(result["matched_points"],0)
        self.assertEqual([m["reason"] for m in result["missed"]].count("ambiguous marker"),3)

    def test_trace_gap_and_conflicting_segments_reduce_support(self):
        group = series([(0,0,1),(1,2,1),(3,6,1),(4,8,1)])
        a = numerical(self.points,group,dict(max_gap_pixels=1))
        self.assertEqual((a["matched_points"],a["span_fraction"]),(4,.5))
        self.assertEqual(numerical(self.points,group,{})["matched_points"],5)
        overlap = series([(0,0,1),(4,8,1),(1,40,2),(3,60,2)])
        b = numerical(self.points,overlap,{})
        self.assertEqual((b["matched_points"],b["span_fraction"]),(2,.5))

    def test_equal_identity_different_exports_are_ambiguous(self):
        other = series([(0,10,0),(4,15,0)],"B")
        for groups in ([self.group,other],[other,self.group]):
            panels = evaluate([self.reference],[dict(self.panel,groups=groups)])
            self.assertEqual(summarize(panels)["ambiguous_assignments"],1)
            self.assertEqual(summarize(panels)["miss_reasons"],{"ambiguous series assignment":5})

    def test_two_pixel_boundary_is_stable_after_calibration_roundoff(self):
        # Two adjacent calibrated ordinates on a synthetic 0.02 Ah/pixel grid.
        resolution = 6.0 - 5.98
        self.assertGreater((4.04 - 4), 2 * resolution)
        plot = dict(resolution=dict(capacity_per_pixel_at_top=resolution))
        points = [(0,4),(1,4),(2,4)]
        for gap,expected in ((.04,3),(.0400001,0)):
            samples = [(x,4+gap*i,i) for x in (0,2) for i in (0,1)]
            r = numerical(points,series(samples),plot)
            self.assertEqual(r["matched_points"],expected)
            self.assertEqual(r["span_fraction"],float(expected>0))

    def test_multivalued_column_cannot_be_hidden_by_another_segment(self):
        group = series([(0,0,0),(4,8,0),(2,4,1),(2,40,1)])
        result = numerical(self.points,group,{})
        self.assertEqual(result["missed"],[dict(point=[2,4],reason="ambiguous column")])

    def test_marker_and_curve_counts_are_disjoint(self):
        panels = evaluate([self.reference],[self.panel])
        self.reference["series"][0]["marker"] = True
        self.group["marker_template"] = [100,200,4]
        markers = evaluate([self.reference],[self.panel])
        stats = summarize(panels+markers)
        self.assertEqual(stats["observed_marker_recall"],2/5)
        self.assertEqual(stats["curve_point_fraction"],1)
        self.assertEqual(stats["sampled_curve_points"],2)
        self.assertEqual(stats["interpolated_curve_points"],3)
        self.assertEqual(stats["all_marker_matches"],2)
        self.assertEqual(stats["matched_points"],7)
        self.assertEqual(stats["miss_reasons"],{"no observed marker":3})
        self.assertIsNone(summarize(markers)["curve_point_fraction"])
        self.assertEqual([p["method"] for p in markers[0]["series"][0]["predictions"]],
                         ["observed_marker"]*2)

    def test_marker_export_on_untyped_target_does_not_raise_curve_coverage(self):
        self.group.update(marker=True)
        stats = summarize(evaluate([self.reference],[self.panel]))
        self.assertEqual(stats["curve_point_fraction"],0)
        self.assertEqual(stats["all_marker_matches"],2)
        self.assertIsNone(stats["observed_marker_recall"])

    def test_mixed_interpolation_and_direct_curve_sample_is_interpolated(self):
        group = series([(0,0,0),(4,8,0),(2,4,1)])
        r = numerical(self.points,group,{})
        self.assertEqual(r["predictions"][2]["method"],"interpolated_curve")

    def test_inclusive_marker_uncertainty_and_no_gap_interpolation(self):
        group = dict(series([(1.1,2,1),(2.1001,4,1),(3,6,1)]),marker=True)
        result = numerical(self.points,group,{},.1)
        self.assertEqual([p["x"] for p in result["predictions"]],[1,3])
        self.assertEqual(result["span_fraction"],0)
        group = series([(0,0,1),(2,4,1),(4,8,1)])
        for row,pixel in zip(group["rows"],[0,16,33]):
            row["pixel_x"] = pixel
        r = numerical(self.points,group,{})
        self.assertEqual([p["method"] for p in r["predictions"]],
                         ["sampled_curve","interpolated_curve","sampled_curve","sampled_curve"])
        self.assertEqual(r["missed"],[dict(point=[3,6],reason="outside support")])
        self.assertEqual(r["span_fraction"],.5)

    def test_equal_total_assignment_cost_is_ambiguous_even_without_local_ties(self):
        # Greyscale distances give two equally good permutations. The third
        # exact label must survive the ambiguity between the other two.
        refs = [dict(rgb=[v]*3,label=str(v)) for v in (10,20)]
        groups = [series([(0,v,0)],str(v),"",[v]*3) for v in (30,40)]
        for order in (groups,groups[::-1]):
            ties = set()
            pairs,_ = assign(refs+self.reference["series"],order+[self.group],ties)
            self.assertEqual(pairs,{2:2})
            self.assertEqual(ties,{0,1})

    def test_equal_coordinates_with_distinct_observation_types_are_not_copies(self):
        other = dict(self.group,group="symbols",marker=True)
        self.assertEqual(assign(self.reference["series"],[other,self.group])[0],{})
