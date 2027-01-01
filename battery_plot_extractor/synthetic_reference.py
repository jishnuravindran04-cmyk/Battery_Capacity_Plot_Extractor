"""Deterministic evaluator fixtures. All source IDs and geometry are invented."""

from hashlib import sha256
import json


# A frozen digest makes changed coordinates fail the manifest join until reviewed.
REFERENCE_SHA256 = "58d71c165592668634f5828eede8333e1d99e45f1dec735f0b11f50b51bc4f0e"


def write_fixture(folder):
    panels, notes = [], []
    index = 0
    for panel, count in enumerate((3, 3, 2, 2, 2, 3, 3, 1, 1)):
        # Reuse a source and label names across panels to exercise composite keys.
        source = f"synthetic-{panel // 2 if panel < 7 else panel}.pdf"
        key = dict(paper=source, sha256=sha256(source.encode()).hexdigest(),
                   page=1, figure=1, panel="ab"[panel % 2],
                   x_unit="days" if panel % 2 else "cycles", y_unit="Ah")
        left, top = 32 + 600 * (panel % 2), 24 + panel
        series, annotations = [], []
        for lane in range(count):
            label = f"Track {lane + 1}"
            marker = index not in (10, 11)
            inline = index < 6 or index == 18
            # Six 8-point and one 7-point inline marker series. Eleven more
            # 9-point marker series are identified only by the sidecar.
            n = 8 if index < 6 else 7 if index == 18 or not marker else 9
            points = [[8 + 12*i, (385 - 42*lane - panel - i*i) / 100] for i in range(n)]
            # Five horizontal pixels per x unit and 150 vertical pixels per Ah.
            pixels = [[left + 5*x, round(top + 150*(4-y), 1)] for x, y in points]
            series.append(dict(label=label, rgb=[45+70*lane, 85, 190-55*lane],
                               marker=inline, points=points, pixels=pixels))
            annotations.append(dict(
                label=label, identity_evidence=f"Synthetic lane {lane + 1} in panel {panel}",
                score="marker" if marker else "curve", line_style="solid",
                representation="connected_markers" if marker else "continuous_curve",
                marker_shape="open circle" if marker else "none",
                needs_review=index >= 7, confidence="high" if index < 7 else "provisional"))
            index += 1
        panels.append(dict(**key, split="development" if panel < 7 else "holdout",
                           image_index=-1 if panel % 2 else 0, box=[left, top, left+550, top+300],
                           x_ticks=[[left+25, 5], [left+525, 105]],
                           y_ticks=[[top+75, 3.5], [top+225, 2.5]],
                           uncertainty_xy=[0.4, 0.01], series=series))
        notes.append(dict(**key, x_axis="bottom", y_axis="left", series=annotations))

    reference = folder / "synthetic.json"
    manifest = folder / "annotations.json"
    data = dict(version=1, provenance="Quadratic test tracks with synthetic source IDs", panels=panels)
    reference.write_bytes(json.dumps(data, sort_keys=True, separators=(",", ":")).encode())
    manifest.write_text(json.dumps(dict(version=1, benchmark_sha256=REFERENCE_SHA256,
                                        human_verified=False, panels=notes)), encoding="utf-8")
    return reference, manifest
