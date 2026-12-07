"""Portable exports also used to inspect the geometry outside Fusion."""
from dataclasses import asdict
import html
import json
import math
from pathlib import Path
from .curves import circle_through, compact_ring


def _svg_contour_from_curves(segments):
    if not segments:
        return ""
    if segments[0][0] == "circle":
        _, (cx, cy), r = segments[0]
        return (f"M {cx + r:.5f},{-cy:.5f} "
                f"A {r:.5f},{r:.5f} 0 0 0 {cx - r:.5f},{-cy:.5f} "
                f"A {r:.5f},{r:.5f} 0 0 0 {cx + r:.5f},{-cy:.5f} Z")
    out = [f"M {segments[0][1][0]:.5f},{-segments[0][1][1]:.5f}"]
    for seg in segments:
        if seg[0] == "line":
            x, y = seg[2]
            out.append(f"L {x:.5f},{-y:.5f}")
        elif seg[0] == "arc":
            a, m, b = seg[1], seg[2], seg[3]
            fitted = circle_through(a, m, b)
            if not fitted:
                out.append(f"L {b[0]:.5f},{-b[1]:.5f}")
                continue
            center, r = fitted
            ccw = ((m[0] - a[0]) * (b[1] - a[1]) - (m[1] - a[1]) * (b[0] - a[0])) > 0
            a0 = math.atan2(a[1] - center[1], a[0] - center[0])
            a1 = math.atan2(b[1] - center[1], b[0] - center[0])
            sweep = (a1 - a0) % (2.0 * math.pi) if ccw else (a0 - a1) % (2.0 * math.pi)
            large = 1 if sweep > math.pi else 0
            # SVG flips Y (-y), which reverses CCW to sweep-flag 0.
            svg_sweep = 0 if ccw else 1
            out.append(f"A {r:.5f},{r:.5f} 0 {large} {svg_sweep} {b[0]:.5f},{-b[1]:.5f}")
    return " ".join(out) + " Z"


def svg_text(result, config):
    points = [p for path in result.face_paths for p in path]
    x0, y0 = min(p[0] for p in points), min(p[1] for p in points)
    x1, y1 = max(p[0] for p in points), max(p[1] for p in points)

    def contour(path):
        out = [f"M {path[0][0]:.5f},{-path[0][1]:.5f}"]
        out += [f"L {x:.5f},{-y:.5f}" for x, y in path[1:]]
        return " ".join(out) + " Z"

    face = " ".join(contour(p) for p in result.face_paths)
    curves = getattr(result, "curves", None)
    if curves and len(curves) == len(result.holes):
        holes = " ".join(_svg_contour_from_curves(seg_list)
                         for comp in curves for seg_list in comp)
    else:
        holes = " ".join(contour(p) for component in result.holes for p in component)
    description = html.escape(json.dumps(asdict(config), ensure_ascii=False))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{x1-x0+4:.3f}mm" '
            f'height="{y1-y0+4:.3f}mm" viewBox="{x0-2} {-y1-2} {x1-x0+4} {y1-y0+4}">'
            f'<title>Lightening Lattice · {len(result.holes)} holes · {result.open_percent:.1f}%</title>'
            f'<desc>{description}</desc><path d="{face}" fill="#256d68" fill-rule="nonzero"/>'
            f'<path d="{holes}" fill="#fff" fill-rule="nonzero" stroke="#152e35" stroke-width="0.08"/>'
            '</svg>')


def write_svg(path, result, config):
    Path(path).write_text(svg_text(result, config), encoding="utf-8")


def write_dxf(path, result, config):
    """ASCII DXF in mm; arcs remain true ARC/CIRCLE entities."""
    entries = []

    def pair(code, value):
        entries.extend([str(code), str(value)])

    pair(0, "SECTION"); pair(2, "HEADER")
    pair(9, "$INSUNITS"); pair(70, 4)
    pair(0, "ENDSEC"); pair(0, "SECTION"); pair(2, "ENTITIES")
    curves = getattr(result, "curves", None)
    use_curves = bool(curves and len(curves) == len(result.holes))
    for comp_idx, component in enumerate(result.holes):
        for ring_idx, ring in enumerate(component):
            if use_curves and ring_idx < len(curves[comp_idx]):
                segs = curves[comp_idx][ring_idx]
            else:
                segs = compact_ring(ring, config.tolerance, True)
            for segment in segs:
                kind = segment[0]
                if kind == "circle":
                    pair(0, "CIRCLE"); pair(8, "LIGHTENING")
                    pair(10, segment[1][0]); pair(20, segment[1][1]); pair(40, segment[2])
                elif kind == "line":
                    pair(0, "LINE"); pair(8, "LIGHTENING")
                    pair(10, segment[1][0]); pair(20, segment[1][1])
                    pair(11, segment[2][0]); pair(21, segment[2][1])
                else:
                    a, middle, b = segment[1:]
                    fitted = circle_through(a, middle, b)
                    if not fitted:
                        pair(0, "LINE"); pair(8, "LIGHTENING")
                        pair(10, a[0]); pair(20, a[1])
                        pair(11, b[0]); pair(21, b[1])
                        continue
                    center, radius = fitted
                    cross = ((middle[0] - a[0]) * (b[1] - middle[1]) -
                             (middle[1] - a[1]) * (b[0] - middle[0]))
                    if cross < 0:
                        a, b = b, a
                    pair(0, "ARC"); pair(8, "LIGHTENING")
                    pair(10, center[0]); pair(20, center[1]); pair(40, radius)
                    pair(50, math.degrees(math.atan2(a[1] - center[1], a[0] - center[0])) % 360)
                    pair(51, math.degrees(math.atan2(b[1] - center[1], b[0] - center[0])) % 360)
    pair(0, "ENDSEC"); pair(0, "EOF")
    Path(path).write_text("\n".join(entries) + "\n", encoding="ascii")


def write_report(path, result, config):
    Path(path).write_text(json.dumps({
        "schema": 1, "config": asdict(config),
        "statistics": {"holes": len(result.holes), "face_area_mm2": result.face_area,
                       "removed_area_mm2": result.removed_area,
                       "open_percent": result.open_percent, "segments": result.segments,
                       "elapsed_seconds": result.elapsed, "opening_scale": result.opening_scale},
        "warnings": result.warnings,
        "note": "开孔率为所选面净面积上的二维估计，不等于一般三维零件的质量减重率。"
    }, ensure_ascii=False, indent=2), encoding="utf-8")
