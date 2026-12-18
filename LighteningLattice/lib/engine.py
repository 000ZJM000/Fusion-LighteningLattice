"""Host-independent, tested lightening geometry pipeline."""
from dataclasses import asdict, dataclass, field
import json
import math
import random
import time
from . import geometry as g
from .curves import (
    analytical_dilate_ring,
    apply_corners_with_poly,
    detect_circle,
    extract_primitives,
    has_analytical_self_intersection,
    primitives_area,
    sample_primitives,
)
from .patterns import PATTERNS, make_cells

CORNER_STYLES = ("fillet", "chamfer", "none")
_STAMP_TRUSS_PATTERNS = ("pocket", "custom", "circle", "slot")
_MESH_PATTERNS = (
    "hex", "triangle", "square", "diamond", "isogrid",
    "cairo", "chevron", "wave", "radial_web", "voronoi",
)


def parse_custom_avoids(raw):
    """Parse and validate JSON list of parametric custom avoid zones (mm, relative to face center)."""
    if not raw or not str(raw).strip():
        return []
    try:
        data = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"自定义避让区格式无效：{exc}") from exc
    if not isinstance(data, list):
        raise ValueError("自定义避让区必须为 JSON 数组。")
    items = []
    for index, entry in enumerate(data):
        if not isinstance(entry, dict):
            raise ValueError(f"第 {index + 1} 个自定义避让区格式无效。")
        shape = entry.get("shape")
        if shape not in ("circle", "rect"):
            raise ValueError(f"第 {index + 1} 个自定义避让区类型不支持（仅支持 circle / rect）。")
        try:
            x = float(entry.get("x", 0.0))
            y = float(entry.get("y", 0.0))
            w = float(entry.get("w", 0.0))
            h = float(entry.get("h", w))
            margin = float(entry.get("margin", 0.0))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"第 {index + 1} 个自定义避让区包含无效数字。") from exc
        if not all(math.isfinite(val) for val in (x, y, w, h, margin)):
            raise ValueError(f"第 {index + 1} 个自定义避让区数值必须为有限数。")
        if w <= 0 or (shape == "rect" and h <= 0):
            raise ValueError(f"第 {index + 1} 个自定义避让区尺寸必须大于零。")
        if margin < 0:
            raise ValueError(f"第 {index + 1} 个自定义避让区延展不能为负。")
        items.append({"shape": shape, "x": x, "y": y, "w": w, "h": h, "margin": margin})
    return items


@dataclass
class Config:
    pattern: str = "branching"
    pitch: float = 12.0
    density: float = 1.0
    web: float = 1.5
    border: float = 3.0
    hole_margin: float = 3.0
    avoid_margin: float = 3.0
    point_radius: float = 4.0
    rib_width: float = 3.0
    override_width: float = 5.0
    divider_width: float = 3.0
    angle: float = 0.0
    offset_x: float = 0.0
    offset_y: float = 0.0
    corner_style: str = "fillet"
    fillet: float = 0.8
    min_width: float = 1.0
    min_area: float = 2.0
    tolerance: float = 0.02
    aspect: float = 2.5
    seed: int = 42
    relaxation: int = 1
    partial: bool = True
    gradient: str = "none"
    gradient_strength: float = 0.5
    attractor_radius: float = 30.0
    reinforcement: float = 0.0
    reinforcement_distance: float = 12.0
    target_open: float = 0.0
    max_cells: int = 4000
    bridge_islands: bool = True
    optimal_truss: bool = False
    truss_width: float = 3.0
    ignore_construction: bool = True
    protect_holes: bool = True
    avoid_curve_margin: float = 3.0
    fill_closed_avoid_curves: bool = True
    custom_avoids: str = ""
    lock_sketch: bool = False

    def validate(self):
        for key, value in asdict(self).items():
            if isinstance(value, (int, float)) and not math.isfinite(value):
                raise ValueError(f"参数 {key} 必须是有限数值。")
        if self.pattern not in PATTERNS:
            raise ValueError("未知晶格类型。")
        if self.corner_style not in CORNER_STYLES:
            raise ValueError("未知转角倒角方式。")
        if not 0.1 <= self.pitch <= 100000 or not 0.05 <= self.density <= 20:
            raise ValueError("间距应为 0.1–100000 mm；密度倍率应为 0.05–20。")
        if not 0.05 <= self.web <= 100000:
            raise ValueError("最小枝条厚度至少为 0.05 mm。")
        for key in ("border", "hole_margin", "avoid_margin", "avoid_curve_margin", "point_radius",
                    "rib_width", "override_width", "divider_width", "truss_width", "fillet",
                    "min_width", "min_area", "reinforcement"):
            if getattr(self, key) < 0:
                raise ValueError(f"{key} 不得为负值。")
        if (self.rib_width < 0.05 or self.point_radius < 0.05
                or self.override_width < 0.05 or self.divider_width < 0.05
                or self.truss_width < 0.05):
            raise ValueError("加强筋、分割线、传力桁架、局部加厚和点保护半径至少为 0.05 mm。")
        if not 0.001 <= self.tolerance <= 0.2:
            raise ValueError("曲线公差应为 0.001–0.2 mm。")
        if self.web < 4 * self.tolerance:
            raise ValueError("枝条厚度至少应为曲线公差的 4 倍，请减小公差。")
        if not 0 <= self.gradient_strength <= 0.95:
            raise ValueError("渐变强度应为 0–0.95。")
        if self.gradient not in ("none", "x", "y", "radial", "attractor"):
            raise ValueError("未知渐变模式。")
        if self.attractor_radius <= 0 or self.reinforcement_distance <= 0:
            raise ValueError("渐变与局部加强的影响距离必须大于零。")
        if not 0 <= self.target_open <= 95:
            raise ValueError("目标开孔率应为 0（关闭）或不大于 95%。")
        if not 1.1 <= self.aspect <= 20 or not 0 <= self.relaxation <= 4:
            raise ValueError("长孔长宽比应为 1.1–20；松弛次数应为 0–4。")
        if not 100 <= self.max_cells <= 10000:
            raise ValueError("单元上限应为 100–10000。")
        if self.pattern not in ("pocket", "custom") and self.web >= self.pitch / math.sqrt(self.density):
            raise ValueError("枝条厚度不能达到或超过实际单元间距。")
        parse_custom_avoids(self.custom_avoids)


@dataclass
class Region:
    outer: list
    holes: list = field(default_factory=list)

    def paths(self):
        result = [g.oriented(g.encode(self.outer))]
        result.extend(g.oriented(g.encode(hole), False) for hole in self.holes)
        return result


@dataclass
class Scene:
    face: Region
    avoids: list = field(default_factory=list)
    avoid_curves: list = field(default_factory=list)  # (points, closed)
    avoid_points: list = field(default_factory=list)
    ribs: list = field(default_factory=list)  # (points, closed)
    overrides: list = field(default_factory=list)  # local edge/rib width override
    dividers: list = field(default_factory=list)  # custom divider curves (points, closed)
    seeds: list = field(default_factory=list)
    attractors: list = field(default_factory=list)


@dataclass
class Result:
    holes: list  # each item is [outer contour, inner contours...] in mm
    safe_paths: list
    face_paths: list
    removed_area: float
    face_area: float
    open_percent: float
    candidates: int
    segments: int
    elapsed: float
    warnings: list
    opening_scale: float = 1.0
    curves: list = field(default_factory=list)  # parallel to holes: analytical segments per ring
    protected_paths: list = field(default_factory=list)
    divider_paths: list = field(default_factory=list)
    truss_paths: list = field(default_factory=list)


class Cancelled(Exception):
    pass


def _poly_bbox(pts):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def _boxes_overlap(a, b, pad=0.0):
    return not (a[2] + pad < b[0] or b[2] + pad < a[0] or a[3] + pad < b[1] or b[3] + pad < a[1])


def _point_box_dist(pt, box):
    dx = max(box[0] - pt[0], 0.0, pt[0] - box[2])
    dy = max(box[1] - pt[1], 0.0, pt[1] - box[3])
    return math.hypot(dx, dy)


def _fast_nearest_pair(contour, boundary):
    """Subsampled nearest-pair search between two closed contours."""
    n_c = len(contour)
    n_b = len(boundary)
    step_c = max(1, n_c // 64)
    step_b = max(1, n_b // 64)
    best_dist = float("inf")
    best_i = 0
    best_pt = boundary[0]
    for i in range(0, n_c, step_c):
        pt = contour[i]
        for j in range(0, n_b, step_b):
            d = math.hypot(pt[0] - boundary[j][0], pt[1] - boundary[j][1])
            if d < best_dist:
                best_dist = d
                best_i = i
    # Refine on full boundary around the coarse contour window.
    start_i = max(0, best_i - step_c)
    end_i = min(n_c, best_i + step_c + 1)
    best = None
    for i in range(start_i, end_i):
        target, distance = g.nearest_on_path(contour[i], boundary)
        if best is None or distance < best[0]:
            best = distance, contour[i], target
    if step_c > 1 and best is not None:
        # Also verify against full contour vertices at coarse boundary stride if boundary is huge.
        return best
    if best is None:
        return None
    return best


def make_domain_full(scene, config):
    """Compute (safe_paths, protected_paths, divider_paths) in Clipper integer coordinates."""
    # Three chord tolerances protect the exact CAD edge and arc reconstruction.
    guard = 3 * config.tolerance
    prot_tol = min(config.tolerance, 0.002)
    outer = [g.oriented(g.encode(scene.face.outer))]
    safe = g.offset(outer, -config.border - guard, config.tolerance)
    protected = []
    if config.protect_holes:
        for hole in scene.face.holes:
            circ = detect_circle(hole, config.tolerance)
            if circ:
                protected.append(g.disk(circ[0], circ[1] + config.hole_margin + guard, prot_tol))
            else:
                protected += g.offset([g.oriented(g.encode(hole))], config.hole_margin + guard,
                                      prot_tol, True)
    for region in scene.avoids:
        circ = None if region.holes else detect_circle(region.outer, config.tolerance)
        if circ:
            protected.append(g.disk(circ[0], circ[1] + config.avoid_margin + guard, prot_tol))
        else:
            protected += g.offset(region.paths(), config.avoid_margin + guard, prot_tol, True)
    for points, closed in scene.avoid_curves:
        if closed and config.fill_closed_avoid_curves and len(points) >= 3:
            circ = detect_circle(points, config.tolerance)
            if circ:
                protected.append(g.disk(circ[0], circ[1] + config.avoid_margin + guard, prot_tol))
            else:
                protected += g.offset([g.oriented(g.encode(points))], config.avoid_margin + guard,
                                      prot_tol, True)
        else:
            protected += g.stroke(points, config.avoid_curve_margin + guard, prot_tol, closed)
    for point in scene.avoid_points:
        protected.append(g.disk(point, config.point_radius + config.avoid_margin + guard, prot_tol))

    custom_items = parse_custom_avoids(config.custom_avoids)
    if custom_items:
        fbox = _poly_bbox(scene.face.outer)
        fcx = 0.5 * (fbox[0] + fbox[2])
        fcy = 0.5 * (fbox[1] + fbox[3])
        for item in custom_items:
            cx, cy = fcx + item["x"], fcy + item["y"]
            if item["shape"] == "circle":
                protected.append(g.disk((cx, cy), item["w"] + item["margin"] + guard, prot_tol))
            else:
                hw, hh = item["w"] / 2.0, item["h"] / 2.0
                rect = [(cx - hw, cy - hh), (cx + hw, cy - hh),
                        (cx + hw, cy + hh), (cx - hw, cy + hh)]
                rect_enc = [g.oriented(g.encode(rect))]
                pad = item["margin"] + guard
                if pad > 0:
                    protected += g.offset(rect_enc, pad, prot_tol, True)
                else:
                    protected += rect_enc

    for points, closed in scene.ribs:
        protected += g.stroke(points, config.rib_width / 2 + guard, prot_tol, closed)
    for points, closed in scene.overrides:
        protected += g.stroke(points, config.override_width / 2 + guard, prot_tol, closed)
    protected = g.boolean(protected)

    divider_paths = []
    for points, closed in getattr(scene, "dividers", []):
        divider_paths += g.stroke(points, config.divider_width / 2 + guard, config.tolerance, closed)
    divider_paths = g.boolean(divider_paths) if divider_paths else []

    truss_paths = []
    if getattr(config, "optimal_truss", False) and protected and config.pattern in _STAMP_TRUSS_PATTERNS:
        truss_paths = _build_optimal_truss(
            scene.face.outer, g.components(protected),
            config.truss_width / 2.0 + guard, config.tolerance)

    blocked = g.boolean(protected + divider_paths + truss_paths)
    safe = g.boolean(safe, blocked, g.pc.CT_DIFFERENCE)
    return safe, protected, divider_paths, truss_paths


def _ray_segment_hit(ox, oy, dx, dy, ax, ay, bx, by):
    """Return ray parameter t > 0 where ray o + t*d intersects segment a->b, or None."""
    sx, sy = bx - ax, by - ay
    denom = dx * sy - dy * sx
    if abs(denom) < 1e-11:
        return None
    qpx, qpy = ax - ox, ay - oy
    t = (qpx * sy - qpy * sx) / denom
    u = (qpx * dy - qpy * dx) / denom
    if t > 1e-6 and -1e-7 <= u <= 1.0 + 1e-7:
        return t
    return None


def _ray_poly_hits(ox, oy, dx, dy, ring):
    hits = []
    n = len(ring)
    for i in range(n):
        a = ring[i]
        b = ring[(i + 1) % n]
        t = _ray_segment_hit(ox, oy, dx, dy, a[0], a[1], b[0], b[1])
        if t is not None:
            hits.append(t)
    hits.sort()
    return hits


def _bury_strut_end(p_edge, into_ux, into_uy, island_ccw, hw):
    """Anchor strut endpoint inside `island_ccw` so a flat butt cap never protrudes."""
    px, py = -into_uy, into_ux
    for d in (0.2, 0.4, 0.7, 1.0, 1.5, hw, hw * 1.5):
        cx, cy = p_edge[0] + d * into_ux, p_edge[1] + d * into_uy
        if (g.contains(island_ccw, (cx + hw * px, cy + hw * py))
                and g.contains(island_ccw, (cx - hw * px, cy - hw * py))
                and g.contains(island_ccw, (p_edge[0] + (d + 0.05) * into_ux, p_edge[1] + (d + 0.05) * into_uy))):
            return (cx, cy), "butt"
    for d in (hw, hw * 0.6, hw * 0.3, 0.1):
        pt = (p_edge[0] + d * into_ux, p_edge[1] + d * into_uy)
        if g.contains(island_ccw, pt):
            return pt, "round"
    return p_edge, "round"


def _build_optimal_truss(face_outer, prot_comps, truss_hw, tol=0.02):
    """Generate angularly balanced inter-island Gabriel struts + perimeter load-dispersion ribs."""
    if not prot_comps:
        return []
    outer_ccw = [g.oriented(g.encode(face_outer), True)]
    islands = []
    for comp in prot_comps:
        contour = g.decode(comp[0])
        if not any(g.contains(outer_ccw, p) for p in contour):
            continue
        cent = g.centroid(contour)
        ccw = [g.oriented(comp[0], True)]
        origin = cent
        if not g.contains(ccw, origin):
            er = g.offset(ccw, -min(truss_hw, 0.5), tol)
            if er:
                origin = g.centroid(g.decode(er[0]))
            else:
                origin = next(
                    (((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)
                     for a, b in zip(contour, contour[len(contour) // 2:])
                     if g.contains(ccw, ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5))),
                    cent,
                )
        islands.append({"comp": comp, "contour": contour, "centroid": cent,
                        "origin": origin, "ccw": ccw, "angles": []})
    if not islands:
        return []

    truss_strokes = []

    def segment_clear(p1, p2, skip_i, skip_j):
        for k in range(1, 8):
            t = k / 8.0
            pt = (p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1]))
            if not g.contains(outer_ccw, pt):
                return False
            for idx, isl in enumerate(islands):
                if idx == skip_i or idx == skip_j:
                    continue
                if g.contains(isl["ccw"], pt):
                    return False
        return True

    # Phase 1: Inter-island Gabriel-graph triangulated struts.
    n_isl = len(islands)
    for i in range(n_isl):
        for j in range(i + 1, n_isl):
            ci, cj = islands[i]["centroid"], islands[j]["centroid"]
            mx, my = 0.5 * (ci[0] + cj[0]), 0.5 * (ci[1] + cj[1])
            r2 = 0.25 * ((cj[0] - ci[0]) ** 2 + (cj[1] - ci[1]) ** 2)
            if any(((islands[k]["centroid"][0] - mx) ** 2 + (islands[k]["centroid"][1] - my) ** 2) < r2 * 0.96
                   for k in range(n_isl) if k != i and k != j):
                continue
            pair = _fast_nearest_pair(islands[i]["contour"], islands[j]["contour"])
            if not pair or pair[0] <= tol * 2.0:
                continue
            dist, pi, pj = pair
            if not segment_clear(pi, pj, i, j):
                continue
            ux, uy = (pj[0] - pi[0]) / dist, (pj[1] - pi[1]) / dist
            s_pt, cap_s = _bury_strut_end(pi, -ux, -uy, islands[i]["ccw"], truss_hw)
            e_pt, cap_e = _bury_strut_end(pj, ux, uy, islands[j]["ccw"], truss_hw)
            cap = "butt" if (cap_s == "butt" and cap_e == "butt") else "round"
            truss_strokes += g.stroke([s_pt, e_pt], truss_hw, tol, cap=cap)
            islands[i]["angles"].append(math.atan2(pj[1] - ci[1], pj[0] - ci[0]))
            islands[j]["angles"].append(math.atan2(pi[1] - cj[1], pi[0] - cj[0]))

    # Phase 2: Multi-directional angular-gap perimeter dispersion struts for each island.
    for idx, isl in enumerate(islands):
        cent = isl["origin"]
        cands = []
        for k in range(36):
            phi = math.radians(k * 10.0)
            dx, dy = math.cos(phi), math.sin(phi)
            isl_hits = _ray_poly_hits(cent[0], cent[1], dx, dy, isl["contour"])
            if not isl_hits:
                continue
            t_exit = isl_hits[-1]
            p_exit = (cent[0] + t_exit * dx, cent[1] + t_exit * dy)
            out_hits = _ray_poly_hits(p_exit[0], p_exit[1], dx, dy, face_outer)
            if not out_hits:
                isl["angles"].append(phi)
                continue
            t_out = out_hits[0]
            if t_out < truss_hw * 2.0:
                isl["angles"].append(phi)
                continue
            step_chk = min(0.5, 0.5 * t_out)
            if not g.contains(outer_ccw, (p_exit[0] + step_chk * dx, p_exit[1] + step_chk * dy)):
                continue
            hit_other = False
            for j, other in enumerate(islands):
                if j == idx:
                    continue
                oh = _ray_poly_hits(p_exit[0], p_exit[1], dx, dy, other["contour"])
                if oh and oh[0] < t_out:
                    hit_other = True
                    break
            if hit_other:
                continue
            p_out = (p_exit[0] + t_out * dx, p_exit[1] + t_out * dy)
            cands.append((phi, t_out, p_exit, p_out, dx, dy))

        added = 0
        while added < 4 and cands:
            angs = sorted(a % (2.0 * math.pi) for a in isl["angles"])
            if not angs:
                best_c = min(cands, key=lambda c: c[1])
            else:
                gaps = []
                for m in range(len(angs)):
                    a0 = angs[m]
                    a1 = angs[(m + 1) % len(angs)]
                    gap = (a1 - a0) % (2.0 * math.pi)
                    if gap <= 1e-6 and len(angs) == 1:
                        gap = 2.0 * math.pi
                    gaps.append((gap, (a0 + 0.5 * gap) % (2.0 * math.pi)))
                max_gap, gap_mid = max(gaps, key=lambda item: item[0])
                if len(angs) >= 3 and max_gap <= math.radians(130.0):
                    break
                min_clear = math.radians(42.0)
                best_c = None
                best_score = -1.0
                for cand in cands:
                    phi, length = cand[0], cand[1]
                    if any(abs((phi - a + math.pi) % (2.0 * math.pi) - math.pi) < min_clear for a in angs):
                        continue
                    diff_mid = abs((phi - gap_mid + math.pi) % (2.0 * math.pi) - math.pi)
                    if diff_mid > max(0.35 * max_gap, math.radians(35.0)):
                        continue
                    score = math.cos(diff_mid) / (max(length, 1.0) ** 0.65)
                    if score > best_score:
                        best_score = score
                        best_c = cand
                if best_c is None:
                    break
            phi, _, p_exit, p_out, dx, dy = best_c
            s_pt, cap = _bury_strut_end(p_exit, -dx, -dy, isl["ccw"], truss_hw)
            e_pt = (p_out[0] + max(truss_hw * 1.5, 1.0) * dx, p_out[1] + max(truss_hw * 1.5, 1.0) * dy)
            truss_strokes += g.stroke([s_pt, e_pt], truss_hw, tol, cap=cap)
            isl["angles"].append(phi)
            added += 1
    return g.boolean(truss_strokes) if truss_strokes else []


def _sample_rim_anchors(rim, target_k, min_sep):
    """Sample up to target_k perimeter anchors prioritizing sharp corners, then smooth subdivisions."""
    n = len(rim)
    if n < 3 or target_k <= 0:
        return []
    lens = [math.hypot(rim[(i + 1) % n][0] - rim[i][0], rim[(i + 1) % n][1] - rim[i][1]) for i in range(n)]
    perim = sum(lens)
    if perim <= 1e-6:
        return []
    corners = []
    cos_corner = math.cos(math.radians(35.0))
    for i in range(n):
        lp = lens[(i - 1) % n]
        ln = lens[i]
        if lp < 0.3 or ln < 0.3:
            continue
        p0, p1, p2 = rim[(i - 1) % n], rim[i], rim[(i + 1) % n]
        u1x, u1y = (p1[0] - p0[0]) / lp, (p1[1] - p0[1]) / lp
        u2x, u2y = (p2[0] - p1[0]) / ln, (p2[1] - p1[1]) / ln
        if u1x * u2x + u1y * u2y < cos_corner:
            if not corners or math.hypot(p1[0] - corners[-1][1][0], p1[1] - corners[-1][1][1]) >= min_sep:
                corners.append((i, p1))
    if corners and math.hypot(corners[0][1][0] - corners[-1][1][0], corners[0][1][1] - corners[-1][1][1]) < min_sep:
        if len(corners) > 1:
            corners.pop()

    if len(corners) >= 2:
        if len(corners) >= target_k:
            step = len(corners) / target_k
            return [corners[int(m * step)][1] for m in range(target_k)]
        anchors = []
        extra_budget = target_k - len(corners)
        spans = []
        c_indices = [idx for idx, _ in corners]
        for m in range(len(c_indices)):
            i0 = c_indices[m]
            i1 = c_indices[(m + 1) % len(c_indices)]
            span_pts = []
            cur = i0
            while True:
                span_pts.append(rim[cur])
                if cur == i1:
                    break
                cur = (cur + 1) % n
            slen = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(span_pts, span_pts[1:]))
            spans.append((span_pts, slen))
        total_slen = sum(s for _, s in spans) or perim
        for span_pts, slen in spans:
            anchors.append(span_pts[0])
            n_sub = round(extra_budget * slen / total_slen)
            if n_sub > 0 and slen >= min_sep * (n_sub + 1):
                cum = [0.0]
                for a, b in zip(span_pts, span_pts[1:]):
                    cum.append(cum[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
                for sub_k in range(1, n_sub + 1):
                    target_s = slen * sub_k / (n_sub + 1)
                    for ei in range(len(cum) - 1):
                        if cum[ei] <= target_s <= cum[ei + 1] and cum[ei + 1] > cum[ei]:
                            t = (target_s - cum[ei]) / (cum[ei + 1] - cum[ei])
                            anchors.append((
                                span_pts[ei][0] + t * (span_pts[ei + 1][0] - span_pts[ei][0]),
                                span_pts[ei][1] + t * (span_pts[ei + 1][1] - span_pts[ei][1]),
                            ))
                            break
        return anchors[:target_k]

    # Smooth circular / oval loop: uniform arc-length anchors.
    out = []
    targets = [perim * m / target_k for m in range(target_k)]
    acc = 0.0
    t_idx = 0
    for i in range(n):
        seg_len = lens[i]
        a, b = rim[i], rim[(i + 1) % n]
        while t_idx < target_k and targets[t_idx] <= acc + seg_len + 1e-9:
            frac = (targets[t_idx] - acc) / max(seg_len, 1e-9)
            frac = max(0.0, min(1.0, frac))
            out.append((a[0] + frac * (b[0] - a[0]), a[1] + frac * (b[1] - a[1])))
            t_idx += 1
        acc += seg_len
    return out[:target_k]


def _extract_island_anchors(face_outer, prot_comps, pitch, web, border, tol=0.02):
    """Extract 1 center anchor for compact holes or K perimeter nodes for large cutouts."""
    if not prot_comps:
        return []
    outer_ccw = [g.oriented(g.encode(face_outer), True)]
    anchors = []
    for comp in prot_comps:
        contour = g.decode(comp[0])
        if len(contour) < 3 or not any(g.contains(outer_ccw, p) for p in contour):
            continue
        ccw = [g.oriented(comp[0], True)]
        area = abs(g.area(ccw))
        perim = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(contour, contour[1:] + contour[:1]))
        r_eq = math.sqrt(area / math.pi)
        _, _, _, _, _, l1, _ = _poly_pca_axis(contour)
        cent = g.centroid(contour)
        origin = cent
        if not g.contains(ccw, origin):
            er = g.offset(ccw, -min(web * 0.5, 0.5), tol)
            if er:
                origin = g.centroid(g.decode(er[0]))
            else:
                origin = next(
                    (((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)
                     for a, b in zip(contour, contour[len(contour) // 2:])
                     if g.contains(ccw, ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5))),
                    cent,
                )
        if r_eq <= pitch * 0.55 and l1 <= pitch * 1.15:
            anchors.append({"pt": origin, "radius": max(r_eq, web), "comp": comp, "ccw": ccw, "multi": False})
        else:
            er_d = min(web * 0.5, r_eq * 0.25, 2.0)
            rim_paths = g.offset(ccw, -er_d, tol, True) if er_d > 0.05 else ccw
            rim = g.decode(rim_paths[0]) if rim_paths else contour
            target_k = max(2, min(12, round(perim / max(pitch * 0.95, 1.0))))
            pts = _sample_rim_anchors(rim, target_k, max(web * 1.5, pitch * 0.22))
            if border > 0 and len(pts) > 2:
                interior_pts = [p for p in pts if g.nearest_on_path(p, face_outer)[1] >= border * 0.5]
                if len(interior_pts) >= 2:
                    pts = interior_pts
            rad = min(r_eq, pitch * 0.45)
            for pt in pts:
                anchors.append({"pt": pt, "radius": rad, "comp": comp, "ccw": ccw, "multi": True})
    return anchors


def _poly_signed_area(pts):
    return 0.5 * sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(pts, pts[1:] + pts[:1]))


def _segs_cross_strict(a, b, c, d):
    if (max(a[0], b[0]) <= min(c[0], d[0]) + 1e-9 or max(c[0], d[0]) <= min(a[0], b[0]) + 1e-9
            or max(a[1], b[1]) <= min(c[1], d[1]) + 1e-9 or max(c[1], d[1]) <= min(a[1], b[1]) + 1e-9):
        return False
    d1 = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    d2 = (b[0] - a[0]) * (d[1] - a[1]) - (b[1] - a[1]) * (d[0] - a[0])
    d3 = (d[0] - c[0]) * (a[1] - c[1]) - (d[1] - c[1]) * (a[0] - c[0])
    d4 = (d[0] - c[0]) * (b[1] - c[1]) - (d[1] - c[1]) * (b[0] - c[0])
    return (d1 * d2 < -1e-9) and (d3 * d4 < -1e-9)


def _poly_is_simple(pts, min_area):
    n = len(pts)
    if n < 3 or _poly_signed_area(pts) < min_area:
        return False
    if n <= 3:
        return True
    if n <= 36:
        for i in range(n):
            a, b = pts[i], pts[(i + 1) % n]
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                if _segs_cross_strict(a, b, pts[j], pts[(j + 1) % n]):
                    return False
    return True


def _attract_mesh_cells(cells, anchors, config):
    """Snap and elastically relax shared lattice junctions onto structural hole anchors."""
    if not cells or not anchors:
        return cells, [], []
    pitch = config.pitch / math.sqrt(config.density)
    v_map = {}
    verts = []
    rest = []
    v_cells = []
    adj = []
    cell_vids = []
    orig_areas = []

    def get_vid(pt):
        key = (round(pt[0] * 10000), round(pt[1] * 10000))
        vid = v_map.get(key)
        if vid is None:
            vid = len(verts)
            v_map[key] = vid
            p = (float(pt[0]), float(pt[1]))
            verts.append(p)
            rest.append(p)
            v_cells.append(set())
            adj.append(set())
        return vid

    for cell in cells:
        raw_vids = [get_vid(p) for p in cell]
        c_vids = []
        for vid in raw_vids:
            if not c_vids or vid != c_vids[-1]:
                c_vids.append(vid)
        if len(c_vids) > 1 and c_vids[0] == c_vids[-1]:
            c_vids.pop()
        if len(c_vids) < 3:
            continue
        area = _poly_signed_area([verts[v] for v in c_vids])
        if abs(area) <= 1e-6:
            continue
        if area < 0:
            c_vids.reverse()
            area = -area
        ci = len(cell_vids)
        cell_vids.append(c_vids)
        orig_areas.append(area)
        m = len(c_vids)
        for k in range(m):
            u, w = c_vids[k], c_vids[(k + 1) % m]
            v_cells[u].add(ci)
            adj[u].add(w)
            adj[w].add(u)

    if not cell_vids:
        return cells, [], []

    junctions = [v for v in range(len(verts)) if len(adj[v]) >= 3]
    junc_set = set(junctions)
    if not junctions:
        return cells, [], []

    # Collect degree-2 curve chains between junctions (for curved wave/radial_web tiles)
    # and direct junction-to-junction neighbor links for relaxation and strut thickening.
    junc_adj = {v: set() for v in junctions}
    chains = {}  # (min_u, max_w, mid0) -> (u, w, mids_list, t_fracs)
    chains_by_junc = {v: [] for v in junctions}
    for c_vids in cell_vids:
        m = len(c_vids)
        j_pos = [k for k, v in enumerate(c_vids) if v in junc_set]
        if len(j_pos) < 2:
            continue
        for idx_j in range(len(j_pos)):
            p0 = j_pos[idx_j]
            p1 = j_pos[(idx_j + 1) % len(j_pos)]
            u, w = c_vids[p0], c_vids[p1]
            if u == w:
                continue
            junc_adj[u].add(w)
            junc_adj[w].add(u)
            mids = []
            cur = (p0 + 1) % m
            while cur != p1:
                mids.append(c_vids[cur])
                cur = (cur + 1) % m
            if mids:
                key = (min(u, w), max(u, w), mids[0] if u < w else mids[-1])
                if key not in chains:
                    seq = [u] + mids + [w]
                    cum = [0.0]
                    for a_i, b_i in zip(seq, seq[1:]):
                        cum.append(cum[-1] + math.hypot(rest[b_i][0] - rest[a_i][0], rest[b_i][1] - rest[a_i][1]))
                    tot = max(cum[-1], 1e-9)
                    fracs = [cum[k + 1] / tot for k in range(len(mids))]
                    entry = (u, w, mids, fracs)
                    chains[key] = entry
                    chains_by_junc[u].append(entry)
                    chains_by_junc[w].append(entry)

    def _update_chains_for(j_ids, backup=None):
        seen_c = set()
        for j in j_ids:
            for ch in chains_by_junc.get(j, ()):
                cid = id(ch)
                if cid in seen_c:
                    continue
                seen_c.add(cid)
                u, w, mids, fracs = ch
                dux, duy = verts[u][0] - rest[u][0], verts[u][1] - rest[u][1]
                dwx, dwy = verts[w][0] - rest[w][0], verts[w][1] - rest[w][1]
                for mv, t in zip(mids, fracs):
                    if backup is not None and mv not in backup:
                        backup[mv] = verts[mv]
                    verts[mv] = (
                        rest[mv][0] + (1.0 - t) * dux + t * dwx,
                        rest[mv][1] + (1.0 - t) * duy + t * dwy,
                    )

    def _touched_cells(v_ids):
        out = set()
        for v in v_ids:
            out.update(v_cells[v])
        return out

    # Phase 1: Snap closest unpinned junction onto each anchor with smooth radial field.
    max_snap = pitch * 0.78
    min_pin_dist = max(config.web * 1.2, pitch * 0.22)
    pinned = {}  # vid -> anchor
    for anchor in anchors:
        ax, ay = anchor["pt"]
        best_v = None
        best_d = max_snap
        for v in junctions:
            if v in pinned:
                continue
            d = math.hypot(verts[v][0] - ax, verts[v][1] - ay)
            if d > best_d:
                continue
            if any(math.hypot(verts[pv][0] - ax, verts[pv][1] - ay) < min_pin_dist for pv in pinned):
                continue
            best_d = d
            best_v = v
        if best_v is None:
            continue
        bx, by = verts[best_v]
        disp_x, disp_y = ax - bx, ay - by
        if math.hypot(disp_x, disp_y) < 1e-6:
            pinned[best_v] = anchor
            continue
        committed = False
        for r_inf in (pitch * 1.8, pitch * 1.15, pitch * 0.55):
            backup = {}
            moved_juncs = [best_v]
            backup[best_v] = verts[best_v]
            verts[best_v] = (ax, ay)
            if r_inf > pitch * 0.6:
                for u in junctions:
                    if u == best_v or u in pinned:
                        continue
                    du = math.hypot(verts[u][0] - bx, verts[u][1] - by)
                    if du < r_inf:
                        w = (1.0 - du / r_inf) ** 2
                        backup[u] = verts[u]
                        verts[u] = (verts[u][0] + w * disp_x, verts[u][1] + w * disp_y)
                        moved_juncs.append(u)
            _update_chains_for(moved_juncs, backup)
            affected = _touched_cells(backup.keys())
            if all(_poly_is_simple([verts[k] for k in cell_vids[ci]], orig_areas[ci] * 0.18) for ci in affected):
                pinned[best_v] = anchor
                committed = True
                break
            for v_old, pt_old in backup.items():
                verts[v_old] = pt_old
        if not committed and best_d < pitch * 0.35:
            backup = {best_v: verts[best_v]}
            verts[best_v] = (ax, ay)
            _update_chains_for([best_v], backup)
            affected = _touched_cells(backup.keys())
            if all(_poly_is_simple([verts[k] for k in cell_vids[ci]], orig_areas[ci] * 0.18) for ci in affected):
                pinned[best_v] = anchor
            else:
                for v_old, pt_old in backup.items():
                    verts[v_old] = pt_old

    if not pinned:
        return cells, [], []

    # Phase 2: Damped elastic Laplacian relaxation around pinned nodes (keeps ribs tensioned).
    relax_r = pitch * 2.8
    relax_candidates = []
    pinned_pts = [verts[pv] for pv in pinned]
    for v in junctions:
        if v in pinned or len(junc_adj[v]) < 3:
            continue
        d_pin = min(math.hypot(verts[v][0] - px, verts[v][1] - py) for px, py in pinned_pts)
        if d_pin <= relax_r:
            relax_candidates.append((v, 0.55 * (1.0 - d_pin / relax_r)))

    for _ in range(8):
        for v, alpha in relax_candidates:
            nbrs = junc_adj[v]
            if not nbrs:
                continue
            avg_x = sum(verts[u][0] for u in nbrs) / len(nbrs)
            avg_y = sum(verts[u][1] for u in nbrs) / len(nbrs)
            step = 0.45 * alpha
            cand = (verts[v][0] + step * (avg_x - verts[v][0]),
                    verts[v][1] + step * (avg_y - verts[v][1]))
            if math.hypot(cand[0] - verts[v][0], cand[1] - verts[v][1]) < 1e-4:
                continue
            backup = {v: verts[v]}
            verts[v] = cand
            _update_chains_for([v], backup)
            affected = _touched_cells(backup.keys())
            if not all(_poly_is_simple([verts[k] for k in cell_vids[ci]], orig_areas[ci] * 0.22) for ci in affected):
                for v_old, pt_old in backup.items():
                    verts[v_old] = pt_old

    # Phase 3: Collect preview highlights and optional thickening on ribs directly incident to pinned nodes.
    guard = 3 * config.tolerance
    preview_hw = max(config.truss_width, config.web) / 2.0 + guard
    extra_hw = config.truss_width / 2.0 + guard if config.truss_width > config.web + 1e-4 else 0.0
    seen_edges = set()
    truss_strokes = []
    extra_strokes = []
    chain_lookup = {}
    for ch in chains.values():
        u, w, mids, _ = ch
        chain_lookup[(u, w)] = [u] + mids + [w]
        chain_lookup[(w, u)] = [w] + list(reversed(mids)) + [u]

    for pv in pinned:
        for nv in junc_adj[pv]:
            ekey = (min(pv, nv), max(pv, nv))
            if ekey in seen_edges:
                continue
            seen_edges.add(ekey)
            seq_ids = chain_lookup.get((pv, nv), [pv, nv])
            pts_chain = [verts[k] for k in seq_ids]
            truss_strokes += g.stroke(pts_chain, preview_hw, config.tolerance, cap="round")
            if extra_hw > 0:
                extra_strokes += g.stroke(pts_chain, extra_hw, config.tolerance, cap="round")

    deformed_cells = [[verts[v] for v in c_vids] for c_vids in cell_vids]
    truss_paths = g.boolean(truss_strokes) if truss_strokes else []
    extra_rib_paths = g.boolean(extra_strokes) if extra_strokes else []
    return deformed_cells, truss_paths, extra_rib_paths


def _bridge_component_islands(comp, config):
    """Bridge any floating inner islands inside a pocket component cleanly to its outer ring."""
    if len(comp) <= 1:
        return [comp]
    hw = config.web / 2.0 + 3.0 * config.tolerance
    pending = [comp]
    done = []
    max_iters = len(comp) + 8
    iters = 0
    while pending and iters < max_iters:
        iters += 1
        cur = pending.pop(0)
        if len(cur) <= 1:
            done.append(cur)
            continue
        outer_pts = g.decode(cur[0])
        best = None
        for idx in range(1, len(cur)):
            isl_pts = g.decode(cur[idx])
            pair = _fast_nearest_pair(isl_pts, outer_pts)
            if pair and (best is None or pair[0] < best[0]):
                best = (pair[0], pair[1], pair[2], cur[idx])
        if best is None:
            done.append(cur)
            continue
        dist, p_isl, p_out, isl_ring = best
        if dist <= 1e-6:
            done.append(cur)
            continue
        ux = (p_out[0] - p_isl[0]) / dist
        uy = (p_out[1] - p_isl[1]) / dist
        isl_ccw = [g.oriented(isl_ring, True)]
        chosen_start, chosen_cap = _bury_strut_end(p_isl, -ux, -uy, isl_ccw, hw)
        p_end = (p_out[0] + max(hw * 1.5, 1.0) * ux, p_out[1] + max(hw * 1.5, 1.0) * uy)

        bridge = g.stroke([chosen_start, p_end], hw, config.tolerance, cap=chosen_cap)
        if not bridge:
            done.append(cur)
            continue
        pieces = g.components(g.boolean(cur, bridge, g.pc.CT_DIFFERENCE))
        pending.extend(pieces)
    done.extend(pending)
    return done


def make_domain(scene, config):
    safe, protected, *_ = make_domain_full(scene, config)
    return safe, protected


def opening_factor(center, box, scene, config):
    x0, y0, x1, y1 = box
    if config.gradient == "x":
        value = (center[0] - x0) / max(x1 - x0, 1e-8)
    elif config.gradient == "y":
        value = (center[1] - y0) / max(y1 - y0, 1e-8)
    elif config.gradient == "radial":
        middle = ((x0 + x1) / 2, (y0 + y1) / 2)
        value = min(1, math.dist(center, middle) / max(math.hypot(x1 - x0, y1 - y0) / 2, 1e-8))
    elif config.gradient == "attractor":
        if not scene.attractors:
            raise ValueError("吸引点渐变需要至少选择一个吸引点。")
        value = min(1, min(math.dist(center, p) for p in scene.attractors) / config.attractor_radius)
    else:
        return 1.0
    return 1 - config.gradient_strength * (1 - max(0, min(1, value)))


def _ring_segs_clean(segs, is_outer, tolerance):
    """Verify curve segments are strictly closed, non-degenerate, and topologically simple."""
    if not segs:
        return False
    if segs[0][0] == "circle":
        return segs[0][2] >= 0.02
    if len(segs) < 2:
        return False
    n = len(segs)
    min_arc_chord = max(0.02, tolerance)
    min_arc_sag = max(0.001, tolerance / 20.0)
    for k, seg in enumerate(segs):
        chord = math.hypot(seg[-1][0] - seg[1][0], seg[-1][1] - seg[1][1])
        if chord < 0.005:
            return False
        nxt = segs[(k + 1) % n]
        if math.hypot(nxt[1][0] - seg[-1][0], nxt[1][1] - seg[-1][1]) > 1e-4:
            return False
        if seg[0] == "arc":
            if chord < min_arc_chord:
                return False
            a, m, b = seg[1], seg[2], seg[3]
            cross = abs((m[0] - a[0]) * (b[1] - a[1]) - (m[1] - a[1]) * (b[0] - a[0]))
            if cross / chord < min_arc_sag:
                return False
    if has_analytical_self_intersection(segs):
        return False
    pts = sample_primitives(segs, min(tolerance, 0.015))
    if len(pts) < 3:
        return False
    enc = g.oriented(g.encode(pts), True)
    if len(enc) < 3 or abs(g.pc.Area(enc)) <= 1:
        return False
    simp = g.components([enc])
    return len(simp) == 1 and len(simp[0]) == 1


def _poly_line_segs(ring_pts, min_seg=0.005):
    """Convert a simple polygon contour into strictly closed >= min_seg line segments."""
    pts = []
    for p in ring_pts:
        pt = (float(p[0]), float(p[1]))
        if not pts or math.hypot(pt[0] - pts[-1][0], pt[1] - pts[-1][1]) >= min_seg:
            pts.append(pt)
    while len(pts) > 2 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < min_seg:
        pts.pop()
    changed = True
    while changed and len(pts) >= 4:
        changed = False
        cleaned = []
        m = len(pts)
        for i in range(m):
            a, b, c = pts[(i - 1) % m], pts[i], pts[(i + 1) % m]
            u1x, u1y = b[0] - a[0], b[1] - a[1]
            u2x, u2y = c[0] - b[0], c[1] - b[1]
            l1, l2 = math.hypot(u1x, u1y), math.hypot(u2x, u2y)
            if l1 < min_seg or l2 < min_seg:
                changed = True
                continue
            if (u1x * u2x + u1y * u2y) / (l1 * l2) < -0.98:
                changed = True
                continue
            cleaned.append(b)
        pts = cleaned
    if len(pts) < 3:
        return []
    return [("line", pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]


def _filleted_comp_rings(comp, radius, erode_tol, tolerance, min_gap=0.0):
    """Apply exact analytical morphological opening to a component and return [(segs_list, ...)]."""
    eps = min(0.01, max(0.005, tolerance * 0.4))
    eroded = g.offset(comp, -(radius + eps), erode_tol, True)
    if not eroded:
        return []
    e_comps = g.components(eroded)
    if len(e_comps) > 1:
        # Sort largest lobe first and trim subsequent eroded lobes so their +radius dilations
        # never collide across narrow waists (< 2*radius) to form sharp crescent cusp bites.
        e_comps.sort(key=lambda c: g.area(c), reverse=True)
        accepted = []
        keep_dist = 2.0 * radius + max(0.0, min_gap) + 2.0 * tolerance
        for ec in e_comps:
            if not accepted:
                accepted.append(ec)
                continue
            forbid = g.offset([r for a in accepted for r in a], keep_dist, erode_tol, True)
            trimmed = g.boolean(ec, forbid, g.pc.CT_DIFFERENCE)
            if not trimmed:
                continue
            for tc in g.components(trimmed):
                if g.area(tc) > 0.05:
                    accepted.append(tc)
        e_comps = accepted

    out = []
    for ec in e_comps:
        ring_segs = []
        ok = True
        for r_idx, ring in enumerate(ec):
            segs = analytical_dilate_ring(g.decode(ring), radius, tolerance)
            if not segs or not _ring_segs_clean(segs, r_idx == 0, tolerance):
                if r_idx == 0:
                    ok = False
                    break
                continue
            ring_segs.append(segs)
        if ok and len(ring_segs) > 1:
            encs = [g.oriented(g.encode(sample_primitives(s, min(tolerance, 0.015))), i == 0)
                    for i, s in enumerate(ring_segs)]
            if not all(len(e) >= 3 and abs(g.pc.Area(e)) > 1 for e in encs):
                ok = False
            else:
                multi = g.components(encs)
                if len(multi) != 1 or len(multi[0]) != len(ring_segs):
                    ok = False
        if ok and ring_segs:
            out.append(ring_segs)
            continue

        # Fallback to Clipper's guaranteed-simple offset result for self-touching / tricky rings.
        fb_paths = g.offset(ec, radius, erode_tol, True)
        for fc in g.components(fb_paths):
            fb_rings = []
            for r_idx, fb_ring in enumerate(fc):
                fb_pts = g.decode(fb_ring)
                segs = extract_primitives(fb_pts, tolerance)
                if not _ring_segs_clean(segs, r_idx == 0, tolerance):
                    segs = _poly_line_segs(fb_pts)
                if not segs:
                    if r_idx == 0:
                        fb_rings = []
                        break
                    continue
                fb_rings.append(segs)
            if fb_rings:
                out.append(fb_rings)
    return out


def _poly_pca_axis(poly):
    """Return (centroid, major_axis, minor_axis, u_min, u_max, l_major, l_minor)."""
    cx, cy = g.centroid(poly)
    sxx = syy = sxy = 0.0
    for x, y in poly:
        dx, dy = x - cx, y - cy
        sxx += dx * dx
        syy += dy * dy
        sxy += dx * dy
    theta = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
    e1 = (math.cos(theta), math.sin(theta))
    e2 = (-e1[1], e1[0])
    p1 = [(x - cx) * e1[0] + (y - cy) * e1[1] for x, y in poly]
    p2 = [(x - cx) * e2[0] + (y - cy) * e2[1] for x, y in poly]
    u0, u1 = min(p1), max(p1)
    v0, v1 = min(p2), max(p2)
    l1, l2 = u1 - u0, v1 - v0
    if l2 > l1:
        return (cx, cy), e2, (-e1[0], -e1[1]), v0, v1, l2, l1
    return (cx, cy), e1, e2, u0, u1, l1, l2


def _halfplane_clip_poly(ox, oy, nx, ny, shift, span):
    """Return Clipper-encoded CCW halfplane box {p : (p - o).n <= -shift}."""
    tx, ty = -ny, nx
    px, py = ox - shift * nx, oy - shift * ny
    return g.oriented(g.encode([
        (px - span * tx, py - span * ty),
        (px + span * tx, py + span * ty),
        (px + span * tx - span * nx, py + span * ty - span * ny),
        (px - span * tx - span * nx, py - span * ty - span * ny),
    ]), True)


def _angle_diff(a, b):
    """Return shortest unsigned angular separation between angles `a` and `b` in [0, pi]."""
    d = abs(a - b) % (2.0 * math.pi)
    return min(d, 2.0 * math.pi - d)


def _split_line_spans(ox, oy, nx, ny, ring, ring_ccw):
    """Return `(spans, min_end_dist)` where each span is an interior chord across `ring`."""
    tx, ty = -ny, nx
    raw_hits = []
    n = len(ring)
    for i in range(n):
        ax, ay = ring[i]
        bx, by = ring[(i + 1) % n]
        da = (ax - ox) * nx + (ay - oy) * ny
        db = (bx - ox) * nx + (by - oy) * ny
        if (da <= 1e-7 and db >= -1e-7) or (da >= -1e-7 and db <= 1e-7):
            denom = da - db
            if abs(denom) < 1e-11:
                continue
            s = da / denom
            if -1e-6 <= s <= 1.0 + 1e-6:
                sc = min(1.0, max(0.0, s))
                hx = ax + sc * (bx - ax)
                hy = ay + sc * (by - ay)
                t = (hx - ox) * tx + (hy - oy) * ty
                L = math.hypot(bx - ax, by - ay)
                end_dist = min(sc * L, (1.0 - sc) * L)
                raw_hits.append((t, hx, hy, end_dist))
    if len(raw_hits) < 2:
        return [], 0.0
    raw_hits.sort(key=lambda item: item[0])
    hits = []
    for t, hx, hy, end_dist in raw_hits:
        if hits and abs(t - hits[-1][0]) < 1e-4:
            pt, phx, phy, ped = hits[-1]
            hits[-1] = (pt, phx, phy, min(ped, end_dist))
        else:
            hits.append((t, hx, hy, end_dist))
    spans = []
    min_end = float("inf")
    ring_poly = [ring_ccw]
    for i in range(len(hits) - 1):
        t0, x0, y0, ed0 = hits[i]
        t1, x1, y1, ed1 = hits[i + 1]
        if t1 - t0 <= 1e-3:
            continue
        mid = (0.5 * (x0 + x1), 0.5 * (y0 + y1))
        if g.contains(ring_poly, mid):
            spans.append((t0, (x0, y0), ed0, t1, (x1, y1), ed1))
            if ed0 < min_end:
                min_end = ed0
            if ed1 < min_end:
                min_end = ed1
    return spans, (min_end if spans else 0.0)


def _split_midspan_clearance(ox, oy, nx, ny, ring):
    """Return minimum distance from line-ring intersection points to nearest ring vertices."""
    ring_ccw = g.oriented(g.encode(ring), True)
    _, min_end = _split_line_spans(ox, oy, nx, ny, ring, ring_ccw)
    return min_end


def _make_branching_components(safe, config, cancel=None, anchors=()):
    """Recursively split `safe` with anchor-attracted structural ribs or mid-span T-junctions."""
    rng = random.Random(config.seed)
    pitch = config.pitch / math.sqrt(config.density)
    target_area = pitch * pitch * 0.95
    min_span = pitch * 0.62
    plain_gap = config.web / 2.0 + 2.0 * config.tolerance
    anchor_gap = max(config.web, config.truss_width) / 2.0 + 2.0 * config.tolerance
    keep_min_area = max(config.min_area, 1e-6)
    min_split_area = max(keep_min_area, target_area * 0.12)
    ang_bias = math.radians(config.angle)
    rim_reach = max(config.hole_margin, config.avoid_margin, config.web) + 2.5
    truss_strips = []

    MAX_NODE_DEGREE = 4
    MIN_ANCHOR_ANGLE = math.radians(55.0)
    node_tol = min(pitch * 0.38, max(config.web * 2.4, config.fillet * 2.0, 5.5))
    anchor_degree = [0] * len(anchors)
    anchor_angles = [[] for _ in anchors]

    def _anchor_cap(a):
        return 2 if a.get("multi") else MAX_NODE_DEGREE

    init_comps = g.components(safe)
    junction_nodes = []
    for comp0 in init_comps:
        ring = g.decode(comp0[0])
        nr = len(ring)
        for i in range(nr):
            p0, p1, p2 = ring[(i - 1) % nr], ring[i], ring[(i + 1) % nr]
            v1x, v1y = p1[0] - p0[0], p1[1] - p0[1]
            v2x, v2y = p2[0] - p1[0], p2[1] - p1[1]
            l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
            if l1 > 0.5 and l2 > 0.5:
                cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))
                if cos_a < 0.906:
                    if not any(math.hypot(p1[0] - a["pt"][0], p1[1] - a["pt"][1]) <= a["radius"] + rim_reach
                               for a in anchors):
                        junction_nodes.append([p1[0], p1[1], 2])

    queue = [(comp, 0) for comp in init_comps]
    leaves = []
    idx = 0
    while queue:
        idx += 1
        if cancel and idx % 20 == 0:
            cancel()
        comp, depth = queue.pop(0)
        outer_pts = g.decode(comp[0])
        area = abs(g.area(comp))
        (cx, cy), e1, _, u_min, u_max, l1, l2 = _poly_pca_axis(outer_pts)
        stop_l = max(min_span * 1.5, 2.0 * plain_gap + config.min_width * 2.0)

        comp_ccw = [g.oriented(comp[0], True)]
        comp_box = _poly_bbox(outer_pts)
        nearby_anc_ids = []
        interior_anc = []
        rim_anc = []
        if anchors:
            hole_ccws = [[g.oriented(h, True)] for h in comp[1:]]
            for aid, a in enumerate(anchors):
                pt = a["pt"]
                if not _boxes_overlap((pt[0], pt[1], pt[0], pt[1]), comp_box,
                                      rim_reach + a["radius"] + config.web):
                    continue
                nearby_anc_ids.append(aid)
                if anchor_degree[aid] >= _anchor_cap(a):
                    continue
                if any(g.contains(hc, pt) for hc in hole_ccws) or g.contains(comp_ccw, pt):
                    interior_anc.append(aid)
                elif g.nearest_on_path(pt, outer_pts)[1] <= rim_reach + a["radius"]:
                    rim_anc.append(aid)

        must_capture_hole = len(comp) > 1 and bool(interior_anc) and area >= min_split_area * 1.5 and l1 >= stop_l
        if (((area <= target_area and l1 <= pitch * 1.45) and not must_capture_hole)
                or (area < min_split_area * 2.0 and not must_capture_hole)
                or l1 < stop_l
                or len(leaves) + len(queue) >= config.max_cells):
            leaves.append(comp)
            continue

        base_e = e1
        if depth == 0 and abs(config.angle) > 1e-3 and l1 / max(l2, 1e-6) < 1.35:
            ca_b, sa_b = math.cos(ang_bias), math.sin(ang_bias)
            base_e = (e1[0] * ca_b - e1[1] * sa_b, e1[0] * sa_b + e1[1] * ca_b)

        jitter = math.radians(rng.uniform(-24.0, 24.0))
        ca, sa = math.cos(jitter), math.sin(jitter)
        nx = base_e[0] * ca - base_e[1] * sa
        ny = base_e[0] * sa + base_e[1] * ca
        span = max(1000.0, l1 + l2 + 100.0)

        anchored_cands = []
        if interior_anc or rim_anc:
            # Tier 1: Direct anchor-to-anchor chords involving an interior anchor or spanning across `comp`.
            pair_pool = []
            interior_set = set(interior_anc)
            pool_all = interior_anc + rim_anc
            for ai in range(len(pool_all)):
                for aj in range(ai + 1, len(pool_all)):
                    id1, id2 = pool_all[ai], pool_all[aj]
                    a1, a2 = anchors[id1], anchors[id2]
                    dist = math.hypot(a2["pt"][0] - a1["pt"][0], a2["pt"][1] - a1["pt"][1])
                    if dist < max(config.web * 2.5, 4.0):
                        continue
                    has_int = (id1 in interior_set) or (id2 in interior_set)
                    mid = (0.5 * (a1["pt"][0] + a2["pt"][0]), 0.5 * (a1["pt"][1] + a2["pt"][1]))
                    if not has_int and not g.contains(comp_ccw, mid):
                        continue
                    pair_pool.append((0 if has_int else 1, dist, a1, a2))
            pair_pool.sort(key=lambda item: (item[0], item[1]))
            for _, dist, a1, a2 in pair_pool[:10]:
                dx = (a2["pt"][0] - a1["pt"][0]) / dist
                dy = (a2["pt"][1] - a1["pt"][1]) / dist
                nnx, nny = -dy, dx
                ox, oy = a1["pt"]
                hits = sum(
                    1 for aid in pool_all
                    if abs((anchors[aid]["pt"][0] - ox) * nnx + (anchors[aid]["pt"][1] - oy) * nny)
                    <= max(anchors[aid]["radius"] * 0.5, anchor_gap)
                )
                anchored_cands.append((max(2, hits), ox, oy, nnx, nny, anchor_gap))

            # Tier 2: Single-anchor hub splits through interior anchors or mid-span rim anchors.
            hub_anchors = list(interior_anc)
            for aid in rim_anc:
                a = anchors[aid]
                u_proj = (a["pt"][0] - cx) * base_e[0] + (a["pt"][1] - cy) * base_e[1]
                if u_min + 0.22 * (u_max - u_min) <= u_proj <= u_min + 0.78 * (u_max - u_min):
                    hub_anchors.append(aid)
            hub_angles = (
                0.0,
                math.radians(30.0), math.radians(-30.0),
                math.radians(60.0), math.radians(-60.0),
                math.radians(90.0),
            )
            for aid in hub_anchors[:8]:
                ox, oy = anchors[aid]["pt"]
                for da in hub_angles:
                    cad, sad = math.cos(da), math.sin(da)
                    nnx = nx * cad - ny * sad
                    nny = nx * sad + ny * cad
                    anchored_cands.append((1, ox, oy, nnx, nny, anchor_gap))

        # Tier 3: Standard mid-span T-junction fallback candidates.
        f0 = rng.uniform(0.36, 0.64)
        cand_fracs = [f0, 0.50, 1.0 - f0, 0.30, 0.70]
        plain_cands = []
        for f in cand_fracs:
            u_s = u_min + f * (u_max - u_min)
            ox = cx + u_s * base_e[0]
            oy = cy + u_s * base_e[1]
            plain_cands.append((0, ox, oy, nx, ny, plain_gap))

        plain_cands_alt = []
        u_mid = u_min + 0.50 * (u_max - u_min)
        ox_mid = cx + u_mid * base_e[0]
        oy_mid = cy + u_mid * base_e[1]
        for da_deg in (25.0, -25.0, 50.0, -50.0):
            da = math.radians(da_deg)
            cad, sad = math.cos(da), math.sin(da)
            nnx = nx * cad - ny * sad
            nny = nx * sad + ny * cad
            plain_cands_alt.append((0, ox_mid, oy_mid, nnx, nny, plain_gap))

        req_split_area = min_split_area * 0.55 if must_capture_hole else min_split_area

        def _check_cand_degrees(ox, oy, snx, sny, h_gap):
            spans, clr = _split_line_spans(ox, oy, snx, sny, outer_pts, comp_ccw[0])
            if not spans:
                return None
            tx, ty = -sny, snx
            ang_pos = math.atan2(ty, tx)
            ang_neg = math.atan2(-ty, -tx)
            anc_updates = []
            max_deg = 3

            for aid in nearby_anc_ids:
                a = anchors[aid]
                ax, ay = a["pt"]
                anc_prox = a["radius"] + h_gap + max(1.0, config.web * 0.5)
                if abs((ax - ox) * snx + (ay - oy) * sny) > anc_prox:
                    continue
                t_a = (ax - ox) * tx + (ay - oy) * ty
                pos_out = any(
                    t0 <= t_a + a["radius"] + rim_reach and t1 > t_a + max(0.5, a["radius"] * 0.5)
                    for t0, _, _, t1, _, _ in spans
                )
                neg_out = any(
                    t1 >= t_a - a["radius"] - rim_reach and t0 < t_a - max(0.5, a["radius"] * 0.5)
                    for t0, _, _, t1, _, _ in spans
                )
                new_dirs = []
                if pos_out:
                    new_dirs.append(ang_pos)
                if neg_out:
                    new_dirs.append(ang_neg)
                if not new_dirs:
                    continue
                new_deg = anchor_degree[aid] + len(new_dirs)
                if new_deg > _anchor_cap(a):
                    return None
                for ang in new_dirs:
                    if any(_angle_diff(ang, prev) < MIN_ANCHOR_ANGLE for prev in anchor_angles[aid]):
                        return None
                anc_updates.append((aid, new_dirs))
                eff_deg = new_deg + (2 if a.get("multi") else 0)
                if eff_deg > max_deg:
                    max_deg = eff_deg

            endpoints = []
            for _, p0, _, _, p1, _ in spans:
                endpoints.append(p0)
                endpoints.append(p1)

            j_hits = {}
            endpoint_updates = []
            for ex, ey in endpoints:
                if any(math.hypot(ex - anchors[aid]["pt"][0], ey - anchors[aid]["pt"][1])
                       <= anchors[aid]["radius"] + rim_reach for aid in nearby_anc_ids):
                    continue
                matched_indices = []
                nearest_ji = None
                nearest_d = float("inf")
                for ji, (jx, jy, _) in enumerate(junction_nodes):
                    d = math.hypot(ex - jx, ey - jy)
                    if d <= node_tol:
                        matched_indices.append(ji)
                        if d < nearest_d:
                            nearest_d = d
                            nearest_ji = ji
                if matched_indices:
                    for ji in matched_indices:
                        j_hits[ji] = j_hits.get(ji, 0) + 1
                        if junction_nodes[ji][2] + j_hits[ji] > MAX_NODE_DEGREE:
                            return None
                    res_deg = junction_nodes[nearest_ji][2] + j_hits[nearest_ji]
                    if res_deg > max_deg:
                        max_deg = res_deg
                    endpoint_updates.append((nearest_ji, ex, ey))
                else:
                    endpoint_updates.append((None, ex, ey))

            return clr, max_deg, anc_updates, endpoint_updates

        def _evaluate_cands(cand_list):
            best_s = None
            best_k = None
            best_strip_args = None
            best_commit = None
            for hits, ox, oy, snx, sny, h_gap in cand_list:
                deg_info = _check_cand_degrees(ox, oy, snx, sny, h_gap)
                if deg_info is None:
                    continue
                clr, max_deg, anc_updates, endpoint_updates = deg_info
                hp_l = [_halfplane_clip_poly(ox, oy, snx, sny, h_gap, span)]
                hp_r = [_halfplane_clip_poly(ox, oy, -snx, -sny, h_gap, span)]
                left_p = g.boolean(comp, hp_l, g.pc.CT_INTERSECTION)
                right_p = g.boolean(comp, hp_r, g.pc.CT_INTERSECTION)
                if not left_p or not right_p:
                    continue
                lc_all = g.components(left_p)
                rc_all = g.components(right_p)
                lc = [c for c in lc_all if abs(g.area(c)) >= keep_min_area]
                rc = [c for c in rc_all if abs(g.area(c)) >= keep_min_area]
                if (not lc or not rc
                        or max(abs(g.area(c)) for c in lc) < req_split_area
                        or max(abs(g.area(c)) for c in rc) < req_split_area):
                    continue
                la = sum(abs(g.area(c)) for c in lc)
                ra = sum(abs(g.area(c)) for c in rc)
                balance = min(la, ra) / max(la, ra, 1e-6)
                wasted = sum(abs(g.area(c)) for c in lc_all + rc_all if abs(g.area(c)) < keep_min_area)
                key = (wasted > 0.5, -hits, max_deg >= 4, round(wasted, 1), -round(balance, 2), -clr)
                if best_k is None or key < best_k:
                    best_k = key
                    best_s = (lc, rc)
                    best_strip_args = (hits, ox, oy, snx, sny, h_gap)
                    best_commit = (anc_updates, endpoint_updates)
            return best_s, best_strip_args, best_commit

        best_split, best_info, best_commit = (
            _evaluate_cands(anchored_cands) if anchored_cands else (None, None, None)
        )
        if best_split is None:
            best_split, best_info, best_commit = _evaluate_cands(plain_cands)
        if best_split is None:
            best_split, best_info, best_commit = _evaluate_cands(plain_cands_alt)
        if best_split is not None:
            if best_commit:
                anc_updates, endpoint_updates = best_commit
                for aid, new_dirs in anc_updates:
                    anchor_degree[aid] += len(new_dirs)
                    anchor_angles[aid].extend(new_dirs)
                for ji, ex, ey in endpoint_updates:
                    if ji is not None:
                        junction_nodes[ji][2] += 1
                    else:
                        junction_nodes.append([ex, ey, 3])
            if best_info and best_info[0] > 0:
                _, ox, oy, snx, sny, h_gap = best_info
                stx, sty = -sny, snx
                strip = g.stroke([(ox - span * stx, oy - span * sty),
                                  (ox + span * stx, oy + span * sty)],
                                 h_gap, config.tolerance, cap="butt")
                if strip:
                    clipped_strip = g.boolean(comp, strip, g.pc.CT_INTERSECTION)
                    if clipped_strip:
                        truss_strips.extend(clipped_strip)
            for sub in best_split[0] + best_split[1]:
                queue.append((sub, depth + 1))
        else:
            leaves.append(comp)
    truss_paths = g.boolean(truss_strips) if truss_strips else []
    return leaves, truss_paths


def _component_to_curves(comp, config, check_min_width=True, measure_only=False):
    """Apply min_width sliver filtering and exact analytical corner rounding/chamfering."""
    if check_min_width and config.min_width > 0:
        xs = [p[0] for p in comp[0]]
        ys = [p[1] for p in comp[0]]
        if ((max(xs) - min(xs)) < config.min_width * g.SCALE * 0.95
                or (max(ys) - min(ys)) < config.min_width * g.SCALE * 0.95):
            return []

    min_area = max(config.min_area, 1e-6)
    results = []

    if config.corner_style == "fillet" and config.fillet > 1e-5:
        R = config.fillet
        if check_min_width and config.min_width > 0 and R < config.min_width / 2.0:
            inner_mw = g.offset(comp, -config.min_width / 2.0, config.tolerance, True)
            if not inner_mw:
                return []
            if sum(1 for p in inner_mw if g.pc.Orientation(p)) != 1:
                sub_comps = []
                remaining = comp
                for ic in g.components(inner_mw):
                    mask = g.offset(ic, config.min_width / 2.0 + config.tolerance, config.tolerance, True)
                    piece = g.boolean(mask, remaining, g.pc.CT_INTERSECTION)
                    if piece:
                        sub_comps.extend(g.components(piece))
                        sep = g.offset(piece, config.tolerance, config.tolerance, True)
                        remaining = g.boolean(remaining, sep, g.pc.CT_DIFFERENCE)
                if not sub_comps:
                    return []
            else:
                sub_comps = [comp]
        else:
            sub_comps = [comp]

        erode_tol = min(config.tolerance, 0.002)
        min_gap = max(0.0, config.web)
        for sub in sub_comps:
            r_used = R
            comp_curve_sets = _filleted_comp_rings(sub, R, erode_tol, config.tolerance, min_gap)
            if not comp_curve_sets:
                lo, hi = 0.0, R
                for _ in range(9):
                    mid_r = 0.5 * (lo + hi)
                    if g.offset(sub, -(mid_r + erode_tol), erode_tol, True):
                        lo = mid_r
                    else:
                        hi = mid_r
                if (check_min_width and config.min_width > 0 and 2.0 * lo < config.min_width - 1e-4) or lo < 0.03:
                    continue
                r_used = lo * 0.96
                comp_curve_sets = _filleted_comp_rings(sub, r_used, erode_tol, config.tolerance, min_gap)

            for curve_rings in comp_curve_sets:
                hole_rings = []
                total_area = 0.0
                valid = True
                for ring_idx, segs in enumerate(curve_rings):
                    if measure_only:
                        ring_area = primitives_area(segs)
                    else:
                        poly_pts = sample_primitives(segs, config.tolerance)
                        if len(poly_pts) < 3:
                            if ring_idx == 0:
                                valid = False
                                break
                            continue
                        enc = g.oriented(g.encode(poly_pts), ring_idx == 0)
                        if len(enc) < 3 or abs(g.pc.Area(enc)) <= 1:
                            if ring_idx == 0:
                                valid = False
                                break
                            continue
                        ring_area = g.area([enc])
                        hole_rings.append(poly_pts)
                    if ring_idx == 0:
                        if abs(ring_area) < min_area:
                            valid = False
                            break
                        total_area += abs(ring_area)
                    else:
                        if abs(ring_area) <= 1e-6:
                            continue
                        total_area -= abs(ring_area)
                if valid and curve_rings and total_area >= min_area:
                    results.append((hole_rings, curve_rings, total_area))
        return results

    if check_min_width and config.min_width > 0:
        inner = g.offset(comp, -config.min_width / 2.0, config.tolerance, True)
        if not inner:
            return []
        # Split necks only when inward offset breaks the component into multiple outer pieces.
        if sum(1 for p in inner if g.pc.Orientation(p)) != 1:
            sub_comps = []
            remaining = comp
            for ic in g.components(inner):
                mask = g.offset(ic, config.min_width / 2.0 + config.tolerance, config.tolerance, True)
                piece = g.boolean(mask, remaining, g.pc.CT_INTERSECTION)
                if piece:
                    sub_comps.extend(g.components(piece))
                    sep = g.offset(piece, config.tolerance, config.tolerance, True)
                    remaining = g.boolean(remaining, sep, g.pc.CT_DIFFERENCE)
            if not sub_comps:
                return []
        else:
            sub_comps = [comp]
    else:
        sub_comps = [comp]

    for sub in sub_comps:
        curve_rings = []
        hole_rings = []
        total_area = 0.0
        valid = True
        for ring_idx, ring in enumerate(sub):
            pts = g.decode(ring)
            segs, poly_pts = apply_corners_with_poly(
                pts, config.corner_style, config.fillet,
                config.tolerance, is_outer=(ring_idx == 0))
            if not _ring_segs_clean(segs, ring_idx == 0, config.tolerance):
                segs = _poly_line_segs(pts)
                poly_pts = [s[1] for s in segs] if segs else []
            if not segs or len(poly_pts) < 3:
                if ring_idx == 0:
                    valid = False
                    break
                continue
            if measure_only:
                ring_area = primitives_area(segs)
            else:
                enc = g.oriented(g.encode(poly_pts), ring_idx == 0)
                if len(enc) < 3 or abs(g.pc.Area(enc)) <= 1:
                    if ring_idx == 0:
                        valid = False
                        break
                    continue
                ring_area = g.area([enc])
            if ring_idx == 0:
                if abs(ring_area) < min_area:
                    valid = False
                    break
                total_area += abs(ring_area)
            else:
                if abs(ring_area) <= 1e-6:
                    continue
                total_area -= abs(ring_area)
            curve_rings.append(segs)
            if not measure_only:
                hole_rings.append(poly_pts)
        if valid and curve_rings and total_area >= min_area:
            results.append((hole_rings, curve_rings, total_area))
    return results


def generate(scene, config=None, cancel=None, cached_domain=None):
    config = config or Config()
    config.validate()
    start = time.perf_counter()
    warnings = []
    face_paths = scene.face.paths()
    face_area = g.area(face_paths)
    if face_area <= 1e-6:
        raise ValueError("面轮廓面积为零，或轮廓方向/闭合关系无效。")

    if cached_domain is not None:
        safe, protected, divider_paths = cached_domain[:3]
        truss_paths = cached_domain[3] if len(cached_domain) > 3 else []
    else:
        safe, protected, divider_paths, truss_paths = make_domain_full(scene, config)

    if not safe:
        raise ValueError("边框与避让区域覆盖了整个面。请减小边框或避让延展。")

    safe_box = g.bounds(safe)
    box = g.bounds(face_paths)

    protected_contours = [g.decode(path) for path in protected]
    protected_boxes = [_poly_bbox(path) for path in protected_contours] if protected_contours else []

    def extra_reinforcement(center):
        if not config.reinforcement or not protected_contours:
            return 0.0
        best_dist = config.reinforcement_distance
        for path, pbox in zip(protected_contours, protected_boxes):
            if _point_box_dist(center, pbox) >= best_dist:
                continue
            d = g.nearest_on_path(center, path)[1]
            if d < best_dist:
                best_dist = d
        return config.reinforcement * max(0.0, 1.0 - best_dist / config.reinforcement_distance)

    anchors = []
    if getattr(config, "optimal_truss", False) and protected and config.pattern not in _STAMP_TRUSS_PATTERNS:
        eff_pitch = config.pitch / math.sqrt(config.density)
        anchors = _extract_island_anchors(
            scene.face.outer, g.components(protected),
            eff_pitch, config.web, config.border, config.tolerance)

    prepared = []  # list of (poly_points_outer, hole_points_list, center, factor, bbox)
    candidate_count = 0

    if config.pattern in ("custom", "branching"):
        if config.pattern == "custom":
            if not getattr(scene, "dividers", None) and not getattr(scene, "ribs", None):
                raise ValueError("自定义梁模式需要至少选择一条草图线或模型边线。")
            work_safe_comps = g.components(safe)
        else:
            work_safe_comps, branch_truss = _make_branching_components(safe, config, cancel, anchors=anchors)
            if branch_truss:
                truss_paths = branch_truss
        candidate_count = len(work_safe_comps)
        for index, comp in enumerate(work_safe_comps):
            if cancel and index % 20 == 0:
                cancel()
            outer_pts = g.decode(comp[0])
            center = g.centroid(outer_pts)
            extra = extra_reinforcement(center)
            work_comps = [comp]
            if extra > 0:
                inset_paths = g.offset(comp, -extra / 2.0, config.tolerance)
                work_comps = g.components(inset_paths) if inset_paths else []
            factor = opening_factor(center, box, scene, config)
            for wc in work_comps:
                o_pts = g.decode(wc[0])
                c_center = g.centroid(o_pts)
                h_pts = [g.decode(h) for h in wc[1:]]
                prepared.append((o_pts, h_pts, c_center, factor, _poly_bbox(o_pts)))
    else:
        avoid_arg = [(a["pt"][0], a["pt"][1], a["radius"]) for a in anchors] if anchors else ()
        cells = make_cells(box, config, scene.seeds, cancel, avoid_anchors=avoid_arg)
        if anchors and config.pattern in _MESH_PATTERNS:
            cells, mesh_truss, extra_ribs = _attract_mesh_cells(cells, anchors, config)
            if mesh_truss:
                truss_paths = mesh_truss
            if extra_ribs:
                safe = g.boolean(safe, extra_ribs, g.pc.CT_DIFFERENCE)
                if not safe:
                    raise ValueError("边框与避让区域覆盖了整个面。请减小边框或避让延展。")
                safe_box = g.bounds(safe)
        candidate_count = len(cells)
        for index, cell in enumerate(cells):
            if cancel and index % 30 == 0:
                cancel()
            cbox = _poly_bbox(cell)
            if not _boxes_overlap(cbox, safe_box):
                continue
            center = g.centroid(cell)
            extra = extra_reinforcement(center)
            inset = (config.web / 2.0 + 2.0 * config.tolerance if config.pattern != "pocket" else 0.0) + extra / 2.0
            if inset > 0:
                paths = g.offset([g.oriented(g.encode(cell))], -inset, config.tolerance)
            else:
                paths = [g.oriented(g.encode(cell))]
            factor = opening_factor(center, box, scene, config)
            for path in paths:
                pts = g.decode(path)
                prepared.append((pts, [], center, factor, _poly_bbox(pts)))

    def render(scale, measure_only=False):
        if scale <= 1e-5 or not prepared:
            return [], [], 0.0
        candidates = []
        cand_items = []
        scaled_1 = abs(scale - 1.0) <= 1e-9
        for index, (pts, inner_list, center, factor, pbox) in enumerate(prepared):
            if cancel and index % 40 == 0:
                cancel()
            size = scale * factor
            if size <= 1e-5:
                continue
            if abs(size - 1.0) <= 1e-9 and scaled_1:
                s_outer = pts
                s_inners = inner_list
                sbox = pbox
            else:
                cx, cy = center
                s_outer = [(cx + (x - cx) * size, cy + (y - cy) * size) for x, y in pts]
                s_inners = [[(cx + (x - cx) * size, cy + (y - cy) * size) for x, y in h]
                            for h in inner_list]
                sbox = (cx + (pbox[0] - cx) * size, cy + (pbox[1] - cy) * size,
                        cx + (pbox[2] - cx) * size, cy + (pbox[3] - cy) * size)
            if not _boxes_overlap(sbox, safe_box):
                continue
            enc_list = [g.oriented(g.encode(s_outer))]
            for h in s_inners:
                enc_h = g.oriented(g.encode(h), False)
                if len(enc_h) >= 3:
                    enc_list.append(enc_h)
            if len(enc_list[0]) < 3 or abs(g.pc.Area(enc_list[0])) <= 1:
                continue
            candidates.extend(enc_list)
            cand_items.append((enc_list, sbox))

        if not candidates:
            return [], [], 0.0

        if not config.partial and config.pattern not in ("custom", "branching"):
            # Batch check which candidates spill outside `safe`.
            outside_all = g.boolean(candidates, safe, g.pc.CT_DIFFERENCE)
            if outside_all:
                out_boxes = [_poly_bbox(g.decode(p)) for p in outside_all]
                filtered = []
                for enc_list, sbox in cand_items:
                    if any(_boxes_overlap(sbox, ob, 0.01) for ob in out_boxes):
                        if g.area(g.boolean(enc_list, safe, g.pc.CT_DIFFERENCE)) > 1e-6:
                            continue
                    filtered.extend(enc_list)
                candidates = filtered
                if not candidates:
                    return [], [], 0.0

        # Single batch Clipper intersection for all disjoint cells!
        clipped_tree = g.boolean(candidates, safe, g.pc.CT_INTERSECTION, tree=True)
        comps = []
        if clipped_tree:
            def _visit(node):
                if node.Contour and not node.IsHole:
                    comps.append([node.Contour] + [c.Contour for c in node.Childs if c.IsHole])
                for child in node.Childs:
                    _visit(child)
            _visit(clipped_tree)

        if config.bridge_islands and any(len(c) > 1 for c in comps):
            bridged_comps = []
            for comp in comps:
                if len(comp) > 1:
                    bridged_comps.extend(_bridge_component_islands(comp, config))
                else:
                    bridged_comps.append(comp)
            comps = bridged_comps

        holes_out = []
        curves_out = []
        total_area = 0.0
        for index, comp in enumerate(comps):
            if cancel and index % 40 == 0:
                cancel()
            converted = _component_to_curves(comp, config, check_min_width=True, measure_only=measure_only)
            for hole_rings, curve_rings, comp_area in converted:
                if not measure_only:
                    holes_out.append(hole_rings)
                    curves_out.append(curve_rings)
                total_area += comp_area
        return holes_out, curves_out, total_area

    holes, curves, removed = render(1.0)
    maximum_percent = 100.0 * removed / face_area
    scale = 1.0
    if config.target_open > 0:
        if config.target_open > maximum_percent + 0.15:
            warnings.append(f"目标开孔率 {config.target_open:.1f}% 超过当前可达上限 {maximum_percent:.1f}%；"
                            "已保留枝条/边框下限。可增大单元间距、减小枝条或减少避让。")
        elif config.target_open < maximum_percent - 0.1:
            lo, hi = 0.0, 1.0
            best = (abs(maximum_percent - config.target_open), 1.0)
            for _ in range(11):
                middle = (lo + hi) / 2.0
                _, _, t_removed = render(middle, measure_only=True)
                percent = 100.0 * t_removed / face_area
                error = abs(percent - config.target_open)
                if error < best[0]:
                    best = error, middle
                if percent < config.target_open:
                    lo = middle
                else:
                    hi = middle
            scale = best[1]
            holes, curves, removed = render(scale, measure_only=False)
            if best[0] > 0.3:
                warnings.append("最小孔面积/宽度过滤导致开孔率跳变，已选择最接近目标的结果。")

    if not holes:
        raise ValueError("没有可生成的孔。请增大单元间距、减小枝条/圆角/最小孔宽，或允许边界裁切。")
    segments = sum(len(path) for component in holes for path in component)
    if segments > 60000:
        raise ValueError(f"草图预计包含 {segments} 条线段，超过保护上限 60000。请增大间距或曲线公差。")
    if segments > 15000 and config.corner_style == "none":
        warnings.append(f"草图约有 {segments} 条离散线段；建议启用真实圆角或增大间距以提升 Fusion 性能。")
    if config.pattern == "pocket" and config.gradient != "none":
        warnings.append("大口袋模式的渐变仅作用于整个口袋尺度；局部渐变请使用晶格模式。")

    return Result(
        holes=holes,
        safe_paths=[g.decode(p) for p in safe],
        face_paths=[g.decode(p) for p in face_paths],
        removed_area=removed,
        face_area=face_area,
        open_percent=100.0 * removed / face_area,
        candidates=candidate_count,
        segments=segments,
        elapsed=time.perf_counter() - start,
        warnings=warnings,
        opening_scale=scale,
        curves=curves,
        protected_paths=protected_contours,
        divider_paths=[g.decode(p) for p in divider_paths],
        truss_paths=[g.decode(p) for p in truss_paths],
    )
