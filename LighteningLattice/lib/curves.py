"""Analytical polygon-to-curve conversion: true circular arcs, chamfers, and micro-segment cleanup."""
import math

_MIN_SEG = 0.002
_MAX_ARC_RADIUS = 5000.0


def circle_through(a, b, c):
    """Return ((cx, cy), radius) for three non-collinear 2D points, or None."""
    # Translate to the first point to avoid cancellation at large coordinates.
    bx, by, cx, cy = b[0] - a[0], b[1] - a[1], c[0] - a[0], c[1] - a[1]
    determinant = 2.0 * (bx * cy - by * cx)
    if abs(determinant) < 1e-10:
        return None
    b2, c2 = bx * bx + by * by, cx * cx + cy * cy
    x = a[0] + (cy * b2 - by * c2) / determinant
    y = a[1] + (bx * c2 - cx * b2) / determinant
    return (x, y), math.hypot(x - a[0], y - a[1])


def _clean_ring(path, min_seg):
    points = []
    for p in path:
        pt = (float(p[0]), float(p[1]))
        if not points or math.hypot(pt[0] - points[-1][0], pt[1] - points[-1][1]) >= min_seg:
            points.append(pt)
    while len(points) > 2 and math.hypot(points[0][0] - points[-1][0], points[0][1] - points[-1][1]) < min_seg:
        points.pop()
    return points


def _valid_arc(a, mid, b, radius, tolerance):
    if not (max(0.02, tolerance * 0.5) <= radius <= _MAX_ARC_RADIUS):
        return False
    chord = math.hypot(b[0] - a[0], b[1] - a[1])
    if chord < max(0.02, tolerance):
        return False
    if math.hypot(mid[0] - a[0], mid[1] - a[1]) < 0.005 or math.hypot(b[0] - mid[0], b[1] - mid[1]) < 0.005:
        return False
    cross = abs((mid[0] - a[0]) * (b[1] - a[1]) - (mid[1] - a[1]) * (b[0] - a[0]))
    sagitta = cross / chord
    return sagitta >= max(0.001, tolerance / 20.0)


def _kasa_circle_fit(points):
    """Algebraic least-squares circle fit; returns ((cx, cy), radius) or None."""
    n = len(points)
    if n < 3:
        return None
    mx = sum(p[0] for p in points) / n
    my = sum(p[1] for p in points) / n
    su2 = sv2 = suv = su3 = sv3 = sr2 = 0.0
    for px, py in points:
        u = px - mx
        v = py - my
        r2 = u * u + v * v
        su2 += u * u
        sv2 += v * v
        suv += u * v
        su3 += u * r2
        sv3 += v * r2
        sr2 += r2
    det = su2 * sv2 - suv * suv
    if abs(det) < 1e-12:
        return None
    a = (su3 * sv2 - sv3 * suv) / det
    b = (su2 * sv3 - suv * su3) / det
    c = sr2 / n
    r_sq = 0.25 * (a * a + b * b) + c
    if r_sq <= 1e-8:
        return None
    radius = math.sqrt(r_sq)
    if not (0.02 <= radius <= _MAX_ARC_RADIUS):
        return None
    return (mx + 0.5 * a, my + 0.5 * b), radius


def _is_full_circle(points, radial_tol):
    n = len(points)
    if n < 12:
        return None
    fitted = circle_through(points[0], points[n // 3], points[(2 * n) // 3])
    if not fitted:
        return None
    center, radius = fitted
    if not (0.02 <= radius <= _MAX_ARC_RADIUS):
        return None
    if not all(abs(math.hypot(p[0] - center[0], p[1] - center[1]) - radius) <= radial_tol for p in points):
        return None
    # Verify uniform chord directions (no sharp corners masquerading on a circle) and bounded chord sagitta.
    max_cos = math.cos(math.radians(35.0))
    max_sag = max(0.03, radial_tol * 3.0)
    r2 = radius * radius
    for i in range(n):
        p0 = points[(i - 1) % n]
        p1 = points[i]
        p2 = points[(i + 1) % n]
        dx1, dy1 = p1[0] - p0[0], p1[1] - p0[1]
        dx2, dy2 = p2[0] - p1[0], p2[1] - p1[1]
        l1, l2 = math.hypot(dx1, dy1), math.hypot(dx2, dy2)
        if l1 < 1e-8 or l2 < 1e-8:
            return None
        if (dx1 * dx2 + dy1 * dy2) / (l1 * l2) < max_cos:
            return None
        if radius - math.sqrt(max(0.0, r2 - 0.25 * l1 * l1)) > max_sag:
            return None
    refined = _kasa_circle_fit(points)
    if refined:
        rc, rr = refined
        if all(abs(math.hypot(p[0] - rc[0], p[1] - rc[1]) - rr) <= radial_tol for p in points):
            return rc, rr
    return center, radius


def detect_circle(points, tolerance=0.02):
    """Detect if a closed ring is a discretized full circle; returns (center, radius) or None."""
    cleaned = _clean_ring(points, max(0.002, min(0.01, tolerance / 4.0)))
    if len(cleaned) < 12:
        return None
    return _is_full_circle(cleaned, max(0.012, tolerance * 0.6))


def _detect_arc(points, index, radial_tol, tolerance, turn_deg=32.0, refit=False):
    """Detect a smooth circular arc starting at index; return (best_end, center, radius, ccw) or None."""
    n = len(points)
    if index + 2 >= n:
        return None
    a, b, c = points[index], points[index + 1], points[index + 2]
    dx1, dy1 = b[0] - a[0], b[1] - a[1]
    dx2, dy2 = c[0] - b[0], c[1] - b[1]
    l1, l2 = math.hypot(dx1, dy1), math.hypot(dx2, dy2)
    if l1 < 1e-8 or l2 < 1e-8:
        return None
    cos_turn_limit = math.cos(math.radians(turn_deg))
    if (dx1 * dx2 + dy1 * dy2) / (l1 * l2) < cos_turn_limit:
        return None
    if refit and index + 3 < n and (l1 < 0.8 * l2 or l1 > 1.4 * l2):
        # Defer to index+1 only when `a` itself does not lie on the continuing arc from b.
        # (Protects alternating Clipper JT_ROUND long/micro chords like 0.43mm / 0.013mm!)
        d_next = _detect_arc(points, index + 1, radial_tol, tolerance, turn_deg, refit=False)
        if d_next is not None and d_next[0] >= index + 3:
            err_a = abs(math.hypot(a[0] - d_next[1][0], a[1] - d_next[1][1]) - d_next[2])
            if err_a > radial_tol:
                return None
    # Seed circle: for short fine-discretized chords (including alternating JT_ROUND chords),
    # Kasa fit over up to 9 consecutive same-sign short vertices eliminates 3-point noise
    # without swallowing an adjacent long straight wall.
    seed_pts = [a, b, c]
    min_seed_len = min(l1, l2)
    if l1 < 2.5 and l2 < 2.5 and (l1 + l2) < 3.0 and index + 4 < n:
        sign0 = dx1 * dy2 - dy1 * dx2
        k = index + 2
        while k + 1 < n and len(seed_pts) < 9:
            p0, p1, p2 = points[k - 1], points[k], points[k + 1]
            u1x, u1y = p1[0] - p0[0], p1[1] - p0[1]
            u2x, u2y = p2[0] - p1[0], p2[1] - p1[1]
            lu1, lu2 = math.hypot(u1x, u1y), math.hypot(u2x, u2y)
            if lu1 < 1e-8 or lu2 < 1e-8 or lu2 > max(0.6, 8.0 * min_seed_len):
                break
            if (u1x * u2x + u1y * u2y) / (lu1 * lu2) < cos_turn_limit:
                break
            if sign0 * (u1x * u2y - u1y * u2x) < 0:
                break
            min_seed_len = min(min_seed_len, lu2)
            seed_pts.append(p2)
            k += 1
    fitted = _kasa_circle_fit(seed_pts) if len(seed_pts) >= 4 else circle_through(a, b, c)
    if not fitted:
        fitted = circle_through(a, b, c)
    if not fitted:
        return None
    center, radius = fitted
    if not (max(0.02, tolerance * 0.5) <= radius <= _MAX_ARC_RADIUS):
        return None
    previous_angle = math.atan2(a[1] - center[1], a[0] - center[0])
    sweep, direction = 0.0, 0
    best = None
    # Never wrap an open arc completely around to points[0] when index == 0.
    max_end = n - 1 if index == 0 else n
    for end in range(index + 1, max_end):
        p = points[end]
        if end >= index + 2:
            p_prev2, p_prev1 = points[end - 2], points[end - 1]
            ux1, uy1 = p_prev1[0] - p_prev2[0], p_prev1[1] - p_prev2[1]
            ux2, uy2 = p[0] - p_prev1[0], p[1] - p_prev1[1]
            ul1, ul2 = math.hypot(ux1, uy1), math.hypot(ux2, uy2)
            if ul1 < 1e-8 or ul2 < 1e-8 or (ux1 * ux2 + uy1 * uy2) / (ul1 * ul2) < cos_turn_limit:
                break
        err = abs(math.hypot(p[0] - center[0], p[1] - center[1]) - radius)
        if err > radial_tol:
            if refit and end >= index + 4:
                kasa = _kasa_circle_fit(points[index:end + 1])
                if not kasa:
                    break
                nc, nr = kasa
                if not (max(0.02, tolerance * 0.5) <= nr <= _MAX_ARC_RADIUS):
                    break
                if not all(abs(math.hypot(pt[0] - nc[0], pt[1] - nc[1]) - nr) <= radial_tol
                           for pt in points[index:end + 1]):
                    break
                center, radius = nc, nr
                # Recompute sweep cleanly from start to p.
                previous_angle = math.atan2(points[index][1] - center[1], points[index][0] - center[0])
                sweep = 0.0
                for k in range(index + 1, end):
                    ak = math.atan2(points[k][1] - center[1], points[k][0] - center[0])
                    sweep += (ak - previous_angle + math.pi) % (2.0 * math.pi) - math.pi
                    previous_angle = ak
            else:
                break
        elif refit and end >= index + 6 and (end - index) % 6 == 0:
            kasa = _kasa_circle_fit(points[index:end + 1])
            if kasa and max(0.02, tolerance * 0.5) <= kasa[1] <= _MAX_ARC_RADIUS:
                nc, nr = kasa
                if all(abs(math.hypot(pt[0] - nc[0], pt[1] - nc[1]) - nr) <= radial_tol
                       for pt in points[index:end + 1]):
                    center, radius = nc, nr
        angle = math.atan2(p[1] - center[1], p[0] - center[0])
        delta = (angle - previous_angle + math.pi) % (2.0 * math.pi) - math.pi
        if abs(delta) < 1e-8 or (direction and delta * direction <= 0):
            break
        if radius * (1.0 - math.cos(delta / 2.0)) > tolerance * 1.5 + radial_tol:
            break
        direction = 1 if delta > 0 else -1
        sweep += delta
        if abs(sweep) > math.pi - 1e-3:
            break
        previous_angle = angle
        if end >= index + 2:
            mid = _arc_midpoint(center, radius, points[index], p, direction > 0)
            if _valid_arc(points[index], mid, p, radius, tolerance):
                if end == index + 2 and refit:
                    if min(l1, l2) > 1e-8 and max(l1, l2) / min(l1, l2) > 3.0:
                        continue
                    # Reject accidental 2-chord polygon corners whose chord sagitta exceeds disk tolerance.
                    sag1 = radius - math.sqrt(max(0.0, radius * radius - 0.25 * l1 * l1))
                    sag2 = radius - math.sqrt(max(0.0, radius * radius - 0.25 * l2 * l2))
                    if max(sag1, sag2) > tolerance * 1.1 + 1e-4:
                        continue
                best = (end, center, radius, direction > 0)
    return best


def _arc_midpoint(center, radius, a, b, ccw):
    a0 = math.atan2(a[1] - center[1], a[0] - center[0])
    a1 = math.atan2(b[1] - center[1], b[0] - center[0])
    if ccw:
        sweep = (a1 - a0) % (2.0 * math.pi)
        mid_ang = a0 + 0.5 * sweep
    else:
        sweep = (a0 - a1) % (2.0 * math.pi)
        mid_ang = a0 - 0.5 * sweep
    return (center[0] + radius * math.cos(mid_ang), center[1] + radius * math.sin(mid_ang))


def compact_ring(path, tolerance=0.02, arcs=True):
    """Yield ('line', a, b), ('arc', a, mid, b), or ('circle', center, radius).

    Only genuinely co-circular runs are merged; this does not fit arbitrary splines.
    The resulting arc-to-chord error is bounded by the source sampling tolerance.
    """
    min_seg = max(_MIN_SEG, min(0.01, tolerance / 4.0))
    points = _clean_ring(path, min_seg)
    if len(points) < 3:
        return []
    radial_tol = max(0.0005, min(0.005, tolerance * 0.1))
    if arcs:
        full = _is_full_circle(points, max(0.0005, tolerance * 0.12))
        if full:
            return [("circle", full[0], full[1])]
    points.append(points[0])
    result = []
    index = 0
    while index < len(points) - 1:
        detected = _detect_arc(points, index, radial_tol, tolerance) if arcs else None
        if detected is not None:
            best, center, radius, ccw = detected
            mid = _arc_midpoint(center, radius, points[index], points[best], ccw)
            result.append(("arc", points[index], mid, points[best]))
            index = best
        else:
            end = index + 1
            while end + 1 < len(points):
                a, b, c = points[index], points[end], points[end + 1]
                dx, dy = c[0] - a[0], c[1] - a[1]
                length = math.hypot(dx, dy)
                if length < 1e-8:
                    break
                deviation = abs((b[0] - a[0]) * dy - (b[1] - a[1]) * dx) / length
                forward = (b[0] - a[0]) * (c[0] - b[0]) + (b[1] - a[1]) * (c[1] - b[1]) >= 0
                if deviation > 0.0002 or not forward:
                    break
                end += 1
            result.append(("line", points[index], points[end]))
            index = end
    return _stitch_segments(result, min_seg)


def _span_points(ring_pts, span):
    """Return polyline vertices for a (start, end) span in ring_pts, supporting cyclic wrap."""
    if span is None:
        return None
    s, e = span
    if s <= e:
        return ring_pts[s:e + 1]
    return ring_pts[s:-1] + ring_pts[:e + 1]


def _merge_spans(sp1, sp2, n_orig):
    """Merge two adjacent spans if contiguous in ring_pts (including wrap at 0/n_orig)."""
    if sp1 is None or sp2 is None:
        return None
    if sp1[1] == sp2[0]:
        return (sp1[0], sp2[1])
    if sp1[1] == n_orig and sp2[0] == 0:
        return (sp1[0], sp2[1])
    return None


def _absorb_arc_stubs(items, ring_pts, n_orig, tolerance):
    """Merge split co-circular arcs and absorb clipped chord stubs at arc endpoints."""
    if len(items) < 2:
        return items
    items = list(items)
    pos_tol = max(0.08, tolerance * 4.0)
    snap_line_tol = max(0.015, tolerance * 0.75)
    snap_arc_tol = max(0.04, tolerance * 2.0)
    cos_tan = math.cos(math.radians(32.0))

    # Pass 1: merge consecutive co-circular arcs with same orientation and combined sweep < pi.
    changed = True
    while changed and len(items) >= 2:
        changed = False
        for i in range(len(items)):
            j = (i + 1) % len(items)
            if i == j:
                break
            s1, sp1 = items[i]
            s2, sp2 = items[j]
            if s1[0] != "arc" or s2[0] != "arc":
                continue
            f1 = circle_through(s1[1], s1[2], s1[3])
            f2 = circle_through(s2[1], s2[2], s2[3])
            if not f1 or not f2:
                continue
            c1, r1 = f1
            c2, r2 = f2
            ccw1 = ((s1[2][0] - s1[1][0]) * (s1[3][1] - s1[1][1])
                    - (s1[2][1] - s1[1][1]) * (s1[3][0] - s1[1][0])) > 0
            ccw2 = ((s2[2][0] - s2[1][0]) * (s2[3][1] - s2[1][1])
                    - (s2[2][1] - s2[1][1]) * (s2[3][0] - s2[1][0])) > 0
            if ccw1 != ccw2 or math.hypot(c2[0] - c1[0], c2[1] - c1[1]) > pos_tol or abs(r1 - r2) > pos_tol:
                continue
            merged_span = _merge_spans(sp1, sp2, n_orig)
            pts = _span_points(ring_pts, merged_span) if merged_span else None
            if pts and len(pts) >= 3:
                kasa = _kasa_circle_fit(pts)
                c, r = kasa if kasa else (c1, r1)
            else:
                c, r = ((c1[0] + c2[0]) * 0.5, (c1[1] + c2[1]) * 0.5), (r1 + r2) * 0.5
            a0 = math.atan2(s1[1][1] - c[1], s1[1][0] - c[0])
            a1 = math.atan2(s2[3][1] - c[1], s2[3][0] - c[0])
            sweep = (a1 - a0) % (2.0 * math.pi) if ccw1 else (a0 - a1) % (2.0 * math.pi)
            if not (0.02 < sweep <= math.pi - 0.02):
                continue
            mid = _arc_midpoint(c, r, s1[1], s2[3], ccw1)
            if not _valid_arc(s1[1], mid, s2[3], r, tolerance):
                continue
            merged_item = (("arc", s1[1], mid, s2[3]), merged_span)
            if j == i + 1:
                items[i:i + 2] = [merged_item]
            else:
                items[i] = merged_item
                items.pop(j)
            changed = True
            break

    # Pass 2: absorb short clipped chord stubs immediately before or after an arc.
    def _extend_arc_check(c, r, ccw, new_a, new_b, allow_split=False):
        a0 = math.atan2(new_a[1] - c[1], new_a[0] - c[0])
        a1 = math.atan2(new_b[1] - c[1], new_b[0] - c[0])
        sweep = (a1 - a0) % (2.0 * math.pi) if ccw else (a0 - a1) % (2.0 * math.pi)
        if sweep <= 0.02:
            return None
        if sweep <= math.pi - 0.02:
            mid = _arc_midpoint(c, r, new_a, new_b, ccw)
            if not _valid_arc(new_a, mid, new_b, r, tolerance):
                return None
            return [("arc", new_a, mid, new_b)]
        if not allow_split or sweep >= 2.0 * math.pi - 0.05:
            return None
        mid_ang = a0 + 0.5 * sweep if ccw else a0 - 0.5 * sweep
        p_split = (c[0] + r * math.cos(mid_ang), c[1] + r * math.sin(mid_ang))
        mid1 = _arc_midpoint(c, r, new_a, p_split, ccw)
        mid2 = _arc_midpoint(c, r, p_split, new_b, ccw)
        if not (_valid_arc(new_a, mid1, p_split, r, tolerance)
                and _valid_arc(p_split, mid2, new_b, r, tolerance)):
            return None
        return [("arc", new_a, mid1, p_split), ("arc", p_split, mid2, new_b)]

    def _split_span(merged_span, p_split):
        if merged_span is None:
            return None, None
        s, e = merged_span
        pts_sp = _span_points(ring_pts, merged_span)
        if not pts_sp or len(pts_sp) < 3:
            return None, None
        best_offset = min(range(1, len(pts_sp) - 1),
                          key=lambda k: math.hypot(pts_sp[k][0] - p_split[0], pts_sp[k][1] - p_split[1]))
        if s <= e:
            k_abs = s + best_offset
            return (s, k_abs), (k_abs, e)
        n_tail = n_orig - s
        if best_offset < n_tail:
            k_abs = s + best_offset
            return (s, k_abs), (k_abs, e)
        k_abs = best_offset - n_tail
        return (s, k_abs), (k_abs, e)

    def _snap_neighbor(neighbor_seg, c, r, target_pt, is_prev):
        if neighbor_seg[0] == "line":
            p_a, p_b = neighbor_seg[1], neighbor_seg[2]
            u = _unit(p_b[0] - p_a[0], p_b[1] - p_a[1])
            if not u:
                return None
            cands = [pt for _, pt in _intersect_line_circle(p_a, u, c, r)]
            if not cands:
                return None
            best_pt = min(cands, key=lambda pt: math.hypot(pt[0] - target_pt[0], pt[1] - target_pt[1]))
            n_len = math.hypot(p_b[0] - p_a[0], p_b[1] - p_a[1])
            lim = snap_arc_tol if n_len <= 2.2 else snap_line_tol
            if math.hypot(best_pt[0] - target_pt[0], best_pt[1] - target_pt[1]) > lim:
                return None
            new_n = ("line", p_a, best_pt) if is_prev else ("line", best_pt, p_b)
            if math.hypot(new_n[2][0] - new_n[1][0], new_n[2][1] - new_n[1][1]) < 0.002:
                return None
            return best_pt, new_n
        fitted_n = circle_through(neighbor_seg[1], neighbor_seg[2], neighbor_seg[3])
        if not fitted_n:
            return None
        cn, rn = fitted_n
        ccw_n = ((neighbor_seg[2][0] - neighbor_seg[1][0]) * (neighbor_seg[3][1] - neighbor_seg[1][1])
                 - (neighbor_seg[2][1] - neighbor_seg[1][1]) * (neighbor_seg[3][0] - neighbor_seg[1][0])) > 0
        cands = _intersect_circle_circle(cn, rn, c, r)
        if not cands:
            return None
        best_pt = min(cands, key=lambda pt: math.hypot(pt[0] - target_pt[0], pt[1] - target_pt[1]))
        if math.hypot(best_pt[0] - target_pt[0], best_pt[1] - target_pt[1]) > snap_arc_tol:
            return None
        new_a, new_b = (neighbor_seg[1], best_pt) if is_prev else (best_pt, neighbor_seg[3])
        new_n = _extend_arc_check(cn, rn, ccw_n, new_a, new_b, allow_split=False)
        if not new_n:
            return None
        return best_pt, new_n[0]

    changed = True
    while changed and len(items) >= 3:
        changed = False
        n_items = len(items)
        for j in range(n_items):
            seg_j, sp_j = items[j]
            if seg_j[0] != "line":
                continue
            la, lb = seg_j[1], seg_j[2]
            stub_len = math.hypot(lb[0] - la[0], lb[1] - la[1])
            if stub_len < 0.02:
                continue
            u_stub = _unit(lb[0] - la[0], lb[1] - la[1])
            if not u_stub:
                continue

            # Case A: stub immediately before an arc.
            nxt_idx = (j + 1) % n_items
            prv_idx = (j - 1) % n_items
            seg_nxt, sp_nxt = items[nxt_idx]
            if seg_nxt[0] == "arc":
                fitted = circle_through(seg_nxt[1], seg_nxt[2], seg_nxt[3])
                if fitted:
                    c, r = fitted
                    ccw = ((seg_nxt[2][0] - seg_nxt[1][0]) * (seg_nxt[3][1] - seg_nxt[1][1])
                           - (seg_nxt[2][1] - seg_nxt[1][1]) * (seg_nxt[3][0] - seg_nxt[1][0])) > 0
                    max_stub = max(2.2, 3.0 * math.sqrt(2.0 * r * tolerance))
                    if stub_len <= max_stub and abs(math.hypot(la[0] - c[0], la[1] - c[1]) - r) <= pos_tol:
                        ang_b = math.atan2(seg_nxt[1][1] - c[1], seg_nxt[1][0] - c[0])
                        sign = 1.0 if ccw else -1.0
                        tan_b = (-sign * math.sin(ang_b), sign * math.cos(ang_b))
                        if u_stub[0] * tan_b[0] + u_stub[1] * tan_b[1] >= cos_tan:
                            seg_prv, sp_prv = items[prv_idx]
                            snapped = _snap_neighbor(seg_prv, c, r, la, is_prev=True)
                            new_start = snapped[0] if snapped else la
                            if abs(math.hypot(new_start[0] - c[0], new_start[1] - c[1]) - r) <= 0.005:
                                new_arcs = _extend_arc_check(c, r, ccw, new_start, seg_nxt[3], allow_split=True)
                                if new_arcs:
                                    if snapped:
                                        items[prv_idx] = (snapped[1], sp_prv)
                                    m_span = _merge_spans(sp_j, sp_nxt, n_orig)
                                    if len(new_arcs) == 1:
                                        items[nxt_idx] = (new_arcs[0], m_span)
                                    else:
                                        sp1, sp2 = _split_span(m_span, new_arcs[0][3])
                                        items[nxt_idx] = (new_arcs[0], sp1)
                                        items.insert(nxt_idx + 1, (new_arcs[1], sp2))
                                        if j > nxt_idx:
                                            j += 1
                                    items.pop(j)
                                    changed = True
                                    break

            # Case B: stub immediately after an arc.
            seg_prv, sp_prv = items[prv_idx]
            if seg_prv[0] == "arc":
                fitted = circle_through(seg_prv[1], seg_prv[2], seg_prv[3])
                if fitted:
                    c, r = fitted
                    ccw = ((seg_prv[2][0] - seg_prv[1][0]) * (seg_prv[3][1] - seg_prv[1][1])
                           - (seg_prv[2][1] - seg_prv[1][1]) * (seg_prv[3][0] - seg_prv[1][0])) > 0
                    max_stub = max(2.2, 3.0 * math.sqrt(2.0 * r * tolerance))
                    if stub_len <= max_stub and abs(math.hypot(lb[0] - c[0], lb[1] - c[1]) - r) <= pos_tol:
                        ang_a = math.atan2(seg_prv[3][1] - c[1], seg_prv[3][0] - c[0])
                        sign = 1.0 if ccw else -1.0
                        tan_a = (-sign * math.sin(ang_a), sign * math.cos(ang_a))
                        if u_stub[0] * tan_a[0] + u_stub[1] * tan_a[1] >= cos_tan:
                            snapped = _snap_neighbor(seg_nxt, c, r, lb, is_prev=False)
                            new_end = snapped[0] if snapped else lb
                            if abs(math.hypot(new_end[0] - c[0], new_end[1] - c[1]) - r) <= 0.005:
                                new_arcs = _extend_arc_check(c, r, ccw, seg_prv[1], new_end, allow_split=True)
                                if new_arcs:
                                    if snapped:
                                        items[nxt_idx] = (snapped[1], sp_nxt)
                                    m_span = _merge_spans(sp_prv, sp_j, n_orig)
                                    if len(new_arcs) == 1:
                                        items[prv_idx] = (new_arcs[0], m_span)
                                    else:
                                        sp1, sp2 = _split_span(m_span, new_arcs[0][3])
                                        items[prv_idx] = (new_arcs[0], sp1)
                                        items.insert(prv_idx + 1, (new_arcs[1], sp2))
                                        if j > prv_idx:
                                            j += 1
                                    items.pop(j)
                                    changed = True
                                    break
    return items


def _collinear_line_pair(a, b, c, max_dev=0.001):
    dx, dy = c[0] - a[0], c[1] - a[1]
    length = math.hypot(dx, dy)
    if length < 1e-8:
        return False
    dev = abs((b[0] - a[0]) * dy - (b[1] - a[1]) * dx) / length
    forward = (b[0] - a[0]) * (c[0] - b[0]) + (b[1] - a[1]) * (c[1] - b[1]) >= 0
    return dev <= max_dev and forward


def _merge_collinear_items(items, n_orig, max_dev=0.001):
    """Merge consecutive collinear line (seg, span) items including wrap-around at index 0."""
    if len(items) < 2:
        return items
    merged = []
    for seg, sp in items:
        if (merged and seg[0] == "line" and merged[-1][0][0] == "line"
                and _collinear_line_pair(merged[-1][0][1], merged[-1][0][2], seg[2], max_dev)):
            m_sp = _merge_spans(merged[-1][1], sp, n_orig)
            merged[-1] = (("line", merged[-1][0][1], seg[2]), m_sp)
        else:
            merged.append((seg, sp))
    while (len(merged) >= 2 and merged[0][0][0] == "line" and merged[-1][0][0] == "line"
           and _collinear_line_pair(merged[-1][0][1], merged[-1][0][2], merged[0][0][2], max_dev)):
        m_sp = _merge_spans(merged[-1][1], merged[0][1], n_orig)
        merged[0] = (("line", merged[-1][0][1], merged[0][0][2]), m_sp)
        merged.pop()
    return merged


def _merge_collinear_prims(prims, max_dev=0.001):
    """Merge consecutive collinear line primitives including wrap-around."""
    if len(prims) < 2 or prims[0][0] == "circle":
        return prims
    merged = []
    for seg in prims:
        if (merged and seg[0] == "line" and merged[-1][0] == "line"
                and _collinear_line_pair(merged[-1][1], merged[-1][2], seg[2], max_dev)):
            merged[-1] = ("line", merged[-1][1], seg[2])
        else:
            merged.append(seg)
    while (len(merged) >= 2 and merged[0][0] == "line" and merged[-1][0] == "line"
           and _collinear_line_pair(merged[-1][1], merged[-1][2], merged[0][2], max_dev)):
        merged[0] = ("line", merged[-1][1], merged[0][2])
        merged.pop()
    return merged


def _extract_with_spans(path, tolerance=0.02):
    """Extract base primitives together with original vertex spans from cleaned ring."""
    min_seg = 0.0005
    points = _clean_ring(path, min_seg)
    if len(points) < 3:
        return [], points
    radial_tol = max(0.004, min(0.01, tolerance * 0.25))
    full = _is_full_circle(points, max(0.012, tolerance * 0.6))
    if full:
        return [(("circle", full[0], full[1]), None)], points
    n_orig = len(points)
    ring_pts = points + [points[0]]
    result = []
    spans = []  # (start_idx, end_idx) in ring_pts
    index = 0
    while index < n_orig:
        detected = _detect_arc(ring_pts, index, radial_tol, tolerance, turn_deg=35.0, refit=True)
        if detected is not None:
            best, center, radius, ccw = detected
            mid = _arc_midpoint(center, radius, ring_pts[index], ring_pts[best], ccw)
            result.append(("arc", ring_pts[index], mid, ring_pts[best]))
            spans.append((index, best))
            index = best
        else:
            end = index + 1
            while end + 1 < len(ring_pts):
                a, b, c = ring_pts[index], ring_pts[end], ring_pts[end + 1]
                dx, dy = c[0] - a[0], c[1] - a[1]
                length = math.hypot(dx, dy)
                if length < 1e-8:
                    break
                deviation = abs((b[0] - a[0]) * dy - (b[1] - a[1]) * dx) / length
                forward = (b[0] - a[0]) * (c[0] - b[0]) + (b[1] - a[1]) * (c[1] - b[1]) >= 0
                if deviation > 0.0005 or not forward:
                    break
                end += 1
            result.append(("line", ring_pts[index], ring_pts[end]))
            spans.append((index, end))
            index = end
    stitched = _stitch_segments(result, min_seg)
    if len(stitched) == len(result):
        items = list(zip(stitched, spans))
    else:
        items = [(s, None) for s in stitched]
    items = _merge_collinear_items(items, n_orig)
    items = _absorb_arc_stubs(items, ring_pts, n_orig, tolerance)
    return items, ring_pts


def extract_primitives(path, tolerance=0.02):
    """Extract clean base lines/arcs/circle from a sampled Clipper polygon contour."""
    items, _ = _extract_with_spans(path, tolerance)
    segs = [seg for seg, _ in items]
    if len(segs) >= 2 and segs[0][0] != "circle":
        segs = _merge_collinear_prims(_stitch_segments(segs, 0.005))
        segs = _stitch_segments(segs, 0.005)
    return segs


def _resnap_arc(seg, new_start=None, new_end=None, max_r_dev=0.01):
    """Re-snap an arc's start/end endpoint onto a junction while keeping true circle geometry."""
    a, m, b = seg[1], seg[2], seg[3]
    fitted = circle_through(a, m, b)
    if not fitted:
        return None
    center, r = fitted
    p0 = new_start if new_start is not None else a
    p1 = new_end if new_end is not None else b
    if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) < 0.005:
        return None
    if abs(math.hypot(p0[0] - center[0], p0[1] - center[1]) - r) > max_r_dev:
        return None
    if abs(math.hypot(p1[0] - center[0], p1[1] - center[1]) - r) > max_r_dev:
        return None
    ccw = ((m[0] - a[0]) * (b[1] - a[1]) - (m[1] - a[1]) * (b[0] - a[0])) > 0
    a0 = math.atan2(p0[1] - center[1], p0[0] - center[0])
    a1 = math.atan2(p1[1] - center[1], p1[0] - center[0])
    sweep = (a1 - a0) % (2.0 * math.pi) if ccw else (a0 - a1) % (2.0 * math.pi)
    if not (0.002 < sweep <= math.pi - 0.01):
        return None
    mid = _arc_midpoint(center, r, p0, p1, ccw)
    if not _valid_arc(p0, mid, p1, r, 0.02):
        return None
    return ("arc", p0, mid, p1)


def _join_pair(seg_prev, seg_next, snap_tol):
    """Close gap between two consecutive segments; returns (updated_prev, updated_next)."""
    p_end = seg_prev[-1]
    p_next = seg_next[1]
    if p_end == p_next:
        return seg_prev, seg_next
    if seg_prev[0] == "line" and seg_next[0] == "arc":
        return ("line", seg_prev[1], p_next), seg_next
    if seg_prev[0] == "arc" and seg_next[0] == "line":
        return seg_prev, ("line", p_end, seg_next[2])
    if seg_prev[0] == "line" and seg_next[0] == "line":
        return ("line", seg_prev[1], p_next), seg_next
    # Both arcs: snap tiny <= snap_tol discrepancies via their shared midpoint.
    if math.hypot(p_next[0] - p_end[0], p_next[1] - p_end[1]) <= snap_tol:
        pm = (0.5 * (p_end[0] + p_next[0]), 0.5 * (p_end[1] + p_next[1]))
        rp = _resnap_arc(seg_prev, new_end=pm)
        rn = _resnap_arc(seg_next, new_start=pm)
        if rp is not None and rn is not None:
            return rp, rn
    return seg_prev, seg_next


def _stitch_segments(segments, min_seg):
    """Ensure consecutive segments share exact endpoints and have no degenerate zero-length lines."""
    if not segments or segments[0][0] == "circle":
        return segments
    snap_tol = max(min_seg, 0.005)
    cleaned = [
        seg for seg in segments
        if math.hypot(seg[-1][0] - seg[1][0], seg[-1][1] - seg[1][1]) >= min_seg
    ]
    if len(cleaned) < 2:
        return cleaned if cleaned else segments
    for _pass in range(2):
        n = len(cleaned)
        for i in range(n):
            nxt_i = (i + 1) % n
            cleaned[i], cleaned[nxt_i] = _join_pair(cleaned[i], cleaned[nxt_i], snap_tol)
        # Drop any lines that collapsed below min_seg after endpoint snapping and re-join neighbors.
        filtered = []
        for seg in cleaned:
            if seg[0] == "line" and math.hypot(seg[2][0] - seg[1][0], seg[2][1] - seg[1][1]) < min_seg:
                continue
            filtered.append(seg)
        if len(filtered) < 2:
            break
        cleaned = filtered
    n = len(cleaned)
    for i in range(n):
        nxt_i = (i + 1) % n
        cleaned[i], cleaned[nxt_i] = _join_pair(cleaned[i], cleaned[nxt_i], snap_tol)
    return cleaned


def _unit(dx, dy):
    length = math.hypot(dx, dy)
    if length < 1e-12:
        return None
    return dx / length, dy / length


def _prim_info(seg):
    if seg[0] == "line":
        a, b = seg[1], seg[2]
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        u = _unit(b[0] - a[0], b[1] - a[1])
        return {"kind": "line", "a": a, "b": b, "len": length, "u_start": u, "u_end": u}
    a, m, b = seg[1], seg[2], seg[3]
    fitted = circle_through(a, m, b)
    if not fitted:
        length = math.hypot(b[0] - a[0], b[1] - a[1])
        u = _unit(b[0] - a[0], b[1] - a[1])
        return {"kind": "line", "a": a, "b": b, "len": length, "u_start": u, "u_end": u}
    center, radius = fitted
    ccw = ((m[0] - a[0]) * (b[1] - a[1]) - (m[1] - a[1]) * (b[0] - a[0])) > 0
    a0 = math.atan2(a[1] - center[1], a[0] - center[0])
    a1 = math.atan2(b[1] - center[1], b[0] - center[0])
    sweep = (a1 - a0) % (2.0 * math.pi) if ccw else (a0 - a1) % (2.0 * math.pi)
    arc_len = radius * sweep
    sign = 1.0 if ccw else -1.0
    u_start = (-sign * math.sin(a0), sign * math.cos(a0))
    u_end = (-sign * math.sin(a1), sign * math.cos(a1))
    return {"kind": "arc", "a": a, "m": m, "b": b, "center": center, "r": radius,
            "ccw": ccw, "a0": a0, "sweep": sweep, "len": arc_len,
            "u_start": u_start, "u_end": u_end}


def _intersect_line_circle(p0, d, c, r):
    """Return list of (t, point) intersections between ray/line p0 + t*d and circle (c, r)."""
    fx, fy = p0[0] - c[0], p0[1] - c[1]
    b = 2.0 * (fx * d[0] + fy * d[1])
    cc = fx * fx + fy * fy - r * r
    disc = b * b - 4.0 * cc
    if disc < -1e-9:
        return []
    disc = max(0.0, disc)
    sq = math.sqrt(disc)
    out = []
    for t in ((-b - sq) / 2.0, (-b + sq) / 2.0):
        out.append((t, (p0[0] + t * d[0], p0[1] + t * d[1])))
    return out


def _intersect_circle_circle(c1, r1, c2, r2):
    dx, dy = c2[0] - c1[0], c2[1] - c1[1]
    d = math.hypot(dx, dy)
    if d < 1e-9 or d > r1 + r2 + 1e-7 or d < abs(r1 - r2) - 1e-7:
        return []
    a = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d)
    h2 = max(0.0, r1 * r1 - a * a)
    h = math.sqrt(h2)
    px = c1[0] + a * dx / d
    py = c1[1] + a * dy / d
    rx = -dy * h / d
    ry = dx * h / d
    pts = [(px + rx, py + ry)]
    if h > 1e-9:
        pts.append((px - rx, py - ry))
    return pts


def _project_on_prim(info, center):
    """Project fillet center onto primitive; return (trim_from_start, trim_from_end, point) or None."""
    if info["kind"] == "line":
        a, b = info["a"], info["b"]
        u = info["u_start"]
        s = (center[0] - a[0]) * u[0] + (center[1] - a[1]) * u[1]
        if not (0.005 < s < info["len"] - 0.005):
            return None
        pt = (a[0] + s * u[0], a[1] + s * u[1])
        return s, info["len"] - s, pt
    c, r, ccw = info["center"], info["r"], info["ccw"]
    ang = math.atan2(center[1] - c[1], center[0] - c[0])
    if ccw:
        da = (ang - info["a0"]) % (2.0 * math.pi)
    else:
        da = (info["a0"] - ang) % (2.0 * math.pi)
    if not (0.005 / r < da < info["sweep"] - 0.005 / r):
        return None
    s = da * r
    pt = (c[0] + r * math.cos(ang), c[1] + r * math.sin(ang))
    return s, info["len"] - s, pt


def _mixed_fillet_corner(prev_info, curr_info, vertex, R, tolerance, max_prev=None, max_curr=None):
    """Compute exact tangent fillet circle for Line-Arc, Arc-Line, or Arc-Arc convex corner."""
    def offset_rep(info):
        if info["kind"] == "line":
            u = info["u_start"]
            n_left = (-u[1], u[0])
            p0 = (info["a"][0] + R * n_left[0], info["a"][1] + R * n_left[1])
            return ("line", p0, u)
        r_off = info["r"] - R if info["ccw"] else info["r"] + R
        if r_off <= 0.02:
            return None
        return ("circle", info["center"], r_off)

    o1 = offset_rep(prev_info)
    o2 = offset_rep(curr_info)
    if not o1 or not o2:
        return None
    if o1[0] == "line" and o2[0] == "circle":
        cands = [pt for _, pt in _intersect_line_circle(o1[1], o1[2], o2[1], o2[2])]
    elif o1[0] == "circle" and o2[0] == "line":
        cands = [pt for _, pt in _intersect_line_circle(o2[1], o2[2], o1[1], o1[2])]
    elif o1[0] == "circle" and o2[0] == "circle":
        cands = _intersect_circle_circle(o1[1], o1[2], o2[1], o2[2])
    else:
        return None
    if not cands:
        return None
    lim_p = prev_info["len"] - 0.005 if max_prev is None else min(max_prev, prev_info["len"] - 0.005)
    lim_c = curr_info["len"] - 0.005 if max_curr is None else min(max_curr, curr_info["len"] - 0.005)
    if lim_p <= 0.005 or lim_c <= 0.005:
        return None
    # Pick candidate closest to corner vertex that projects cleanly onto both primitives.
    cands.sort(key=lambda pt: math.hypot(pt[0] - vertex[0], pt[1] - vertex[1]))
    for fc in cands:
        p1 = _project_on_prim(prev_info, fc)
        p2 = _project_on_prim(curr_info, fc)
        if not p1 or not p2:
            continue
        t_prev_end = p1[1]
        t_curr_start = p2[0]
        if t_prev_end <= 0.005 or t_curr_start <= 0.005:
            continue
        if t_prev_end > lim_p or t_curr_start > lim_c:
            continue
        T1, T2 = p1[2], p2[2]
        # Verify fillet arc runs CCW (inward convex cut) from T1 to T2 with sweep <= pi.
        a1 = math.atan2(T1[1] - fc[1], T1[0] - fc[0])
        a2 = math.atan2(T2[1] - fc[1], T2[0] - fc[0])
        sweep = (a2 - a1) % (2.0 * math.pi)
        if not (0.02 < sweep < math.pi - 1e-3):
            continue
        mid = (fc[0] + R * math.cos(a1 + 0.5 * sweep), fc[1] + R * math.sin(a1 + 0.5 * sweep))
        if not _valid_arc(T1, mid, T2, R, tolerance):
            continue
        return t_prev_end, t_curr_start, ("arc", T1, mid, T2)
    return None


def _solve_mixed_fillet(prev_info, curr_info, vertex, target_r, tolerance, max_prev, max_curr):
    """Find largest mixed-corner fillet radius <= target_r fitting within (max_prev, max_curr)."""
    res = _mixed_fillet_corner(prev_info, curr_info, vertex, target_r, tolerance, max_prev, max_curr)
    if res is not None:
        return res
    if target_r <= 0.03:
        return None
    lo, hi = 0.03, target_r
    best = None
    for _ in range(8):
        mid_r = 0.5 * (lo + hi)
        trial = _mixed_fillet_corner(prev_info, curr_info, vertex, mid_r, tolerance, max_prev, max_curr)
        if trial is not None:
            best = trial
            lo = mid_r
        else:
            hi = mid_r
    return best


def _safe_mixed_chamfer(prev_info, curr_info, t_c):
    """Compute straight bevel between two primitives without cutting into CW obstacle arcs."""
    if t_c < 0.01:
        return None
    p1 = _point_on_prim_from_start(prev_info, prev_info["len"] - t_c)
    p2 = _point_on_prim_from_start(curr_info, t_c)
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    l2 = dx * dx + dy * dy
    if l2 < 0.0001:
        return None
    for adj in (prev_info, curr_info):
        if adj["kind"] == "arc" and not adj["ccw"]:
            c = adj["center"]
            t_proj = max(0.0, min(1.0, ((c[0] - p1[0]) * dx + (c[1] - p1[1]) * dy) / l2))
            dist = math.hypot(c[0] - (p1[0] + t_proj * dx), c[1] - (p1[1] + t_proj * dy))
            if dist < adj["r"] - 1e-6:
                return None
    return ("line", p1, p2)


def _point_on_prim_from_start(info, s):
    if info["kind"] == "line":
        u = info["u_start"]
        return (info["a"][0] + s * u[0], info["a"][1] + s * u[1])
    c, r, ccw = info["center"], info["r"], info["ccw"]
    da = s / r
    ang = info["a0"] + da if ccw else info["a0"] - da
    return (c[0] + r * math.cos(ang), c[1] + r * math.sin(ang))


def _trim_shifted_concave(prev_s, curr_s, tolerance):
    """Trim two intersecting concave shifted primitives (including arc junctions) to their exact crossing."""
    p_end = prev_s[2] if prev_s[0] == "line" else prev_s[3]
    p_start = curr_s[1]
    if prev_s[0] == "line" and curr_s[0] == "line":
        ax, ay = prev_s[1]
        bx, by = prev_s[2]
        cx, cy = curr_s[1]
        dx, dy = curr_s[2]
        rx, ry = bx - ax, by - ay
        sx, sy = dx - cx, dy - cy
        det = rx * sy - ry * sx
        if abs(det) <= 1e-9:
            return None
        t = ((cx - ax) * sy - (cy - ay) * sx) / det
        px, py = ax + t * rx, ay + t * ry
        if math.hypot(px - p_end[0], py - p_end[1]) >= 0.25 or math.hypot(px - p_start[0], py - p_start[1]) >= 0.25:
            return None
        p_int = (px, py)
        if math.hypot(p_int[0] - ax, p_int[1] - ay) < 0.005 or math.hypot(dx - p_int[0], dy - p_int[1]) < 0.005:
            return None
        return (
            ("line", prev_s[1], p_int, prev_s[3], prev_s[4], prev_s[5], prev_s[6]),
            ("line", p_int, curr_s[2], curr_s[3], curr_s[4], curr_s[5], curr_s[6]),
        )

    def _geom(s):
        if s[0] == "line":
            u = _unit(s[2][0] - s[1][0], s[2][1] - s[1][1])
            return ("line", s[1], u) if u else None
        fc = circle_through(s[1], s[2], s[3])
        return ("circle", fc[0], fc[1]) if fc else None

    g1, g2 = _geom(prev_s), _geom(curr_s)
    if not g1 or not g2:
        return None
    if g1[0] == "line" and g2[0] == "circle":
        cands = [pt for _, pt in _intersect_line_circle(g1[1], g1[2], g2[1], g2[2])]
    elif g1[0] == "circle" and g2[0] == "line":
        cands = [pt for _, pt in _intersect_line_circle(g2[1], g2[2], g1[1], g1[2])]
    elif g1[0] == "circle" and g2[0] == "circle":
        cands = _intersect_circle_circle(g1[1], g1[2], g2[1], g2[2])
    else:
        return None
    ref = (0.5 * (p_end[0] + p_start[0]), 0.5 * (p_end[1] + p_start[1]))
    cands.sort(key=lambda pt: math.hypot(pt[0] - ref[0], pt[1] - ref[1]))
    for p_int in cands:
        if math.hypot(p_int[0] - p_end[0], p_int[1] - p_end[1]) >= 0.25:
            continue
        if math.hypot(p_int[0] - p_start[0], p_int[1] - p_start[1]) >= 0.25:
            continue
        if prev_s[0] == "line":
            ux, uy = prev_s[2][0] - prev_s[1][0], prev_s[2][1] - prev_s[1][1]
            if (p_int[0] - prev_s[1][0]) * ux + (p_int[1] - prev_s[1][1]) * uy <= 0:
                continue
            if math.hypot(p_int[0] - prev_s[1][0], p_int[1] - prev_s[1][1]) < 0.005:
                continue
            new_prev = ("line", prev_s[1], p_int, prev_s[3], prev_s[4], prev_s[5], prev_s[6])
        else:
            rp = _resnap_arc(("arc", prev_s[1], prev_s[2], prev_s[3]), new_end=p_int)
            if rp is None:
                continue
            new_prev = ("arc", rp[1], rp[2], rp[3], prev_s[4], prev_s[5], prev_s[6], prev_s[7])
        if curr_s[0] == "line":
            ux, uy = curr_s[2][0] - curr_s[1][0], curr_s[2][1] - curr_s[1][1]
            if (curr_s[2][0] - p_int[0]) * ux + (curr_s[2][1] - p_int[1]) * uy <= 0:
                continue
            if math.hypot(curr_s[2][0] - p_int[0], curr_s[2][1] - p_int[1]) < 0.005:
                continue
            new_curr = ("line", p_int, curr_s[2], curr_s[3], curr_s[4], curr_s[5], curr_s[6])
        else:
            rn = _resnap_arc(("arc", curr_s[1], curr_s[2], curr_s[3]), new_start=p_int)
            if rn is None:
                continue
            new_curr = ("arc", rn[1], rn[2], rn[3], curr_s[4], curr_s[5], curr_s[6], curr_s[7])
        return new_prev, new_curr
    return None


def _collapse_z_folds(segs, max_fold_len=0.35):
    """Collapse short 180-deg fold-back Z-glitches introduced near pinched eroded vertices."""
    if not segs or segs[0][0] == "circle":
        return segs
    segs = list(segs)
    max_passes = len(segs) * 2
    passes = 0
    while len(segs) >= 3 and passes < max_passes:
        passes += 1
        infos = [_prim_info(s) for s in segs]
        n = len(segs)
        removed = False
        for i in range(n):
            seg = segs[i]
            ii = infos[i]
            if seg[0] != "line" or ii["len"] >= max_fold_len or not ii["u_start"]:
                continue
            prev_idx = (i - 1) % n
            next_idx = (i + 1) % n
            ip = infos[prev_idx]
            inx = infos[next_idx]
            dot_p = (ip["u_end"][0] * ii["u_start"][0] + ip["u_end"][1] * ii["u_start"][1]) if ip["u_end"] else 1.0
            dot_n = (ii["u_end"][0] * inx["u_start"][0] + ii["u_end"][1] * inx["u_start"][1]) if inx["u_start"] else 1.0
            if dot_p >= -0.90 and dot_n >= -0.90:
                continue
            prev_seg = segs[prev_idx]
            next_seg = segs[next_idx]
            updated = False
            if prev_seg[0] == "line" and next_seg[0] == "line" and ip["u_end"] and inx["u_start"]:
                dot_pn = ip["u_end"][0] * inx["u_start"][0] + ip["u_end"][1] * inx["u_start"][1]
                ax, ay = prev_seg[1]
                bx, by = prev_seg[2]
                cx, cy = next_seg[1]
                dx, dy = next_seg[2]
                if dot_pn > 0.99:
                    # Nearly collinear flanking walls: bridge gap directly and let collinear merge simplify.
                    lat = abs((cx - ax) * ip["u_end"][1] - (cy - ay) * ip["u_end"][0])
                    if lat < 0.05:
                        segs[next_idx] = ("line", prev_seg[2], next_seg[2])
                        updated = True
                if not updated:
                    rx, ry = bx - ax, by - ay
                    sx, sy = dx - cx, dy - cy
                    det = rx * sy - ry * sx
                    if abs(det) > 1e-9:
                        t = ((cx - ax) * sy - (cy - ay) * sx) / det
                        px, py = ax + t * rx, ay + t * ry
                        if (math.hypot(px - bx, py - by) < 0.5 and math.hypot(px - cx, py - cy) < 0.5
                                and (px - ax) * ip["u_end"][0] + (py - ay) * ip["u_end"][1] >= 0.005
                                and (dx - px) * inx["u_start"][0] + (dy - py) * inx["u_start"][1] >= 0.005):
                            segs[prev_idx] = ("line", prev_seg[1], (px, py))
                            segs[next_idx] = ("line", (px, py), next_seg[2])
                            updated = True
                if not updated:
                    if ip["len"] >= inx["len"]:
                        segs[next_idx] = ("line", prev_seg[2], next_seg[2])
                    else:
                        segs[prev_idx] = ("line", prev_seg[1], next_seg[1])
                    updated = True
            elif prev_seg[0] == "arc" and next_seg[0] == "line":
                segs[next_idx] = ("line", prev_seg[-1], next_seg[2])
                updated = True
            elif prev_seg[0] == "line" and next_seg[0] == "arc":
                segs[prev_idx] = ("line", prev_seg[1], next_seg[1])
                updated = True
            elif prev_seg[0] == "arc" and next_seg[0] == "arc":
                fp = circle_through(prev_seg[1], prev_seg[2], prev_seg[3])
                fn = circle_through(next_seg[1], next_seg[2], next_seg[3])
                if fp and fn:
                    cands = _intersect_circle_circle(fp[0], fp[1], fn[0], fn[1])
                    ref = (0.5 * (prev_seg[-1][0] + next_seg[1][0]), 0.5 * (prev_seg[-1][1] + next_seg[1][1]))
                    cands.sort(key=lambda pt: math.hypot(pt[0] - ref[0], pt[1] - ref[1]))
                    for pt in cands:
                        if math.hypot(pt[0] - prev_seg[-1][0], pt[1] - prev_seg[-1][1]) < 0.25 and math.hypot(pt[0] - next_seg[1][0], pt[1] - next_seg[1][1]) < 0.25:
                            rp = _resnap_arc(prev_seg, new_end=pt)
                            rn = _resnap_arc(next_seg, new_start=pt)
                            if rp is not None and rn is not None:
                                segs[prev_idx] = rp
                                segs[next_idx] = rn
                                updated = True
                                break
                if not updated and math.hypot(next_seg[1][0] - prev_seg[-1][0], next_seg[1][1] - prev_seg[-1][1]) <= 0.01:
                    pm = (0.5 * (prev_seg[-1][0] + next_seg[1][0]), 0.5 * (prev_seg[-1][1] + next_seg[1][1]))
                    rp = _resnap_arc(prev_seg, new_end=pm)
                    rn = _resnap_arc(next_seg, new_start=pm)
                    if rp is not None and rn is not None:
                        segs[prev_idx] = rp
                        segs[next_idx] = rn
                        updated = True
            if updated:
                segs.pop(i)
                removed = True
                break
        if not removed:
            break
    if len(segs) >= 2:
        segs = _merge_collinear_prims(segs, max_dev=0.005)
        segs = _stitch_segments(segs, 0.005)
    return segs


def analytical_dilate_ring(ring_pts_mm, radius, tolerance=0.02):
    """Analytically dilate (+radius) a CCW-outer or CW-inner eroded ring.

    Each straight edge shifts right (outward to material) by `radius`; convex
    corners expand into exact CCW circular arcs of radius `radius`; CCW arcs grow
    to `r + radius` and CW obstacle arcs shrink to `r - radius` (collapsing to a
    concave vertex marker when `r - radius <= 0.02`).
    """
    if len(ring_pts_mm) < 3 or radius <= 1e-5:
        return None
    extract_tol = min(tolerance, 0.01)
    items, _ = _extract_with_spans(ring_pts_mm, extract_tol)
    if not items:
        return None
    prims = [seg for seg, _ in items]
    if prims[0][0] == "circle":
        _, c, r = prims[0]
        twice_area = sum(a[0] * b[1] - b[0] * a[1]
                         for a, b in zip(ring_pts_mm, ring_pts_mm[1:] + ring_pts_mm[:1]))
        new_r = r + radius if twice_area > 0 else r - radius
        if new_r <= 0.02:
            return None
        return [("circle", c, new_r)]

    prims = _merge_collinear_prims(prims)
    infos = [_prim_info(s) for s in prims]
    shifted = []  # tuples ending with (v_start, v_end, n_start, n_end)
    for info in infos:
        if info["kind"] == "line":
            u = info["u_start"]
            if not u or info["len"] < 1e-6:
                continue
            nr = (u[1], -u[0])
            p0 = (info["a"][0] + radius * nr[0], info["a"][1] + radius * nr[1])
            p1 = (info["b"][0] + radius * nr[0], info["b"][1] + radius * nr[1])
            shifted.append(("line", p0, p1, info["a"], info["b"], nr, nr))
        else:
            c, r, ccw = info["center"], info["r"], info["ccw"]
            new_r = r + radius if ccw else r - radius
            a0 = info["a0"]
            sweep = info["sweep"]
            a1 = a0 + sweep if ccw else a0 - sweep
            n0 = (math.cos(a0), math.sin(a0)) if ccw else (-math.cos(a0), -math.sin(a0))
            n1 = (math.cos(a1), math.sin(a1)) if ccw else (-math.cos(a1), -math.sin(a1))
            if new_r <= 0.02:
                # Sharp concave pocket corner that rounded during erosion collapses back to vertex c.
                shifted.append(("point", c, c, info["a"], info["b"], n0, n1))
                continue
            p0 = (c[0] + new_r * math.cos(a0), c[1] + new_r * math.sin(a0))
            p1 = (c[0] + new_r * math.cos(a1), c[1] + new_r * math.sin(a1))
            mid = _arc_midpoint(c, new_r, p0, p1, ccw)
            if _valid_arc(p0, mid, p1, new_r, tolerance):
                shifted.append(("arc", p0, mid, p1, info["a"], info["b"], n0, n1))
            elif math.hypot(p1[0] - p0[0], p1[1] - p0[1]) >= 0.002:
                shifted.append(("line", p0, p1, info["a"], info["b"], n0, n1))

    if not any(s[0] != "point" for s in shifted):
        return None

    out = []
    m = len(shifted)
    for i in range(m):
        prev_s = shifted[(i - 1) % m]
        curr_s = shifted[i]
        p_end = prev_s[2] if prev_s[0] in ("line", "point") else prev_s[3]
        p_start = curr_s[1]
        v_prev = prev_s[-3]
        v_curr = curr_s[-4]
        n_in = prev_s[-1]
        n_out = curr_s[-2]
        if prev_s[0] != "point" and curr_s[0] != "point" and math.hypot(v_prev[0] - v_curr[0], v_prev[1] - v_curr[1]) < 0.05:
            cross_n = n_in[0] * n_out[1] - n_in[1] * n_out[0]
            a0 = math.atan2(n_in[1], n_in[0])
            a1 = math.atan2(n_out[1], n_out[0])
            sweep = (a1 - a0) % (2.0 * math.pi)
            if cross_n > 0.005 and 0.01 < sweep <= math.pi + 1e-4:
                if sweep <= math.pi - 0.01:
                    mid = (v_curr[0] + radius * math.cos(a0 + 0.5 * sweep),
                           v_curr[1] + radius * math.sin(a0 + 0.5 * sweep))
                    if _valid_arc(p_end, mid, p_start, radius, tolerance):
                        out.append(("arc", p_end, mid, p_start))
                else:
                    h = 0.5 * sweep
                    pm = (v_curr[0] + radius * math.cos(a0 + h), v_curr[1] + radius * math.sin(a0 + h))
                    m1 = (v_curr[0] + radius * math.cos(a0 + 0.5 * h), v_curr[1] + radius * math.sin(a0 + 0.5 * h))
                    m2 = (v_curr[0] + radius * math.cos(a0 + 1.5 * h), v_curr[1] + radius * math.sin(a0 + 1.5 * h))
                    if _valid_arc(p_end, m1, pm, radius, tolerance) and _valid_arc(pm, m2, p_start, radius, tolerance):
                        out.append(("arc", p_end, m1, pm))
                        out.append(("arc", pm, m2, p_start))
            elif cross_n < -0.005:
                trimmed_pair = _trim_shifted_concave(prev_s, curr_s, tolerance)
                if trimmed_pair is not None:
                    new_prev, curr_s = trimmed_pair
                    if out and out[-1][0] in ("line", "arc"):
                        out[-1] = new_prev[:3] if new_prev[0] == "line" else new_prev[:4]
                    elif i == 0:
                        shifted[-1] = new_prev
        elif out and math.hypot(p_start[0] - out[-1][-1][0], p_start[1] - out[-1][-1][1]) >= 0.005:
            # Tiny bridge only if collinear/forward; reject backward steps that cross neighbors.
            gap_v = (p_start[0] - out[-1][-1][0], p_start[1] - out[-1][-1][1])
            u_prev = _prim_info(out[-1])["u_end"]
            u_bridge = _unit(gap_v[0], gap_v[1])
            if curr_s[0] != "point" and u_prev and u_bridge and (u_prev[0] * u_bridge[0] + u_prev[1] * u_bridge[1]) >= -0.3:
                out.append(("line", out[-1][-1], p_start))

        if curr_s[0] == "line":
            out.append(("line", curr_s[1], curr_s[2]))
        elif curr_s[0] == "arc":
            out.append(("arc", curr_s[1], curr_s[2], curr_s[3]))

    if len(out) < 2:
        return None
    stitched = _stitch_segments(out, 0.005)
    stitched = _collapse_z_folds(stitched)
    if len(stitched) < 2:
        return None
    for idx_s, seg in enumerate(stitched):
        a_pt = seg[-1]
        b_pt = stitched[(idx_s + 1) % len(stitched)][1]
        if math.hypot(b_pt[0] - a_pt[0], b_pt[1] - a_pt[1]) > 1e-4:
            return None
        if math.hypot(seg[-1][0] - seg[1][0], seg[-1][1] - seg[1][1]) < 0.005:
            return None
        if seg[0] == "arc":
            fc = circle_through(seg[1], seg[2], seg[3])
            if not fc or not _valid_arc(seg[1], seg[2], seg[3], fc[1], tolerance):
                return None
    if has_analytical_self_intersection(stitched):
        return None
    return stitched


def _point_on_prim_interior(info, pt, end_tol=1e-4):
    """Return True if pt lies strictly in the interior of primitive `info`."""
    if (math.hypot(pt[0] - info["a"][0], pt[1] - info["a"][1]) <= end_tol
            or math.hypot(pt[0] - info["b"][0], pt[1] - info["b"][1]) <= end_tol):
        return False
    if info["kind"] == "line":
        u = info["u_start"]
        if not u:
            return False
        s = (pt[0] - info["a"][0]) * u[0] + (pt[1] - info["a"][1]) * u[1]
        if not (end_tol < s < info["len"] - end_tol):
            return False
        return math.hypot(pt[0] - (info["a"][0] + s * u[0]), pt[1] - (info["a"][1] + s * u[1])) <= 1e-4
    c, r = info["center"], info["r"]
    if abs(math.hypot(pt[0] - c[0], pt[1] - c[1]) - r) > 1e-4:
        return False
    ang = math.atan2(pt[1] - c[1], pt[0] - c[0])
    da = (ang - info["a0"]) % (2.0 * math.pi) if info["ccw"] else (info["a0"] - ang) % (2.0 * math.pi)
    ang_tol = end_tol / max(r, 1e-6)
    return ang_tol < da < info["sweep"] - ang_tol


def _prim_bbox(info):
    if info["kind"] == "line":
        a, b = info["a"], info["b"]
        return min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])
    c, r = info["center"], info["r"]
    xs = [info["a"][0], info["m"][0], info["b"][0]]
    ys = [info["a"][1], info["m"][1], info["b"][1]]
    for ang, px, py in ((0.0, c[0] + r, c[1]), (0.5 * math.pi, c[0], c[1] + r),
                        (math.pi, c[0] - r, c[1]), (-0.5 * math.pi, c[0], c[1] - r)):
        da = (ang - info["a0"]) % (2.0 * math.pi) if info["ccw"] else (info["a0"] - ang) % (2.0 * math.pi)
        if 0.0 <= da <= info["sweep"]:
            xs.append(px)
            ys.append(py)
    return min(xs), min(ys), max(xs), max(ys)


def has_analytical_self_intersection(segs):
    """Return True if exact analytical segments self-intersect, exceed 180 deg, or fold back."""
    if not segs:
        return True
    if segs[0][0] == "circle":
        return False
    if len(segs) < 2:
        return True
    infos = [_prim_info(s) for s in segs]
    for info in infos:
        if info["kind"] == "arc" and info["sweep"] > math.pi - 1e-3:
            return True
    n = len(infos)
    for i in range(n):
        ii = infos[i]
        ij = infos[(i + 1) % n]
        u_end, u_next = ii["u_end"], ij["u_start"]
        if u_end and u_next:
            dot = u_end[0] * u_next[0] + u_end[1] * u_next[1]
            if dot < -0.995 or (dot < -0.98 and min(ii["len"], ij["len"]) < 0.5):
                return True
    bboxes = [_prim_bbox(info) for info in infos]
    for i in range(n):
        bi = bboxes[i]
        ii = infos[i]
        for j in range(i + 1, n):
            bj = bboxes[j]
            if bi[2] + 1e-3 < bj[0] or bj[2] + 1e-3 < bi[0] or bi[3] + 1e-3 < bj[1] or bj[3] + 1e-3 < bi[1]:
                continue
            ij = infos[j]
            cands = []
            if ii["kind"] == "line" and ij["kind"] == "line":
                ax, ay = ii["a"]
                bx, by = ii["b"]
                cx, cy = ij["a"]
                dx, dy = ij["b"]
                rx, ry = bx - ax, by - ay
                sx, sy = dx - cx, dy - cy
                det = rx * sy - ry * sx
                if abs(det) > 1e-10:
                    t = ((cx - ax) * sy - (cy - ay) * sx) / det
                    cands.append((ax + t * rx, ay + t * ry))
            elif ii["kind"] == "line" and ij["kind"] == "arc":
                if ii["u_start"]:
                    cands = [pt for _, pt in _intersect_line_circle(ii["a"], ii["u_start"], ij["center"], ij["r"])]
            elif ii["kind"] == "arc" and ij["kind"] == "line":
                if ij["u_start"]:
                    cands = [pt for _, pt in _intersect_line_circle(ij["a"], ij["u_start"], ii["center"], ii["r"])]
            else:
                cands = _intersect_circle_circle(ii["center"], ii["r"], ij["center"], ij["r"])
            for pt in cands:
                if _point_on_prim_interior(ii, pt) and _point_on_prim_interior(ij, pt):
                    return True
    return False


def apply_corners_with_poly(path, corner_style="fillet", radius=0.0, tolerance=0.02, is_outer=True):
    """Return (analytical_segments, safe_polygon_points).

    analytical_segments uses true circular arcs/circles/lines for CAD export.
    safe_polygon_points preserves original Clipper vertices along pre-existing
    boundary arcs so polygon containment matches Clipper's discretized domain.
    """
    items, ring_pts = _extract_with_spans(path, tolerance)
    if not items:
        return [], list(path)
    if items[0][0][0] == "circle":
        return [items[0][0]], ring_pts
    prims = [seg for seg, _ in items]
    spans = [span for _, span in items]
    if corner_style == "none" or radius <= 1e-5 or len(prims) < 2:
        return prims, ring_pts[:-1] if len(ring_pts) > 3 else list(path)

    infos = [_prim_info(s) for s in prims]
    n = len(infos)
    # Corner i sits between infos[i - 1] and infos[i].
    corner_specs = [None] * n  # None or (trim_prev_end, trim_curr_start, kind_or_seg)
    sin_min = math.sin(math.radians(2.0))

    for i in range(n):
        prev_info = infos[(i - 1) % n]
        curr_info = infos[i]
        t_in = prev_info["u_end"]
        t_out = curr_info["u_start"]
        if not t_in or not t_out:
            continue
        cross = t_in[0] * t_out[1] - t_in[1] * t_out[0]
        dot = t_in[0] * t_out[0] + t_in[1] * t_out[1]
        if cross <= sin_min or dot < -0.999:
            continue  # Concave, nearly collinear, or hairpin: leave intact.

        if prev_info["kind"] == "line" and curr_info["kind"] == "line":
            u1 = (-t_in[0], -t_in[1])
            u2 = t_out
            cos_theta = max(-0.999999, min(0.999999, u1[0] * u2[0] + u1[1] * u2[1]))
            theta = math.acos(cos_theta)
            tan_half = math.tan(theta / 2.0)
            if tan_half < 1e-6:
                continue
            t_req = radius / tan_half if corner_style == "fillet" else radius
            if t_req >= 0.01:
                corner_specs[i] = ("line_line", t_req, t_req, theta, u1, u2)
        else:
            vertex = curr_info["a"]
            if corner_style == "fillet":
                res = _solve_mixed_fillet(prev_info, curr_info, vertex, radius, tolerance,
                                          prev_info["len"] * 0.999, curr_info["len"] * 0.999)
                if res is not None:
                    corner_specs[i] = ("mixed_seg", res[0], res[1], res[2])
            elif corner_style == "chamfer":
                t_c = min(radius, prev_info["len"] * 0.999, curr_info["len"] * 0.999)
                seg_ch = _safe_mixed_chamfer(prev_info, curr_info, t_c)
                if seg_ch is not None:
                    corner_specs[i] = ("mixed_seg", t_c, t_c, seg_ch)

    # Enforce per-primitive trim budgets so adjacent corners never overlap on an edge.
    req_start = [0.0] * n
    req_end = [0.0] * n
    for i, spec in enumerate(corner_specs):
        if spec is None:
            continue
        req_end[(i - 1) % n] = spec[1]
        req_start[i] = spec[2]

    scale_edge = [1.0] * n
    for j in range(n):
        total = req_start[j] + req_end[j]
        limit = infos[j]["len"]
        if total > limit and total > 1e-9:
            scale_edge[j] = limit / total

    trim_start = [0.0] * n
    trim_end = [0.0] * n
    corner_seg = [None] * n

    for i, spec in enumerate(corner_specs):
        if spec is None:
            continue
        prev_idx = (i - 1) % n
        s_factor = min(scale_edge[prev_idx], scale_edge[i])
        if spec[0] == "line_line":
            _, t_req, _, theta, u1, u2 = spec
            t_final = t_req * s_factor
            if t_final < 0.01:
                continue
            vertex = infos[i]["a"]
            t1 = (vertex[0] + t_final * u1[0], vertex[1] + t_final * u1[1])
            t2 = (vertex[0] + t_final * u2[0], vertex[1] + t_final * u2[1])
            if corner_style == "fillet":
                r_i = t_final * math.tan(theta / 2.0)
                sagitta = r_i * (1.0 - math.sin(theta / 2.0))
                if r_i < 0.02 or sagitta < max(0.001, tolerance / 20.0) or math.hypot(t2[0] - t1[0], t2[1] - t1[1]) < 0.01:
                    continue
                bisector = _unit(u1[0] + u2[0], u1[1] + u2[1])
                if not bisector:
                    continue
                dist_c = r_i / math.sin(theta / 2.0)
                center = (vertex[0] + dist_c * bisector[0], vertex[1] + dist_c * bisector[1])
                mid = (center[0] - r_i * bisector[0], center[1] - r_i * bisector[1])
                if not _valid_arc(t1, mid, t2, r_i, tolerance):
                    continue
                corner_seg[i] = ("arc", t1, mid, t2)
            else:
                if math.hypot(t2[0] - t1[0], t2[1] - t1[1]) < 0.01:
                    continue
                corner_seg[i] = ("line", t1, t2)
            trim_end[prev_idx] = t_final
            trim_start[i] = t_final
        elif spec[0] == "mixed_seg":
            _, t_p, t_c, seg = spec
            if s_factor >= 0.999:
                corner_seg[i] = seg
                trim_end[prev_idx] = t_p
                trim_start[i] = t_c
            else:
                avail_p = t_p * scale_edge[prev_idx]
                avail_c = t_c * scale_edge[i]
                if corner_style == "fillet":
                    res = _solve_mixed_fillet(infos[prev_idx], infos[i], infos[i]["a"],
                                              radius, tolerance, avail_p, avail_c)
                    if res is not None:
                        corner_seg[i] = res[2]
                        trim_end[prev_idx] = res[0]
                        trim_start[i] = res[1]
                elif corner_style == "chamfer":
                    t_c_new = min(avail_p, avail_c)
                    seg_ch = _safe_mixed_chamfer(infos[prev_idx], infos[i], t_c_new)
                    if seg_ch is not None:
                        corner_seg[i] = seg_ch
                        trim_end[prev_idx] = t_c_new
                        trim_start[i] = t_c_new

    out = []
    poly_pts = []
    min_seg = 0.0005

    def append_poly(pts_seq):
        for p in pts_seq:
            if not poly_pts or math.hypot(p[0] - poly_pts[-1][0], p[1] - poly_pts[-1][1]) > 1e-6:
                poly_pts.append(p)

    def _poly_slice(sub, dist0, dist1, arc_len=None):
        """Return polyline points along `sub` from distance dist0 to dist1."""
        if not sub:
            return []
        if arc_len and arc_len > 1e-9:
            poly_total = sum(math.hypot(b_p[0] - a_p[0], b_p[1] - a_p[1])
                             for a_p, b_p in zip(sub, sub[1:]))
            scale = poly_total / arc_len
            dist0 *= scale
            dist1 *= scale
        pts_out = []
        cum = 0.0
        started = dist0 <= 1e-6
        if started:
            pts_out.append(sub[0])
        for a_p, b_p in zip(sub, sub[1:]):
            seg_len = math.hypot(b_p[0] - a_p[0], b_p[1] - a_p[1])
            nxt = cum + seg_len
            if not started and nxt >= dist0 - 1e-6 and seg_len > 1e-9:
                t = max(0.0, min(1.0, (dist0 - cum) / seg_len))
                pts_out.append((a_p[0] + t * (b_p[0] - a_p[0]), a_p[1] + t * (b_p[1] - a_p[1])))
                started = True
            if started:
                if nxt >= dist1 - 1e-6 and seg_len > 1e-9:
                    t = max(0.0, min(1.0, (dist1 - cum) / seg_len))
                    pts_out.append((a_p[0] + t * (b_p[0] - a_p[0]), a_p[1] + t * (b_p[1] - a_p[1])))
                    return pts_out
                pts_out.append(b_p)
            cum = nxt
        return pts_out

    for i in range(n):
        if corner_seg[i] is not None:
            cseg = corner_seg[i]
            out.append(cseg)
            if cseg[0] == "arc":
                append_poly(sample_primitives([cseg], tolerance))
            else:
                # For mixed chamfer on an arc, clip endpoints onto the original polyline so poly_pts stays inside safe.
                prev_idx = (i - 1) % n
                p_start = cseg[1]
                p_end = cseg[2]
                if infos[prev_idx]["kind"] == "arc" and spans[prev_idx] is not None:
                    sub_p = _span_points(ring_pts, spans[prev_idx])
                    sliced = _poly_slice(sub_p, 0.0, infos[prev_idx]["len"] - trim_end[prev_idx], infos[prev_idx]["len"])
                    if sliced:
                        p_start = sliced[-1]
                if infos[i]["kind"] == "arc" and spans[i] is not None:
                    sub_c = _span_points(ring_pts, spans[i])
                    sliced = _poly_slice(sub_c, trim_start[i], infos[i]["len"], infos[i]["len"])
                    if sliced:
                        p_end = sliced[0]
                append_poly([p_start, p_end])
        info = infos[i]
        s0 = trim_start[i]
        s1 = info["len"] - trim_end[i]
        if s1 - s0 < min_seg:
            continue
        p0 = _point_on_prim_from_start(info, s0)
        p1 = _point_on_prim_from_start(info, s1)
        if info["kind"] == "line":
            if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) >= min_seg:
                out.append(("line", p0, p1))
                span = spans[i]
                if span is not None and trim_start[i] == 0.0 and trim_end[i] == 0.0:
                    pts_sp = _span_points(ring_pts, span)
                    append_poly(pts_sp[:-1] if pts_sp else [p0])
                else:
                    append_poly([p0])
        else:
            s_mid = 0.5 * (s0 + s1)
            pm = _point_on_prim_from_start(info, s_mid)
            if _valid_arc(p0, pm, p1, info["r"], tolerance):
                out.append(("arc", p0, pm, p1))
            elif math.hypot(p1[0] - p0[0], p1[1] - p0[1]) >= min_seg:
                out.append(("line", p0, p1))
            span = spans[i]
            if span is not None and trim_start[i] == 0.0 and trim_end[i] == 0.0:
                pts_sp = _span_points(ring_pts, span)
                append_poly(pts_sp[:-1] if pts_sp else [p0])
            elif span is not None:
                sub = _span_points(ring_pts, span)
                append_poly(_poly_slice(sub, s0, s1, info["len"]))
            else:
                append_poly(sample_primitives([out[-1]], tolerance))

    if len(out) < 2:
        return prims, ring_pts[:-1] if len(ring_pts) > 3 else list(path)
    stitched = _stitch_segments(out, min_seg)
    if len(poly_pts) > 2 and math.hypot(poly_pts[0][0] - poly_pts[-1][0], poly_pts[0][1] - poly_pts[-1][1]) < 1e-6:
        poly_pts.pop()
    return stitched, (poly_pts if len(poly_pts) >= 3 else sample_primitives(stitched, tolerance))


def apply_corners(path, corner_style="fillet", radius=0.0, tolerance=0.02, is_outer=True):
    """Round (true circular arcs) or chamfer convex corners of a polygon contour."""
    segs, _ = apply_corners_with_poly(path, corner_style, radius, tolerance, is_outer)
    return segs


def sample_primitives(segments, tolerance=0.02):
    """Sample exact analytical curve segments into a closed 2D polygon vertex list."""
    if not segments:
        return []
    if segments[0][0] == "circle":
        _, (cx, cy), r = segments[0]
        count = max(16, min(512, math.ceil(math.pi / math.acos(max(-1.0, min(1.0, 1.0 - tolerance / max(r, 1e-6)))))))
        return [(cx + r * math.cos(2.0 * math.pi * i / count),
                 cy + r * math.sin(2.0 * math.pi * i / count)) for i in range(count)]
    pts = []
    for seg in segments:
        if seg[0] == "line":
            a = seg[1]
            if not pts or math.hypot(a[0] - pts[-1][0], a[1] - pts[-1][1]) > 1e-6:
                pts.append(a)
        elif seg[0] == "arc":
            a, m, b = seg[1], seg[2], seg[3]
            fitted = circle_through(a, m, b)
            if not fitted:
                if not pts or math.hypot(a[0] - pts[-1][0], a[1] - pts[-1][1]) > 1e-6:
                    pts.append(a)
                continue
            center, r = fitted
            ccw = ((m[0] - a[0]) * (b[1] - a[1]) - (m[1] - a[1]) * (b[0] - a[0])) > 0
            a0 = math.atan2(a[1] - center[1], a[0] - center[0])
            a1 = math.atan2(b[1] - center[1], b[0] - center[0])
            sweep = (a1 - a0) % (2.0 * math.pi) if ccw else -((a0 - a1) % (2.0 * math.pi))
            eff_tol = min(tolerance, 0.002) if not ccw else min(tolerance, 0.01)
            max_step = 2.0 * math.acos(max(-1.0, min(1.0, 1.0 - eff_tol / max(r, 1e-6))))
            steps = max(4, min(128, math.ceil(abs(sweep) / max(max_step, 1e-3))))
            for k in range(steps):
                ang = a0 + sweep * (k / steps)
                pt = (center[0] + r * math.cos(ang), center[1] + r * math.sin(ang))
                if not pts or math.hypot(pt[0] - pts[-1][0], pt[1] - pts[-1][1]) > 1e-6:
                    pts.append(pt)
    if len(pts) > 2 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-6:
        pts.pop()
    return pts


def primitives_area(segments):
    """Exact signed area of closed analytical segments (positive for CCW)."""
    if not segments:
        return 0.0
    if segments[0][0] == "circle":
        return math.pi * segments[0][2] ** 2
    twice = 0.0
    arc_extra = 0.0
    for seg in segments:
        a = seg[1]
        b = seg[-1]
        twice += a[0] * b[1] - b[0] * a[1]
        if seg[0] == "arc":
            m = seg[2]
            fitted = circle_through(a, m, b)
            if fitted:
                center, r = fitted
                ccw = ((m[0] - a[0]) * (b[1] - a[1]) - (m[1] - a[1]) * (b[0] - a[0])) > 0
                a0 = math.atan2(a[1] - center[1], a[0] - center[0])
                a1 = math.atan2(b[1] - center[1], b[0] - center[0])
                sweep = (a1 - a0) % (2.0 * math.pi) if ccw else (a0 - a1) % (2.0 * math.pi)
                seg_area = 0.5 * r * r * (sweep - math.sin(sweep))
                arc_extra += seg_area if ccw else -seg_area
    return 0.5 * twice + arc_extra
