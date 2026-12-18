"""Deterministic unit cells and bounded Voronoi diagrams; all coordinates in mm."""
from collections import defaultdict
import math
import random
from . import geometry as g

PATTERNS = (
    "hex", "triangle", "square", "diamond", "circle", "slot", "voronoi",
    "isogrid", "chevron", "cairo", "wave", "radial_web", "branching",
    "pocket", "custom",
)


def rotate(point, angle):
    c, s = math.cos(angle), math.sin(angle)
    return c * point[0] - s * point[1], s * point[0] + c * point[1]


def halfplane(poly, nx, ny, limit):
    out = []
    if not poly:
        return out
    previous = poly[-1]
    pd = previous[0] * nx + previous[1] * ny - limit
    for current in poly:
        cd = current[0] * nx + current[1] * ny - limit
        if (pd <= 1e-9) != (cd <= 1e-9):
            t = pd / (pd - cd)
            out.append((previous[0] + t * (current[0] - previous[0]),
                        previous[1] + t * (current[1] - previous[1])))
        if cd <= 1e-9:
            out.append(current)
        previous, pd = current, cd
    return out


def voronoi(seeds, box, cancel=None):
    x0, y0, x1, y1 = box
    n = len(seeds)
    if n == 0:
        return []
    area = max(1e-6, (x1 - x0) * (y1 - y0))
    cell_size = max(1e-3, math.sqrt(area / n))
    grid = defaultdict(list)
    gx_min = gy_min = 10**9
    gx_max = gy_max = -10**9
    for idx, site in enumerate(seeds):
        gx = math.floor(site[0] / cell_size)
        gy = math.floor(site[1] / cell_size)
        grid[(gx, gy)].append((idx, site))
        if gx < gx_min:
            gx_min = gx
        if gx > gx_max:
            gx_max = gx
        if gy < gy_min:
            gy_min = gy
        if gy > gy_max:
            gy_max = gy

    result = []
    for index, site in enumerate(seeds):
        if cancel and index % 20 == 0:
            cancel()
        sx, sy = site
        cell = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        radius = max(math.hypot(vx - sx, vy - sy) for vx, vy in cell)
        gx0 = math.floor(sx / cell_size)
        gy0 = math.floor(sy / cell_size)
        max_ring = max(abs(gx0 - gx_min), abs(gx_max - gx0), abs(gy0 - gy_min), abs(gy_max - gy0))

        for ring in range(max_ring + 1):
            if not cell:
                break
            if ring >= 2 and (ring - 1) * cell_size > 2.0 * radius + 1e-6:
                break
            candidates = []
            if ring == 0:
                bucket = grid.get((gx0, gy0))
                if bucket:
                    for j, other in bucket:
                        if j != index:
                            candidates.append((math.hypot(other[0] - sx, other[1] - sy), other))
            else:
                for ix in range(gx0 - ring, gx0 + ring + 1):
                    for iy in (gy0 - ring, gy0 + ring):
                        bucket = grid.get((ix, iy))
                        if bucket:
                            for j, other in bucket:
                                candidates.append((math.hypot(other[0] - sx, other[1] - sy), other))
                for iy in range(gy0 - ring + 1, gy0 + ring):
                    for ix in (gx0 - ring, gx0 + ring):
                        bucket = grid.get((ix, iy))
                        if bucket:
                            for j, other in bucket:
                                candidates.append((math.hypot(other[0] - sx, other[1] - sy), other))
            if not candidates:
                continue
            candidates.sort(key=lambda item: item[0])
            for distance, other in candidates:
                if not cell:
                    break
                if distance > 2.0 * radius + 1e-8:
                    break
                nx, ny = other[0] - sx, other[1] - sy
                limit = (other[0] ** 2 + other[1] ** 2 - sx ** 2 - sy ** 2) / 2.0
                cell = halfplane(cell, nx, ny, limit)
                if cell:
                    radius = max(math.hypot(vx - sx, vy - sy) for vx, vy in cell)
        if len(cell) >= 3:
            result.append(cell)
    return result


def make_cells(box, config, custom_seeds=(), cancel=None, avoid_anchors=()):
    """Spacing is center pitch; density multiplier scales cell count per unit area."""
    pattern = config.pattern
    if pattern == "custom":
        return []
    angle = math.radians(config.angle + (45 if pattern == "diamond" else 0))
    pitch = config.pitch / math.sqrt(config.density)
    x0, y0, x1, y1 = box
    origin = ((x0 + x1) / 2 + config.offset_x, (y0 + y1) / 2 + config.offset_y)

    def local(point):
        return rotate((point[0] - origin[0], point[1] - origin[1]), -angle)

    def world(point):
        x, y = rotate(point, angle)
        return x + origin[0], y + origin[1]

    corners = [local(p) for p in ((x0, y0), (x0, y1), (x1, y0), (x1, y1))]
    lx0, ly0 = min(p[0] for p in corners), min(p[1] for p in corners)
    lx1, ly1 = max(p[0] for p in corners), max(p[1] for p in corners)
    if pattern == "pocket":
        return [[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]]
    if pattern == "branching":
        rng = random.Random(config.seed)
        target_area = pitch * pitch * 0.95
        min_side = pitch * 0.62
        queue = [[(lx0, ly0), (lx1, ly0), (lx1, ly1), (lx0, ly1)]]
        leaves = []
        while queue:
            if cancel and len(leaves) % 20 == 0:
                cancel()
            poly = queue.pop(0)
            cx, cy = g.centroid(poly)
            area = abs(0.5 * sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(poly, poly[1:] + poly[:1])))
            sxx = syy = sxy = 0.0
            for px, py in poly:
                dx, dy = px - cx, py - cy
                sxx += dx * dx
                syy += dy * dy
                sxy += dx * dy
            theta = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
            e1 = (math.cos(theta), math.sin(theta))
            e2 = (-e1[1], e1[0])
            p1 = [(px - cx) * e1[0] + (py - cy) * e1[1] for px, py in poly]
            p2 = [(px - cx) * e2[0] + (py - cy) * e2[1] for px, py in poly]
            u0, u1 = min(p1), max(p1)
            v0, v1 = min(p2), max(p2)
            if v1 - v0 > u1 - u0:
                e1 = e2
                u0, u1 = v0, v1
            l1 = u1 - u0
            if (area <= target_area and l1 <= pitch * 1.45) or l1 < min_side * 1.5 or len(leaves) + len(queue) >= config.max_cells:
                leaves.append(poly)
                continue
            frac = rng.uniform(0.36, 0.64)
            u_split = u0 + frac * l1
            jitter = math.radians(rng.uniform(-24.0, 24.0))
            ca, sa = math.cos(jitter), math.sin(jitter)
            nx = e1[0] * ca - e1[1] * sa
            ny = e1[0] * sa + e1[1] * ca
            ox, oy = cx + u_split * e1[0], cy + u_split * e1[1]
            lim = ox * nx + oy * ny
            a_poly = halfplane(poly, nx, ny, lim)
            b_poly = halfplane(poly, -nx, -ny, -lim)
            if len(a_poly) >= 3 and len(b_poly) >= 3:
                aa = abs(0.5 * sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(a_poly, a_poly[1:] + a_poly[:1])))
                ab = abs(0.5 * sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(b_poly, b_poly[1:] + b_poly[:1])))
                if aa > target_area * 0.12 and ab > target_area * 0.12:
                    queue.append(a_poly)
                    queue.append(b_poly)
                    continue
            leaves.append(poly)
        return [[world(p) for p in cell] for cell in leaves]
    if pattern == "voronoi":
        rng = random.Random(config.seed)
        vbox = (lx0 - pitch, ly0 - pitch, lx1 + pitch, ly1 + pitch)
        if custom_seeds:
            seeds = [local(p) for p in custom_seeds]
        else:
            count_x = math.ceil((vbox[2] - vbox[0]) / pitch)
            count_y = math.ceil((vbox[3] - vbox[1]) / pitch)
            if count_x * count_y > min(config.max_cells, 1200):
                raise ValueError("Voronoi 站点超过上限（最多 1200）。请增大间距或降低密度。")
            seeds = [(vbox[0] + (i + 0.5 + rng.uniform(-0.42, 0.42)) * pitch,
                      vbox[1] + (j + 0.5 + rng.uniform(-0.42, 0.42)) * pitch)
                     for i in range(count_x) for j in range(count_y)]
        local_anchors = ([(local((ax, ay)), max(arad, pitch * 0.35)) for ax, ay, arad in avoid_anchors]
                         if (not custom_seeds and avoid_anchors) else ())

        def _repel_seeds(pts):
            if not local_anchors:
                return pts
            out = []
            for sx, sy in pts:
                for (ax, ay), min_d in local_anchors:
                    dx, dy = sx - ax, sy - ay
                    d = math.hypot(dx, dy)
                    if d < min_d:
                        ux, uy = (dx / d, dy / d) if d > 1e-6 else (1.0, 0.0)
                        sx = max(vbox[0] + 0.1, min(vbox[2] - 0.1, ax + ux * min_d))
                        sy = max(vbox[1] + 0.1, min(vbox[3] - 0.1, ay + uy * min_d))
                out.append((sx, sy))
            return out

        seeds = _repel_seeds(list(dict.fromkeys((round(x, 7), round(y, 7)) for x, y in seeds)))
        if not 2 <= len(seeds) <= min(config.max_cells, 1200):
            raise ValueError("Voronoi 需要 2–1200 个不同站点。")
        for _ in range(config.relaxation):
            cells = voronoi(seeds, vbox, cancel)
            # Custom sites remain exactly where the user put them.
            if custom_seeds:
                break
            seeds = _repel_seeds([g.centroid(cell) for cell in cells])
        return [[world(p) for p in cell] for cell in voronoi(seeds, vbox, cancel)]

    step_x, step_y = pitch, pitch
    if pattern in ("hex", "circle", "triangle"):
        step_y = pitch * math.sqrt(3) / 2
    elif pattern == "slot":
        step_x = pitch * config.aspect
    elif pattern == "chevron":
        step_y = pitch * 0.55
    elif pattern == "wave":
        step_y = pitch * 0.65

    if pattern == "isogrid":
        s = pitch / 2.0
        h = s * math.sqrt(3.0)
        jy0 = math.floor(ly0 / h) - 2
        jy1 = math.ceil(ly1 / h) + 2
        ix0 = math.floor((lx0 - jy1 * s) / (2.0 * s)) - 2
        ix1 = math.ceil((lx1 - jy0 * s) / (2.0 * s)) + 2
        estimate = (jy1 - jy0 + 1) * (ix1 - ix0 + 1) * 3
        if estimate > config.max_cells:
            raise ValueError(f"预计需要 {estimate} 个单元，超过上限 {config.max_cells}。请增大间距或降低密度。")
        result = []
        for j in range(jy0, jy1 + 1):
            if cancel:
                cancel()
            for i in range(ix0, ix1 + 1):
                cx = i * (2.0 * s) + j * s
                cy = j * h
                hx = [(cx + s * math.cos(math.radians(60 * k)),
                       cy + s * math.sin(math.radians(60 * k))) for k in range(6)]
                t_up = [(cx + s, cy), (cx + 1.5 * s, cy + 0.5 * h), (cx + 0.5 * s, cy + 0.5 * h)]
                t_dn = [(cx + 1.5 * s, cy + 0.5 * h), (cx + 2.5 * s, cy + 0.5 * h), (cx + 2.0 * s, cy + h)]
                for poly in (hx, t_up, t_dn):
                    result.append([world(p) for p in poly])
        return result

    if pattern == "cairo":
        d = 0.5 * (math.sqrt(3.0) - 1.0)
        scale = pitch * 0.72
        ix0, ix1 = math.floor(lx0 / scale) - 2, math.ceil(lx1 / scale) + 2
        iy0, iy1 = math.floor(ly0 / scale) - 2, math.ceil(ly1 / scale) + 2
        pair_count = ((ix1 - ix0 + 1) * (iy1 - iy0 + 1) + 1) // 2
        estimate = pair_count * 4
        if estimate > config.max_cells:
            raise ValueError(f"预计需要 {estimate} 个单元，超过上限 {config.max_cells}。请增大间距或降低密度。")
        result = []
        for j in range(iy0, iy1 + 1):
            if cancel:
                cancel()
            for i in range(ix0, ix1 + 1):
                if (i + j) % 2 != 0:
                    continue
                bx, by = float(i), float(j)
                p1 = [(bx - d, by), (bx + d, by), (bx + 0.5, by + 0.5), (bx, by + 1 - d), (bx - 0.5, by + 0.5)]
                p2 = [(bx + d, by), (bx - d, by), (bx - 0.5, by - 0.5), (bx, by - 1 + d), (bx + 0.5, by - 0.5)]
                p3 = [(bx + 1, by + d), (bx + 0.5, by + 0.5), (bx + d, by), (bx + 0.5, by - 0.5), (bx + 1, by - d)]
                p4 = [(bx + 1, by - d), (bx + 1.5, by - 0.5), (bx + 2 - d, by), (bx + 1.5, by + 0.5), (bx + 1, by + d)]
                for poly in (p1, p2, p3, p4):
                    result.append([world((px * scale, py * scale)) for px, py in poly])
        return result

    if pattern == "radial_web":
        dr = pitch * 0.85
        r_max = max(math.hypot(px, py) for px, py in corners) + dr
        radii = [dr * 0.6]
        while radii[-1] < r_max:
            radii.append(radii[-1] + dr)
        ring_nsecs = []
        for idx in range(len(radii) - 1):
            r_mid = 0.5 * (radii[idx] + radii[idx + 1])
            target_n = max(6, round(2.0 * math.pi * r_mid / (pitch * 1.1)))
            p2 = 1
            while 6 * p2 * 2 <= target_n * 1.35:
                p2 *= 2
            n_sec = 6 * p2
            if ring_nsecs and n_sec < ring_nsecs[-1]:
                n_sec = ring_nsecs[-1]
            ring_nsecs.append(n_sec)
        estimate = 1 + sum(ring_nsecs)
        if estimate > config.max_cells:
            raise ValueError(f"预计需要 {estimate} 个单元，超过上限 {config.max_cells}。请增大间距或降低密度。")
        circle_pts = []
        for k, r in enumerate(radii):
            max_sec = (ring_nsecs[0] if k == 0
                       else ring_nsecs[-1] if k == len(radii) - 1
                       else max(ring_nsecs[k - 1], ring_nsecs[k]))
            max_step = 2.0 * math.acos(max(-1.0, min(1.0, 1.0 - config.tolerance / max(r, 1e-6))))
            sub = max(2, math.ceil((2.0 * math.pi / max_sec) / max(max_step, 1e-3)))
            total_pts = max_sec * sub
            circle_pts.append([(r * math.cos(2.0 * math.pi * t / total_pts),
                                r * math.sin(2.0 * math.pi * t / total_pts)) for t in range(total_pts)])
        result = [[world(p) for p in circle_pts[0]]]
        for k, n_sec in enumerate(ring_nsecs):
            if cancel:
                cancel()
            inner_ring = circle_pts[k]
            outer_ring = circle_pts[k + 1]
            step_in = len(inner_ring) // n_sec
            step_out = len(outer_ring) // n_sec
            ni, no = len(inner_ring), len(outer_ring)
            for s_idx in range(n_sec):
                i0 = s_idx * step_in
                o0 = s_idx * step_out
                pts = [inner_ring[(i0 + t) % ni] for t in range(step_in + 1)]
                pts += [outer_ring[(o0 + step_out - t) % no] for t in range(step_out + 1)]
                result.append([world(p) for p in pts])
        return result

    ix0, ix1 = math.floor(lx0 / step_x) - 2, math.ceil(lx1 / step_x) + 2
    iy0, iy1 = math.floor(ly0 / step_y) - 2, math.ceil(ly1 / step_y) + 2
    mult = 2 if pattern in ("triangle", "chevron") else 1
    estimate = (ix1 - ix0 + 1) * (iy1 - iy0 + 1) * mult
    if estimate > config.max_cells:
        raise ValueError(f"预计需要 {estimate} 个单元，超过上限 {config.max_cells}。请增大间距或降低密度。")
    result = []
    wave_steps = (max(12, min(32, math.ceil(pitch / max(config.tolerance * 50.0, 0.5))))
                  if pattern == "wave" else 12)
    for j in range(iy0, iy1 + 1):
        if cancel:
            cancel()
        for i in range(ix0, ix1 + 1):
            x = i * step_x + (pitch / 2 if pattern in ("hex", "circle", "triangle") and j % 2 else 0)
            y = j * step_y
            if pattern == "hex":
                radius = pitch / math.sqrt(3)
                cell = [(x + radius * math.cos(math.radians(30 + k * 60)),
                         y + radius * math.sin(math.radians(30 + k * 60))) for k in range(6)]
            elif pattern == "circle":
                cell = g.decode(g.disk((x, y), pitch / 2, config.tolerance))
            elif pattern == "triangle":
                # Two equilateral triangles tile each parallelogram of the triangular grid.
                a, b = (x, y), (x + pitch, y)
                shift = pitch / 2 if j % 2 == 0 else -pitch / 2
                c, d = (x + shift, y + step_y), (x + shift + pitch, y + step_y)
                triangles = [(a, b, c), (b, d, c)] if shift > 0 else [(a, b, d), (a, d, c)]
                result.extend([[world(p) for p in tri] for tri in triangles])
                continue
            elif pattern == "slot":
                half_length = (config.aspect - 1) * pitch / 2
                cell = g.decode(g.stroke([(x - half_length, y), (x + half_length, y)],
                                         pitch / 2, config.tolerance)[0])
            elif pattern == "chevron":
                hw = pitch / 2.0
                ch = step_y
                cd = pitch * 0.28
                left = [(x - hw, y), (x, y + cd), (x, y + ch + cd), (x - hw, y + ch)]
                right = [(x, y + cd), (x + hw, y), (x + hw, y + ch), (x, y + ch + cd)]
                result.extend([[world(p) for p in wing] for wing in (left, right)])
                continue
            elif pattern == "wave":
                wh = step_y
                amp = 0.22 * wh
                sign = 1.0 if j % 2 == 0 else -1.0
                x0_cell = x + (0.0 if j % 2 == 0 else 0.5 * pitch)
                cell = [(x0_cell + t * pitch / wave_steps,
                         y + sign * amp * math.cos(2.0 * math.pi * (x0_cell + t * pitch / wave_steps) / pitch))
                        for t in range(wave_steps + 1)]
                cell += [(x0_cell + t * pitch / wave_steps,
                          y + wh - sign * amp * math.cos(2.0 * math.pi * (x0_cell + t * pitch / wave_steps) / pitch))
                         for t in range(wave_steps, -1, -1)]
            else:
                cell = [(x - pitch / 2, y - pitch / 2), (x + pitch / 2, y - pitch / 2),
                        (x + pitch / 2, y + pitch / 2), (x - pitch / 2, y + pitch / 2)]
            result.append([world(p) for p in cell])
    return result
