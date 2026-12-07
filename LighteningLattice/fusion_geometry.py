"""Fusion entity sampling, world/plane transforms, preview and closed sketch output."""
from dataclasses import dataclass
import math
import adsk.core
import adsk.fusion
from .lib import geometry as g
from .lib.engine import Scene, Region
from .lib.curves import compact_ring


def items(collection):
    return [collection.item(i) for i in range(collection.count)]


def target_component(design, face):
    """Return the component that owns the sketch/extrude for the target face."""
    if getattr(face, "assemblyContext", None) is not None:
        return design.rootComponent
    body = getattr(face, "body", None)
    parent = getattr(body, "parentComponent", None)
    return parent or design.rootComponent


@dataclass
class Frame:
    origin: object
    u: tuple
    v: tuple
    n: tuple

    @classmethod
    def from_face(cls, face):
        plane = adsk.core.Plane.cast(face.geometry)
        if not plane:
            raise ValueError("请选择平面，曲面目前不支持。")
        normal = plane.normal
        normal.normalize()
        n = (normal.x, normal.y, normal.z)
        reference = (1, 0, 0) if abs(n[0]) < 0.85 else (0, 1, 0)
        dot = sum(a * b for a, b in zip(reference, n))
        u = tuple(a - dot * b for a, b in zip(reference, n))
        length = math.sqrt(sum(a * a for a in u))
        u = tuple(a / length for a in u)
        v = (n[1] * u[2] - n[2] * u[1], n[2] * u[0] - n[0] * u[2], n[0] * u[1] - n[1] * u[0])
        return cls(plane.origin, u, v, n)

    def to_2d(self, point, check=True, tolerance=0.02):
        delta = (point.x - self.origin.x, point.y - self.origin.y, point.z - self.origin.z)
        if check and abs(sum(a * b for a, b in zip(delta, self.n))) * 10 > tolerance * 2:
            raise ValueError("所选区域/曲线不在目标面的同一平面，请先投影到目标平面。")
        return tuple(sum(a * b for a, b in zip(delta, axis)) * 10 for axis in (self.u, self.v))

    def to_world(self, point, lift=0):
        return adsk.core.Point3D.create(*[
            origin + (point[0] * u + point[1] * v + lift * n) / 10
            for origin, u, v, n in zip((self.origin.x, self.origin.y, self.origin.z),
                                     self.u, self.v, self.n)])


def sample_curve(entity, frame, tolerance):
    edge = adsk.fusion.BRepEdge.cast(entity)
    curve = adsk.fusion.SketchCurve.cast(entity)
    transform_sketch = None
    if edge:
        evaluator = edge.evaluator
    elif curve:
        world_geom = getattr(curve, "worldGeometry", None)
        if world_geom is not None:
            evaluator = world_geom.evaluator
        else:
            evaluator = curve.geometry.evaluator
            transform_sketch = curve.parentSketch
    else:
        raise ValueError("请选模型边线或草图曲线。")
    success, start, end = evaluator.getParameterExtents()
    if not success:
        raise ValueError("无法读取曲线参数范围。")
    success, points = evaluator.getStrokes(start, end, tolerance / 10)
    if not success or len(points) < 2:
        raise ValueError("无法离散所选曲线，请检查几何或放宽公差。")
    if transform_sketch is not None:
        points = [transform_sketch.sketchToModelSpace(p) for p in points]
    values = [frame.to_2d(p, tolerance=tolerance) for p in points]
    closed = math.dist(values[0], values[-1]) < tolerance / 5
    if closed:
        values.pop()
    return values, closed


def stitch(parts, tolerance):
    remaining = [list(p) for p in parts if len(p) >= 2]
    if not remaining:
        raise ValueError("空轮廓。")
    chain = remaining.pop(0)
    while remaining:
        best = min(((math.dist(chain[-1], path[0]), i, False) for i, path in enumerate(remaining)),
                   default=(float("inf"), 0, False))
        reverse_best = min(((math.dist(chain[-1], path[-1]), i, True) for i, path in enumerate(remaining)),
                           default=(float("inf"), 0, False))
        distance, index, reverse = min(best, reverse_best)
        if distance > max(0.0001, tolerance / 4):
            raise ValueError("轮廓没有闭合，无法可靠连接边线。")
        path = remaining.pop(index)
        if reverse:
            path.reverse()
        chain.extend(path[1:])
    if math.dist(chain[0], chain[-1]) > max(0.0001, tolerance / 4):
        raise ValueError("轮廓没有闭合。")
    return chain[:-1]


def face_region(face, frame, tolerance):
    outers, holes = [], []
    for loop in items(face.loops):
        pieces = []
        for edge in items(loop.edges):
            points, closed = sample_curve(edge, frame, tolerance)
            pieces.append(points + [points[0]] if closed else points)
        ring = stitch(pieces, tolerance)
        (outers if loop.isOuter else holes).append(ring)
    if len(outers) != 1:
        raise ValueError("目标面需要一个外轮廓。请对分离区域分别运行生成器。")
    return Region(outers[0], holes)


def profile_region(profile, frame, tolerance, check_coplanar=True):
    outers, holes = [], []
    for loop in items(profile.profileLoops):
        pieces = []
        for curve in items(loop.profileCurves):
            # ProfileCurve.geometry is in sketch space; sketchEntity.worldGeometry
            # is wrong for trimmed ProfileCurves, so transform sampled geometry.
            evaluator = curve.geometry.evaluator
            success, start, end = evaluator.getParameterExtents()
            if not success:
                raise ValueError("无法读取草图轮廓曲线。")
            success, points = evaluator.getStrokes(start, end, tolerance / 10)
            if not success:
                raise ValueError("无法读取草图轮廓。")
            pieces.append([frame.to_2d(profile.parentSketch.sketchToModelSpace(p),
                                       check=check_coplanar, tolerance=tolerance) for p in points])
        (outers if loop.isOuter else holes).append(stitch(pieces, tolerance))
    if len(outers) != 1:
        raise ValueError("避让草图区域需要一个外轮廓。")
    return Region(outers[0], holes)


def point_2d(entity, frame, tolerance):
    point = adsk.fusion.SketchPoint.cast(entity)
    vertex = adsk.fusion.BRepVertex.cast(entity)
    if point:
        return frame.to_2d(point.worldGeometry, tolerance=tolerance)
    if vertex:
        return frame.to_2d(vertex.geometry, tolerance=tolerance)
    raise ValueError("请选择草图点或模型顶点。")


def read_scene(face, selections, config):
    frame = Frame.from_face(face)
    scene = Scene(face_region(face, frame, config.tolerance))
    for entity in selections.get("avoid", []):
        other_face = adsk.fusion.BRepFace.cast(entity)
        profile = adsk.fusion.Profile.cast(entity)
        if other_face:
            if not adsk.core.Plane.cast(other_face.geometry):
                raise ValueError("避让面必须是共面的平面。圆柱孔会自动识别，无需选择圆柱侧面。")
            scene.avoids.append(face_region(other_face, frame, config.tolerance))
        elif profile:
            scene.avoids.append(profile_region(profile, frame, config.tolerance))
        else:
            raise ValueError("避让区域请选择共面面或闭合草图区域。")
    for entity in selections.get("avoid_curves", []):
        scene.avoid_curves.append(sample_curve(entity, frame, config.tolerance))
    for entity in selections.get("avoid_points", []):
        scene.avoid_points.append(point_2d(entity, frame, config.tolerance))
    for key in ("ribs", "overrides", "dividers"):
        for entity in selections.get(key, []):
            curve = adsk.fusion.SketchCurve.cast(entity)
            if curve and config.ignore_construction and curve.isConstruction:
                continue
            getattr(scene, key).append(sample_curve(entity, frame, config.tolerance))
    for key in ("seeds", "attractors"):
        for entity in selections.get(key, []):
            getattr(scene, key).append(point_2d(entity, frame, config.tolerance))
    return frame, scene


def show_preview(component, frame, result, show_helpers=True):
    group = component.customGraphicsGroups.add()
    ox, oy, oz = frame.origin.x, frame.origin.y, frame.origin.z
    ux, uy, uz = frame.u
    vx, vy, vz = frame.v
    nx, ny, nz = frame.n

    def draw_paths(paths, lift, rgba, weight):
        coordinates, lengths = [], []
        lx = (lift * nx) / 10.0
        ly = (lift * ny) / 10.0
        lz = (lift * nz) / 10.0
        for path in paths:
            if len(path) < 2:
                continue
            lengths.append(len(path) + 1)
            for px, py in path:
                coordinates.extend((
                    ox + (px * ux + py * vx) / 10.0 + lx,
                    oy + (px * uy + py * vy) / 10.0 + ly,
                    oz + (px * uz + py * vz) / 10.0 + lz,
                ))
            px0, py0 = path[0]
            coordinates.extend((
                ox + (px0 * ux + py0 * vx) / 10.0 + lx,
                oy + (px0 * uy + py0 * vy) / 10.0 + ly,
                oz + (px0 * uz + py0 * vz) / 10.0 + lz,
            ))
        if not coordinates:
            return
        lines = group.addLines(adsk.fusion.CustomGraphicsCoordinates.create(coordinates), [], True, lengths)
        lines.color = adsk.fusion.CustomGraphicsSolidColorEffect.create(adsk.core.Color.create(*rgba))
        lines.weight = weight

    hole_paths = [path for hole in result.holes for path in hole]
    draw_paths(hole_paths, 0.03, (30, 210, 175, 255), 2)
    if show_helpers:
        protected = getattr(result, "protected_paths", None)
        if protected:
            draw_paths(protected, 0.02, (255, 150, 45, 220), 1)
        dividers = getattr(result, "divider_paths", None)
        if dividers:
            draw_paths(dividers, 0.025, (80, 175, 255, 240), 2)
        trusses = getattr(result, "truss_paths", None)
        if trusses:
            draw_paths(trusses, 0.028, (255, 205, 45, 240), 2)
    group.isSelectable = False
    return group


def _resolve_endpoints(curve, start_xy, end_xy, given_start_sp=None, given_end_sp=None):
    """Return (logical_start_sp, logical_end_sp) even when Fusion flips CW arcs."""
    sp = curve.startSketchPoint
    ep = curve.endSketchPoint
    if given_start_sp is not None:
        if sp == given_start_sp:
            return sp, ep
        if ep == given_start_sp:
            return ep, sp
    if given_end_sp is not None:
        if ep == given_end_sp:
            return sp, ep
        if sp == given_end_sp:
            return ep, sp
    sg = sp.geometry
    eg = ep.geometry
    d_direct = ((sg.x - start_xy[0]) ** 2 + (sg.y - start_xy[1]) ** 2
                + (eg.x - end_xy[0]) ** 2 + (eg.y - end_xy[1]) ** 2)
    d_flipped = ((eg.x - start_xy[0]) ** 2 + (eg.y - start_xy[1]) ** 2
                 + (sg.x - end_xy[0]) ** 2 + (sg.y - end_xy[1]) ** 2)
    return (ep, sp) if d_flipped < d_direct else (sp, ep)


def write_sketch(design, face, frame, result, config, name, smooth=True, progress=None):
    owner = target_component(design, face)
    sketch = owner.sketches.addWithoutEdges(face)
    if not sketch:
        raise RuntimeError("Fusion 无法在所选面上创建草图。")
    sketch.name = name

    # Precompute 2D affine mapping from mm in plane frame -> cm in sketch space (z = 0).
    s0 = sketch.modelToSketchSpace(frame.to_world((0, 0)))
    su = sketch.modelToSketchSpace(frame.to_world((10, 0)))
    sv = sketch.modelToSketchSpace(frame.to_world((0, 10)))
    ox, oy = s0.x, s0.y
    ux, uy = (su.x - ox) / 10.0, (su.y - oy) / 10.0
    vx, vy = (sv.x - ox) / 10.0, (sv.y - oy) / 10.0

    def to_xy(point):
        return (ox + point[0] * ux + point[1] * vx,
                oy + point[0] * uy + point[1] * vy)

    def to_pt3(xy):
        return adsk.core.Point3D.create(xy[0], xy[1], 0.0)

    lock = bool(getattr(config, "lock_sketch", False))
    curves_data = getattr(result, "curves", None)
    use_analytical = bool(smooth and curves_data and len(curves_data) == len(result.holes))
    circles_api = sketch.sketchCurves.sketchCircles
    arcs_api = sketch.sketchCurves.sketchArcs
    lines_api = sketch.sketchCurves.sketchLines

    sketch.isComputeDeferred = True
    try:
        total = len(result.holes)
        for index, component in enumerate(result.holes):
            if progress:
                progress(index, total)
            comp_curves = curves_data[index] if use_analytical else None
            for ring_idx, path in enumerate(component):
                if comp_curves is not None and ring_idx < len(comp_curves):
                    segments = comp_curves[ring_idx]
                else:
                    segments = compact_ring(path, config.tolerance, smooth)
                previous, first = None, None
                prev_xy = None
                first_xy = None
                last_idx = len(segments) - 1
                for seg_idx, segment in enumerate(segments):
                    kind = segment[0]
                    if kind == "circle":
                        radius_cm = segment[2] / 10.0
                        if radius_cm <= 1e-4:
                            continue
                        curve = circles_api.addByCenterRadius(to_pt3(to_xy(segment[1])), radius_cm)
                        if lock:
                            curve.isFixed = True
                        continue

                    is_last = seg_idx == last_idx
                    s_xy = prev_xy if prev_xy is not None else to_xy(segment[1])
                    e_xy = first_xy if (first_xy is not None and is_last) else to_xy(segment[-1])
                    start_arg = previous if previous is not None else to_pt3(s_xy)
                    end_arg = first if (first is not None and is_last) else to_pt3(e_xy)
                    if start_arg is end_arg:
                        continue
                    chord_cm = math.hypot(e_xy[0] - s_xy[0], e_xy[1] - s_xy[1])
                    must_close = is_last and first is not None and previous is not None and previous is not first
                    if chord_cm < 5e-5 and not (must_close and chord_cm >= 1e-5):
                        continue

                    if kind == "arc":
                        m_xy = to_xy(segment[2])
                        sag_cm = (abs((m_xy[0] - s_xy[0]) * (e_xy[1] - s_xy[1])
                                      - (m_xy[1] - s_xy[1]) * (e_xy[0] - s_xy[0])) / max(chord_cm, 1e-12))
                        if chord_cm < 2e-3 or sag_cm < 1e-4:
                            kind = "line"
                    if kind == "arc":
                        created = None
                        try:
                            created = arcs_api.addByThreePoints(start_arg, to_pt3(m_xy), end_arg)
                        except RuntimeError:
                            created = None
                        if created is not None:
                            logical_start, logical_end = _resolve_endpoints(
                                created, s_xy, e_xy, previous, first if is_last else None)
                            if lock:
                                created.isFixed = True
                            if first is None:
                                first = logical_start
                                first_xy = s_xy
                            previous = logical_end
                            prev_xy = e_xy
                        else:
                            # Fallback to two straight chords if Fusion rejects a borderline arc.
                            l1 = lines_api.addByTwoPoints(start_arg, to_pt3(m_xy))
                            ls1, le1 = _resolve_endpoints(l1, s_xy, m_xy, previous, None)
                            if lock:
                                l1.isFixed = True
                            if first is None:
                                first = ls1
                                first_xy = s_xy
                            l2 = lines_api.addByTwoPoints(le1, end_arg)
                            _, le2 = _resolve_endpoints(l2, m_xy, e_xy, le1, first if is_last else None)
                            if lock:
                                l2.isFixed = True
                            previous = le2
                            prev_xy = e_xy
                    else:
                        curve = lines_api.addByTwoPoints(start_arg, end_arg)
                        logical_start, logical_end = _resolve_endpoints(
                            curve, s_xy, e_xy, previous, first if is_last else None)
                        if lock:
                            curve.isFixed = True
                        if first is None:
                            first = logical_start
                            first_xy = s_xy
                        previous = logical_end
                        prev_xy = e_xy
    except Exception:
        sketch.isComputeDeferred = False
        sketch.deleteMe()
        raise
    sketch.isComputeDeferred = False
    sketch.areProfilesShown = True
    # Each contour adds one planar region, including a separate protected island.
    expected_profiles = sum(len(component) for component in result.holes)
    if sketch.profiles.count != expected_profiles:
        count = sketch.profiles.count
        areas_mm2 = []
        for prof in items(sketch.profiles):
            try:
                props = prof.areaProperties(adsk.fusion.CalculationAccuracy.LowCalculationAccuracy)
                areas_mm2.append(round(props.area * 100.0, 4))
            except (RuntimeError, AttributeError):
                pass
        detail = ""
        if areas_mm2:
            areas_mm2.sort()
            tiny = [a for a in areas_mm2 if a < 1.0]
            detail = (f"（最小面积 {areas_mm2[0]} mm²，最大 {areas_mm2[-1]} mm²"
                      + (f"，其中 {len(tiny)} 个小于 1 mm²：{tiny[:5]}" if tiny else "") + "）")
        sketch.deleteMe()
        raise RuntimeError(f"草图得到 {count} 个闭合区域，预期 {expected_profiles} 个{detail}。"
                           "请增大最小孔宽，或检查是否有交叉曲线。")
    return sketch


def _body_sketch_z_range(sketch, body):
    bbox = getattr(body, "boundingBox", None)
    if not bbox:
        return None
    mn, mx = bbox.minPoint, bbox.maxPoint
    zs = []
    for x in (mn.x, mx.x):
        for y in (mn.y, mx.y):
            for z in (mn.z, mx.z):
                zs.append(sketch.modelToSketchSpace(adsk.core.Point3D.create(x, y, z)).z)
    return min(zs), max(zs)


def cut_sketch(design, sketch, body, frame, result, mode, depth, flip=False, source_face=None):
    if body is None or (hasattr(body, "isSolid") and not body.isSolid):
        raise RuntimeError("自动切除仅支持实体（Solid Body），不支持曲面体。")
    collection = adsk.core.ObjectCollection.create()
    # Fast path: when profile count matches hole count, every profile is a hole cutter (no islands).
    if sketch.profiles.count == len(result.holes):
        for profile in items(sketch.profiles):
            collection.add(profile)
    else:
        cutters = [g.oriented(g.encode(ring), index == 0)
                   for component in result.holes for index, ring in enumerate(component)]
        for profile in items(sketch.profiles):
            ring = profile_region(profile, frame, 0.02, check_coplanar=False)
            candidate = ring.paths()
            overlap = g.boolean(candidate, cutters, g.pc.CT_INTERSECTION)
            expected = g.area(candidate)
            if expected > 1e-8 and g.area(overlap) / expected > 0.995:
                collection.add(profile)
    if collection.count != len(result.holes):
        raise RuntimeError(f"切除区域检查失败：找到 {collection.count} 个孔，预期 {len(result.holes)} 个。"
                           "请使用仅草图输出，检查轮廓后手动拉伸。")
    owner = target_component(design, source_face or sketch.referencePlane)
    extrudes = owner.features.extrudeFeatures
    request = extrudes.createInput(collection, adsk.fusion.FeatureOperations.CutFeatureOperation)
    if mode == "through":
        z_range = _body_sketch_z_range(sketch, body)
        if z_range is not None and z_range[0] >= -1e-4:
            request.setOneSideExtent(adsk.fusion.ThroughAllExtentDefinition.create(),
                                     adsk.fusion.ExtentDirections.PositiveExtentDirection)
        elif z_range is not None and z_range[1] <= 1e-4:
            request.setOneSideExtent(adsk.fusion.ThroughAllExtentDefinition.create(),
                                     adsk.fusion.ExtentDirections.NegativeExtentDirection)
        else:
            all1 = adsk.fusion.ThroughAllExtentDefinition.create()
            all2 = adsk.fusion.ThroughAllExtentDefinition.create()
            zero = adsk.core.ValueInput.createByReal(0.0)
            try:
                request.setTwoSidesExtent(all1, all2, zero, zero)
            except TypeError:
                request.setTwoSidesExtent(all1, all2)
    else:
        # Choose the side entering the selected body from the actual face normal.
        face = source_face or sketch.referencePlane
        normal_ok, outward = face.evaluator.getNormalAtPoint(face.pointOnFace)
        if not normal_ok:
            raise RuntimeError("无法判断切除方向，请使用仅草图输出。")
        world_step = frame.to_world((0, 0), 1)
        a = sketch.modelToSketchSpace(frame.origin)
        b = sketch.modelToSketchSpace(world_step)
        normal_sign = 1 if b.z > a.z else -1
        aligned = outward.x * frame.n[0] + outward.y * frame.n[1] + outward.z * frame.n[2]
        sign = -normal_sign if aligned >= 0 else normal_sign
        if flip:
            sign *= -1
        direction = (adsk.fusion.ExtentDirections.PositiveExtentDirection if sign > 0
                     else adsk.fusion.ExtentDirections.NegativeExtentDirection)
        request.setOneSideExtent(adsk.fusion.DistanceExtentDefinition.create(
            adsk.core.ValueInput.createByReal(depth / 10)), direction)
    request.participantBodies = [body]
    feature = extrudes.add(request)
    feature.name = "减重晶格 · 切除"
    sketch.isLightBulbOn = False
    return feature
