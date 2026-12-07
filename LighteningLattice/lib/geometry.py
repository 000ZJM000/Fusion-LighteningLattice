"""Integer polygon operations, in millimetres at the public boundary.

No Fusion objects enter this module. Clipper supplies robust non-convex clipping,
offsetting and topology. Paths use Clipper's positive outer / negative inner winding.
"""
import math
from .clipper_backend import pc

SCALE = 100000


def encode(points):
    result = []
    for x, y in points:
        if not math.isfinite(x) or not math.isfinite(y) or max(abs(x), abs(y)) > 1e7:
            raise ValueError("坐标无效或超过支持范围（±10 km）。")
        point = (round(x * SCALE), round(y * SCALE))
        if not result or point != result[-1]:
            result.append(point)
    if len(result) > 1 and result[0] == result[-1]:
        result.pop()
    return result


def decode(path):
    return [(x / SCALE, y / SCALE) for x, y in path]


def oriented(path, outer=True):
    path = list(path)
    return path if bool(pc.Orientation(path)) == outer else list(reversed(path))


def area(paths):
    return sum(pc.Area(p) for p in paths) / SCALE ** 2


def boolean(subject, clip=(), operation=None, tree=False):
    operation = pc.CT_UNION if operation is None else operation
    subject = [p for p in subject if len(p) >= 3 and abs(pc.Area(p)) > 1]
    clip = [p for p in clip if len(p) >= 3 and abs(pc.Area(p)) > 1]
    if not subject:
        return None if tree else []
    if operation == pc.CT_INTERSECTION and not clip:
        return None if tree else []
    engine = pc.Pyclipper()
    engine.StrictlySimple = True
    engine.AddPaths(subject, pc.PT_SUBJECT, True)
    if clip:
        engine.AddPaths(clip, pc.PT_CLIP, True)
    execute = engine.Execute2 if tree else engine.Execute
    return execute(operation, pc.PFT_NONZERO, pc.PFT_NONZERO)


def offset(paths, distance, tolerance=0.02, rounded=False):
    if not paths:
        return []
    if abs(distance) < 1 / SCALE:
        return [list(p) for p in paths]
    engine = pc.PyclipperOffset(2.0 if rounded else 3.5, max(1, tolerance * SCALE))
    engine.AddPaths(paths, pc.JT_ROUND if rounded else pc.JT_MITER, pc.ET_CLOSEDPOLYGON)
    return engine.Execute(distance * SCALE)


def stroke(points, radius, tolerance=0.02, closed=False, cap="round"):
    path = encode(points)
    if radius <= 0 or len(path) < 2:
        return []
    end_type = pc.ET_CLOSEDLINE if closed else (pc.ET_OPENBUTT if cap == "butt" else pc.ET_OPENROUND)
    engine = pc.PyclipperOffset(2.0, max(1, tolerance * SCALE))
    engine.AddPath(path, pc.JT_ROUND, end_type)
    return engine.Execute(radius * SCALE)


def disk(center, radius, tolerance=0.02):
    if radius <= 0:
        return []
    count = max(16, min(2048, math.ceil(math.pi / math.acos(
        max(-1, min(1, 1 - tolerance / radius))))))
    return encode([(center[0] + radius * math.cos(2 * math.pi * i / count),
                    center[1] + radius * math.sin(2 * math.pi * i / count))
                   for i in range(count)])


def bounds(paths):
    points = [p for path in paths for p in path]
    if not points:
        raise ValueError("选中面的可用区域为空。")
    return (min(p[0] for p in points) / SCALE, min(p[1] for p in points) / SCALE,
            max(p[0] for p in points) / SCALE, max(p[1] for p in points) / SCALE)


def components(paths):
    """Return each filled component, with its inner boundaries, from a PolyTree."""
    root = boolean(paths, tree=True)
    result = []

    def visit(node):
        if node.Contour and not node.IsHole:
            result.append([node.Contour] + [c.Contour for c in node.Childs if c.IsHole])
        for child in node.Childs:
            visit(child)

    if root:
        visit(root)
    return result


def contains(paths, point):
    pt = (round(point[0] * SCALE), round(point[1] * SCALE))
    winding = 0
    for path in paths:
        value = pc.PointInPolygon(pt, path)
        if value == -1:
            return True
        if value:
            winding += 1 if pc.Orientation(path) else -1
    return winding > 0


def centroid(path):
    # Polygon centroid, with stable fallback for almost degenerate cells.
    twice_area = sx = sy = 0.0
    for a, b in zip(path, path[1:] + path[:1]):
        cross = a[0] * b[1] - b[0] * a[1]
        twice_area += cross
        sx += (a[0] + b[0]) * cross
        sy += (a[1] + b[1]) * cross
    if abs(twice_area) < 1e-10:
        return (sum(p[0] for p in path) / len(path),
                sum(p[1] for p in path) / len(path))
    return sx / (3 * twice_area), sy / (3 * twice_area)


def nearest_on_path(point, path):
    best, distance = None, float("inf")
    for a, b in zip(path, path[1:] + path[:1]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        length2 = dx * dx + dy * dy
        t = max(0, min(1, ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy)
                       / length2)) if length2 else 0
        q = a[0] + t * dx, a[1] + t * dy
        d = math.dist(point, q)
        if d < distance:
            best, distance = q, d
    return best, distance
