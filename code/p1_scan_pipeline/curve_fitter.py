from dataclasses import dataclass
from typing import Protocol
import numpy as np
import cv2
from skimage.morphology import skeletonize, medial_axis
from scipy.ndimage import distance_transform_edt, binary_dilation
from scipy.interpolate import splprep, splev


@dataclass(eq=False)
class Curve:
    dense_points: np.ndarray        # N x 2, evenly-sampled points -- for visualization
    spline_params: tuple | None     # (t, c, k) from splprep -- None only if degenerate
    origin_offset: tuple[int, int]  # page-coordinate placement, inherited from Component
    degenerate: bool = False        # True = single-point segment, no real spline fit


@dataclass(frozen=True)
class RecenterParams:
    """Controls used by the hybrid/prune/recenter experiment pipeline.

    Kept separate from the public function defaults so an experiment can vary
    related values together while existing callers retain their behaviour.
    Values expressed as ratios are scaled by the component half-width.
    """
    hybrid_width_percentile: float = 73.23055871712805
    hybrid_dilation_iterations: int = 1
    max_spur_length: int = 2
    max_shift_ratio: float = 0.31080310858995536
    tangent_lookback: int = 3
    ray_limit_ratio: float = 1.9301960287900635
    red_profile_radius: int = 2
    displacement_profile_radius: int = 1
    min_red_region_area_factor: float = 1.270458780815832
    outline_red_dilation_extra: int = 0
    existing_skeleton_moat: int = 1
    allowed_new_red_pixels: int = 0


@dataclass(frozen=True)
class CorrectionParams:
    """Controls for `correct_skeleton_from_fidelity()`.

    Defaults are tuned on real scanned handwriting (4-6 page validation curve).
    """
    max_iterations: int = 2
    min_iou_improvement: float = 0.001
    max_spur_length: int = 3
    max_shift_ratio: float = 0.5          # max normal shift = half_width * ratio
    ray_limit_ratio: float = 2.6          # ray search limit = max(2.0, half_width * ratio)
    tangent_lookback: int = 2             # +/- index window for segment tangent
    profile_smooth_radius: int = 4        # moving-average radius along segment
    path_smoothing_per_point: float = 0.15
    min_region_area_factor: float = 0.5   # min red area = max(4, int(pi * half_width^2 * factor))
    safe_interior_ratio: float = 0.5      # inserted paths stay >= max(1.0, half_width * ratio) inside ink


class CenterlineExtractor(Protocol):
    def extract(self, mask: np.ndarray) -> np.ndarray:
        """mask: uint8 ink blob (0/255) -> uint8 skeleton (0/255), same shape, 1px wide."""
        ...


class ZhangSuenExtractor:
    """Default centerline extractor. Thin wrapper around skimage's
    skeletonize(), which implements Zhang-Suen thinning -- the same
    algorithm confirmed safe (doesn't introduce gaps) during the old P1
    postmortem."""

    def extract(self, mask: np.ndarray) -> np.ndarray:
        if mask.ndim != 2:
            raise ValueError("mask must be a 2D binary array")
        if mask.dtype != np.uint8:
            raise ValueError("mask must be dtype uint8 (0/255)")

        if not np.any(mask):
            return np.zeros_like(mask)

        skeleton_bool = skeletonize(mask > 0)
        return (skeleton_bool.astype(np.uint8)) * 255


class MedialAxisExtractor:
    """Alternative centerline extractor, for comparison against Zhang-Suen.
    Based on the distance transform: finds the ridge of points locally
    farthest from the ink boundary, rather than iterative pixel thinning.
    Tends to behave differently at tapered stroke ends -- worth comparing
    directly on real handwriting rather than assuming either is better."""

    def extract(self, mask: np.ndarray) -> np.ndarray:
        if mask.ndim != 2:
            raise ValueError("mask must be a 2D binary array")
        if mask.dtype != np.uint8:
            raise ValueError("mask must be dtype uint8 (0/255)")

        if not np.any(mask):
            return np.zeros_like(mask)

        skeleton_bool = medial_axis(mask > 0)
        return (skeleton_bool.astype(np.uint8)) * 255


class HybridExtractor:
    """
    Combines both approaches based on local stroke width: Zhang-Suen is
    cleaner on simple, uniform-width strokes; medial axis is more
    geometrically accurate at junctions and loop interiors (which are
    locally WIDER than straight strokes). Uses the distance transform to
    find those wide regions, takes medial axis pixels there and
    Zhang-Suen pixels elsewhere, then re-skeletonizes the combined
    result once to guarantee a clean, fully-connected 1px-wide output
    (the two source skeletons don't perfectly align pixel-for-pixel, so
    this cleanup step is required, not optional).
    """

    def __init__(self, width_percentile: float = 73.23055871712805,
                 dilation_iterations: int = 1):
        self.width_percentile = width_percentile
        self.dilation_iterations = dilation_iterations
        self._zs = ZhangSuenExtractor()
        self._ma = MedialAxisExtractor()

    def extract(self, mask: np.ndarray) -> np.ndarray:
        if mask.ndim != 2:
            raise ValueError("mask must be a 2D binary array")
        if mask.dtype != np.uint8:
            raise ValueError("mask must be dtype uint8 (0/255)")
        if not np.any(mask):
            return np.zeros_like(mask)

        dist = distance_transform_edt(mask > 0)
        ink_distances = dist[mask > 0]
        threshold = np.percentile(ink_distances, self.width_percentile)

        wide_region = dist >= threshold
        wide_region = binary_dilation(wide_region, iterations=self.dilation_iterations)

        skel_zs = self._zs.extract(mask) > 0
        skel_ma = self._ma.extract(mask) > 0

        hybrid = np.where(wide_region, skel_ma, skel_zs)
        if not np.any(hybrid):
            return np.zeros_like(mask)

        hybrid_clean = skeletonize(hybrid)  # fixes seams/doubled-width at region boundaries
        return (hybrid_clean.astype(np.uint8)) * 255


def _neighbor_count(skeleton: np.ndarray, y: int, x: int) -> int:
    """Counts 8-connected skeleton neighbors of pixel (y, x)."""
    h, w = skeleton.shape
    count = 0
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and skeleton[ny, nx] > 0:
                count += 1
    return count


def _get_skeleton_neighbors(skel_set: set, y: int, x: int) -> list:
    """8-connected skeleton neighbors of (y, x), using a set for O(1) lookup."""
    neighbors = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            p = (y + dy, x + dx)
            if p in skel_set:
                neighbors.append(p)
    return neighbors


def _find_branch_and_endpoints(skeleton: np.ndarray) -> tuple[set, set]:
    """
    branch_points: pixels with 3+ skeleton neighbors (junctions, loop attachments)
    endpoints: pixels with exactly 1 skeleton neighbor (stroke tips)
    """
    ys, xs = np.where(skeleton > 0)
    skel_set = set(zip(ys.tolist(), xs.tolist()))

    branch_points, endpoints = set(), set()
    for p in skel_set:
        degree = len(_get_skeleton_neighbors(skel_set, *p))
        if degree == 1:
            endpoints.add(p)
        elif degree >= 3:
            branch_points.add(p)

    return branch_points, endpoints


def _split_into_segments(skeleton: np.ndarray, branch_points: set, endpoints: set) -> list:
    """
    Splits a skeleton into branch-free paths. Each returned array is an
    ordered sequence of (y, x) points from one node to another node --
    which may be the SAME node (a loop attached to the rest of the shape,
    e.g. the top of a cursive 'b' or 'o'). Fully isolated closed loops
    (no branch/endpoint anywhere) are handled separately at the end.

    Returns: list of np.ndarray, each shape (N, 2).
    """
    ys, xs = np.where(skeleton > 0)
    skel_set = set(zip(ys.tolist(), xs.tolist()))
    nodes = branch_points | endpoints

    visited_edges = set()
    segments = []

    def walk(start, first_step):
        path = [start, first_step]
        visited_edges.add(frozenset((start, first_step)))
        prev, current = start, first_step

        while current not in nodes:
            candidates = [n for n in _get_skeleton_neighbors(skel_set, *current) if n != prev]
            if len(candidates) != 1:
                break  # dead end or ambiguity -- stop safely rather than guess
            nxt = candidates[0]
            visited_edges.add(frozenset((current, nxt)))
            prev, current = current, nxt
            path.append(current)

        return path

    for node in nodes:
        for neighbor in _get_skeleton_neighbors(skel_set, *node):
            edge = frozenset((node, neighbor))
            if edge in visited_edges:
                continue
            segments.append(np.array(walk(node, neighbor)))

    # fully isolated closed loops: pixels no node-based walk ever reached
    used_pixels = {tuple(pt) for seg in segments for pt in seg}
    remaining = skel_set - used_pixels

    while remaining:
        start = next(iter(remaining))
        path = [start]
        remaining.discard(start)
        prev, current = None, start

        while True:
            candidates = [n for n in _get_skeleton_neighbors(skel_set, *current) if n != prev]
            if not candidates:
                break  # isolated single pixel
            nxt = candidates[0]
            if nxt == start:
                path.append(start)  # close the loop
                break
            path.append(nxt)
            remaining.discard(nxt)
            prev, current = current, nxt

        segments.append(np.array(path))

    return segments


class NoiseSuppressor(Protocol):
    def suppress(self, points: np.ndarray) -> np.ndarray:
        """points: N x 2 ordered raw points -> fewer, denoised N' x 2 points."""
        ...


def _perpendicular_distance(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    """Distance from `point` to the line segment start-end (used by RDP)."""
    if np.array_equal(start, end):
        return float(np.linalg.norm(point - start))
    line_vec = end - start
    point_vec = point - start
    line_len = np.linalg.norm(line_vec)
    proj = np.dot(point_vec, line_vec) / (line_len ** 2)
    proj = np.clip(proj, 0.0, 1.0)
    closest = start + proj * line_vec
    return float(np.linalg.norm(point - closest))


def _rdp(points: np.ndarray, epsilon: float) -> np.ndarray:
    """Standard recursive Ramer-Douglas-Peucker simplification."""
    if len(points) < 3:
        return points

    start, end = points[0], points[-1]
    max_dist = 0.0
    max_idx = 0

    for i in range(1, len(points) - 1):
        dist = _perpendicular_distance(points[i], start, end)
        if dist > max_dist:
            max_dist = dist
            max_idx = i

    if max_dist > epsilon:
        left = _rdp(points[:max_idx + 1], epsilon)
        right = _rdp(points[max_idx:], epsilon)
        return np.vstack([left[:-1], right])
    else:
        return np.array([start, end])


class RDPSuppressor:
    """Default noise suppressor. Strips pixel-level jitter from a raw
    centerline walk before spline fitting -- this is the main lever
    against the squiggly-line problem: fitting a spline through every
    noisy pixel produces a wobbly curve, RDP first reduces the point
    count to only the geometrically significant ones.

    Very short segments (< min_points) are returned untouched, and closed
    loops are never collapsed below 4 points (3 distinct vertices + closing
    point) so tiny loops like 'e' or 'o' cannot be flattened into a line.
    """

    def __init__(self, epsilon: float = 2.0, min_points: int = 4):
        if epsilon < 0:
            raise ValueError("epsilon must be non-negative")
        if min_points < 2:
            raise ValueError("min_points must be at least 2")
        self.epsilon = float(epsilon)  # max allowed deviation, in pixels
        self.min_points = int(min_points)

    def suppress(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=float)
        if len(pts) < self.min_points:
            return pts  # too short to simplify safely
        closed = bool(len(pts) >= 4 and np.array_equal(pts[0], pts[-1]))
        simplified = _rdp(pts, self.epsilon)
        if closed and len(simplified) < 4:
            return pts  # never crush a tiny closed loop flat
        return simplified


def prune_spurs(skeleton: np.ndarray, max_spur_length: int = 2) -> np.ndarray:
    """
    Removes short dangling branches (spurs) from a skeleton -- both at
    outer stroke tips (thinning-artifact curls) and near true branch
    points (boundary-noise forks at junctions like a cursive 't' or
    'b'-'e' connection). Iterative: removing one spur can expose a new
    short one, so this repeats until no more short spurs remain or
    max_spur_length iterations pass (safety cap, not a tuning parameter).

    skeleton: uint8, 0/255, 1px wide.
    max_spur_length: spurs shorter than this (in pixels) are removed.
                      Longer branches are assumed to be real strokes,
                      not artifacts, and are left alone.
    """
    skel = (skeleton > 0).copy()

    for _ in range(max_spur_length):
        ys, xs = np.where(skel)
        if len(ys) == 0:
            break

        degree = {}
        for y, x in zip(ys, xs):
            degree[(y, x)] = _neighbor_count(skel, y, x)

        endpoints = [p for p, d in degree.items() if d == 1]
        if not endpoints:
            break  # closed loop or no endpoints left -- nothing more to prune

        removed_any = False
        for start in endpoints:
            if not skel[start]:
                continue  # already removed as part of an earlier spur this pass

            path = [start]
            current = start
            prev = None

            for _ in range(max_spur_length + 1):
                y, x = current
                neighbors = []
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dy == 0 and dx == 0:
                            continue
                        ny, nx = y + dy, x + dx
                        if (ny, nx) != prev and 0 <= ny < skel.shape[0] and 0 <= nx < skel.shape[1] and skel[ny, nx]:
                            neighbors.append((ny, nx))

                if len(neighbors) != 1:
                    break

                prev = current
                current = neighbors[0]
                path.append(current)

                if _neighbor_count(skel, current[0], current[1]) >= 3:
                    break

            if len(path) <= max_spur_length and _neighbor_count(skel, current[0], current[1]) >= 3:
                for (py, px) in path[:-1]:
                    skel[py, px] = False
                removed_any = True

        if not removed_any:
            break

    return (skel.astype(np.uint8)) * 255


def estimate_stroke_width(mask: np.ndarray, skeleton: np.ndarray) -> int:
    """
    ONE representative stroke-width radius for the whole component,
    used to uniformly dilate the skeleton for fidelity comparison.

    Deliberately NOT sampled per-pixel at each skeleton point -- that
    would trivially "succeed," since every skeleton pixel sits inside
    real ink by construction and would always get a locally-correct
    radius there regardless of whether the skeleton's PATH is actually
    well-centered. A single global width makes the test sensitive to
    real positional/path deviations instead of self-correcting around
    them.
    """
    dist = distance_transform_edt(mask > 0)
    ys, xs = np.where(skeleton > 0)
    if len(ys) == 0:
        return 1
    widths = dist[ys, xs]
    return max(1, int(round(np.median(widths))))


def reconstruct_from_skeleton(skeleton: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Reconstructs the filled shape by dilating the skeleton UNIFORMLY,
    using one representative stroke-width radius for the whole
    component (see estimate_stroke_width) -- like stroking a fixed-width
    pen along the traced path -- not by custom-fitting a radius at each
    individual point. Used purely for measuring skeleton fidelity, not
    part of the production fitting pipeline.
    """
    radius = estimate_stroke_width(mask, skeleton)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
    skel_u8 = (skeleton > 0).astype(np.uint8) * 255
    recon = cv2.dilate(skel_u8, kernel)
    return recon


def skeleton_fidelity(mask: np.ndarray, skeleton: np.ndarray) -> dict:
    """
    Scores how faithfully a skeleton represents the original ink shape.

    Returns:
        iou: intersection-over-union between original mask and the
             skeleton's disk-reconstruction. 1.0 = perfect, lower = worse.
        missed_pixels: real ink the skeleton's reconstruction failed to
                        cover -- indicates a gap or a path that deviated
                        away from where the ink actually is.
        extra_pixels: reconstruction area with no real ink underneath --
                      indicates the skeleton path deviated outside the
                      real stroke (e.g. into a spur or noise artifact).
        reconstruction: the actual reconstructed image, for visualization.
    """
    recon = reconstruct_from_skeleton(skeleton, mask)
    mask_bool = mask > 0
    recon_bool = recon > 0

    intersection = np.sum(mask_bool & recon_bool)
    union = np.sum(mask_bool | recon_bool)
    iou = float(intersection / union) if union > 0 else 1.0

    missed = int(np.sum(mask_bool & ~recon_bool))
    extra = int(np.sum(recon_bool & ~mask_bool))

    return {
        "iou": iou,
        "missed_pixels": missed,
        "extra_pixels": extra,
        "reconstruction": recon,
    }


def render_fidelity_diff(mask: np.ndarray, skeleton: np.ndarray) -> np.ndarray:
    """
    Color-coded diff for visual debugging:
      GREEN = mask and reconstruction agree (correctly represented ink)
      RED   = mask has ink, reconstruction missed it (skeleton gap/deviation)
      BLUE  = reconstruction claims ink that isn't really there (skeleton
              path went somewhere it shouldn't have)
    """
    result = skeleton_fidelity(mask, skeleton)
    recon_bool = result["reconstruction"] > 0
    mask_bool = mask > 0

    h, w = mask.shape
    diff = np.zeros((h, w, 3), dtype=np.uint8)
    diff[mask_bool & recon_bool] = (0, 200, 0)      # green: agree
    diff[mask_bool & ~recon_bool] = (0, 0, 255)     # red: missed
    diff[~mask_bool & recon_bool] = (255, 0, 0)     # blue: extra

    return diff


def _reconstruct_with_local_widths(skeleton: np.ndarray, widths: np.ndarray) -> np.ndarray:
    """Rasterize a skeleton with one half-width per skeleton pixel.

    This is deliberately private: the existing public fidelity functions retain
    their fixed-width semantics.  The correction loop needs this local model so
    symmetric blue error can reduce width without moving a correctly centred
    line.
    """
    reconstruction = np.zeros(skeleton.shape, dtype=np.uint8)
    ys, xs = np.where(skeleton > 0)
    for y, x in zip(ys, xs):
        cv2.circle(reconstruction, (int(x), int(y)), max(1, int(round(widths[y, x]))), 255, -1)
    return reconstruction > 0


def _ray_ink_extent(mask_bool: np.ndarray, point: np.ndarray, direction: np.ndarray,
                    max_distance: float, step: float = 0.5) -> float | None:
    """Measure the contiguous ink run from ``point`` along one normal ray.

    A ray is intentionally one-dimensional.  Unlike the previous square
    neighbourhood measurement, it cannot mistake a nearby loop or a parallel
    stroke for error belonging to this particular centreline point.
    """
    h, w = mask_bool.shape
    py, px = float(point[0]), float(point[1])
    dy, dx = float(direction[0]), float(direction[1])
    limit = max_distance + step
    n_steps = int(limit / step) + 1
    last_inside = 0.0
    seen_ink = False
    for k in range(n_steps):
        distance = k * step
        if distance >= limit:
            break
        y = round(py + dy * distance)
        x = round(px + dx * distance)
        if not (0 <= y < h and 0 <= x < w) or not mask_bool[y, x]:
            return last_inside if seen_ink else None
        seen_ink = True
        last_inside = distance
    return last_inside


def _smooth_profile(values: np.ndarray, radius: int) -> np.ndarray:
    """Edge-preserving moving-average smoothing for a segment profile."""
    if radius <= 0 or len(values) < 3:
        return values.copy()
    padded = np.pad(values, (radius, radius), mode="edge")
    kernel = np.full(2 * radius + 1, 1.0 / (2 * radius + 1))
    return np.convolve(padded, kernel, mode="valid")


def _smooth_open_path(points: np.ndarray, smoothing_per_point: float = 0.35) -> np.ndarray:
    """Return a dense, endpoint-preserving smoothing spline for one path.

    The skew is computed in floating point, but drawing its rounded raster
    samples still leaves stair-steps.  This final geometric smoothing happens
    before drawing, rather than trying to blur a path after it has become
    pixels again.
    """
    if len(points) < 6:
        return points
    keep = np.r_[True, np.any(np.diff(points, axis=0) != 0, axis=1)]
    pts = points[keep]
    if len(pts) < 6:
        return points
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    if arc[-1] == 0:
        return points
    try:
        tck, _ = splprep([pts[:, 0], pts[:, 1]], u=arc / arc[-1],
                         s=len(pts) * smoothing_per_point, k=3)
        u = np.linspace(0.0, 1.0, max(len(pts) * 3, 24))
        y, x = splev(u, tck)
        smoothed = np.column_stack((y, x))
        smoothed[0], smoothed[-1] = pts[0], pts[-1]
        return smoothed
    except Exception:
        return points


def _shift_segments_from_normal_rays(mask: np.ndarray, skeleton: np.ndarray,
                                     fallback_half_width: float,
                                     max_shift: float,
                                     ray_limit_ratio: float = 3.0,
                                     tangent_lookback: int = 3,
                                     profile_smooth_radius: int = 3,
                                     path_smoothing_per_point: float = 0.35) -> tuple[np.ndarray, np.ndarray]:
    """Re-centre complete paths from measured normal-ray boundary distances.

    For every point on a branch-free path, the two ray lengths provide a direct
    geometric estimate: offset is half their difference and local half-width
    is half their sum.  Those profiles are smoothed along arc length before
    moving any point.  Segment endpoints (including junction pixels) remain
    anchored, preventing corrections on one path from tearing apart a join.
    """
    mask_bool = mask > 0
    branches, ends = _find_branch_and_endpoints(skeleton)
    segments = _split_into_segments(skeleton, branches, ends)
    working = np.zeros(mask.shape, dtype=np.uint8)
    local_widths = np.zeros(mask.shape, dtype=float)
    ray_limit = max(2.0, fallback_half_width * ray_limit_ratio)

    for segment in segments:
        count = len(segment)
        if count < 3:
            for y, x in segment:
                working[y, x] = 1
                local_widths[y, x] = fallback_half_width
            continue

        offsets = np.zeros(count, dtype=float)
        radii = np.full(count, fallback_half_width, dtype=float)
        normals = np.zeros((count, 2), dtype=float)
        valid = np.zeros(count, dtype=bool)
        for i, point in enumerate(segment):
            before, after = max(0, i - tangent_lookback), min(count - 1, i + tangent_lookback)
            tangent = (segment[after] - segment[before]).astype(float)
            tangent_length = np.linalg.norm(tangent)
            if tangent_length == 0:
                continue
            normal = np.array([-tangent[1], tangent[0]]) / tangent_length
            positive = _ray_ink_extent(mask_bool, point, normal, ray_limit)
            negative = _ray_ink_extent(mask_bool, point, -normal, ray_limit)
            if positive is None or negative is None:
                continue
            normals[i] = normal
            offsets[i] = np.clip((positive - negative) / 2.0, -max_shift, max_shift)
            radii[i] = max(1.0, (positive + negative) / 2.0)
            valid[i] = True

        # Do not blend missing measurements into valid ones.  This matters at
        # narrow tips and crossings, where the skeleton may already be outside
        # the mask by a fraction of a pixel.
        if np.any(valid):
            smooth_offsets = _smooth_profile(offsets, radius=profile_smooth_radius)
            smooth_radii = _smooth_profile(radii, radius=profile_smooth_radius)
            smooth_offsets[~valid] = 0.0
            smooth_radii[~valid] = fallback_half_width
        else:
            smooth_offsets, smooth_radii = offsets, radii

        shifted = segment.astype(float).copy()
        # Anchor both path ends.  They are endpoints or branch nodes and must
        # not be dragged sideways by a neighbouring segment's measurement.
        for i in range(1, count - 1):
            if valid[i]:
                shifted[i] += normals[i] * smooth_offsets[i]
        shifted = _smooth_open_path(shifted, smoothing_per_point=path_smoothing_per_point)
        shifted = np.rint(shifted).astype(int)
        shifted[:, 0] = np.clip(shifted[:, 0], 0, mask.shape[0] - 1)
        shifted[:, 1] = np.clip(shifted[:, 1], 0, mask.shape[1] - 1)
        cv2.polylines(working, [shifted[:, ::-1]], False, 1, 1)
        for point, radius in zip(shifted, smooth_radii):
            local_widths[tuple(point)] = max(local_widths[tuple(point)], radius)

    local_widths[working > 0] = np.where(local_widths[working > 0] > 0,
                                           local_widths[working > 0], fallback_half_width)
    return (skeletonize(working > 0).astype(np.uint8) * 255), local_widths


def _insert_missing_centerlines(mask: np.ndarray, skeleton: np.ndarray, reconstruction: np.ndarray,
                                half_width: float, min_region_area: int | None = None,
                                min_region_area_factor: float = 0.5,
                                safe_interior_ratio: float = 0.5) -> np.ndarray:
    """Add medial-axis paths through sizeable red components far from a line.

    The medial axis of the original ink is retained only where it crosses an
    uncovered component and is at least roughly half a stroke-width from the
    boundary.  Thus an inserted path sits approximately half a width inside
    the ink rather than tracing the red component's outer edge.
    """
    red = (mask > 0) & ~reconstruction
    if min_region_area is None:
        min_region_area = max(4, int(np.pi * half_width * half_width * min_region_area_factor))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(red.astype(np.uint8), 8)
    if count <= 1:
        return np.zeros_like(skeleton)
    big_labels = [lbl for lbl in range(1, count) if stats[lbl, cv2.CC_STAT_AREA] >= min_region_area]
    if not big_labels:
        return np.zeros_like(skeleton)
    distance_to_line = distance_transform_edt(skeleton == 0)
    far_components = []
    for label in big_labels:
        component = labels == label
        if np.min(distance_to_line[component]) > half_width:
            far_components.append(component)
    if not far_components:
        return np.zeros_like(skeleton)
    ink_distance = distance_transform_edt(mask > 0)
    medial = medial_axis(mask > 0)
    safe_interior = ink_distance >= max(1.0, half_width * safe_interior_ratio)
    inserted = np.zeros(mask.shape, dtype=np.uint8)
    for component in far_components:
        candidates = medial & binary_dilation(component, iterations=1) & safe_interior
        inserted |= candidates
    return inserted.astype(np.uint8) * 255


def correct_skeleton_from_fidelity(mask: np.ndarray, skeleton: np.ndarray,
                                   max_iterations: int | None = None,
                                   min_iou_improvement: float | None = None,
                                   max_spur_length: int | None = None,
                                   params: CorrectionParams | None = None) -> np.ndarray:
    """Iteratively correct position, local width, and missing centreline paths.

    Assumptions: masks are binary ink images; a single representative stroke
    half-width is a useful starting point; and new paths must be supported by a
    substantial uncovered ink region.  Width is an internal correction state:
    the returned value remains a normal 1-pixel skeleton, preserving callers'
    existing API.
    """
    cfg = params or CorrectionParams()
    iters = cfg.max_iterations if max_iterations is None else max_iterations
    min_gain = cfg.min_iou_improvement if min_iou_improvement is None else min_iou_improvement
    spur_len = cfg.max_spur_length if max_spur_length is None else max_spur_length

    current = (skeleton > 0).astype(np.uint8) * 255
    if not np.any(current) or not np.any(mask):
        return current
    half_width = float(estimate_stroke_width(mask, current))
    widths = np.zeros(mask.shape, dtype=float)
    widths[current > 0] = half_width
    previous_iou = skeleton_fidelity(mask, current)["iou"]

    for _ in range(iters):
        shifted, widths = _shift_segments_from_normal_rays(
            mask, current, half_width,
            max_shift=half_width * cfg.max_shift_ratio,
            ray_limit_ratio=cfg.ray_limit_ratio,
            tangent_lookback=cfg.tangent_lookback,
            profile_smooth_radius=cfg.profile_smooth_radius,
            path_smoothing_per_point=cfg.path_smoothing_per_point,
        )
        seeded_widths = widths.copy()
        seeded_widths[(shifted > 0) & (seeded_widths == 0)] = half_width
        reconstruction = _reconstruct_with_local_widths(shifted, seeded_widths)
        inserted = _insert_missing_centerlines(
            mask, shifted, reconstruction, half_width,
            min_region_area_factor=cfg.min_region_area_factor,
            safe_interior_ratio=cfg.safe_interior_ratio,
        )
        combined = (shifted > 0) | (inserted > 0)
        candidate = skeletonize(combined).astype(np.uint8) * 255
        candidate = prune_spurs(candidate, max_spur_length=spur_len)
        new_iou = skeleton_fidelity(mask, candidate)["iou"]
        if new_iou < previous_iou:
            break  # retain the last known-good geometry
        improvement = new_iou - previous_iou
        # Re-thinning can move a pixel by one cell.  Carry the width from the
        # nearest shifted pixel, then initialise genuinely inserted paths.
        _, nearest = distance_transform_edt(shifted == 0, return_indices=True)
        candidate_widths = seeded_widths[nearest[0], nearest[1]]
        candidate_widths[candidate == 0] = 0
        current, widths, previous_iou = candidate, candidate_widths, new_iou
        widths[current > 0] = np.where(widths[current > 0] > 0,
                                       widths[current > 0], half_width)
        if improvement < min_gain and not np.any(inserted):
            break
    return current


def skew_left_red_first(mask: np.ndarray, skeleton: np.ndarray,
                        global_half_width: int = None, max_shift: float = None,
                        tangent_lookback: int = 2, ray_limit_ratio: float = 2.0,
                        red_profile_radius: int = 6,
                        displacement_profile_radius: int = 5,
                        red_mask: np.ndarray | None = None) -> np.ndarray:
    """Diagnostic one-sided correction: move only toward red on the left.

    This deliberately ignores blue error, local width, and red on the right.
    ``left`` means the left-hand normal after each path is oriented consistently
    from lower-x to higher-x (or top-to-bottom for vertical paths).  It exists
    to make one proposed rule visible in isolation before combining it with any
    other correction mechanism.  By default it shifts affected points by one
    full estimated half-width; pass ``max_shift`` to make that explicit.
    """
    half_width = float(global_half_width or estimate_stroke_width(mask, skeleton))
    if max_shift is None:
        # This is intentionally an all-the-way one-sided experiment: a red
        # region found on the left may move its centreline by a whole pen
        # radius, rather than the earlier one-pixel diagnostic nudge.
        max_shift = half_width
    if red_mask is None:
        reconstruction = reconstruct_from_skeleton(skeleton, mask) > 0
        red = (mask > 0) & ~reconstruction
    else:
        red = red_mask > 0
    branches, ends = _find_branch_and_endpoints(skeleton)
    working = np.zeros(mask.shape, dtype=np.uint8)
    ray_limit = max(2, int(np.ceil(half_width * ray_limit_ratio)))

    for segment in _split_into_segments(skeleton, branches, ends):
        if len(segment) < 3:
            for y, x in segment:
                working[y, x] = 1
            continue
        # _split_into_segments walks from an unordered set of graph nodes.  A
        # stable direction makes "left" mean the same thing on every pass.
        if (segment[-1, 1], segment[-1, 0]) < (segment[0, 1], segment[0, 0]):
            segment = segment[::-1]
        left_red_profile = np.zeros(len(segment), dtype=float)
        normals = np.zeros((len(segment), 2), dtype=float)
        for i in range(len(segment)):
            tangent = (segment[min(len(segment) - 1, i + tangent_lookback)] -
                       segment[max(0, i - tangent_lookback)]).astype(float)
            length = np.linalg.norm(tangent)
            if length == 0:
                continue
            left_normal = np.array([-tangent[1], tangent[0]]) / length
            normals[i] = left_normal
            found_red = False
            for distance in range(max(1, int(np.floor(half_width))), ray_limit + 1):
                y, x = np.rint(segment[i] + left_normal * distance).astype(int)
                if 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and red[y, x]:
                    found_red = True
                    break
            if found_red:
                left_red_profile[i] = 1.0

        # The raw decision is binary per raster pixel, which is what created
        # the saw-tooth paths.  Blur the *amount of movement* along the path,
        # then apply it once; this keeps the same left-red rule while making
        # neighbouring points move by compatible amounts.
        smooth_profile = _smooth_profile(left_red_profile, radius=red_profile_radius)
        raw_displacement = normals * (smooth_profile * max_shift)[:, None]
        # Raster tangents turn in one-pixel increments.  Smooth the vector,
        # not merely its magnitude, so that a tiny normal-direction flip does
        # not turn a otherwise smooth skew into a zig-zag.
        displacement = np.column_stack((
            _smooth_profile(raw_displacement[:, 0], radius=displacement_profile_radius),
            _smooth_profile(raw_displacement[:, 1], radius=displacement_profile_radius),
        ))
        shifted = segment.astype(float).copy()
        for i in range(len(segment)):
            if np.any(normals[i]):
                shifted[i] += displacement[i]
        shifted = _smooth_open_path(shifted)
        shifted = np.rint(shifted).astype(int)
        shifted[:, 0] = np.clip(shifted[:, 0], 0, mask.shape[0] - 1)
        shifted[:, 1] = np.clip(shifted[:, 1], 0, mask.shape[1] - 1)
        cv2.polylines(working, [shifted[:, ::-1]], False, 1, 1)
    # ``working`` is already made of explicit 1px polylines.  Re-thinning the
    # union can turn a harmless near-touch between separate segments into a
    # branch/joint, so preserve the rendered paths exactly.
    return (working > 0).astype(np.uint8) * 255


def _offset_outline_runs_near_red(ink_core: np.ndarray, red_region: np.ndarray,
                                  half_width: int,
                                  dilation_extra: int = 1) -> list[np.ndarray]:
    """Return ordered inward-outline arcs facing one remaining-red component.

    A contour is ordered by OpenCV.  Selecting contiguous runs from that order
    is crucial: masking a contour as an unordered bitmap and re-skeletonizing
    it was what joined nearby, otherwise independent lines into spaghetti.
    """
    near_red = binary_dilation(red_region, iterations=half_width + dilation_extra).astype(np.uint8)
    contours, _ = cv2.findContours(ink_core.astype(np.uint8), cv2.RETR_LIST,
                                   cv2.CHAIN_APPROX_NONE)
    runs = []
    for contour in contours:
        points_xy = contour.reshape(-1, 2)
        if len(points_xy) < 3:
            continue
        selected = np.array([near_red[y, x] > 0 for x, y in points_xy])
        if not np.any(selected):
            continue
        if np.all(selected):
            runs.append(points_xy)
            continue
        # Rotate after a non-selected point, making a wrapped contour behave
        # like a simple linear sequence for run extraction.
        start = int(np.flatnonzero(~selected)[0])
        points_xy = np.roll(points_xy, -(start + 1), axis=0)
        selected = np.roll(selected, -(start + 1))
        run_start = None
        for index, keep in enumerate(selected):
            if keep and run_start is None:
                run_start = index
            elif not keep and run_start is not None:
                if index - run_start >= 3:
                    runs.append(points_xy[run_start:index])
                run_start = None
        if run_start is not None and len(points_xy) - run_start >= 3:
            runs.append(points_xy[run_start:])
    return runs


def _reconstruct_with_fixed_half_width(skeleton: np.ndarray, half_width: int) -> np.ndarray:
    """Fixed-width reconstruction used for comparable candidate experiments."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (half_width * 2 + 1, half_width * 2 + 1))
    return cv2.dilate((skeleton > 0).astype(np.uint8) * 255, kernel) > 0


def _split_candidate_components(candidate: np.ndarray) -> list[np.ndarray]:
    """Keep every disconnected inserted arc as an independently testable path."""
    count, labels = cv2.connectedComponents((candidate > 0).astype(np.uint8), 8)
    paths = []
    for label in range(1, count):
        path = labels == label
        if np.any(path):
            paths.append(path)
    return paths


def _prune_paths_without_red_regression(mask: np.ndarray, base_skeleton: np.ndarray,
                                        candidate_paths: list[np.ndarray],
                                        half_width: int,
                                        allowed_new_red_pixels: int = 1) -> np.ndarray:
    """Greedily remove inserted paths that uniquely cover no real ink.

    Candidates are tested from smallest to largest.  A path is retained only
    when removing it would make at least ``allowed_new_red_pixels + 1`` ink
    pixels become newly red.  The fixed reconstruction width prevents a
    candidate removal from changing the measuring ruler itself.
    """
    active = [path.copy() for path in candidate_paths if np.any(path)]
    for index in sorted(range(len(active)), key=lambda i: np.count_nonzero(active[i])):
        if not np.any(active[index]):
            continue
        current = base_skeleton > 0
        for path in active:
            current |= path
        trial = base_skeleton > 0
        for other_index, path in enumerate(active):
            if other_index != index:
                trial |= path
        current_reconstruction = _reconstruct_with_fixed_half_width(current, half_width)
        trial_reconstruction = _reconstruct_with_fixed_half_width(trial, half_width)
        newly_red = int(np.sum((mask > 0) & current_reconstruction & ~trial_reconstruction))
        if newly_red <= allowed_new_red_pixels:
            active[index][:] = False

    kept = np.zeros(mask.shape, dtype=bool)
    for path in active:
        kept |= path
    return kept


def add_centerlines_in_missing_red(mask: np.ndarray, skeleton: np.ndarray,
                                   global_half_width: int = None,
                                   min_region_area: int = None,
                                   params: RecenterParams | None = None) -> np.ndarray:
    """Add paths rather than bending paths into unsupported red ink.

    A candidate centreline is made from the skeleton of the red region eroded
    by one pen radius.  Every candidate pixel is therefore at least a
    half-width inside the red boundary: re-outlining it with that same pen
    radius cannot spill outside the red region.  Existing skeleton pixels are
    never moved, which avoids the zig-zag produced by forced skewing.
    """
    half_width = int(round(global_half_width or estimate_stroke_width(mask, skeleton)))
    half_width = max(1, half_width)
    reconstruction = _reconstruct_with_fixed_half_width(skeleton, half_width)
    red = (mask > 0) & ~reconstruction
    params = params or RecenterParams()
    if min_region_area is None:
        # Remaining-red crescents can be narrow but long.  Their area is not
        # necessarily a complete pen disk, so do not discard them on that
        # basis alone.
        min_region_area = max(8, int(round(half_width * params.min_red_region_area_factor)))

    count, labels, stats, _ = cv2.connectedComponentsWithStats(red.astype(np.uint8), 8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (half_width * 2 + 1, half_width * 2 + 1))
    # This is the locus of points exactly one half-width inside the original
    # ink edge.  Stroking it by that same radius puts its outside outline on
    # the red/ink boundary while allowing its inside outline to overlap the
    # already reconstructed stroke.
    ink_core = cv2.erode((mask > 0).astype(np.uint8), kernel) > 0
    # OpenCV drawing requires an integer image; a boolean canvas raises an
    # overload error in cv2.polylines.
    candidate_paths = []
    for label in range(1, count):
        region = labels == label
        if stats[label, cv2.CC_STAT_AREA] < min_region_area:
            continue
        core = cv2.erode(region.astype(np.uint8), kernel) > 0
        if np.any(core):
            candidate_paths.extend(_split_candidate_components(skeletonize(core)))
            continue
        # A residual red crescent is too thin to contain an entire new stroke
        # by itself.  Its outer edge is still legitimate ink, though: add the
        # matching inward offset of the ORIGINAL ink outline.  This is the
        # requested "new line whose outline sits on the red outline" case.
        for run_xy in _offset_outline_runs_near_red(
            ink_core, region, half_width, params.outline_red_dilation_extra,
        ):
            # Draw only this ordered contour arc.  It remains an independent
            # path; no bitmap thinning is allowed to invent a connection.
            candidate = np.zeros(mask.shape, dtype=np.uint8)
            cv2.polylines(candidate, [run_xy], False, 1, 1)
            candidate_paths.extend(_split_candidate_components(candidate))

    if not candidate_paths:
        return (skeleton > 0).astype(np.uint8) * 255
    # Leave a one-pixel moat around the old skeleton.  Two paths that merely
    # touch diagonally are 8-connected to downstream topology code, so keeping
    # this separation is what lets them remain genuinely disconnected.
    existing_neighbourhood = binary_dilation(
        skeleton > 0, iterations=params.existing_skeleton_moat,
    )
    separated_paths = []
    for path in candidate_paths:
        separated = path & ~existing_neighbourhood
        separated_paths.extend(_split_candidate_components(separated))
    inserted = _prune_paths_without_red_regression(
        mask, skeleton, separated_paths, half_width,
        allowed_new_red_pixels=params.allowed_new_red_pixels,
    )
    return (((skeleton > 0) | inserted).astype(np.uint8)) * 255


def recenter_skeleton(mask: np.ndarray, skeleton: np.ndarray,
                       global_half_width: int = None, max_shift: float = None,
                       params: RecenterParams | None = None) -> np.ndarray:
    """Skew toward left-side red, then add paths for red still uncovered.

    The second stage measures red against the *skewed* skeleton, not the input
    skeleton.  It therefore only adds a line where skewing did not already
    cover the ink, and positions that line a half-width inside the remaining
    red region.
    """
    params = params or RecenterParams()
    half_width = float(global_half_width or estimate_stroke_width(mask, skeleton))
    if max_shift is None:
        max_shift = half_width * params.max_shift_ratio
    skewed = skew_left_red_first(
        mask, skeleton, global_half_width=global_half_width, max_shift=max_shift,
        tangent_lookback=params.tangent_lookback,
        ray_limit_ratio=params.ray_limit_ratio,
        red_profile_radius=params.red_profile_radius,
        displacement_profile_radius=params.displacement_profile_radius,
    )
    return add_centerlines_in_missing_red(
        mask, skewed, global_half_width=global_half_width, params=params,
    )


def correct_skeleton_hybrid(
    mask: np.ndarray,
    skeleton: np.ndarray,
    params: CorrectionParams | None = None,
    recenter_params: RecenterParams | None = None,
    min_red_area_factor: float = 1.2,
    min_added_pixels: int = 4,
) -> np.ndarray:
    """Hybrid correction: fidelity everywhere, targeted clean recenter only on big red patches.

    Mirrors ``HybridExtractor``:
      1. Run ``correct_skeleton_from_fidelity`` for clean centering on normal strokes.
      2. Find sizeable remaining uncovered-red blobs (e.g. double-wide retraced stems
         where a single centerline is too narrow).  If none exist, return as-is.
      3. Shift smoothly *only* beside those big red blobs, re-thin the shifted path
         so 2x2 polyline corners never shatter into micro-segments, then insert a
         clean 1px-thin second line inside the remaining uncovered red patch.
      4. Roll back to the fidelity skeleton unless IoU strictly improves.
    """
    skel_fid = correct_skeleton_from_fidelity(mask, skeleton, params=params)
    if not np.any(skel_fid) or not np.any(mask):
        return skel_fid

    half_width = max(1, int(round(estimate_stroke_width(mask, skel_fid))))
    recon = _reconstruct_with_fixed_half_width(skel_fid, half_width)
    red = (mask > 0) & ~recon
    min_red_area = max(12, int(round(np.pi * half_width * half_width * min_red_area_factor)))

    count, labels, stats, _ = cv2.connectedComponentsWithStats(red.astype(np.uint8), 8)
    big_red = np.zeros(mask.shape, dtype=bool)
    for lbl in range(1, count):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_red_area:
            big_red |= (labels == lbl)
    if not np.any(big_red):
        return skel_fid

    rparams = recenter_params or RecenterParams()
    # Smoothly shift ONLY segments adjacent to big_red (no boundary cut seam),
    # then re-thin immediately so cv2.polylines 2x2 clumps don't shatter segments.
    skewed = skew_left_red_first(
        mask, skel_fid,
        global_half_width=half_width,
        max_shift=half_width * rparams.max_shift_ratio,
        tangent_lookback=rparams.tangent_lookback,
        ray_limit_ratio=rparams.ray_limit_ratio,
        red_profile_radius=rparams.red_profile_radius,
        displacement_profile_radius=rparams.displacement_profile_radius,
        red_mask=big_red,
    )
    skewed_thin = (skeletonize(skewed > 0).astype(np.uint8)) * 255

    # Only allow second lines inside a dilated zone around big_red.
    patch_zone = binary_dilation(big_red, iterations=half_width * 3 + 2)
    with_second = add_centerlines_in_missing_red(
        mask, skewed_thin, global_half_width=half_width, params=rparams,
    )
    added_raw = (with_second > 0) & ~(skewed_thin > 0) & patch_zone
    if np.any(added_raw):
        added_thin = skeletonize(added_raw)
        # Drop tiny isolated specks (< min_added_pixels) so only real second strokes remain.
        a_cnt, a_lbl, a_stats, _ = cv2.connectedComponentsWithStats(added_thin.astype(np.uint8), 8)
        added_clean = np.zeros(mask.shape, dtype=bool)
        for lbl in range(1, a_cnt):
            if a_stats[lbl, cv2.CC_STAT_AREA] >= min_added_pixels:
                added_clean |= (a_lbl == lbl)
    else:
        added_clean = np.zeros(mask.shape, dtype=bool)

    candidate = (((skewed_thin > 0) | added_clean).astype(np.uint8)) * 255
    iou_before = skeleton_fidelity(mask, skel_fid)["iou"]
    iou_after = skeleton_fidelity(mask, candidate)["iou"]
    return candidate if iou_after > iou_before else skel_fid


def _seam_is_smooth(path: np.ndarray, min_cos: float = 0.5) -> bool:
    """True if a closed path (path[0] == path[-1]) passes smoothly across its seam.

    Isolated ovals like 'o' have aligned incoming/outgoing tangents (cos ~ 1.0)
    and benefit from periodic splines (per=True). Teardrop junction loops like
    'd', 'b', or 'g' meet at a sharp corner (cos < 0.5); forcing per=True there
    makes a cubic spline balloon outside the ink.
    """
    if len(path) < 4 or not np.array_equal(path[0], path[-1]):
        return False
    step = 1 if len(path) < 12 else min(3, (len(path) - 1) // 4)
    v_out = path[step] - path[0]
    v_in = path[-1] - path[-1 - step]
    n_out = float(np.linalg.norm(v_out))
    n_in = float(np.linalg.norm(v_in))
    if n_out == 0.0 or n_in == 0.0:
        return False
    return float(np.dot(v_in, v_out) / (n_in * n_out)) >= min_cos


def _max_distance_to_polyline(dense: np.ndarray, poly: np.ndarray) -> float:
    """Maximum Euclidean distance from sampled curve points to a reference polyline."""
    if len(dense) == 0 or len(poly) < 2:
        return 0.0
    if len(dense) > 128:
        idx = np.linspace(0, len(dense) - 1, 128).astype(int)
        pts = dense[idx]
    else:
        pts = dense
    a = poly[:-1]
    b = poly[1:]
    ab = b - a
    ab_sq = np.sum(ab * ab, axis=1)
    safe_sq = np.where(ab_sq > 0.0, ab_sq, 1.0)
    ap = pts[:, None, :] - a[None, :, :]
    t = np.where(ab_sq[None, :] > 0.0, np.sum(ap * ab[None, :, :], axis=2) / safe_sq[None, :], 0.0)
    t = np.clip(t, 0.0, 1.0)
    proj = a[None, :, :] + t[:, :, None] * ab[None, :, :]
    d_sq = np.sum((pts[:, None, :] - proj) ** 2, axis=2)
    return float(np.sqrt(np.min(d_sq, axis=1)).max())


def _smooth_closed_path(points: np.ndarray, smoothing_per_point: float = 0.35) -> np.ndarray:
    """Periodic smoothing spline for a closed loop (first point == last point).

    Falls back to endpoint-anchored open smoothing when the loop meets at a
    sharp junction corner so teardrop loops ('d', 'b') don't balloon.
    """
    pts = np.asarray(points, dtype=float)
    keep = np.r_[True, np.any(np.diff(pts, axis=0) != 0, axis=1)]
    pts = pts[keep]
    if len(pts) < 7 or not np.array_equal(pts[0], pts[-1]):
        return np.asarray(points, dtype=float)
    if not _seam_is_smooth(pts):
        return _smooth_open_path(pts, smoothing_per_point=smoothing_per_point)
    unique = pts[:-1]
    path = np.vstack([unique, unique[0]])
    seg_lens = np.linalg.norm(np.diff(path, axis=0), axis=1)
    total = float(seg_lens.sum())
    if total == 0:
        return np.asarray(points, dtype=float)
    u = np.r_[0.0, np.cumsum(seg_lens)] / total
    try:
        tck, _ = splprep([path[:, 0], path[:, 1]], u=u,
                         s=len(unique) * smoothing_per_point, per=True, k=3)
        u_dense = np.linspace(0.0, 1.0, max(len(unique) * 3, 24), endpoint=True)
        y, x = splev(u_dense, tck)
        smoothed = np.column_stack((y, x))
        smoothed[-1] = smoothed[0]
        return smoothed
    except Exception:
        return np.asarray(points, dtype=float)


def smooth_segments(segments: list[np.ndarray], smoothing_per_point: float = 0.35) -> list[np.ndarray]:
    """Smooth ordered branch-free segments in float space without rasterizing.

    Working directly on ordered float paths (instead of re-painting onto a
    pixel bitmap with cv2.line) guarantees segment count and endpoint/junction
    positions stay exact.
    """
    if smoothing_per_point < 0:
        raise ValueError("smoothing_per_point must be non-negative")
    out: list[np.ndarray] = []
    for seg in segments:
        pts = np.asarray(seg, dtype=float)
        if smoothing_per_point == 0 or len(pts) < 6:
            out.append(pts.copy())
            continue
        if np.array_equal(pts[0], pts[-1]):
            out.append(_smooth_closed_path(pts, smoothing_per_point=smoothing_per_point))
        else:
            out.append(_smooth_open_path(pts, smoothing_per_point=smoothing_per_point))
    return out


class SplineFitter(Protocol):
    """Turns one ordered, already-simplified path into a drawable curve."""

    def fit(self, points: np.ndarray,
            origin_offset: tuple[int, int] = (0, 0)) -> Curve:
        """points: N x 2 ordered local (y, x) points -> fitted Curve."""
        ...


class BSplineFitter:
    """Arc-length-parameterized interpolating B-spline fitter.

    The input is expected to have already passed through RDP, so the default
    is ``s=0``: every retained point is geometrically significant and should
    be interpolated.  ``sample_spacing`` is in the same coordinate units as
    the input (normally pixels) and controls output density by curve length,
    rather than by an arbitrary fixed sample count.

    If SciPy cannot construct a spline, the input path is retained as a
    densely arc-length-resampled polyline.  That is deliberately *not* a
    degenerate curve: callers can still draw and order the multi-point stroke;
    ``spline_params is None`` identifies this fallback.
    """

    def __init__(self, sample_spacing: float = 0.5, smoothing: float = 0.0,
                 smoothing_per_point: float | None = None,
                 max_overshoot: float = 1.25):
        if sample_spacing <= 0:
            raise ValueError("sample_spacing must be positive")
        if smoothing < 0:
            raise ValueError("smoothing must be non-negative")
        if smoothing_per_point is not None and smoothing_per_point < 0:
            raise ValueError("smoothing_per_point must be non-negative")
        if max_overshoot <= 0:
            raise ValueError("max_overshoot must be positive")
        self.sample_spacing = float(sample_spacing)
        self.smoothing = float(smoothing)
        self.smoothing_per_point = smoothing_per_point
        self.max_overshoot = float(max_overshoot)

    @staticmethod
    def _remove_consecutive_duplicates(points: np.ndarray) -> np.ndarray:
        if len(points) == 0:
            return points
        keep = np.r_[True, np.any(np.diff(points, axis=0) != 0, axis=1)]
        return points[keep]

    def _sample_polyline(self, points: np.ndarray, closed: bool) -> np.ndarray:
        """Resample a polyline at roughly ``sample_spacing`` intervals."""
        path = np.vstack([points, points[0]]) if closed else points
        lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
        total_length = float(lengths.sum())
        if total_length == 0:
            return points[:1].copy()

        count = max(2, int(np.ceil(total_length / self.sample_spacing)) + 1)
        distances = np.linspace(0.0, total_length, count)
        cumulative = np.r_[0.0, np.cumsum(lengths)]
        samples = np.empty((count, 2), dtype=float)
        for axis in range(2):
            samples[:, axis] = np.interp(distances, cumulative, path[:, axis])
        return samples

    def fit(self, points: np.ndarray,
            origin_offset: tuple[int, int] = (0, 0)) -> Curve:
        pts = np.asarray(points, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 2:
            raise ValueError("points must be an N x 2 array")
        if not np.all(np.isfinite(pts)):
            raise ValueError("points must contain only finite coordinates")

        pts = self._remove_consecutive_duplicates(pts)
        if len(pts) == 0:
            raise ValueError("points must contain at least one point")
        if len(pts) == 1:
            return Curve(pts.copy(), None, origin_offset, degenerate=True)

        closed = bool(np.array_equal(pts[0], pts[-1]))
        # The repeated endpoint declares closure but is not an independent
        # periodic-spline control point (it doesn't count toward degree choice).
        fit_points = pts[:-1] if closed else pts
        if len(fit_points) == 1:
            return Curve(fit_points.copy(), None, origin_offset, degenerate=True)

        path = np.vstack([fit_points, fit_points[0]]) if closed else fit_points
        segment_lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
        total_length = float(segment_lengths.sum())
        if total_length == 0:
            return Curve(fit_points[:1].copy(), None, origin_offset, degenerate=True)

        # Only use periodic wrap-around (per=True) when the seam is genuinely smooth
        # (like an 'o'); sharp teardrop junction loops ('d', 'b') stay endpoint-anchored
        # so cubic splines don't balloon outside the ink at the corner.
        periodic = closed and _seam_is_smooth(path)
        n_ctrl = len(fit_points) if periodic else len(path)
        degree = min(3, n_ctrl - 1)
        smoothing = (self.smoothing if self.smoothing_per_point is None
                     else self.smoothing_per_point * n_ctrl)

        def _try_spline(deg: int, centripetal: bool) -> Curve | None:
            weights = np.sqrt(segment_lengths) if centripetal else segment_lengths
            w_total = float(weights.sum())
            if w_total == 0:
                return None
            u_param = np.r_[0.0, np.cumsum(weights)] / w_total
            try:
                tck, _ = splprep(
                    [path[:, 0], path[:, 1]], u=u_param,
                    s=smoothing, per=periodic, k=deg,
                )
                probe_count = max(256, int(np.ceil(total_length / self.sample_spacing)) * 8)
                probe_u = np.linspace(0.0, 1.0, probe_count, endpoint=True)
                probe_y, probe_x = splev(probe_u, tck)
                probe = np.column_stack([probe_y, probe_x])
                curve_length = float(np.linalg.norm(np.diff(probe, axis=0), axis=1).sum())
                sample_count = max(2, int(np.ceil(curve_length / self.sample_spacing)) + 1)
                u_dense = np.linspace(0.0, 1.0, sample_count, endpoint=True)
                dense_y, dense_x = splev(u_dense, tck)
                dense_points = np.column_stack([dense_y, dense_x])
                if _max_distance_to_polyline(dense_points, path) > self.max_overshoot:
                    return None
                return Curve(dense_points, tck, origin_offset, degenerate=False)
            except Exception:
                return None

        # Try centripetal cubic first (provably suppresses overshoot on uneven chords),
        # then quadratic if needed, then safe polyline fallback.
        for deg, cent in ((degree, True), (min(2, degree), True)):
            if deg < 1:
                continue
            fitted = _try_spline(deg, cent)
            if fitted is not None:
                return fitted

        return Curve(self._sample_polyline(fit_points, closed), None,
                     origin_offset, degenerate=False)


@dataclass(frozen=True)
class CurveFitterConfig:
    """Immutable configuration for `CurveFitter`."""
    prune_max_spur_length: int = 2
    correction: str = "hybrid"              # "none" | "fidelity" | "recenter" | "hybrid"
    correction_params: CorrectionParams = CorrectionParams()
    recenter_params: RecenterParams = RecenterParams()
    smoothing_per_point: float = 0.35       # vector-space smoothing; 0 disables it

    def __post_init__(self):
        if self.correction not in ("none", "fidelity", "recenter", "hybrid"):
            raise ValueError(f"correction must be 'none', 'fidelity', 'recenter', or 'hybrid', got {self.correction!r}")
        if self.prune_max_spur_length < 0:
            raise ValueError("prune_max_spur_length must be non-negative")
        if self.smoothing_per_point < 0:
            raise ValueError("smoothing_per_point must be non-negative")


@dataclass(eq=False)
class CurveFitTrace:
    """Every intermediate stage of one `CurveFitter` run, for visual inspection and tuning."""
    raw_skeleton: np.ndarray
    pruned_skeleton: np.ndarray
    corrected_skeleton: np.ndarray
    segments: list[np.ndarray]
    smoothed_segments: list[np.ndarray]
    simplified_segments: list[np.ndarray]
    curves: list[Curve]
    fidelity_before: dict | None = None
    fidelity_after: dict | None = None


class CurveFitter:
    """Orchestrates centerline extraction -> cleanup -> topology split ->
    vector smoothing -> noise suppression -> B-spline fitting for one Component.

    Algorithms are replaceable behind stable Protocols (CenterlineExtractor,
    NoiseSuppressor, SplineFitter) and no state is mutated during `fit()`.
    """

    def __init__(
        self,
        extractor: CenterlineExtractor | None = None,
        suppressor: NoiseSuppressor | None = None,
        spline_fitter: SplineFitter | None = None,
        config: CurveFitterConfig | None = None,
    ):
        self.extractor = extractor or HybridExtractor()
        self.suppressor = suppressor or RDPSuppressor(epsilon=0.5)
        self.spline_fitter = spline_fitter or BSplineFitter()
        self.config = config or CurveFitterConfig()

    def fit(self, component) -> list[Curve]:
        """Fit geometric Curve objects for one Component (never mutates component)."""
        return self.fit_mask_with_trace(component.mask, component.origin_offset).curves

    def fit_with_trace(self, component) -> CurveFitTrace:
        """Like `fit()`, returning every intermediate stage for inspection or tuning."""
        return self.fit_mask_with_trace(component.mask, component.origin_offset)

    def fit_mask(self, mask: np.ndarray, origin_offset: tuple[int, int] = (0, 0)) -> list[Curve]:
        """Convenience entry point when working directly with a binary uint8 mask."""
        return self.fit_mask_with_trace(mask, origin_offset).curves

    def fit_mask_with_trace(
        self,
        mask: np.ndarray,
        origin_offset: tuple[int, int] = (0, 0),
    ) -> CurveFitTrace:
        if mask.ndim != 2 or mask.dtype != np.uint8:
            raise ValueError("mask must be a 2D uint8 array (0/255)")

        empty = np.zeros_like(mask)
        if not np.any(mask):
            return CurveFitTrace(empty, empty, empty, [], [], [], [], None, None)

        cfg = self.config
        raw = self.extractor.extract(mask)
        pruned = prune_spurs(raw, max_spur_length=cfg.prune_max_spur_length) if cfg.prune_max_spur_length > 0 else raw.copy()

        # Tiny 1-2px ink dot fallback: never silently drop valid ink.
        if not np.any(pruned):
            ys, xs = np.nonzero(mask)
            pt = np.array([[float(ys.mean()), float(xs.mean())]])
            deg = Curve(pt, None, origin_offset, degenerate=True)
            return CurveFitTrace(raw, pruned, pruned, [pt], [pt], [pt], [deg], None, None)

        fid_before = skeleton_fidelity(mask, pruned)

        if cfg.correction == "fidelity":
            corrected = correct_skeleton_from_fidelity(mask, pruned, params=cfg.correction_params)
        elif cfg.correction == "recenter":
            corrected = recenter_skeleton(mask, pruned, params=cfg.recenter_params)
        elif cfg.correction == "hybrid":
            corrected = correct_skeleton_hybrid(
                mask, pruned, params=cfg.correction_params, recenter_params=cfg.recenter_params,
            )
        else:
            corrected = pruned.copy()

        fid_after = skeleton_fidelity(mask, corrected)

        branch_pts, end_pts = _find_branch_and_endpoints(corrected)
        segments = _split_into_segments(corrected, branch_pts, end_pts)
        smoothed = smooth_segments(segments, smoothing_per_point=cfg.smoothing_per_point)
        simplified = [self.suppressor.suppress(seg) for seg in smoothed]
        curves = [self.spline_fitter.fit(pts, origin_offset=origin_offset) for pts in simplified]

        return CurveFitTrace(
            raw_skeleton=raw,
            pruned_skeleton=pruned,
            corrected_skeleton=corrected,
            segments=segments,
            smoothed_segments=smoothed,
            simplified_segments=simplified,
            curves=curves,
            fidelity_before=fid_before,
            fidelity_after=fid_after,
        )


def render_fit_stages(mask: np.ndarray, trace: CurveFitTrace, scale: int = 4) -> np.ndarray:
    """Side-by-side BGR visual debug panel:
    [1. Ink + Pruned Skel] | [2. Fidelity Diff (Before)] | [3. Fidelity Diff (After)] | [4. Fitted Curves]
    """
    h, w = mask.shape
    sh, sw = max(1, h * scale), max(1, w * scale)

    def _up(bgr: np.ndarray) -> np.ndarray:
        return cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_NEAREST)

    p1 = np.zeros((h, w, 3), dtype=np.uint8)
    p1[mask > 0] = (90, 90, 90)
    p1[trace.pruned_skeleton > 0] = (0, 255, 255)

    p2 = render_fidelity_diff(mask, trace.pruned_skeleton) if np.any(trace.pruned_skeleton) else p1.copy()
    p3 = render_fidelity_diff(mask, trace.corrected_skeleton) if np.any(trace.corrected_skeleton) else p1.copy()

    p4 = _up(cv2.cvtColor((mask > 0).astype(np.uint8) * 60, cv2.COLOR_GRAY2BGR))
    palette = [(0, 255, 0), (255, 200, 0), (0, 180, 255), (255, 0, 255), (120, 255, 180)]
    for idx, curve in enumerate(trace.curves):
        col = palette[idx % len(palette)]
        pts = curve.dense_points
        if curve.degenerate or len(pts) < 2:
            y, x = int(round(pts[0, 0] * scale)), int(round(pts[0, 1] * scale))
            cv2.circle(p4, (x, y), max(2, scale), col, -1)
        else:
            xy = np.rint(pts[:, ::-1] * scale).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(p4, [xy], False, col, max(1, scale // 2), lineType=cv2.LINE_AA)

    panels = [_up(p1), _up(p2), _up(p3), p4]
    labels = [
        f"Pruned ({len(trace.segments)} segs)",
        f"Before IoU={trace.fidelity_before['iou']:.3f}" if trace.fidelity_before else "Before",
        f"After IoU={trace.fidelity_after['iou']:.3f}" if trace.fidelity_after else "After",
        f"Curves ({len(trace.curves)})",
    ]
    header_h = 26
    sep = np.full((sh + header_h, 2, 3), 200, dtype=np.uint8)
    out_parts = []
    for panel, label in zip(panels, labels):
        box = np.zeros((sh + header_h, sw, 3), dtype=np.uint8)
        box[header_h:, :] = panel
        cv2.putText(box, label, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
        out_parts.append(box)
        out_parts.append(sep)
    return np.hstack(out_parts[:-1])
