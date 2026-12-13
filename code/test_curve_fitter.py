"""Synthetic unit tests for Step 1 & Step 2 of CurveFitter."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from p1_scan_pipeline.component_extractor import Component
from p1_scan_pipeline.curve_fitter import (
    BSplineFitter,
    CorrectionParams,
    Curve,
    CurveFitter,
    CurveFitterConfig,
    RDPSuppressor,
    _find_branch_and_endpoints,
    _split_into_segments,
    correct_skeleton_from_fidelity,
    render_fit_stages,
    smooth_segments,
)


def _comp(mask: np.ndarray, origin=(10, 20)) -> Component:
    h, w = mask.shape
    return Component(mask=mask, bbox=(0, 0, w, h), origin_offset=origin, area=int(np.count_nonzero(mask)))


def _straight_stroke_mask() -> np.ndarray:
    mask = np.zeros((50, 80), dtype=np.uint8)
    cv2.line(mask, (10, 25), (70, 25), 255, thickness=5)
    return mask


def _t_junction_mask() -> np.ndarray:
    mask = np.zeros((70, 70), dtype=np.uint8)
    cv2.line(mask, (35, 10), (35, 60), 255, thickness=5)
    cv2.line(mask, (12, 30), (58, 30), 255, thickness=5)
    return mask


def _closed_loop_mask() -> np.ndarray:
    mask = np.zeros((70, 70), dtype=np.uint8)
    cv2.circle(mask, (35, 35), 20, 255, thickness=5)
    return mask


def test_rdp_skips_very_short_and_preserves_tiny_closed_loop():
    rdp = RDPSuppressor(epsilon=5.0, min_points=4)
    short = np.array([[0.0, 0.0], [1.0, 0.5], [2.0, 0.0]])
    np.testing.assert_array_equal(rdp.suppress(short), short)

    tiny_loop = np.array([[0.0, 0.0], [0.0, 2.0], [2.0, 2.0], [2.0, 0.0], [0.0, 0.0]])
    out = rdp.suppress(tiny_loop)
    assert len(out) >= 4
    np.testing.assert_array_equal(out[0], out[-1])


def test_smooth_segments_preserves_count_and_endpoints():
    mask = _t_junction_mask()
    fitter = CurveFitter(config=CurveFitterConfig(correction="none"))
    trace = fitter.fit_with_trace(_comp(mask))
    assert len(trace.segments) >= 3
    assert len(trace.smoothed_segments) == len(trace.segments)
    for raw, sm in zip(trace.segments, trace.smoothed_segments):
        if not np.array_equal(raw[0], raw[-1]):
            np.testing.assert_allclose(sm[0], raw[0], atol=1e-6)
            np.testing.assert_allclose(sm[-1], raw[-1], atol=1e-6)


def test_smooth_segments_keeps_closed_loop_closed():
    mask = _closed_loop_mask()
    fitter = CurveFitter(config=CurveFitterConfig(correction="none"))
    trace = fitter.fit_with_trace(_comp(mask))
    assert len(trace.segments) == 1
    assert len(trace.smoothed_segments) == 1
    sm = trace.smoothed_segments[0]
    np.testing.assert_allclose(sm[0], sm[-1], atol=1e-6)


def test_curve_fitter_straight_stroke_and_origin_offset():
    comp = _comp(_straight_stroke_mask(), origin=(123, 456))
    fitter = CurveFitter(config=CurveFitterConfig(correction="none"))
    curves = fitter.fit(comp)
    assert len(curves) == 1
    assert not curves[0].degenerate
    assert curves[0].origin_offset == (123, 456)
    assert len(curves[0].dense_points) > 10


def test_curve_fitter_keeps_branches_separate():
    comp = _comp(_t_junction_mask())
    fitter = CurveFitter(config=CurveFitterConfig(correction="none"))
    trace = fitter.fit_with_trace(comp)
    assert len(trace.curves) == len(trace.segments) >= 3
    assert all(isinstance(c, Curve) for c in trace.curves)


def test_curve_fitter_handles_single_pixel_dot_as_degenerate():
    mask = np.zeros((15, 15), dtype=np.uint8)
    mask[7, 8] = 255
    curves = CurveFitter().fit(_comp(mask, origin=(50, 60)))
    assert len(curves) == 1
    assert curves[0].degenerate is True
    assert curves[0].spline_params is None
    assert curves[0].origin_offset == (50, 60)
    np.testing.assert_allclose(curves[0].dense_points[0], [7.0, 8.0])


def test_curve_fitter_empty_mask_returns_empty():
    mask = np.zeros((20, 20), dtype=np.uint8)
    assert CurveFitter().fit(_comp(mask)) == []


def test_correction_params_wired_into_fidelity_correction():
    mask = _closed_loop_mask()
    fitter_default = CurveFitter(config=CurveFitterConfig(correction="fidelity"))
    trace_a = fitter_default.fit_with_trace(_comp(mask))
    params = CorrectionParams(max_iterations=2, max_shift_ratio=0.4, ray_limit_ratio=2.5, tangent_lookback=2)
    fitter_custom = CurveFitter(config=CurveFitterConfig(correction="fidelity", correction_params=params))
    trace_b = fitter_custom.fit_with_trace(_comp(mask))
    assert trace_a.fidelity_after["iou"] > 0.7
    assert trace_b.fidelity_after["iou"] > 0.7
    # Direct function call with CorrectionParams works too
    skel = correct_skeleton_from_fidelity(mask, trace_a.pruned_skeleton, params=params)
    assert np.any(skel)


def test_curve_fitter_all_correction_modes_and_stage_panel():
    comp = _comp(_closed_loop_mask())
    for mode in ("none", "fidelity", "recenter", "hybrid"):
        fitter = CurveFitter(config=CurveFitterConfig(correction=mode))
        trace = fitter.fit_with_trace(comp)
        assert len(trace.curves) >= 1
        panel = render_fit_stages(comp.mask, trace, scale=2)
        assert panel.ndim == 3 and panel.shape[2] == 3


def test_bspline_no_ballooning_on_sharp_skinny_loop():
    # Skinny 30px-tall teardrop loop (like the cursive 'd' stem in "proceedings")
    teardrop = np.array([
        [30.0, 10.0],
        [15.0, 11.5],
        [0.0,  10.0],
        [15.0, 8.5],
        [30.0, 10.0],
    ])
    curve = BSplineFitter().fit(teardrop)
    assert not curve.degenerate
    pts = curve.dense_points
    # Curve must hug the skinny loop instead of ballooning wildly sideways
    assert pts[:, 1].min() >= 7.0
    assert pts[:, 1].max() <= 13.0
    assert pts[:, 0].min() >= -1.5
    assert pts[:, 0].max() <= 31.5


def test_invalid_config_raises():
    with pytest.raises(ValueError):
        CurveFitterConfig(correction="bogus")
    with pytest.raises(ValueError):
        smooth_segments([], smoothing_per_point=-1.0)
