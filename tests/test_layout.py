import numpy as np
import pytest

from spatio_image_encoder import LayoutConfig, fit_layout
from spatio_image_encoder.layout import align_to_axes, assign_unique_pixels, collision_rate, scale_to_grid


def test_scale_respects_margin_per_axis():
    pts = np.random.default_rng(0).standard_normal((40, 2))
    pos = scale_to_grid(pts, (20, 50), margin=2)
    assert pos[:, 0].min() == pytest.approx(2) and pos[:, 0].max() == pytest.approx(17)
    assert pos[:, 1].min() == pytest.approx(2) and pos[:, 1].max() == pytest.approx(47)


def test_align_makes_rotated_rectangle_axis_aligned():
    rng = np.random.default_rng(1)
    rect = rng.uniform([0, 0], [10, 2], size=(300, 2))
    angle = 0.6
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    aligned = align_to_axes(rect @ rot.T)
    extent = np.sort(aligned.max(axis=0) - aligned.min(axis=0))
    np.testing.assert_allclose(extent, np.sort(rect.max(axis=0) - rect.min(axis=0)), rtol=1e-3)


def test_unique_assignment_has_no_collisions_and_stays_inside():
    pos = np.full((30, 2), 5.0)  # everyone wants the same pixel
    pix = assign_unique_pixels(pos, (12, 12), margin=1)
    assert collision_rate(pix, (12, 12)) == 0.0
    assert pix.min() >= 1 and pix.max() <= 10


def test_too_many_variables_raises():
    with pytest.raises(ValueError, match="do not fit"):
        assign_unique_pixels(np.zeros((10, 2)), (3, 3))


@pytest.mark.parametrize("collisions", ["resolve", "allow"])
def test_fit_layout_reports_collisions(collisions):
    z = np.random.default_rng(2).standard_normal((100, 60))
    cfg = LayoutConfig(method="pca", collisions=collisions)
    layout = fit_layout(z, cfg, (8, 8))
    report = layout.collision_report()
    assert report["n_variables"] == 60
    if collisions == "resolve":
        assert report["collision_rate"] == 0.0
    else:
        assert report["collision_rate"] == pytest.approx(layout.rounding_collision_rate)


def test_shuffled_keeps_the_same_pixels():
    z = np.random.default_rng(3).standard_normal((100, 40))
    layout = fit_layout(z, LayoutConfig(method="pca"), (16, 16))
    shuffled = layout.shuffled(seed=0)
    as_set = lambda p: sorted(map(tuple, p))  # noqa: E731
    assert as_set(layout.pixels) == as_set(shuffled.pixels)
    assert not np.array_equal(layout.pixels, shuffled.pixels)


def test_given_coordinates_and_random_are_deterministic():
    z = np.zeros((10, 5))
    coords = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [0.5, 0.5]])
    layout = fit_layout(z, LayoutConfig(method="given", rotate=False), (11, 11), coordinates=coords)
    np.testing.assert_array_equal(layout.pixels, [[0, 0], [10, 0], [0, 10], [10, 10], [5, 5]])
    a = fit_layout(z, LayoutConfig(method="random", seed=4), (11, 11))
    b = fit_layout(z, LayoutConfig(method="random", seed=4), (11, 11))
    np.testing.assert_array_equal(a.pixels, b.pixels)


def test_coordinates_rejected_for_learned_methods():
    with pytest.raises(ValueError, match="only used with method 'given'"):
        fit_layout(np.zeros((10, 5)), LayoutConfig(method="pca"), (8, 8), coordinates=np.zeros((5, 2)))
