import numpy as np

from spatio_image_encoder import RenderConfig, build_raster
from spatio_image_encoder.layout import Layout


def _layout(pixels, resolution=(9, 9)):
    pixels = np.asarray(pixels)
    return Layout(positions=pixels.astype(float), pixels=pixels, resolution=resolution, rounding_collision_rate=0.0)


def test_point_render_places_values_and_averages_collisions():
    raster = build_raster(_layout([[1, 1], [4, 4], [4, 4]]), RenderConfig(resolution=(9, 9), splat="point"))
    frame = raster.render(np.array([[2.0, 4.0, 8.0]]))[0]
    assert frame[1, 1] == 2.0
    assert frame[4, 4] == 6.0  # shared pixel is the mean, not the last writer
    assert frame.sum() == 8.0
    assert raster.occupancy.sum() == 2.0


def test_disk_small_on_top_painters_rule():
    raster = build_raster(
        _layout([[4, 4], [4, 5]]),
        RenderConfig(resolution=(9, 9), splat="disk", min_radius=0, max_radius=3),
        radii=np.array([3, 1]),
    )
    frame = raster.render(np.array([[1.0, 2.0]]))[0]
    assert frame[4, 5] == 2.0 and frame[4, 6] == 2.0  # small disk owns its footprint
    assert frame[4, 3] == 1.0 and frame[1, 4] == 1.0  # large disk keeps the rest


def test_gaussian_is_weighted_average_with_soft_mask():
    raster = build_raster(_layout([[4, 4]]), RenderConfig(resolution=(9, 9), splat="gaussian", gaussian_sigma=1.0))
    frame = raster.render(np.array([[3.0]]))[0]
    covered = raster.occupancy > 0
    np.testing.assert_allclose(frame[covered], 3.0, rtol=1e-6)
    assert raster.occupancy[4, 4] == 1.0 and 0 < raster.occupancy[4, 6] < 1.0
