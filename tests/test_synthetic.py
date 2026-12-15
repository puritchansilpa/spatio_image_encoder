import numpy as np
import pytest

from spatio_image_encoder import make_clustered_exogenous, make_moving_front, power_curve


def _lagged_corr(a, b, lag):
    """corr(a[t], b[t + lag])."""
    return np.corrcoef(a[: len(a) - lag], b[lag:])[0, 1]


def _cluster_signal(data, c):
    """Sign-aligned mean of a cluster's columns: a clean estimate of its latent."""
    cols = data.x[:, data.cluster == c]
    signs = np.sign(np.corrcoef(cols.T)[0])
    return (cols * signs).mean(axis=1)


def test_clustered_shapes_and_defaults():
    data = make_clustered_exogenous(n_steps=1000)
    assert data.x.shape == (1000, 200)
    assert data.y.shape == (1000,)
    assert data.leads == (1, 6, 24)
    assert data.nonlinear == (1,)
    assert np.bincount(data.cluster).tolist() == [25] * 8
    assert data.noise_scale.min() >= 0.5 and data.noise_scale.max() <= 2.0


def test_each_informative_cluster_leads_by_its_own_lead():
    data = make_clustered_exogenous(n_steps=20000, nonlinear=(), target_noise=0.1, phi=0.6, seed=3)
    for c, lead in zip(data.informative, data.leads):
        signal = _cluster_signal(data, c)
        corrs = [abs(_lagged_corr(signal, data.y, lag)) for lag in range(0, 40)]
        assert int(np.argmax(corrs)) == lead


def test_uninformative_clusters_are_weak():
    data = make_clustered_exogenous(n_steps=8000, cluster_corr=0.0, seed=0)
    informative = max(abs(_lagged_corr(_cluster_signal(data, c), data.y, 6)) for c in data.informative)
    distractor = max(abs(_lagged_corr(_cluster_signal(data, c), data.y, 6)) for c in range(5, 8))
    assert informative > 0.3 > distractor


def test_nonlinear_cluster_enters_through_power_curve():
    data = make_clustered_exogenous(n_steps=20000, informative=(0,), leads=(6,), nonlinear=(0,),
                                    target_noise=0.05, noise=0.2, mixed_signs=False, seed=1)
    signal = _cluster_signal(data, 0)
    signal = (signal - signal.mean()) / signal.std()
    linear = abs(_lagged_corr(signal, data.y, 6))
    curved = abs(_lagged_corr(power_curve(signal), data.y, 6))
    assert curved > linear + 0.05
    assert curved > 0.9


def test_validation():
    with pytest.raises(ValueError, match="one lead"):
        make_clustered_exogenous(informative=(0, 1), leads=(6,))
    with pytest.raises(ValueError, match="nonlinear"):
        make_clustered_exogenous(informative=(0,), leads=(6,), nonlinear=(3,))


def test_moving_front_geometry():
    data = make_moving_front(n_steps=500, n_sensors=50, transit_steps=30)
    assert data.x.shape == (500, 50)
    assert data.coordinates.shape == (50, 2)
    assert data.lead.min() == pytest.approx(0.0) and data.lead.max() == pytest.approx(30.0)
    # direction 0: the flow runs along the column axis, so lead falls with the column coordinate
    assert np.corrcoef(data.coordinates[:, 1], data.lead)[0, 1] < -0.99
    assert data.relevance.max() <= 1.0 + 1e-9 and data.relevance.min() >= 0.0


def test_moving_front_sensors_lead_the_target():
    data = make_moving_front(n_steps=20000, n_sensors=200, transit_steps=30, nonlinear=False,
                             target_noise=0.05, noise=0.1, phi=0.6, seed=2)
    upwind = np.flatnonzero((data.relevance > 0.95) & (data.lead > 20))
    assert upwind.size
    for i in upwind[:5]:
        corrs = [_lagged_corr(data.x[:, i], data.y, lag) for lag in range(0, 40)]
        assert abs(int(np.argmax(corrs)) - data.lead[i]) <= 1


def test_moving_front_distant_lanes_are_irrelevant():
    data = make_moving_front(n_steps=8000, nonlinear=False, seed=0)
    best = [max(_lagged_corr(data.x[:, i], data.y, lag) for lag in range(0, 37)) for i in range(data.x.shape[1])]
    best = np.array(best)
    assert best[data.relevance > 0.9].mean() > 0.4
    assert best[data.relevance < 0.1].mean() < 0.15


def test_direction_rotates_the_flow():
    data = make_moving_front(n_steps=200, n_sensors=60, direction_deg=90.0)
    assert np.corrcoef(data.coordinates[:, 0], data.lead)[0, 1] < -0.99
