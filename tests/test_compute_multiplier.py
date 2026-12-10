import math

from mekong.eval.compute_multiplier import Curve, fit_exact, fit_power, multiplier


def test_exact_fit_recovers_curve():
    true = Curve(e=0.4, b=50.0, beta=0.12)
    pts = [(c, true.loss(c)) for c in (1e16, 1e17, 1e18)]
    fit = fit_exact(pts)
    assert math.isclose(fit.e, 0.4, abs_tol=1e-6)
    assert math.isclose(fit.beta, 0.12, abs_tol=1e-6)


def test_multiplier_matches_known_compute():
    curve = Curve(e=0.4, b=50.0, beta=0.12)
    delta = curve.loss(2e16) - curve.loss(1e16)  # the gain from doubling compute
    assert math.isclose(multiplier(curve, 1e16, delta), 2.0, rel_tol=1e-9)
    assert math.isclose(multiplier(curve, 1e16, 0.0), 1.0)


def test_below_floor_is_infinite_and_power_law_has_no_floor():
    curve = Curve(e=0.4, b=50.0, beta=0.12)
    assert multiplier(curve, 1e16, -10.0) == math.inf
    power = fit_power([(1e16, 1.0), (1e17, 0.8), (1e18, 0.7)])
    assert power.e == 0.0 and math.isclose(power.loss(1e17), 0.8)
