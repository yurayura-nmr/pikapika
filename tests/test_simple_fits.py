"""Examples taken from the author's earlier Ceres fitters; all data are simulated."""
import numpy as np

from pikapika.fit.curve import fit_curve
from pikapika.models.cleanex import cleanex
from pikapika.models.poly import quadratic

# simulated with k = 5, R1a = 0.4, R1b = 1.2 (1/s)
TM_MS = np.array([
    1.0000, 1.1610, 1.3478, 1.5648, 1.8167, 2.1091, 2.4486,
    2.8427, 3.3002, 3.8315, 4.4482, 5.1642, 5.9954, 6.9604,
    8.0808, 9.3815, 10.8916, 12.6447, 14.6800, 17.0430, 19.7863,
    22.9711, 26.6686, 30.9612, 35.9448, 41.7306, 48.4477, 56.2459,
    65.2994, 75.8102, 88.0128, 102.1795, 118.6266, 137.7210, 159.8889,
    185.6251, 215.5037, 250.1918, 290.4632, 337.2169, 391.4962, 454.5124,
    527.6719, 612.6072, 711.2140, 825.6928, 958.5984, 1112.8968, 1292.0314,
    1500.0000,
])
INTENSITY = np.array([
    0.004984, 0.005783, 0.006709, 0.007784, 0.009029, 0.010472, 0.012144,
    0.014081, 0.016323, 0.018917, 0.021917, 0.025385, 0.029391, 0.034013,
    0.039343, 0.045481, 0.052540, 0.060647, 0.069940, 0.080572, 0.092705,
    0.106512, 0.122173, 0.139869, 0.159773, 0.182043, 0.206804, 0.234132,
    0.264031, 0.296402, 0.331015, 0.367469, 0.405156, 0.443231, 0.480585,
    0.515843, 0.547388, 0.573424, 0.592083, 0.601589, 0.600459, 0.587719,
    0.563107, 0.527211, 0.481498, 0.428204, 0.370105, 0.310212, 0.251455,
    0.196423,
])


def test_quadratic_matches_linear_least_squares():
    x = np.array([-2, -1, 0, 1, 2, 3, 4], float)
    y = np.array([15.1, 5.9, 1.05, -0.02, 3.0, 10.1, 21.0])
    fit = fit_curve(quadratic, x, y, 0.1, [1.0, 1.0, 0.0])
    coef, cov = np.polyfit(x, y, 2, w=np.full(x.size, 10.0), cov="unscaled")
    np.testing.assert_allclose(fit.params, coef, rtol=1e-6)
    np.testing.assert_allclose(fit.errors, np.sqrt(np.diag(cov)), rtol=1e-6)


def test_cleanex_recovers_simulation_values():
    fit = fit_curve(cleanex, TM_MS / 1000, INTENSITY, 0.01, [2.0, 1.0, 2.0],
                    bounds=([1e-6] * 3, [1000.0, 50.0, 50.0]))
    assert fit.success
    np.testing.assert_allclose(fit.params, [5.0, 0.4, 1.2], rtol=1e-3)
    assert fit.errors is not None


def test_cleanex_has_a_twin_solution_when_k_is_below_r1b():
    tm = np.linspace(0.01, 2.0, 20)
    np.testing.assert_allclose(cleanex(tm, 0.5, 0.4, 1.2), cleanex(tm, 0.5, 0.7, 0.9))
