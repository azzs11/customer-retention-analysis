import numpy as np
import pytest

from retention.models.btyd import BGNBDParams, fit_bgnbd, p_alive, p_no_purchase, simulate

TRUE = BGNBDParams(r=0.24, alpha=4.41, a=0.79, b=2.43)  # Fader, Hardie & Lee (2005), CDNOW


def test_fit_recovers_simulated_parameters() -> None:
    x, t_x, t = simulate(TRUE, 4000, 39.0, seed=1)
    fit = fit_bgnbd(x, t_x, t)
    assert fit.r == pytest.approx(TRUE.r, rel=0.15)
    assert fit.alpha == pytest.approx(TRUE.alpha, rel=0.15)
    # a and b are weakly identified individually; their ratio (mean drop-out prob) is not.
    assert fit.a / (fit.a + fit.b) == pytest.approx(TRUE.a / (TRUE.a + TRUE.b), abs=0.03)


def test_probabilities_behave() -> None:
    x = np.array([0.0, 5.0, 5.0])
    t_x = np.array([0.0, 30.0, 5.0])
    t = np.array([40.0, 40.0, 40.0])
    alive = p_alive(TRUE, x, t_x, t)
    assert alive[0] == 1.0  # no repeat purchase: cannot have dropped out yet
    assert alive[1] > alive[2]  # recent last purchase -> more likely alive
    silent = p_no_purchase(TRUE, x, t_x, t, horizon=13.0)
    assert ((silent > 0) & (silent < 1)).all()
    assert silent[2] > silent[1]


def test_fit_rejects_empty() -> None:
    with pytest.raises(ValueError, match="zero customers"):
        fit_bgnbd(np.array([]), np.array([]), np.array([]))
