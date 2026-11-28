import numpy as np
import pytest

from drift import (
    any_major,
    check_categorical,
    check_numeric,
    drift_report,
    psi_categorical,
    psi_numeric,
)

rng = np.random.default_rng(0)


def test_psi_same_distribution_is_near_zero():
    a = rng.normal(0, 1, 20000)
    b = rng.normal(0, 1, 20000)
    assert psi_numeric(a, b) < 0.02


def test_psi_detects_shift():
    a = rng.normal(0, 1, 20000)
    b = rng.normal(3, 1, 20000)
    assert psi_numeric(a, b) > 0.25


def test_categorical_psi():
    a = ["x"] * 900 + ["y"] * 100
    b = ["x"] * 900 + ["y"] * 100
    assert psi_categorical(a, b) == pytest.approx(0.0, abs=1e-9)
    c = ["x"] * 100 + ["y"] * 900
    assert psi_categorical(a, c) > 0.25


def test_numeric_check_fields():
    a = rng.normal(0, 1, 3000)
    d = check_numeric("x", a, rng.normal(0, 1, 3000))
    assert d.kind == "numeric"
    assert d.verdict == "stable"
    assert 0.0 <= d.p_value <= 1.0
    assert d.detail["ks_significant"] is False


def test_categorical_check_flags_new_category():
    d = check_categorical("chan", ["email", "push"] * 1000, ["sms"] * 2000)
    assert d.verdict in {"moderate", "major"}
    assert d.detail["chi2_significant"] is True


def test_report_requires_all_features():
    with pytest.raises(ValueError):
        drift_report({"a": [1, 2, 3]}, {})


def test_any_major():
    a = rng.normal(0, 1, 2000)
    rep = drift_report({"x": a, "y": ["a", "b"] * 1000}, {"x": a, "y": ["a", "b"] * 1000})
    assert any_major(rep) is False
