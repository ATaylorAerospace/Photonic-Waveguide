"""Tests for the JAX inverse-design engine (skipped when JAX is absent)."""
import pytest

pytest.importorskip("jax")

from mcp_server.schemas.waveguide import InverseDesignInput  # noqa: E402
from mcp_server.tools.inverse_design import InverseDesigner, _waveguide_model  # noqa: E402


@pytest.mark.parametrize("metric, target", [
    ("confinement", 0.8),
    ("confinement", 0.3),
    ("propagation_loss", 0.2),
    ("insertion_loss", 0.1),
    ("coupling_efficiency", 0.8),
])
def test_default_settings_reach_a_reachable_target(metric, target):
    # Exactly what the agent's optimize_design tool sends: metric and target only.
    out = InverseDesigner().optimize(InverseDesignInput(target_metric=metric, target_value=target))
    assert out.converged
    assert out.iterations < 200
    assert abs(out.achieved_value - target) < 1e-3
    assert 0.3 <= out.optimized_width_um <= 5.0
    assert 100.0 <= out.optimized_height_nm <= 800.0
    assert out.convergence_history[-1] < out.convergence_history[0]


def test_height_is_optimized_too():
    # A thin film cannot confine the mode however wide the core is, so high
    # and low confinement targets must land on different heights.
    designer = InverseDesigner()
    high = designer.optimize(InverseDesignInput(target_metric="confinement", target_value=0.85))
    low = designer.optimize(InverseDesignInput(target_metric="confinement", target_value=0.3))
    assert high.converged and low.converged
    assert high.optimized_height_nm > low.optimized_height_nm + 100.0


def test_respects_the_search_bounds():
    out = InverseDesigner().optimize(InverseDesignInput(
        target_metric="confinement", target_value=0.6,
        width_range_um=(0.8, 1.6), height_range_nm=(300.0, 500.0),
    ))
    assert out.converged
    assert 0.8 <= out.optimized_width_um <= 1.6
    assert 300.0 <= out.optimized_height_nm <= 500.0


def test_reports_an_unreached_target():
    # The surrogate's propagation loss floors at 0.1 dB/cm, so 0.05 is unreachable.
    out = InverseDesigner().optimize(InverseDesignInput(
        target_metric="propagation_loss", target_value=0.05, max_iterations=50,
    ))
    assert not out.converged
    assert out.iterations == 50
    assert len(out.convergence_history) == 50
    assert 0.3 <= out.optimized_width_um <= 5.0
    assert 100.0 <= out.optimized_height_nm <= 800.0


def test_learning_rate_caps_the_step():
    # One iteration may move each normalized coordinate by at most learning_rate.
    out = InverseDesigner().optimize(InverseDesignInput(
        target_metric="confinement", target_value=0.3, max_iterations=1, learning_rate=0.01,
    ))
    assert abs(out.optimized_width_um - 2.65) <= 0.01 * (5.0 - 0.3) + 1e-6
    assert abs(out.optimized_height_nm - 450.0) <= 0.01 * (800.0 - 100.0) + 1e-3


def test_model_depends_on_both_dimensions():
    base = _waveguide_model({"width_um": 1.5, "height_nm": 400.0}, 1.55)
    wider = _waveguide_model({"width_um": 2.0, "height_nm": 400.0}, 1.55)
    taller = _waveguide_model({"width_um": 1.5, "height_nm": 600.0}, 1.55)
    for larger in (wider, taller):
        assert float(larger["confinement"]) > float(base["confinement"])
        assert float(larger["n_eff"]) > float(base["n_eff"])
        assert float(larger["propagation_loss"]) < float(base["propagation_loss"])
    assert 1.44 < float(base["n_eff"]) < 2.0
    assert 0.0 < float(base["confinement"]) < 1.0


def test_model_tracks_the_eigenmode_solver():
    mode_solver = pytest.importorskip("mcp_server.tools.mode_solver")
    from mcp_server.schemas.waveguide import ModeSolverInput

    solved = mode_solver.WaveguideSolver().solve(ModeSolverInput(
        width_um=1.5, height_nm=400, grid_step_um=0.05, include_group_index=False,
    ))
    model = _waveguide_model({"width_um": 1.5, "height_nm": 400.0}, 1.55)
    assert float(model["n_eff"]) == pytest.approx(solved.n_eff, rel=0.03)
    assert float(model["confinement"]) == pytest.approx(solved.confinement_factor, abs=0.05)


def test_compilation_is_reused_across_requests():
    designer = InverseDesigner()
    designer.optimize(InverseDesignInput(
        target_metric="confinement", target_value=0.8, max_iterations=5,
    ))
    designer.optimize(InverseDesignInput(
        target_metric="confinement", target_value=0.6, wavelength_nm=1310.0,
        width_range_um=(0.5, 2.0), max_iterations=5,
    ))
    assert list(designer._compiled) == ["confinement"]
    compiled = designer._compiled["confinement"]
    if hasattr(compiled, "_cache_size"):
        # Different targets, wavelengths and bounds must not trigger a retrace.
        assert compiled._cache_size() == 1
