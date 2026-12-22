"""Tests for the modesolverpy-backed mode solver (skipped when modesolverpy is absent)."""
import pytest

mode_solver = pytest.importorskip("mcp_server.tools.mode_solver")

from mcp_server.config import MATERIAL_INDEX  # noqa: E402
from mcp_server.schemas.waveguide import ModeSolverInput  # noqa: E402

# A coarse grid keeps each eigen-solve well under a second.
COARSE_STEP_UM = 0.1


@pytest.fixture(scope="module")
def results():
    solver = mode_solver.WaveguideSolver()
    return {
        pol: solver.solve(ModeSolverInput(
            width_um=1.5, height_nm=400, polarization=pol, grid_step_um=COARSE_STEP_UM,
        ))
        for pol in ("TE", "TM")
    }


def test_te_mode_is_physical(results):
    te = results["TE"]
    assert MATERIAL_INDEX["SiO2"] < te.n_eff < MATERIAL_INDEX["SiN"]
    assert 0.0 < te.confinement_factor < 1.0
    assert te.mfd_um > 0.0
    assert te.group_index > te.n_eff
    assert te.te_fraction > 0.9
    assert te.grid_step_um == COARSE_STEP_UM


def test_tm_request_returns_the_tm_mode(results):
    te, tm = results["TE"], results["TM"]
    assert tm.te_fraction < 0.1
    assert tm.n_eff < te.n_eff
    assert 0.0 < tm.confinement_factor < 1.0


def test_group_index_can_be_skipped(results):
    out = mode_solver.WaveguideSolver().solve(ModeSolverInput(
        width_um=1.5, height_nm=400, grid_step_um=COARSE_STEP_UM, include_group_index=False,
    ))
    assert out.group_index is None
    assert out.n_eff == pytest.approx(results["TE"].n_eff)


def test_field_grid_matches_cell_centres():
    # The confinement masks are built on the solver's cell-centre grids; a
    # mismatch between those and the returned field arrays is a hard error.
    solver = mode_solver.WaveguideSolver()
    params = ModeSolverInput(width_um=1.0, height_nm=300, grid_step_um=COARSE_STEP_UM)
    structure = solver._build_structure(params, 1.55, MATERIAL_INDEX["SiN"], MATERIAL_INDEX["SiO2"])
    inner, index = solver._solve_polarized(structure, "TE", 1)
    field = inner.modes[index].fields["Ex"]
    assert field.shape == (structure.yc.size, structure.xc.size)


def test_core_too_small_to_guide_is_an_error():
    # The eigen-solver still returns a field for this core, but with n_eff
    # below the cladding index: a mode of the simulation box, not the waveguide.
    solver = mode_solver.WaveguideSolver()
    with pytest.raises(ValueError, match="No guided TE mode"):
        solver.solve(ModeSolverInput(width_um=0.3, height_nm=100, grid_step_um=COARSE_STEP_UM))


def test_tm_mode_of_a_wide_core_is_found():
    # A 5 um core carries higher-order TE modes above the first TM mode, so
    # the TM mode is not among the two lowest-order modes.
    solver = mode_solver.WaveguideSolver()
    params = ModeSolverInput(
        width_um=5.0, height_nm=400, polarization="TM",
        grid_step_um=COARSE_STEP_UM, include_group_index=False,
    )
    structure = solver._build_structure(params, 1.55, MATERIAL_INDEX["SiN"], MATERIAL_INDEX["SiO2"])
    two_modes = mode_solver.ms.ModeSolverFullyVectorial(2)
    two_modes.solve(structure)
    assert all(label != "qTM" for label, _ in two_modes.mode_types)

    tm = solver.solve(params)
    assert tm.te_fraction < 0.1
    assert MATERIAL_INDEX["SiO2"] < tm.n_eff < MATERIAL_INDEX["SiN"]
