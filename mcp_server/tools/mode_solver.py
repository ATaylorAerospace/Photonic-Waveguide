"""Waveguide mode solver using modesolverpy."""
import numpy as np

from mcp_server.tools import _modesolverpy_compat

_modesolverpy_compat.install()

import modesolverpy.mode_solver as ms  # noqa: E402  (must follow the shim)
import modesolverpy.structure as st  # noqa: E402

from mcp_server.config import MATERIAL_INDEX, DEFAULT_BOUNDARY_UM  # noqa: E402
from mcp_server.schemas.waveguide import ModeSolverInput, ModeSolverOutput  # noqa: E402

# modesolverpy labels each solved mode by its dominant transverse E component.
_MODE_LABEL = {"TE": "qTE", "TM": "qTM"}
_DOMINANT_FIELD = {"TE": "Ex", "TM": "Ey"}
# Wavelength step for the finite-difference dn_eff/dλ in the group index.
_GROUP_INDEX_DELTA_UM = 0.001
# How many of the lowest-order modes to solve for, in turn, while looking for
# the requested polarization. Wide cores carry several higher-order TE modes
# above the first TM mode, so two modes are not always enough.
_MODE_SEARCH_SIZES = (2, 6, 10)


class WaveguideSolver:
    """Wraps modesolverpy to solve waveguide eigenmodes.

    Stateless: the grid step comes from each request (ModeSolverInput.grid_step_um),
    so one instance can serve concurrent calls.
    """

    def _get_refractive_index(self, material: str) -> float:
        key = material.strip()
        if key not in MATERIAL_INDEX:
            raise ValueError(f"Unknown material: {material}. Available: {list(MATERIAL_INDEX.keys())}")
        return MATERIAL_INDEX[key]

    def _build_structure(self, params: ModeSolverInput, wavelength_um: float,
                         n_core: float, n_clad: float) -> st.RidgeWaveguide:
        height_um = params.height_nm / 1000.0
        return st.RidgeWaveguide(
            wavelength=wavelength_um,
            x_step=params.grid_step_um,
            y_step=params.grid_step_um,
            wg_height=height_um,
            wg_width=params.width_um,
            sub_height=DEFAULT_BOUNDARY_UM,
            sub_width=params.width_um + 2 * DEFAULT_BOUNDARY_UM,
            clad_height=DEFAULT_BOUNDARY_UM,
            n_sub=n_clad,
            n_wg=n_core,
            n_clad=n_clad,
            film_thickness=height_um,
            angle=90.0,
        )

    def _solve_polarized(self, structure: st.RidgeWaveguide, polarization: str, num_modes: int):
        """Solve and return (solver, index of the lowest-order mode of this polarization).

        Modes come back sorted by n_eff, so index 0 is simply the fundamental
        mode (normally quasi-TE); a TM request has to look further down the
        list. The search widens to more modes only when the polarization is
        not among those already solved, since every extra mode costs time.
        """
        wanted = _MODE_LABEL[polarization]
        first = max(num_modes, _MODE_SEARCH_SIZES[0])
        for n_modes in (first, *(n for n in _MODE_SEARCH_SIZES if n > first)):
            solver = ms.ModeSolverFullyVectorial(n_modes)
            solver.solve(structure)
            for index, (label, _) in enumerate(solver.mode_types):
                if label == wanted:
                    return solver, index
        raise ValueError(
            f"No {polarization} mode among the {n_modes} lowest-order modes of this geometry"
        )

    def _group_index(self, params: ModeSolverInput, wl_um: float, n_eff: float,
                     n_core: float, n_clad: float, num_modes: int) -> float:
        """n_g = n_eff - λ dn_eff/dλ from a second solve at λ + 1 nm.

        This second eigen-solve costs as much as the first; warm-starting it
        from the first solution's eigenvector was measured to be slower, not
        faster, so it is simply skipped when the caller does not need n_g.
        """
        structure_plus = self._build_structure(params, wl_um + _GROUP_INDEX_DELTA_UM, n_core, n_clad)
        # Start from the mode count that located the mode at the centre wavelength.
        solver_plus, index_plus = self._solve_polarized(
            structure_plus, params.polarization, num_modes
        )
        n_eff_plus = float(np.real(solver_plus.n_effs[index_plus]))
        dn_dwl = (n_eff_plus - n_eff) / _GROUP_INDEX_DELTA_UM
        return float(n_eff - wl_um * dn_dwl)

    def solve(self, params: ModeSolverInput) -> ModeSolverOutput:
        """Run the fully vectorial finite-difference eigenmode solve for the given geometry."""
        n_core = self._get_refractive_index(params.core_material)
        n_clad = self._get_refractive_index(params.cladding_material)
        wl_um = params.wavelength_nm / 1000.0
        height_um = params.height_nm / 1000.0
        step = params.grid_step_um

        structure = self._build_structure(params, wl_um, n_core, n_clad)
        solver, index = self._solve_polarized(structure, params.polarization, params.num_modes)
        n_eff = float(np.real(solver.n_effs[index]))
        if n_eff <= n_clad:
            # The eigen-solver always returns something: below the cladding
            # index it is a mode of the simulation window, not of the waveguide.
            raise ValueError(
                f"No guided {params.polarization} mode: the best candidate has "
                f"n_eff={n_eff:.4f}, not above the cladding index {n_clad} "
                f"(the core is too small to confine light at {params.wavelength_nm:g} nm)"
            )
        te_fraction = float(solver.fraction_te[index])

        intensity = np.abs(solver.modes[index].fields[_DOMINANT_FIELD[params.polarization]]) ** 2
        # Fields are sampled on the cell-centre grids (structure.xc / .yc), one
        # point shorter than the edge grids on each axis, and indexed [y, x].
        xc, yc = structure.xc, structure.yc
        if intensity.shape != (yc.size, xc.size):
            raise ValueError(
                f"Mode field shape {intensity.shape} does not match the cell-centre "
                f"grid ({yc.size}, {xc.size})"
            )
        total_power = float(np.sum(intensity))
        # The core is centred horizontally and sits on the substrate slab of
        # thickness DEFAULT_BOUNDARY_UM.
        core_x = np.abs(xc - structure.x_ctr) <= params.width_um / 2
        core_y = (yc >= DEFAULT_BOUNDARY_UM) & (yc <= DEFAULT_BOUNDARY_UM + height_um)
        core_power = float(np.sum(intensity[np.ix_(core_y, core_x)]))
        confinement = core_power / total_power if total_power > 0 else 0.0

        threshold = np.max(intensity) / (np.e ** 2)
        above_threshold = intensity >= threshold
        x_extent = np.sum(np.any(above_threshold, axis=0)) * step
        y_extent = np.sum(np.any(above_threshold, axis=1)) * step
        mfd_um = float(np.sqrt(x_extent * y_extent))

        group_index = (
            self._group_index(params, wl_um, n_eff, n_core, n_clad, len(solver.mode_types))
            if params.include_group_index else None
        )

        return ModeSolverOutput(
            n_eff=n_eff,
            confinement_factor=confinement,
            mfd_um=mfd_um,
            group_index=group_index,
            te_fraction=te_fraction,
            grid_step_um=step,
            mode_profile_path=None,
        )
