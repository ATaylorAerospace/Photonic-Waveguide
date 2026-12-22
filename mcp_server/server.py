"""FastMCP server entry point.

Registers three physics tools and serves them via the Model Context Protocol.
Each tool integrates with the DynamoDB simulation cache — checking for cached
results before running expensive physics, and writing results back on cache miss.

Run with: python -m mcp_server.server
"""
import os

from fastmcp import FastMCP

from mcp_server.auth import build_auth
from mcp_server.config import (
    DEFAULT_GRID_STEP_UM,
    DEFAULT_HEIGHT_RANGE_NM,
    DEFAULT_LAYER,
    DEFAULT_LEARNING_RATE,
    DEFAULT_MAX_ITERATIONS,
    DEFAULT_POLARIZATION,
    DEFAULT_TAPER_LENGTH_UM,
    DEFAULT_WAVELENGTH_NM,
    DEFAULT_WIDTH_RANGE_UM,
    MCP_SERVER_HOST,
    MCP_SERVER_PORT,
    MCP_SERVER_TOKEN,
)
from mcp_server.schemas.waveguide import (
    InverseDesignInput,
    MaskGenInput,
    ModeSolverInput,
)
from mcp_server.storage.cache import SimulationCache
from mcp_server.tools.inverse_design import InverseDesigner
from mcp_server.tools.mask_gen import MaskGenerator
from mcp_server.tools.mode_solver import WaveguideSolver

mcp = FastMCP(
    name="photonic-waveguide-mcp-server",
    instructions=(
        "Deterministic physics tools for SiN photonic waveguide design. "
        "Provides eigenmode solving (modesolverpy), gradient-based inverse "
        "design (JAX autodiff), and GDSII mask generation (gdsfactory). "
        "Backed by a hybrid storage layer: DynamoDB simulation cache, "
        "S3 Express One Zone Parquet bulk data, and S3 Tables SQL queries."
    ),
    auth=build_auth(MCP_SERVER_TOKEN),
)

_solver = WaveguideSolver()
_designer = InverseDesigner()
_mask_gen = MaskGenerator()
_cache = SimulationCache()


@mcp.tool()
def solve_waveguide_mode(
    width_um: float,
    height_nm: float,
    core_material: str = "SiN",
    cladding_material: str = "SiO2",
    wavelength_nm: float = DEFAULT_WAVELENGTH_NM,
    polarization: str = DEFAULT_POLARIZATION,
    num_modes: int = 1,
    grid_step_um: float = DEFAULT_GRID_STEP_UM,
    include_group_index: bool = True,
) -> dict:
    """Compute waveguide eigenmode properties with a fully vectorial finite-difference solver.

    Returns effective refractive index (n_eff), optical confinement factor,
    mode field diameter (MFD), group index, and the TE field fraction of the
    selected mode for the specified waveguide cross-section and operating
    conditions. The lowest-order mode of the requested polarization is
    reported; a geometry too small to guide one is an error, not a result.

    Cost: one eigen-solve takes ~12 s at the default 20 nm grid and ~2 s at
    40 nm; the group index needs a second solve at wavelength + 1 nm, so set
    include_group_index=False when n_g is not needed. Results are cached in
    DynamoDB — repeated calls for the same inputs return in milliseconds.

    Args:
        width_um: Waveguide core width in microns (e.g. 1.5)
        height_nm: Waveguide core height in nanometers (e.g. 400)
        core_material: Core material — "SiN", "Si3N4", or "Si"
        cladding_material: Cladding material — "SiO2", "Air", or "SiN"
        wavelength_nm: Operating wavelength in nm (e.g. 1550)
        polarization: "TE" or "TM"
        num_modes: Minimum number of modes to solve for (1-10); more are solved
            automatically if the requested polarization is not among them
        grid_step_um: Finite-difference grid step in microns (0.005-0.2); 0.02 resolves n_eff to ~1e-4
        include_group_index: Also compute the group index (doubles the solve time)
    """
    # Validate before touching the cache: invalid inputs must never be served
    # from (or written to) the cache, and the validated dump gives every
    # equivalent request the same cache key.
    params = ModeSolverInput(
        width_um=width_um, height_nm=height_nm,
        core_material=core_material, cladding_material=cladding_material,
        wavelength_nm=wavelength_nm, polarization=polarization,
        num_modes=num_modes, grid_step_um=grid_step_um,
        include_group_index=include_group_index,
    )
    raw_params = params.model_dump()
    cached = _cache.get("solve_waveguide_mode", raw_params)
    if cached is not None:
        return {**cached, "cache_hit": True}
    result = _solver.solve(params).model_dump()
    _cache.put("solve_waveguide_mode", raw_params, result)
    return {**result, "cache_hit": False}


@mcp.tool()
def optimize_waveguide(
    target_metric: str,
    target_value: float,
    wavelength_nm: float = DEFAULT_WAVELENGTH_NM,
    polarization: str = DEFAULT_POLARIZATION,
    constraints: dict | None = None,
    width_range_um: tuple[float, float] = DEFAULT_WIDTH_RANGE_UM,
    height_range_nm: tuple[float, float] = DEFAULT_HEIGHT_RANGE_NM,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    learning_rate: float = DEFAULT_LEARNING_RATE,
) -> dict:
    """Perform gradient-based inverse design to optimize waveguide geometry.

    Uses JAX automatic differentiation on an analytic effective-index model of
    a SiN core in SiO2 to find a width and height that achieve the target
    metric value. The model follows the eigenmode solver closely for the
    quasi-TE mode; confirm a final geometry with solve_waveguide_mode.

    Results are cached in DynamoDB — identical optimization requests return
    the previously computed optimum instantly. The result's `converged` flag
    says whether the target was actually reached within max_iterations.

    Args:
        target_metric: "insertion_loss", "coupling_efficiency", "propagation_loss", or "confinement"
        target_value: Desired value (e.g. 0.2 for propagation_loss in dB/cm)
        wavelength_nm: Operating wavelength in nm
        polarization: "TE" or "TM" (recorded; the analytic model is polarization-independent)
        constraints: Fixed process parameters e.g. {"deposition": "LPCVD"} (recorded; not yet used)
        width_range_um: (min, max) width bounds in microns
        height_range_nm: (min, max) height bounds in nanometers
        max_iterations: Maximum optimization iterations
        learning_rate: Largest step per iteration, as a fraction of the search range
    """
    params = InverseDesignInput(
        target_metric=target_metric, target_value=target_value,
        wavelength_nm=wavelength_nm, polarization=polarization,
        constraints=constraints or {},
        width_range_um=width_range_um, height_range_nm=height_range_nm,
        max_iterations=max_iterations, learning_rate=learning_rate,
    )
    # polarization and constraints do not influence the analytic model, so
    # they are left out of the cache key: requests that differ only in them
    # would otherwise recompute the identical optimum.
    raw_params = params.model_dump(exclude={"polarization", "constraints"})
    cached = _cache.get("optimize_waveguide", raw_params)
    if cached is not None:
        return {**cached, "cache_hit": True}
    result = _designer.optimize(params).model_dump()
    _cache.put("optimize_waveguide", raw_params, result)
    return {**result, "cache_hit": False}


@mcp.tool()
def generate_mask(
    width_um: float,
    height_nm: float,
    length_mm: float,
    io_type: str = "edge_coupler",
    taper_length_um: float = DEFAULT_TAPER_LENGTH_UM,
    layer: tuple[int, int] = DEFAULT_LAYER,
    output_filename: str = "waveguide_design.gds",
) -> dict:
    """Generate a foundry-ready GDSII mask file from waveguide parameters.

    Uses gdsfactory to create a straight photonic waveguide layout with
    inverse tapers and optional grating couplers. Returns the file path to
    the generated .gds file; the filename is suffixed with a geometry hash
    so different designs never overwrite each other.

    GDSII file paths are cached in DynamoDB — if the exact same layout was
    previously generated, the cached file path is returned immediately.

    Args:
        width_um: Waveguide width in microns
        height_nm: Waveguide height in nm (not a mask dimension; stored in the cell metadata)
        length_mm: Length of the straight waveguide section in millimeters
            (tapers / grating couplers add to it; see total_length_um)
        io_type: "edge_coupler" or "grating_coupler"
        taper_length_um: Taper length in microns
        layer: GDS layer and datatype as (layer, datatype)
        output_filename: Base filename for the .gds file (bare filename, no directories)
    """
    params = MaskGenInput(
        width_um=width_um, height_nm=height_nm, length_mm=length_mm,
        io_type=io_type, taper_length_um=taper_length_um,
        layer=layer, output_filename=output_filename,
    )
    raw_params = params.model_dump()
    cached = _cache.get("generate_mask", raw_params)
    if cached is not None and os.path.exists(cached.get("gds_file_path", "")):
        return {**cached, "cache_hit": True}
    result = _mask_gen.generate(params).model_dump()
    _cache.put("generate_mask", raw_params, result)
    return {**result, "cache_hit": False}


if __name__ == "__main__":
    mcp.run(transport="http", host=MCP_SERVER_HOST, port=MCP_SERVER_PORT)
