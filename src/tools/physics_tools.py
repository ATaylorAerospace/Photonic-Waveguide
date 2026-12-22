"""Physics tools that call the MCP server's solve_waveguide_mode endpoint."""
from strands import tool

from src.tools.mcp_client import call_mcp_tool


@tool
def solve_mode(
    width_um: float, height_nm: float,
    core_material: str = "SiN", cladding_material: str = "SiO2",
    wavelength_nm: float = 1550.0, polarization: str = "TE",
    grid_step_um: float = 0.02, include_group_index: bool = True,
) -> dict:
    """Solve waveguide eigenmodes using modesolverpy via the MCP physics server.

    Computes effective refractive index, confinement factor, mode field diameter,
    and group index with a fully vectorial finite-difference eigenmode solver.
    A solve takes ~12 s at the default 20 nm grid (~2 s at 40 nm); the group
    index needs a second solve, so pass include_group_index=False when it is
    not needed. Cached geometries return immediately. Raises an error if the
    geometry does not guide a mode of that polarization.
    """
    return call_mcp_tool("solve_waveguide_mode", {
        "width_um": width_um, "height_nm": height_nm,
        "core_material": core_material, "cladding_material": cladding_material,
        "wavelength_nm": wavelength_nm, "polarization": polarization,
        "grid_step_um": grid_step_um, "include_group_index": include_group_index,
    })
