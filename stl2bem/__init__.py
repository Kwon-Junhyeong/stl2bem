"""Microphone transfer functions on STL and STEP models with rigid or impedance boundaries."""
from .adjoint import evaluate_directions
from .analysis import Table, load_table
from .analytic import rigid_sphere, rigid_sphere_point
from .backend import HAS_CUPY, Backend, gpu_available
from .bem_core import (FrequencyLimitReached, TimeLimitReached, compute_p_total_panel_major,
                       direction_grid, estimate_cost, solve_table, spherical_doa_grid,
                       write_free_field)
from .chief import chief_points, points_inside
from .comparison import compare_tables, join_frequencies
from .changes import design_changes
from .ratios import pressure_ratios
from .limits import check_limits, refine_limits
from .panels import (ReceiverProjection, auto_panel_targets, load_mic_positions, map_to_elements,
                     project_to_surface, receiver_projections, surface_receivers)
from .recordings import compare_recordings
from .refinement import RefinementResult, refine_frequencies
from .report import write_csv
from .simulation import MicrophonePlacement, inspect_microphones, simulate
from .step import mesh_from_step
from .stl_io import Mesh, build_mesh, mesh_from_arrays, read_stl, write_stl
from .vented import simulate_vented
from .variants import solve_variants
from .study import DesignStudy, check_design

__version__ = "0.14.0"

__all__ = [
    "refine_frequencies", "RefinementResult", "DesignStudy", "check_design",
    "check_limits", "refine_limits",
    "MicrophonePlacement", "inspect_microphones",
    "simulate", "simulate_vented", "solve_variants", "TimeLimitReached", "FrequencyLimitReached",
    "load_table", "compare_tables", "compare_recordings", "design_changes", "pressure_ratios",
    "join_frequencies", "evaluate_directions", "write_csv", "Table", "direction_grid",
    "build_mesh", "mesh_from_step", "mesh_from_arrays", "read_stl", "write_stl", "Mesh",
    "chief_points", "points_inside",
    "load_mic_positions", "auto_panel_targets", "map_to_elements", "project_to_surface",
    "surface_receivers", "receiver_projections", "ReceiverProjection",
    "spherical_doa_grid", "estimate_cost", "solve_table", "compute_p_total_panel_major",
    "write_free_field", "rigid_sphere", "rigid_sphere_point", "Backend", "HAS_CUPY",
    "gpu_available",
]
