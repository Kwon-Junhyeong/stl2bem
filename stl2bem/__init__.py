"""Microphone transfer functions on STL and STEP models with rigid or impedance boundaries.

The solver uses the conventional boundary integral equation with CHIEF points, for plane waves (far
field) or point sources (near field), on the GPU (CuPy) or the CPU (NumPy).
"""
from .adjoint import evaluate_directions
from .analysis import Table, load_table
from .analytic import rigid_sphere, rigid_sphere_point
from .backend import HAS_CUPY, Backend, gpu_available
from .bem_core import (FrequencyLimitReached, TimeLimitReached, compute_p_total_panel_major,
                       direction_grid, estimate_cost, solve_table, spherical_doa_grid,
                       write_free_field)
from .chief import chief_points, points_inside
from .comparison import compare_tables, join_frequencies
from .panels import (ReceiverProjection, auto_panel_targets, load_mic_positions, map_to_elements,
                     project_to_surface, receiver_projections, surface_receivers)
from .refinement import RefinementResult, refine_frequencies
from .report import write_csv
from .simulation import simulate
from .step import mesh_from_step
from .stl_io import Mesh, build_mesh, mesh_from_arrays, read_stl, write_stl
from .vented import simulate_vented

__version__ = "0.8.0"

__all__ = [
    "refine_frequencies", "RefinementResult",
    "simulate", "simulate_vented", "TimeLimitReached", "FrequencyLimitReached",
    "load_table", "compare_tables",
    "join_frequencies", "evaluate_directions", "write_csv", "Table", "direction_grid",
    "build_mesh", "mesh_from_step", "mesh_from_arrays", "read_stl", "write_stl", "Mesh",
    "chief_points", "points_inside",
    "load_mic_positions", "auto_panel_targets", "map_to_elements", "project_to_surface",
    "surface_receivers", "receiver_projections", "ReceiverProjection",
    "spherical_doa_grid", "estimate_cost", "solve_table", "compute_p_total_panel_major",
    "write_free_field", "rigid_sphere", "rigid_sphere_point", "Backend", "HAS_CUPY",
    "gpu_available",
]
