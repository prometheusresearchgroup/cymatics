"""B2 — Modal-truncation convergence helper.

Scientific-instrument upgrade B2 (additive, 2026-05-23). Exposes a single
``check_modal_convergence`` helper that runs a config at N and 2N modes and
confirms a representative observable shifts by less than a tolerance.

USAGE
=====
The substrate config classes already expose N_modes knobs:

  - Substrate A (``SimulationConfig``): ``m_u_max``, ``m_v_max``
  - Substrate C (``LiquidSimConfig``): ``m_max``, ``n_max``

For Substrate A the number of modes is roughly (m_u_max+1)·(m_v_max+1) - 1.
For Substrate C it is (m_max+1)·n_max.

``check_modal_convergence`` re-runs a config with the modal cutoff doubled and
returns the relative shift in a callable-extracted observable. The default
observable is the L2 norm of the final modal amplitude vector — a generic
energy proxy. Callers can pass any function `obs(run_output) -> scalar`.

This is purely a sanity helper — it does NOT re-run the entire test battery.
For a heavy test you'd call this once on a representative config.

REFERENCES
==========
Trefethen, L. N. (2000). Spectral Methods in MATLAB. SIAM. (Convergence
analysis of spectral truncations.)
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Optional

import numpy as np


# ---------------------------------------------------------------------------
# Convergence result
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ConvergenceResult:
    """Result of one N→2N convergence step.

    Attributes
    ----------
    n_modes_N : int
        Number of modes carried at the lower truncation.
    n_modes_2N : int
        Number of modes carried at the higher truncation.
    observable_N : float
        Representative observable measured at N.
    observable_2N : float
        Representative observable measured at 2N.
    relative_shift : float
        |observable_2N - observable_N| / |observable_N| (NaN if observable_N is 0).
    passed : bool
        Whether |relative_shift| < tolerance.
    tolerance : float
    note : str
    """
    n_modes_N: int
    n_modes_2N: int
    observable_N: float
    observable_2N: float
    relative_shift: float
    passed: bool
    tolerance: float
    note: str = ""


# ---------------------------------------------------------------------------
# Default observable extractors
# ---------------------------------------------------------------------------

def l2_amplitude_norm(run_output: Any) -> float:
    """Default observable: L2 norm of the final modal amplitude vector.

    Works for any RunOutput / LiquidRunOutput / ModalState-like object: it
    looks for a `.state.A` attribute first, then `.A`. Generic energy-proxy.
    """
    if hasattr(run_output, "state") and hasattr(run_output.state, "A"):
        A = np.asarray(run_output.state.A)
    elif hasattr(run_output, "A"):
        A = np.asarray(run_output.A)
    else:
        raise AttributeError(
            "run_output has no .state.A or .A attribute; "
            "pass a custom observable function instead"
        )
    return float(np.sqrt(np.sum(A * A)))


def dominant_mode_amplitude(run_output: Any) -> float:
    """Alternate observable: amplitude of the dominant mode at end-of-run."""
    if hasattr(run_output, "state") and hasattr(run_output.state, "A"):
        A = np.asarray(run_output.state.A)
    elif hasattr(run_output, "A"):
        A = np.asarray(run_output.A)
    else:
        raise AttributeError("run_output has no .state.A or .A attribute")
    return float(np.max(np.abs(A))) if A.size else 0.0


# ---------------------------------------------------------------------------
# Core helper
# ---------------------------------------------------------------------------

def check_modal_convergence(
    base_config: Any,
    run_fn: Callable[[Any], Any],
    n_modes_fields: tuple,
    *,
    observable: Callable[[Any], float] = l2_amplitude_norm,
    tolerance: float = 0.05,
    doubling_factor: int = 2,
    note: str = "",
) -> ConvergenceResult:
    """Run base_config at the given mode-cutoffs and at doubled cutoffs.

    Parameters
    ----------
    base_config : dataclass instance
        A frozen dataclass (e.g. SimulationConfig or LiquidSimConfig). The
        function uses dataclasses.replace to build a doubled-N copy.
    run_fn : callable
        run_fn(config) -> run_output. Typically ``run_substrate_a`` or
        ``run_substrate_c``.
    n_modes_fields : tuple of str
        Names of the fields in base_config that control the modal cutoff
        (e.g. ('m_u_max', 'm_v_max') or ('m_max', 'n_max')). Each will be
        doubled.
    observable : callable, optional
        observable(run_output) -> scalar. Default: l2_amplitude_norm.
    tolerance : float, optional
        Relative-shift tolerance. Default 5% (instrument-grade).
    doubling_factor : int, optional
        How much to scale each modal-cutoff field. Default 2.
    note : str, optional
        Free-form annotation carried into the result.

    Returns
    -------
    ConvergenceResult
    """
    # Build doubled-N config.
    doubled_kwargs = {}
    for field_name in n_modes_fields:
        if not hasattr(base_config, field_name):
            raise AttributeError(
                f"base_config has no field {field_name!r}; "
                f"check n_modes_fields for typos")
        doubled_kwargs[field_name] = (
            getattr(base_config, field_name) * doubling_factor)
    config_2N = replace(base_config, **doubled_kwargs)

    # Count modes pre-run if possible (cheap for both substrates).
    def _count_modes(cfg) -> int:
        # Try Substrate A counting first.
        if hasattr(cfg, "m_u_max") and hasattr(cfg, "m_v_max"):
            return (cfg.m_u_max + 1) * (cfg.m_v_max + 1) - 1
        if hasattr(cfg, "m_max") and hasattr(cfg, "n_max"):
            return (cfg.m_max + 1) * cfg.n_max
        return -1  # unknown

    n_N = _count_modes(base_config)
    n_2N = _count_modes(config_2N)

    # Run at N.
    out_N = run_fn(base_config)
    obs_N = observable(out_N)
    # Run at 2N.
    out_2N = run_fn(config_2N)
    obs_2N = observable(out_2N)

    if abs(obs_N) > 0:
        rel = abs(obs_2N - obs_N) / abs(obs_N)
    else:
        rel = float("nan")
    passed = (rel == rel) and (rel < tolerance)

    return ConvergenceResult(
        n_modes_N=int(n_N),
        n_modes_2N=int(n_2N),
        observable_N=float(obs_N),
        observable_2N=float(obs_2N),
        relative_shift=float(rel),
        passed=bool(passed),
        tolerance=float(tolerance),
        note=note,
    )
