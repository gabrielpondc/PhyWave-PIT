"""Stage 3: Label-blind extrema summary and deterministic post-audit state-transition projection."""

from __future__ import annotations

from dataclasses import dataclass

from .wave_mechanics import ORDERED_LATTICE


@dataclass(frozen=True)
class PhysicsFlags:
    kappa_toe: float
    i_shape: int
    i_multi_defect: int
    i_unexplained_osc: int
    r_eff: float


def project_llm_proposal(
    stage2_grade: str,
    llm_proposed_grade: str,
    flags: PhysicsFlags,
    rebound_cap: float = 0.35,
) -> tuple[str, list[str]]:
    """Apply hard physics-constrained projection preventing invalid LLM downgrades."""
    rank = {g: i for i, g in enumerate(ORDERED_LATTICE)}
    if llm_proposed_grade not in rank or stage2_grade not in rank:
        return stage2_grade, ["fallback_invalid_schema"]

    s2_idx = rank[stage2_grade]
    llm_idx = rank[llm_proposed_grade]
    clamped: list[str] = []

    # Rule (a): prohibit downgrading confirmed periodic multi-defect or unexplained oscillation to Intact
    if llm_idx == 0 and (flags.i_multi_defect == 1 or flags.i_unexplained_osc == 1):
        llm_idx = max(llm_idx, rank["Moderate"] if flags.i_multi_defect == 1 else rank["Minor"])
        clamped.append("block_multidefect_or_osc_to_intact")

    # Rule (b): prohibit bulge-recovery downgrade when I_shape == 0 or R_eff exceeds passive ceiling
    if llm_idx < s2_idx and (flags.i_shape == 0 or flags.r_eff > rebound_cap):
        llm_idx = s2_idx
        clamped.append("block_invalid_bulge_downgrade")

    # Rule (c): prohibit 'visible toe' downgrade when kappa_toe == 0
    if llm_idx < s2_idx and flags.kappa_toe < 1.0:
        llm_idx = s2_idx
        clamped.append("block_downgrade_without_credible_toe")

    return ORDERED_LATTICE[llm_idx], clamped
