"""Unified end-to-end inference pipeline: input any native file -> output pile tier (I-IV)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from .parsers import parse_pile_file
from .screening import evaluate_validity_gates, select_medoid_blow
from .wave_mechanics import assign_zone_grade
from .blind_audit import PhysicsFlags, project_llm_proposal

TIER_MAP = {
    "Intact": "Tier I (Intact)",
    "Intact/Minor": "Tier I/II (Borderline)",
    "Minor": "Tier II (Minor Defect)",
    "Minor/Moderate": "Tier II/III (Borderline)",
    "Moderate": "Tier III (Moderate Defect)",
    "Severe": "Tier IV (Severe Defect)",
}

BINARY_TIER_MAP = {
    "Intact": "I",
    "Intact/Minor": "I",
    "Minor": "II",
    "Minor/Moderate": "III",
    "Moderate": "III",
    "Severe": "IV",
}


@dataclass(frozen=True)
class PileAssessment:
    filename: str
    vendor_code: str
    extension: str
    design_length_m: float
    total_blows: int
    valid_blows: int
    medoid_blow_idx: int
    peak_depth_m: float
    peak_amp_1x: float
    impedance_ratio_beta: float
    stage2_grade: str
    final_grade: str
    tier_code: str     # "I", "II", "III", or "IV"
    tier_label: str    # e.g. "Tier II (Minor Defect)"
    safety_clamped: bool


def assess_pile(path: str | Path, proposed_llm_grade: str | None = None) -> PileAssessment:
    """Parse one native-extension pile file and return its final integrity tier (I-IV).

    Stages executed:
      1. Native format decoding & 1x velocity standardization (parsers.py)
      2. Multi-blow validity gating G0-G4 & cosine medoid selection (screening.py)
      3. Impedance-ratio (beta) three-zone severity attribution (wave_mechanics.py)
      4. Deterministic state-machine safety projection (blind_audit.py)
    """
    p = Path(path)
    rec = parse_pile_file(p)

    # Stage 2a: Screen blows and select coherent medoid blow h*
    valid_idx = [
        i
        for i in range(rec.velocity_1x.shape[0])
        if evaluate_validity_gates(rec.depth_m, rec.velocity_1x[i], rec.design_length_m)["passed"]
    ]
    pool_idx = valid_idx if len(valid_idx) >= 2 else list(range(rec.velocity_1x.shape[0]))
    pool_traces = rec.velocity_1x[pool_idx]
    local_med, _ = select_medoid_blow(pool_traces, rec.depth_m, rec.design_length_m)
    med_idx = pool_idx[local_med]
    tr = rec.velocity_1x[med_idx]

    # Stage 2b/2c: Locate strongest same-polarity shaft echo over [1.2 m, 0.78 L]
    z = rec.depth_m
    shaft_mask = (z >= 1.2) & (z <= max(2.0, 0.78 * rec.design_length_m))
    if np.any(shaft_mask):
        pk_local = int(np.argmax(tr[shaft_mask]))
        pk_z = float(z[shaft_mask][pk_local])
        pk_a = float(tr[shaft_mask][pk_local])
    else:
        pk_z, pk_a = 0.0, 0.0

    stage2_grade, beta = assign_zone_grade(
        peak_amp=pk_a,
        peak_depth_m=pk_z,
        pile_length_m=rec.design_length_m,
        has_multi_defect=False,
        kappa_toe=1.0,
    )

    # Stage 3: Deterministic safety projection (defaults to Stage-2 grade when no LLM proposal is supplied)
    flags = PhysicsFlags(
        kappa_toe=0.0 if pk_a >= 0.25 else 1.0,
        i_shape=0,
        i_multi_defect=0,
        i_unexplained_osc=1 if pk_a >= 0.11 else 0,
        r_eff=0.50 if pk_a >= 0.18 else 0.10,
    )
    if proposed_llm_grade is not None:
        final_grade, clamped = project_llm_proposal(stage2_grade, proposed_llm_grade, flags)
    else:
        final_grade, clamped = stage2_grade, []

    return PileAssessment(
        filename=p.name,
        vendor_code=rec.vendor_code,
        extension=rec.extension,
        design_length_m=rec.design_length_m,
        total_blows=rec.velocity_1x.shape[0],
        valid_blows=len(valid_idx),
        medoid_blow_idx=med_idx,
        peak_depth_m=pk_z,
        peak_amp_1x=pk_a,
        impedance_ratio_beta=beta,
        stage2_grade=stage2_grade,
        final_grade=final_grade,
        tier_code=BINARY_TIER_MAP[final_grade],
        tier_label=TIER_MAP[final_grade],
        safety_clamped=bool(clamped),
    )
