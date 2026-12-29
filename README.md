# PhyWave-PIT: End-to-End Automated Low-Strain Integrity Grading of Foundation Piles

> **Title:** *PhyWave-PIT: End-to-End Automated Low-Strain Integrity Grading of Foundation Piles via Physics-Constrained Multi-Blow Learning and Blind-Audit Reasoning*  
> **Keywords:** Structural Health Monitoring; Pile Integrity Testing; Low-Strain Integrity Testing; Physics-Informed Machine Learning; Multiple-Instance Learning; Large Language Model; Decision Support System

---

## 1. Background and Core Challenges

Low-strain impact echo testing is the most widely adopted nondestructive evaluation method for deep foundations in buildings, municipal infrastructure, ports, and highway bridges. However, both routine engineering practice and purely data-driven AI classifiers still face four major bottlenecks:

1. **Inter-inspector subjectivity:** Conventional workflows rely on operators manually picking a single "representative" hammer blow and tuning exponential display magnification by eye, causing conflicting diagnoses across inspectors and across subfiles of the same pile.
2. **Manual screening latency:** Large infrastructure projects generate thousands to tens of thousands of raw hammer impacts, creating severe reporting backlogs under curve-by-curve visual inspection.
3. **Lack of physical safeguards in black-box deep learning:** Existing CNN and multimodal classifiers collapse repeated blows into a single trace or rasterized image. Without stress-wave constraints, they frequently confuse **benign concrete bulges** with necking defects, misclassify **equidistant decaying defect reverberations ($z_1, 2z_1$)** as sensor ringing, and require costly point-by-point manual depth annotations.
4. **Cross-format fragmentation:** Commercial pile testers use incompatible binary and structured encodings and often split repeated blows of one physical pile across multiple subfiles, causing file-isolated models to emit self-contradictory grades.

---

## 2. Proposed Framework: PhyWave-PIT

Without modifying field sensing hardware, **PhyWave-PIT** processes raw multi-vendor project archives directly through a three-stage operator-independent pipeline:

### Stage 1 — Cross-Format Standardization and Pile-Scoped Consolidation
- Supports five anonymized commercial instrument ecosystems (`V1`–`V5`, retaining native file extensions strictly to document physical encoding formats without commercial endorsement):
  - **V1 (`.rui`):** Calibrated acceleration streams → pre-trigger baseline removal & velocity integration;
  - **V2 (`.sss`):** Multi-subfile velocity captures → pile-scoped merging & deduplication;
  - **V3 (`.zit`):** Gain-table quantized acceleration packed in Tag–Length–Value (`TLV`) chunks;
  - **V4 (`.prt` / `.pit` / `.rsm` / `.xml`):** Native floating-point velocity streams & structured exports;
  - **V5 (`.dt` / `.dts`):** Delta-encoded uncalibrated ADC counts.
- All records are mapped onto an unmagnified **`1×` canonical apparent-depth representation**, deduplicated, and consolidated per physical pile.

### Stage 2 — Multi-Blow Screening, MBRE Learning, and Physics-Embedded Lattice
- **Three-tier blow screening & wave-speed calibration:** Physical invalidity gates (`G0`–`G4`: dead channel, excessive rebound, undamped tail ringing, baseline drift, and double-hit impact) and cosine clustering select the most coherent medoid blow $h^*$. Pre-defect wave speed is calibrated within concrete plausibility bounds $\hat{c}=2L/\Delta t_b \in [3500, 4500]\text{ m/s}$ with a pile-toe credibility indicator $\kappa_{\mathrm{toe}}$ (reporting effective detection depth $z_{\max}$ when skin friction attenuates the toe echo rather than falsely calling a shaft break).
- **Three-branch Multi-Blow Reflection Evidence (MBRE) & weakly supervised MIL:**
  1. Polarity-paired cross-blow consistency score ($p_r$);
  2. Majority-cluster histogram GBDT ensemble ($p_t$);
  3. Weakly supervised multiple-instance learning (MIL, $p_e$), localizing primary anomaly depths $\hat{z}_p$ directly from **binary pile-level labels without manual depth annotations**.
- **Closed-form 1D stress-wave constraints:** Embeds wave-impedance ratio $\beta=(1-r_v)/(1+r_v)$, finite-bulge two-way transmission ceiling $P_{\mathrm{rec}}=D(1-D^2)$, geometric reverberation decay, and a shallow/middle/deep three-zone severity lattice to enforce deterministic upper bounds even under extreme tail-class scarcity.

### Stage 3 — Risk-Aware Routing and State-Machine-Bounded Blind LLM Audit
- **Sub-second fast path:** Compliant multi-blow Intact piles passing all consistency gates terminate directly at Stage 2 on CPU without invoking GPU/LLM inference.
- **Independent second-opinion verification:** Defective and borderline high-risk piles have preliminary labels stripped and are audited by a locally deployed quantized open-weights LLM (`Qwen3.8-27B-FP8`, requiring only a dual-GPU 48 GB VRAM slice) over full-resolution numerical extrema tables. A **deterministic state-transition projection operator** blocks physically inadmissible downgrades (e.g., downgrading confirmed periodic echoes or low-toe-credibility anomalies to Intact).

---

## 3. Summary of Field Validation (Real Field Piles Only, Zero Synthetic Data)

Validated across **77 real engineering projects, 4,529 raw files, and 2,723 consolidated physical piles** (>30,000 hammer blows):

| Cohort | Dataset Scale & Ecosystem | Key Quantitative Results |
| :--- | :--- | :--- |
| **Cohort 1** (Building & municipal) | 22 projects / `473` piles (`V1`, `.rui`); strict project split: 16 train (`368`) + 6 unseen test (`104` Intact/Minor + `1` Moderate) | Macro-F1 = **0.839** (untouched historical reports) and **0.910** (multi-blow waveform-audited) vs. **0.739** for an adapted 2026 multimodal neural network; weakly supervised localization median error = **0.441 m** (**70.4%** within ±0.75 m) |
| **Cohort 2** (Highway bridge) | 15 batches / `662` subfiles consolidated into `189` valid piles (`V2`, `.sss`) | Stage 1–2 median latency = **0.58 s/pile** (Stage 3 blind audit mean = **26.9 s/pile**); eliminated **94** intra-pile cross-file contradictions; blocked all **48** unconstrained LLM false downgrades (**93.8%** recovered); **70.2%** strict Moderate recall and **93.6%** overall defect sensitivity on chief-engineer Red piles |
| **Cohort 3** (Supervisory deployment) | 13 independent institutes / 40 projects / `3,394` files consolidated into `2,061` piles (`V1`–`V5`) | Zero parsing failures; **76.3% (`1,572/2,061`)** completed on the Stage 2 fast path; **80.3% (`1,625/2,023`)** direct ledger agreement with a full `2×3` confusion matrix reported (`281` `I→II/III` flags and `117` `II→I` discrepancies dominated by ultra-long `42–59 m` friction shafts) |

---

## 4. What Do Pile Integrity Tiers I, II, III, and IV Represent?

Aligned with regional four-grade pile inspection specifications (`JTG/T 3512-2020`) and international low-strain impact integrity guidelines (`ASTM D5882-16`), the four-tier taxonomy is defined as follows:

| Tier | Label | Engineering Meaning & Waveform Signature | Impedance Ratio ($\beta=Z_2/Z_1$) & Reflection Criteria | Pile-Toe Credibility | Recommended Action |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier I** | **Intact** | Structurally sound pile shaft; regular decaying velocity trace with calibrated wave speed $\hat{c}$ within concrete bounds | Continuous shaft impedance ($\beta \approx 1$); no defect peak, or a verified compound-valley bulge ($\beta > 1$) with damped tail | Credible toe echo ($\kappa_{\mathrm{toe}}=1$) or normal friction-pile attenuation | Passes routine quality acceptance |
| **Tier II** | **Minor Defect** | Slight localized defect or shaft irregularity that generally does not compromise normal design capacity; regular trace without periodic defect multiples | Slight impedance reduction ($0.60 < \beta \le 0.82$), or persistent low-amplitude unexplained oscillation | Toe echo identifiable or bounded by effective depth $z_{\max}$ | Generally acceptable; confirm against geology and design records |
| **Tier III** | **Moderate Defect** | Marked structural defect (e.g., pronounced necking, segregation, soil inclusion, or shallow damage) that can affect load-bearing capacity; $\hat{c}$ often depressed, clamped, or masked | Marked impedance reduction ($\beta \le 0.60$ shallow or $\beta \le 0.38$ overall), or decaying equidistant multiples at $z_1, 2z_1$ | Toe echo weakened, absent, or masked by secondary defect multiples | Requires physical verification (coring, cross-hole sonic logging, or static load test) and remediation |
| **Tier IV** | **Severe Defect** | Severe shaft discontinuity or complete break; strongly distorted waveform with unmeasurable $\hat{c}$ | Near-discontinuity ($\beta \to 0$, shallow $A \ge 0.80$) accompanied by strong periodic reflections | Raw toe echo completely absent ($\mathrm{SNR}_{\mathrm{toe}} < 1.8$) | Critical defect; reject, repair, or install replacement piles |

> **Note on Tier IV (Severe) incidence:** Under modern quality-controlled foundation construction (tremie concreting logs, casing stabilization, and real-time drilling telemetry), catastrophic broken piles are normally detected and remediated during construction prior to formal acceptance testing (*construction-stage censoring*). Accordingly, all `2,723` commercial field piles analyzed contain **`0` confirmed Tier IV specimens**. Adhering strictly to real field data without synthetic fabrication, empirical benchmarking evaluates Tiers I–III while confirming **`0` false Tier IV over-escalations** across the entire archive via deterministic $\beta \to 0$ physical upper bounds.

---

## 5. Companion Open Reference Package (`PhyWave-PIT_OpenRelease_v3.zip`)

To support transparency and independent verification without disclosing confidential client information:
- **Unified tier-grading API (`phywave_pit/pipeline.py`):** Call `assess_pile(path)` on any supported extension (`.rui`, `.sss`, `.zit`, `.prt`, `.xml`, `.dt`) to obtain the final integrity tier (`Tier I`–`Tier IV`), reflection depth, and impedance ratio $\beta$.
- **50 de-identified real field piles (`data/`):** `25` Intact (`Tier I`) + `25` clear Minor-defect (`Tier II`) multi-blow recordings spanning all five ecosystems (`V1`–`V5`) in vendor-neutral open containers carrying their matching extensions and physical channel encodings (zero Chinese text, company names, brand names, serial numbers, or client identifiers).
- **One-command verification:** Run `python run_demo.py` to parse and grade all 50 piles end-to-end (`49/50 = 98.0%` binary defect detection agreement).
