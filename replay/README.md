# Offline evidence

Run `python -B scripts/verify.py` from the repository root. The [guide](../docs/reproduction.md) lists the checks that can be run separately.

- [P1/P2](p1_p2/) contains measured effects, selection trajectories and the equal-count controls.
- [P3 selection](p3_selection/) shares the S1–S3 validation inputs with [P4](../SAE-Final/04_Replay/validation/). The root launcher assembles the original package in a temporary directory before checking the archived hashes.
- [P3 effects](p3_effects/) provides the condition table, candidate statistics, five-rule results and statistical replay.
- [P4 primary replay](../SAE-Final/04_Replay/) contains six dictionaries' cached validation summaries and the formal evaluation scores.
- [P4 supplemental diagnostics](p4_diagnostics/) and [three-seed subsets](p4_subsets/) are post-hoc checks. Position-pair counts overlap across features, panels and shapes. The 20 subsets reuse the same six dictionaries.
