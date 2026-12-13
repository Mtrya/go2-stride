# Experiment Archive Index

This directory holds reproducible records for training runs, sim2sim ablations, and diagnostic studies in Go2 Stride. For the consolidated project story and verified release numbers, start with the [Technical Report](../technical-report.md).

## Published Policies & Acceptance

| Record | What it establishes |
| --- | --- |
| [acceptance-baseline.md](acceptance-baseline.md) | Fixed MuJoCo acceptance suite design (original 17 cases, later expanded to 21 cases in `tools/eval_acceptance.py`). |
| [perceptive-final-local-rerun.md](perceptive-final-local-rerun.md) | Training and original evaluation of the default perceptive policy (`0400`, `20/21` Linux dev, `17/21` held-out). |
| [proprio-v3-training.md](proprio-v3-training.md) | Two-stage training of the frozen pure-proprioceptive baseline (`proprioceptive-v3`). |
| [proprioceptive-demo-v3.md](proprioceptive-demo-v3.md) | End-to-end entry verification and acceptance breakdown of `proprioceptive-v3` (`11/21` dev, `8/21` held-out). |
| [final-continuation.md](final-continuation.md) | Final two zero-teacher clean-curriculum runs producing `perceptive-clean-7200` (`18/22` dev, `15/21` held-out, `19/20` five-speed demo, `-97%` standing calf-angle gap). |

## Robustness, Curriculum & Simulator Contacts

| Record | What it establishes |
| --- | --- |
| [automatic-stairs.md](automatic-stairs.md) | Removing `stair_fixed_max_fraction = 0.50` eliminates a 99.9% cold-start uphill failure wall (`0/6 → 5/6` on 120 mm stairs while preserving diagonal trot). |
| [demo-contacts.md](demo-contacts.md) | Eliminating stair internal box seams and heightfield prism-snag (`20 ms → 5 ms` foot contact time constant) in `go2-demo` raises 24 multi-wait/multi-speed trials from `12/24 → 24/24` zero-fall while keeping official acceptance scenes unchanged. |
| [obstacle-stop-placement.md](obstacle-stop-placement.md) | Analysis of `0400`'s remaining obstacle-stop foot-lifting behavior across stop placements. |
| [crossing-action-reference.md](crossing-action-reference.md) | Multi-speed crossing trade-offs and low-speed front-foot sliding measurements. |

## Research Tracks

| Track | Record | Key finding |
| --- | --- | --- |
| Streaming state (Exploration 1) | [multiaxis-history-comparison.md](multiaxis-history-comparison.md) | Early GRU vs stateless comparison on steady-speed multi-axis tracking. |
| Streaming state (Exploration 1) | [exploration1-streaming-state.md](exploration1-streaming-state.md) | Matched-budget stateless vs 4-frame window vs streaming SSM comparison and history-isolation test on full-command control. |
| Pre-contact perception (Exploration 2) | [stair-preview.md](stair-preview.md) | Single-step pre-contact scan intervention on 120 mm stairs (`6/6` reach change, showing both pre-contact and post-contact elevation sensing matter). |
| Pre-contact perception (Exploration 2) | [rough-preview-causal.md](rough-preview-causal.md) | Full-scan masking across seven fixed rubble layouts under both original (`5/7` vs `2/7` masked vs `3/7` proprioceptive) and demo contacts (`7/7` vs `6/7` vs `4/7`). |
