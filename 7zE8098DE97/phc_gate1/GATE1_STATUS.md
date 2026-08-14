# Gate 1 status — PARTIAL

## Environment
- Python: 3.13.14
- PyTorch: 2.13.0+cpu
- CUDA: unavailable in this environment

## Completed and executed
- [x] Source provenance copies and pinned references.
- [x] Multi-shell centres with one apex; polynomial matrix and quotient basis.
- [x] CPU-fp64 orthogonality and polynomial-quotient checks.
- [x] Differentiable TPS, Gaussian, Matérn-3/2 and SoftTPS APIs.
- [x] R0 dense augmented saddle reference.
- [x] R1/R2 dense quotient and explicit quotient-block-basis forward.
- [x] A0 ↔ Q1 forward, update, and short-training-curve parity.
- [x] Q2 ↔ QW forward, GN-coordinate parity, and short training-trajectory parity.
- [x] Autograd / FD JVP and VJP-adjoint tests away from TPS centres.
- [x] Dense primal ↔ dual GN parity.
- [x] LM accept/reject/retry implementation; transactional rollback behavior unit-tested.
- [x] fp32 diagnostic behavior: accepted cases compared to fp64; near-zero Gaussian quotient modes are explicitly rejected rather than floored.
- [x] Smoke one-layer training, JSONL records, and aggregate report.

## Executed evidence
```text
pytest -q: 19 passed
smoke: affine / interaction / discontinuous negative-control, A0/Q1/Q2
```
The smoke result verifies exact A0/Q1 trajectory equivalence to numerical precision. It also confirms that the one-layer low-capacity model fits affine data and does not solve the discontinuous negative control.

## Pending / NOT RUN
- [ ] R3 no-dense structured block implementation. It is intentionally not mislabelled: current R2 materialises Uq.
- [ ] GPU fp32 diagnostics (no GPU available).
- [ ] Full 5-seed × 6-task × 4-model 5000/1000/5000 reference sweep: completed. Deduplicated output has 120 unique runs; interrupted/resumed raw JSONL retains duplicate records for provenance.
- [ ] Small nonlinear two-layer model. Per task specification it follows one-layer Gate acceptance.

## Status
| category | status |
|---|---|
| correctness | PARTIAL: R0/R1/R2 green; R3 pending |
| derivatives | PASS for executed fp64 tests |
| precision | PARTIAL: CPU fp32 diagnostics only |
| training parity | PASS for smoke A0/Q1 parity |
| empirical benefit | NOT RUN |

## Scope correction
The completed 120-run sweep is **one geometry** (`[0.5, 1.2, 2.0`) and **one solver** (trust-LM), with TPS A0/Q1/Q2 and SoftTPS Q2. It is not the requested full geometry × solver factorial. QW is now implemented and tested at short-trajectory level; its 5-seed full sweep is pending in `gate1_factorial_pending.json`.
