# Bugs and specification notes

1. **Legacy upstream dtype allocation.** `PreparationPars`, `CalcPurePars` and `FlammaPars` allocate with `torch.zeros`, risking a dtype mismatch/downcast. Gate 1 does not import this logic into the quotient forward.

2. **TPS derivative at an exact centre.** For TPS `d phi/dm = 0.5(log m + 1)` has no finite limit at `m=0`. The function value has a continuous extension, and the input-gradient product has a zero vector limit, but a finite scalar `dvalue_dm(0)` is not mathematically exact. Gate tests use SoftTPS or queries away from centres.

3. **Learned-radii static check is not a quotient-native condition metric.** The inherited `check_10_learned_radii.py` reports a full finite-matrix absolute-eigenvalue ratio. Gate-1 Q2 needs a positivity-aware quotient-block condition report instead.

4. **Long full Gate-1 reference sweep runtime.** Dense autograd reference training at train=5000 uses full parameter Jacobians and takes roughly 10--14 seconds per model/task/seed on this CPU. The configured 120-run full sweep exceeds a 10-minute interactive execution window. This is a runtime limitation of the reference protocol, not a result; smoke runs and unit tests complete.
