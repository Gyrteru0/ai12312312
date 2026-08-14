"""R3 interface.

The current Gate-1 implementation deliberately refuses to label R2 as R3:
R2 materialises Uq.  R3 is a separate API placeholder until the per-sector
A×A applications are implemented without materialising Uq/K/Kq.
"""
class StructuredBlockBackend:
    def __init__(self,*args,**kwargs):
        raise NotImplementedError('R3 NOT RUN: correctness Gate-1 uses R0/R1/R2 only; do not mislabel dense Uq as structured O(n).')
