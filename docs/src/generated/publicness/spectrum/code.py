import numpy as np
import BEAM
from BEAM import PublicnessModel
from BEAM.analytics.exact_occupancy import ExactOccupancy

BEAM.set_memory_budget(48 << 30)       # a fine grid is checked at 42 GB and uses about 20
model = BEAM.load_pretrained("human_tcrb_cdr3_aa_foundation")

# Every sequence the model can produce, grouped onto a fine grid of probabilities
p, w = model.pseq_analysis().atoms(16384).as_arrays()
cohort = PublicnessModel([100_000] * 100)             # 100 people, 100,000 cells each

counts = cohort.expected_counts(p, w)["expected_counts"]   # [k]: sequences in exactly k people
seen = counts[1:].sum()
print(f"distinct sequences in the cohort: {seen:,.0f}")
print(f"private (in one person):          {counts[1]:,.0f}  ({counts[1] / seen:.1%})")
for k in (2, 5, 10, 50, 100):
    print(f"in exactly {k:3} people:            {counts[k]:,.1f}")

# The grid is an approximation; check it against the grid-free calculation
direct = ExactOccupancy(model).equal_depth_cohort(100_000, 100)
print(f"grid-free: {direct['seen'].value:,.0f} distinct, {direct['private'].value:,.0f} private "
      f"(grid within {abs(seen / direct['seen'].value - 1):.1e} and "
      f"{abs(counts[1] / direct['private'].value - 1):.1e})")
