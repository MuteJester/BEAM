import numpy as np
from BEAM import BeamModel
# --- hide
import random
_rng = random.Random(3)
_AA = "ACDEFGHIKLMNPQRSTVWY"
def _variants(root, n, rate=0.08):
    return ["".join(c if _rng.random() > rate else _rng.choice(_AA) for c in root)
            for _ in range(n)]
group = _variants("CASSLGQGYEQYF", 40)
# --- show
model = BeamModel(group, order=2, max_length=20)       # group: 40 related sequences

inside = model.log_pseq_batch(group)                   # each member, scored by a model that saw it
held_out = model.log_pseq_leave_one_out(group)         # ... and by the model without it
print(np.round(inside[:5], 2))
print(np.round(held_out[:5], 2))
print(held_out[0] == model.without([group[0]]).log_pseq(group[0]))
