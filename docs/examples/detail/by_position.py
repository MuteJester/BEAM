import numpy as np
import BEAM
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
reference = BEAM.load_pretrained("human_tcrb_cdr3_aa_foundation")
model = BeamModel(group, order=2, max_length=20)       # group: 40 related sequences
queries = ["CASSLGQGYEQYF", "CASSPGTGELFF", "CASSLGQGYEQ"]

rows = model.log_pseq_by_position_batch(queries)       # (sequences, longest); nan past the end
print(rows.shape)
print(np.round(rows[2], 2))
print(np.allclose(np.nansum(rows, axis=1), model.log_pseq_batch(queries)))

# Where does `model` explain the first sequence better than the reference model does?
ratio = model.log_pseq_ratio_by_position(reference, queries[0])
print(np.round(ratio, 2))
print(f"{ratio.sum():.3f}  {model.log_pseq(queries[0]) - reference.log_pseq(queries[0]):.3f}")
