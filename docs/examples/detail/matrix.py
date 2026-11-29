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
groups = [_variants(root, 40) for root in ("CASSLGQGYEQYF", "CASSPGTGELFF", "CSARDRTGNGYTF")]
queries = ["CASSLGQGYEQYF", "CASSPGTGELFF", "CSARDRTGNGYTF", "CASSLGQGYEQFF", "CASSYSNQPQHF"]
# --- show
# groups: three lists of related sequences;  queries: five sequences to score
models = [BeamModel(g, order=2, max_length=20) for g in groups]

scores = BEAM.log_pseq_matrix(models, queries)      # one row per model, one column per sequence
print(scores.shape)
print(np.round(scores, 1))
print(scores.argmax(axis=0))                        # the model each sequence scores highest under
