import BEAM
from BEAM import BeamModel
# --- hide
import random
import numpy as np
np.set_printoptions(precision=3, linewidth=100)
_rng = random.Random(3)
_AA = "ACDEFGHIKLMNPQRSTVWY"
def _variants(root, n, rate=0.08):
    return ["".join(c if _rng.random() > rate else _rng.choice(_AA) for c in root)
            for _ in range(n)]
group = _variants("CASSLGQGYEQYF", 40)
# --- show
reference = BEAM.load_pretrained("human_tcrb_cdr3_aa_foundation")
config = dict(order=2, max_length=20)
model = BeamModel(group, **config)                              # 40 related sequences
background = BeamModel(reference.sample(20_000, seed=1), **config)

candidates = [group[0], "CASSLGQGYEQFF", "CASSPGTGELFFF"]       # 13 residues each
u = -model.log_pseq_batch(candidates)

# One call: at most this share of background sequences scores as well as each candidate.
print(u)                                     # the scores, in nats
print(model.lower_tail_against(background, 13, u, bins=4096))

# The same null kept for many reads: the grid up to a cap, every step rounded down.
null = model.calibrate_against(background, bins=4096, max_surprisal=45.0, bound="upper")
print(null)
print(null.pvalue(13, u))                    # an upper bound on P(U <= u)
low, high = null.pvalue(13, u, bounds=True)  # the true value lies between these
print(low, high)
print(null.pvalue(13, 60.0))                 # above the cap
