import numpy as np
from BEAM import BeamModel
# --- hide
import random
_rng = random.Random(5)
_root = "TGTGCCAGCAGCTTAGGACAGGGATACGAG"
reads = ["".join(c if _rng.random() > 0.06 else _rng.choice("ACGT") for c in _root)
         for _ in range(60)]
# --- show
# reads: 60 related nucleotide sequences, 30 bases each
model = BeamModel(reads, alphabet="nt", order=3, max_length=30)

for order in (2, 1, 0):
    lower = model.coarsened(order)             # from the counts: nothing is re-read
    direct = BeamModel(reads, alphabet="nt", order=order, max_length=30)
    print(order, f"{lower.log_pseq(reads[0]):8.3f}",
          lower.log_pseq(reads[0]) == direct.log_pseq(reads[0]))

# Order 0 reads no neighbours: one residue distribution per position.
independent = model.coarsened(0)
print(independent.consensus(30))
print(np.round(independent.positional_marginals(30)[0], 3))   # position 0: A C G T N
