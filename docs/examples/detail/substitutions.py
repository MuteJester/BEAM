import numpy as np
import BEAM

model = BEAM.load_pretrained("human_tcrb_cdr3_aa_foundation")
residues = "ACDEFGHIKLMNPQRSTVWY"                    # the columns, in the alphabet's order
s = "CASSLGQGYEQYF"

scores = model.log_pseq_substitutions(s)             # (positions, residues)
print(scores.shape)
print(scores[4, residues.index("L")] == model.log_pseq(s))   # L is already at position 4

# The change that costs most, and the best residue at each position with the others fixed.
i, a = np.unravel_index(scores.argmin(), scores.shape)
print(f"{s[i]}{i}{residues[a]}: {scores[i, a] - model.log_pseq(s):.1f}")
print("".join(residues[k] for k in scores.argmax(axis=1)))

print(model.consensus(13))                           # the most probable residue at each position
