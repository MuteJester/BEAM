import numpy as np
from BEAM import BeamModel
# --- hide
import random
_rng = random.Random(3)
_AA = "ACDEFGHIKLMNPQRSTVWY"
def _variants(root, n, rate=0.08):
    return ["".join(c if _rng.random() > rate else _rng.choice(_AA) for c in root)
            for _ in range(n)]
first, second = _variants("CASSLGQGYEQYF", 30), _variants("CASSLGQGYEQYF", 30)
other = _variants("CSARDRTGNGYTF", 30)
# --- show
config = dict(order=2, max_length=20)
a, b, c = (BeamModel(seqs, **config) for seqs in (first, second, other))

print(f"{a.log_evidence():.2f}")                       # at the strengths the model chose
parts = a.log_evidence(alpha=1.0, alpha_length=1.0, parts=True)
print(np.round(parts["levels"], 2), round(parts["length"], 2), round(parts["total"], 2))

# Pooling two models: what the pooled counts gain over the two apart, at the same strengths.
def gain(x, y, **strengths):
    return (x.merged(y).log_evidence(**strengths)
            - x.log_evidence(**strengths) - y.log_evidence(**strengths))

print(f"{gain(a, b, alpha=1.0, alpha_length=1.0):9.1f}")    # two samples of one group
print(f"{gain(a, c, alpha=1.0, alpha_length=1.0):9.1f}")    # two different groups
