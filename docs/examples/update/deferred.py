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
model = BeamModel(group[:10], order=2, max_length=20)
for s in group[10:]:
    model.add_sequences([s], finalize=False)   # counts only: nothing is rebuilt yet
model.finalize()                               # one rebuild for all thirty

at_once = BeamModel(group, order=2, max_length=20)
print(model.n_observed, model.log_pseq(group[0]) == at_once.log_pseq(group[0]))
