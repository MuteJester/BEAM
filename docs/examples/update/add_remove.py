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
# group: 40 related CDR3 sequences
model = BeamModel(group[:30], order=2, max_length=20)
print(model.n_observed, f"{model.log_pseq(group[35]):.3f}")

model.add_sequences(group[30:])            # in place: counted, then rebuilt once
print(model.n_observed, f"{model.log_pseq(group[35]):.3f}")

model.remove_sequences(group[30:])         # and taken out again
print(model.n_observed, f"{model.log_pseq(group[35]):.3f}")

fresh = BeamModel(group[:30], order=2, max_length=20)
print(model.log_pseq(group[35]) == fresh.log_pseq(group[35]))
