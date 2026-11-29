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
config = dict(order=2, max_length=20)
model = BeamModel(group, **config)                              # 40 related sequences
background = BeamModel(reference.sample(20_000, seed=1), **config)

# The distribution of model's score for sequences drawn from background.
null = model.calibrate_against(background)

for s in (group[0], "CASSLGQGYEQFF", "CASSPGTGELFFF"):
    u = -model.log_pseq(s)
    p = null.pvalue(len(s), u, tail="lower")       # share of background sequences scoring this well
    print(f"{s:14} {p:9.2e}   {model.scale_score(s, null, tail='lower'):5.2f}")
