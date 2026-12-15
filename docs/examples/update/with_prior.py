import numpy as np
import BEAM
from BEAM import BeamModel

reference = BEAM.load_pretrained("human_tcrb_cdr3_aa_foundation")
# --- hide
from _standins import population
cells = population(reference, "C", 5_000, seed=21)
later = population(reference, "C", 2_000, seed=22)
# --- show
# cells: a small repertoire of 5,000 cells. later: 2,000 more cells of the same repertoire.
own = BeamModel(cells)
personal = own.with_prior(reference, kappa=100)      # the reference counts as 100 observations per context

seen = set(cells)
unseen = [s for s in later if s not in seen]
print(f"{len(unseen):,} of the later cells carry a sequence the model was not built on")
for name, model in (("the repertoire alone", own), ("the reference alone", reference),
                    ("the repertoire, with the reference as prior", personal)):
    print(f"  {name:45} mean ln P = {np.mean(model.log_pseq_batch(unseen)):.2f}")
