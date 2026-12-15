import math
from BEAM import BeamModel
# --- hide
import BEAM
from _standins import population
cells = population(BEAM.load_pretrained("human_tcrb_cdr3_aa_foundation"), "C", 5_000, seed=21)
# --- show
# cells: one repertoire's cells
model = BeamModel(cells)

print("            entropy (nats)   effective sequences   probability of the top sequence")
for label, m in (("t = 0.5", model.tempered(0.5)), ("as built", model), ("t = 2", model.tempered(2))):
    top, log_p = m.top_k_sequences(1)[0]
    print(f"{label:10}  {m.entropy():14.1f}   {m.hill_number(1):19.3g}   {math.exp(log_p):.2g}  ({top})")
