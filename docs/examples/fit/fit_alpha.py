from collections import Counter
from BEAM import BeamModel, fit_alpha
# --- hide
import BEAM
from _standins import population
cells = population(BEAM.load_pretrained("human_tcrb_cdr3_aa_foundation"), "C", 20_000, seed=23)
# --- show
# cells: one repertoire's cells
tally = Counter(cells)
sequences, counts = list(tally), list(tally.values())

# Split each sequence's cells in two; build on one half, predict the other
fit = fit_alpha(sequences, counts, order=3, seed=0)
print(f"strengths chosen from the counts:  mean ln P per held-out cell = {fit.default_log_lik:.3f}")
print(f"strengths fitted to held-out cells: mean ln P per held-out cell = {fit.held_out_log_lik:.3f}")
print("fitted strengths:", ", ".join(f"{a:.3g}" for a in fit.alpha), f"; lengths {fit.alpha_length:.3g}")

model = BeamModel(sequences, abundances=counts, order=3,
                  alpha=fit.alpha, alpha_length=fit.alpha_length)
print("model built with them:", model.n_observed, "sequences")
