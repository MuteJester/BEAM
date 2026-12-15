from collections import Counter
import BEAM
from BEAM import pair_likelihood

BEAM.set_memory_budget(8 << 30)       # the grid behind the pieces needs more than the default 4 GiB
model = BEAM.load_pretrained("human_tcrb_cdr3_aa_foundation")
# --- hide
from _standins import population
cells_1 = population(model, "A", 20_000, seed=11)
cells_2 = population(model, "A", 20_000, seed=12)
# --- show
# cells_1, cells_2: two repertoires of 20,000 cells each
one, two = Counter(cells_1), Counter(cells_2)
pair = pair_likelihood(model, list(one), list(one.values()), list(two), list(two.values()))

print(f"ln P of both repertoires: {pair.log_likelihood:,.0f}")
sharing = pair.piece("sharing")
print(f"sequences in both:  {pair.n_shared:,} observed, {sharing.expected[0]:,.1f} expected")
richness = pair.piece("richness")
for i in (0, 1):
    print(f"distinct in repertoire {i + 1}: {richness.observed[i]:,.0f} observed, {richness.expected[i]:,.1f} expected")
