from collections import Counter
from BEAM import BeamModel, repertoire_likelihood
# cells_a, cells_b: the cells of two groups. donor: a new repertoire from group B.
models = {"A": BeamModel(cells_a, order=3), "B": BeamModel(cells_b, order=3)}

tally = Counter(donor)                       # each distinct sequence once, with its count
sequences, counts = list(tally), list(tally.values())

results = {name: repertoire_likelihood(model, sequences, counts) for name, model in models.items()}
for name, r in results.items():
    print(f"model {name}: ln P = {r.log_likelihood:12,.0f}   per cell {r.log_likelihood / r.n_reads:.3f}")
print(f"difference, B over A: {results['B'].log_likelihood - results['A'].log_likelihood:,.0f} nats")

# The same total, as a chain of pieces
r = results["B"]
print(f"\n{r.n_reads:,} cells, {r.n_unique:,} distinct sequences")
for piece in r.pieces:
    print(f"  {piece.name:10} ln P = {piece.log_prob:12,.1f}   computed directly: {piece.exact}")
richness = r.piece("richness")
print(f"distinct sequences: {richness.observed[0]:,.0f} observed, {richness.expected[0]:,.0f} expected")
