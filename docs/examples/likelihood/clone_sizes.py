import numpy as np
import BEAM
from BEAM import abundance_spectrum
from _docs import figure  # hide

model = BEAM.load_pretrained("human_tcrb_cdr3_aa_foundation")
# --- hide
from collections import Counter
from _standins import population
tally = Counter(population(model, "A", 20_000, seed=11))
rng = np.random.default_rng(3)
for s in rng.choice(sorted(tally), size=150, replace=False):       # 150 clones expand
    tally[s] += int(2 + 4 * rng.pareto(1.1))
sequences, counts = list(tally), list(tally.values())
# --- show
# sequences, counts: a repertoire in which some clones have expanded
spectrum = abundance_spectrum(model, sequences, counts)

print("clone size   observed   expected       z")
for k, seen, expected, z in zip(spectrum.counts, spectrum.observed, spectrum.expected, spectrum.z):
    if k <= 6:
        print(f"{k:10}   {seen:8,}   {expected:8,.1f}   {z:5.1f}")
large = spectrum.counts >= 5
print(f"5 or more:   {spectrum.observed[large].sum():8,}   {spectrum.expected[large].sum():8,.1f}")
print(f"cells: {spectrum.n_reads:,} observed, {spectrum.expected_reads:,.0f} expected from these sequences")
# --- hide
with figure("clone_sizes", size=(6.4, 3.4)) as (fig, ax):
    k = spectrum.counts
    ax.loglog(k[spectrum.observed > 0], spectrum.observed[spectrum.observed > 0], "o", ms=4, label="observed")
    shown = spectrum.expected > 1e-3
    ax.loglog(k[shown], spectrum.expected[shown], "-", label="expected by the model")
    ax.set_xlabel("clone size (cells carrying the sequence)")
    ax.set_ylabel("number of sequences")
    ax.legend(frameon=False)
# --- show
