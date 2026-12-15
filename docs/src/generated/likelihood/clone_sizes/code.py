import numpy as np
import BEAM
from BEAM import abundance_spectrum

model = BEAM.load_pretrained("human_tcrb_cdr3_aa_foundation")
# sequences, counts: a repertoire in which some clones have expanded
spectrum = abundance_spectrum(model, sequences, counts)

print("clone size   observed   expected       z")
for k, seen, expected, z in zip(spectrum.counts, spectrum.observed, spectrum.expected, spectrum.z):
    if k <= 6:
        print(f"{k:10}   {seen:8,}   {expected:8,.1f}   {z:5.1f}")
large = spectrum.counts >= 5
print(f"5 or more:   {spectrum.observed[large].sum():8,}   {spectrum.expected[large].sum():8,.1f}")
print(f"cells: {spectrum.n_reads:,} observed, {spectrum.expected_reads:,.0f} expected from these sequences")
