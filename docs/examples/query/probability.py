import BEAM
from BEAM import BeamQuery

model = BEAM.load_pretrained("human_tcrb_cdr3_aa_foundation")
q = BeamQuery(model)

# Among sequences of 14 residues, how many carry the motif GQG anywhere?
motif = q.condition(14).contains("GQG")
print(f"contains GQG:                        {q.probability(motif):.4f}")

# How many have a leucine at position 4 (positions count from 0)?
print(f"L at position 4:                     {q.probability(q.condition(14).at(4, 'L')):.4f}")

# How many start with CASS and hold two to four aromatic residues?
both = q.condition(14).run(0, "CASS") & q.condition(14).count("FWY", 2, 4)
print(f"CASS... with 2 to 4 of F, W, Y:      {q.probability(both):.4f}")

# What the last question costs, before asking it
cost = q.cost(both)
print(f"it needs {cost['bytes'] / 1e6:,.0f} MB")
