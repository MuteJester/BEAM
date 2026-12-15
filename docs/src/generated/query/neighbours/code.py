import BEAM
from BEAM import BeamQuery

model = BEAM.load_pretrained("human_tcrb_cdr3_aa_foundation")
q = BeamQuery(model)
sequence = "CASSLGQGNTEAFF"

print("one residue shorter:")
for n in q.deletions(sequence)[:3]:
    print(f"  {n['sequence']:16} {n['posterior']:.0%} of the deletions,  log odds {n['log_odds']:+.2f}")

print("one residue longer:")
for n in q.insertions(sequence)[:3]:
    print(f"  {n['sequence']:16} {n['posterior']:.0%} of the insertions, log odds {n['log_odds']:+.2f}")
