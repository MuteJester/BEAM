import BEAM
from BEAM import attribute

model = BEAM.load_pretrained("human_tcrb_cdr3_aa_foundation")

examples = {
    "as observed":           "CASSLGQGNTEAFF",
    "E changed to W":        "CASSLGQGNTWAFF",
    "T left out":            "CASSLGQGNEAFF",
}
for label, sequence in examples.items():
    where = attribute(model, sequence)
    print(f"{label:16} {sequence:15} ln P = {model.log_pseq(sequence):6.1f}   "
          f"residue {where.site} ({sequence[where.site]}),  gap {where.gap_site}")

# The surprisal of each residue of the changed sequence, in nats
changed = attribute(model, "CASSLGQGNTWAFF")
print(" ".join(f"{r}:{c:.1f}" for r, c in zip("CASSLGQGNTWAFF", changed.residue)))
