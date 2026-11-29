from BEAM import BeamModel
# group: 40 sequences, all 13 residues long
config = dict(order=2, max_length=20)
models = {
    "every length": BeamModel(group, **config),
    "observed":     BeamModel(group, lengths="observed", **config),
    "listed":       BeamModel(group, lengths=[12, 13, 14], **config),
}
for name, m in models.items():
    print(f"{name:13} {len(m.observed_lengths):2} lengths   "
          f"13 residues: {m.log_pseq('CASSLGQGYEQYF'):8.3f}   "
          f"11 residues: {m.log_pseq('CASSLGQGYEQ'):8.3f}")
