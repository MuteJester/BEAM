import numpy as np
import BEAM
from BEAM import BeamQuery
from _docs import figure  # hide

model = BEAM.load_pretrained("human_tcrb_cdr3_aa_foundation")
q = BeamQuery(model)
AA = "ACDEFGHIKLMNPQRSTVWY"

motif = q.condition(14).contains("GQG")
everything = q.condition(14)

# The most likely residue at each position, with and without the motif
given = q.marginals(motif)                       # positions x residues
print("all sequences of length 14: ", model.consensus(14))
print("those that contain GQG:     ", "".join(AA[i] for i in given.argmax(axis=1)))

# How far the motif moves each position's residue distribution, in nats
shift = q.position_divergence(motif)
print("positions moved most:", ", ".join(f"{i} ({shift[i]:.2f})" for i in np.argsort(shift)[::-1][:3]))

# How much less varied the sequences are once the motif is required
print(f"entropy: {q.entropy(everything):.2f} nats over all, {q.entropy(motif):.2f} with the motif")
# --- hide
with figure("shift", size=(6.4, 3.0)) as (fig, ax):
    ax.bar(range(14), shift)
    ax.set_xticks(range(14))
    ax.set_xlabel("position")
    ax.set_ylabel("shift in residue\ndistribution (nats)")
# --- show
