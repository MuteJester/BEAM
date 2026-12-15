import BEAM
from BEAM import ScaleIndex

model = BEAM.load_pretrained("human_tcrb_cdr3_aa_foundation")
calibration = model.calibrate()

sequences = ["CASSLGQGNTEAFF",      # as observed
             "CASSLGQGNTWAFF",      # E changed to W
             "CASSLGQGNEAFF"]       # T left out

# One view: how surprising the sequence is for its length
by_surprisal = model.scale_score(sequences, calibration)

# Three views combined, calibrated on sequences drawn from the model
index = ScaleIndex.build(model, calibration=calibration, lengths=[13, 14], seed=1)
combined = index.score(model, sequences)
views = index.channels(model, sequences)

print("sequence          surprisal alone   three views    p-values U / X / L")
for i, s in enumerate(sequences):
    print(f"{s:16}  {by_surprisal[i]:15.2f}   {combined[i]:11.2f}    "
          f"{views['U'][i]:.3f} / {views['X'][i]:.3f} / {views['L'][i]:.4f}")
