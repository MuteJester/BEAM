import BEAM

model = BEAM.load_pretrained("human_tcrb_cdr3_aa_foundation")
s = "CASSLGQGYEQYF"

middle = model.log_pseq_region(s, 4, 9)                    # LGQGY at positions 4 to 8
print(f"{middle:.3f}")

# The same stretch, among sequences that start with CASS:
print(f"{model.log_pseq_region(s, 4, 9, given=(0, 4)):.3f}")

# The whole sequence is a stretch, and then the rest given that stretch.
rest = model.log_pseq_region(s, 0, len(s), given=(4, 9))
whole = model.log_pseq(s) - model.log_length_prior(len(s))   # ln P(s | length)
print(f"{middle:.3f} + {rest:.3f} = {middle + rest:.3f}   whole: {whole:.3f}")
