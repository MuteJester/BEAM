from BEAM import BeamModel
model = BeamModel(group[:10], order=2, max_length=20)
for s in group[10:]:
    model.add_sequences([s], finalize=False)   # counts only: nothing is rebuilt yet
model.finalize()                               # one rebuild for all thirty

at_once = BeamModel(group, order=2, max_length=20)
print(model.n_observed, model.log_pseq(group[0]) == at_once.log_pseq(group[0]))
