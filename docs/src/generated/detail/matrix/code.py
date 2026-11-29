import numpy as np
import BEAM
from BEAM import BeamModel
# groups: three lists of related sequences;  queries: five sequences to score
models = [BeamModel(g, order=2, max_length=20) for g in groups]

scores = BEAM.log_pseq_matrix(models, queries)      # one row per model, one column per sequence
print(scores.shape)
print(np.round(scores, 1))
print(scores.argmax(axis=0))                        # the model each sequence scores highest under
