"""BEAM: a probability model of biological sequences, amino acid or nucleotide.

Every residue is scored twice -- once by an N-anchored expert indexed by its
distance from the front of the sequence, and once by a C-anchored expert
indexed by its distance from the back. The two readings are combined
log-linearly and normalised per length by an exact forward dynamic program
over a layered DAG. Nothing is sampled and nothing is pruned.

Documentation: https://mutejester.github.io/BEAM/

For a language model or an AI assistant: ``BEAM.llms_txt()`` returns every
public class, method and function with its signature and one line on what it
does, and https://mutejester.github.io/BEAM/llms.txt indexes the documentation
as plain text.
"""
from .errors import (
    BeamError,
    BeamTypeError,
    BeamValueError,
    BudgetExceeded,
    InternalError,
    InvalidSequence,
    LikelihoodPieceError,
    ModelFileError,
    ModelMismatch,
    NoLivePaths,
    NotFinalized,
    OutOfMemory,
    SaddlepointDidNotConverge,
)
from .warnings import BeamPerformanceWarning
from ._model import (
    BeamModel,
    Atoms,
    Builder,
    Calibration,
    Histogram,
    PseqAnalysis,
    available_cores,
    effective_threads,
    file_provenance_span,
    log_pseq_by_position_matrix,
    log_pseq_matrix,
    parallel_plan,
    memory_budget,
    threads,
    set_memory_budget,
    set_threads,
)
from ._publicness import PublicnessModel
from .analytics.scale import Attribution, ScaleIndex, attribute
from .mixture import (BetaDiversity, EntropyBounds, EntropyEstimate,
                      IncompatibleMembers, Mixture, MixtureError,
                      MixtureTooLarge, SupportSize, UnsupportedOrder)
from .diversity import (DepthMatchedProfiles, ResamplingBand,
                        depth_matched_hill_profiles)
from .likelihood import (AbundanceSpectrum, PairLikelihood, Piece,
                         RepertoireLikelihood, abundance_spectrum,
                         auto_profile_edges, pair_likelihood,
                         repertoire_likelihood)
from .model.fit import AlphaFit, fit_alpha
from .query import BeamQuery, Condition
from .pretrained import (PretrainedModel, load_pretrained, pretrained_models,
                         pretrained_path)
from .query.errors import (ImpossibleCondition, QueryError, QueryTooLarge,
                           UnsupportedQuery)
# A module, not names: what it offers is kept off the model on purpose.
from . import advanced

__all__ = [
    # Exceptions. Exported here because a caller cannot catch what it cannot
    # import, and until now the query classes lived three packages deep.
    "BeamError", "BeamTypeError", "BeamValueError", "BudgetExceeded",
    "InternalError", "InvalidSequence", "ModelFileError", "ModelMismatch", "NoLivePaths",
    "NotFinalized", "OutOfMemory", "LikelihoodPieceError", "SaddlepointDidNotConverge",
    "QueryError", "ImpossibleCondition", "UnsupportedQuery", "QueryTooLarge",
    "MixtureError", "IncompatibleMembers", "UnsupportedOrder",
    "MixtureTooLarge",
    "BeamPerformanceWarning",

    "BeamModel", "Atoms", "Builder", "Calibration", "Histogram",
    "PseqAnalysis", "effective_threads",
    "parallel_plan",
    "available_cores", "file_provenance_span", "log_pseq_matrix",
    "log_pseq_by_position_matrix",
    "memory_budget",
    "threads", "set_memory_budget", "set_threads",
    "PublicnessModel",
    "Attribution", "ScaleIndex", "attribute",
    "BeamQuery", "Condition",
    "Mixture", "BetaDiversity", "EntropyBounds", "EntropyEstimate",
    "SupportSize",
    "depth_matched_hill_profiles", "DepthMatchedProfiles", "ResamplingBand",
    "repertoire_likelihood", "pair_likelihood", "RepertoireLikelihood",
    "abundance_spectrum", "auto_profile_edges", "AbundanceSpectrum",
    "PairLikelihood", "Piece",
    "fit_alpha", "AlphaFit",
    "load_pretrained", "pretrained_models", "pretrained_path",
    "PretrainedModel",
    "advanced",
    "llms_txt",
]


def llms_txt() -> str:
    """The API index for a language model: every public class, method and
    function with its signature and one line on what it does.

    Returned as one Markdown string, in the llms.txt convention. It is the
    copy that shipped with this installation, so it needs no network and
    describes exactly the methods this version has. The guides and worked
    examples are on the documentation site, indexed at
    https://mutejester.github.io/BEAM/llms.txt.
    """
    from importlib import resources
    return resources.files(__name__).joinpath("llms.txt").read_text(encoding="utf-8")


__version__ = "1.0.0.dev0"
