"""fastJCC: Fast, strand-aware, statistically calibrated JCC analysis."""

from .annotation import ReferenceAnnotation, load_annotation
from .bias import FragmentBiasModel, fit_bias_model
from .cohort import CohortJCCResult, aggregate_cohort_results
from .io import (
    BamSampleSummary,
    ObservedJunctionData,
    QuantificationData,
    load_quantifications,
    load_star_sj,
    scan_bam_for_bias_and_sj,
)
from .pipeline import SampleSpec, analyze_cohort, analyze_sample
from .plot import plot_cohort_overview, plot_sample_overview
from .predict import (
    aggregate_predicted_junction_counts,
    predict_junction_probabilities,
)
from .stats import (
    SampleJCCResult,
    benjamini_hochberg,
    calibrate_empirical_null,
    compute_sample_jcc_statistics,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ReferenceAnnotation",
    "load_annotation",
    "QuantificationData",
    "ObservedJunctionData",
    "BamSampleSummary",
    "load_quantifications",
    "load_star_sj",
    "scan_bam_for_bias_and_sj",
    "FragmentBiasModel",
    "fit_bias_model",
    "predict_junction_probabilities",
    "aggregate_predicted_junction_counts",
    "SampleJCCResult",
    "benjamini_hochberg",
    "calibrate_empirical_null",
    "compute_sample_jcc_statistics",
    "CohortJCCResult",
    "aggregate_cohort_results",
    "SampleSpec",
    "analyze_sample",
    "analyze_cohort",
    "plot_sample_overview",
    "plot_cohort_overview",
]
