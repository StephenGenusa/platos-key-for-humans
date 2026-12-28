"""Plato's Key: donor-absent entity-memory sidecars for local LLMs.

The public API exposes only the parts that have proven useful:
- closed-form Procrustes / PCA maps between model hidden spaces
- extraction of donor/recipient keys
- calibration Bridge and sidecar SubjectDeltaBank build/serve
- entity matching via Aho–Corasick + optional context gating
- OpenAI-compatible sidecar serving
"""

from importlib import metadata as _metadata

from platos_key import bench
from platos_key.bank import (
    AssistResult,
    BankAdapter,
    ConceptBank,
    InspectResult,
)
from platos_key.bridge import Bridge, SteeringVector, SwapResult
from platos_key.datasets import (
    COUNTERFACT_SHA256,
    COUNTERFACT_URL,
    DEFAULT_COMPLETION_EXCLUDED_ANSWERS,
    DEFAULT_COMPLETION_EXCLUDED_SUBJECTS,
    DEFAULT_COMPLETION_PREFIX,
    Fact,
    answer_in_subject,
    build_few_shot_prompt,
    download_counterfact,
    ensure_facts,
    fact_matches,
    filter_answer_in_subject,
    is_answer_settled,
    is_mcq_collapse,
    load_counterfact,
    load_facts_jsonl,
    load_popqa,
    matches_answer,
    same_relation_candidates,
    sample_swap_partners,
    save_facts_jsonl,
    split_by_answer,
    split_by_subject,
)
from platos_key.distill import (
    DistillConfig,
    SubjectCatalog,
    default_recipient_layer,
    distill_subject_bank,
    fit_full_rank_anchors,
    fit_subject_space_map,
    load_aliases_file,
    load_subject_catalog,
    load_subject_list,
    parse_donor_spec,
    proportional_layer,
    retrieval_top1,
)
from platos_key.eval_bank import (
    EvalBankConfig,
    evaluate_subject_bank,
    finalize_bio_judge_artifact,
)
from platos_key.hf_jobs import (
    DEFAULT_HF_CUDA_IMAGE,
    DEFAULT_HF_PACKAGE_SPEC,
    FlavorSelection,
    HFPipelinePlan,
    PipelineProgress,
    StagePlan,
    format_duration,
    format_hf_plan_table,
    format_pipeline_error,
    plan_hf_pipeline,
    publish_artifacts_to_space,
    run_hf_pipeline,
    select_optimal_hf_flavor,
)
from platos_key.hub import (
    detect_artifact_type,
    from_hub,
    list_hub_artifacts,
    load_artifact,
    push_to_hub,
)
from platos_key.maps import random_semi_orthogonal
from platos_key.maps import (
    AffineMap,
    DeviationNormRidgeMap,
    GeneralizedProcrustesHub,
    KeyMap,
    LocalProcrustesMap,
    OrthogonalDampedMap,
    PCACompressedMap,
    ProcrustesMap,
    ScaleMode,
    SufficientStats,
    compute_read_aware_scales,
    dampen_orthogonal_residual,
    fit_bures_wasserstein_map,
    fit_deviation_norm_ridge,
    fit_read_aware_procrustes,
    fit_ridge_map,
    fit_soft_whitened_procrustes,
    fit_whitened_rotation_map,
    random_rotation_control,
)
from platos_key.matcher import (
    DEFAULT_COMMON_STOPWORDS,
    TIERED_COMMON_WORDS,
    ContextGateDecision,
    ContextGatedMatcher,
    SubjectMatch,
    SubjectMatcher,
    is_abstention,
    is_qualified_symbol,
)
from platos_key.model import (
    ExtractedKeys,
    HFModelAdapter,
    extract_keys_for_facts,
    needs_neutral_prefix,
    resolve_neutral_prefix,
)
from platos_key.pipeline import (
    PipelineConfig,
    StateArchive,
    build_hf_job_commands,
    catalog_fingerprint,
    run_pipeline,
    stage_pipeline_inputs,
)
from platos_key.runtime import ArtifactStore, ResourceEstimate, RuntimeMode
from platos_key.server import SidecarConfig, SidecarService, create_sidecar_server
from platos_key.subject_bank import (
    InHookUncertaintyGate,
    SubjectDeltaBank,
    extract_subject_states,
)
from platos_key.utils import (
    CoordinateOutlierReport,
    audit_coordinate_outliers,
    clamp_coordinate_outliers,
    filter_norm_outliers,
    filter_position_mask,
)

__version__ = _metadata.version("platos-key-for-humans")

__all__ = ['AffineMap', 'ArtifactStore', 'AssistResult', 'BankAdapter', 'Bridge', 'COUNTERFACT_SHA256', 'COUNTERFACT_URL', 'ConceptBank', 'ContextGateDecision', 'ContextGatedMatcher', 'CoordinateOutlierReport', 'DEFAULT_COMMON_STOPWORDS', 'DEFAULT_COMPLETION_EXCLUDED_ANSWERS', 'DEFAULT_COMPLETION_EXCLUDED_SUBJECTS', 'DEFAULT_COMPLETION_PREFIX', 'DEFAULT_HF_CUDA_IMAGE', 'DEFAULT_HF_PACKAGE_SPEC', 'DeviationNormRidgeMap', 'DistillConfig', 'EvalBankConfig', 'ExtractedKeys', 'Fact', 'FlavorSelection', 'GeneralizedProcrustesHub', 'HFModelAdapter', 'HFPipelinePlan', 'InHookUncertaintyGate', 'InspectResult', 'KeyMap', 'LocalProcrustesMap', 'OrthogonalDampedMap', 'PCACompressedMap', 'PipelineConfig', 'PipelineProgress', 'ProcrustesMap', 'ResourceEstimate', 'RuntimeMode', 'ScaleMode', 'SidecarConfig', 'SidecarService', 'StagePlan', 'StateArchive', 'SteeringVector', 'SubjectCatalog', 'SubjectDeltaBank', 'SubjectMatch', 'SubjectMatcher', 'SufficientStats', 'SwapResult', 'TIERED_COMMON_WORDS', '__version__', 'answer_in_subject', 'audit_coordinate_outliers', 'bench', 'build_few_shot_prompt', 'build_hf_job_commands', 'catalog_fingerprint', 'clamp_coordinate_outliers', 'compute_read_aware_scales', 'create_sidecar_server', 'dampen_orthogonal_residual', 'default_recipient_layer', 'detect_artifact_type', 'distill_subject_bank', 'download_counterfact', 'ensure_facts', 'evaluate_subject_bank', 'extract_keys_for_facts', 'extract_subject_states', 'fact_matches', 'filter_answer_in_subject', 'filter_norm_outliers', 'filter_position_mask', 'finalize_bio_judge_artifact', 'fit_bures_wasserstein_map', 'fit_deviation_norm_ridge', 'fit_full_rank_anchors', 'fit_read_aware_procrustes', 'fit_ridge_map', 'fit_soft_whitened_procrustes', 'fit_subject_space_map', 'fit_whitened_rotation_map', 'format_duration', 'format_hf_plan_table', 'format_pipeline_error', 'from_hub', 'is_abstention', 'is_answer_settled', 'is_mcq_collapse', 'is_qualified_symbol', 'list_hub_artifacts', 'load_aliases_file', 'load_artifact', 'load_counterfact', 'load_facts_jsonl', 'load_popqa', 'load_subject_catalog', 'load_subject_list', 'matches_answer', 'needs_neutral_prefix', 'parse_donor_spec', 'plan_hf_pipeline', 'proportional_layer', 'publish_artifacts_to_space', 'push_to_hub', 'random_rotation_control', 'random_semi_orthogonal', 'resolve_neutral_prefix', 'retrieval_top1', 'run_hf_pipeline', 'run_pipeline', 'same_relation_candidates', 'sample_swap_partners', 'save_facts_jsonl', 'select_optimal_hf_flavor', 'split_by_answer', 'split_by_subject', 'stage_pipeline_inputs']
