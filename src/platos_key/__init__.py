"""Plato's Key: cross-model representation alignment and donor-absent entity sidecars for local LLMs.

Public modules include:
- closed-form Procrustes, read-aware, soft-whitened, Bures-Wasserstein, Ridge, and orthogonal-damped maps
- multi-layer trajectory alignment, multi-donor pooling, and disjoint-entity hub validation
- donor-absent SubjectDeltaBank distillation, Aho-Corasick matching, and OpenAI-compatible sidecar serving
- sequential Woodbury null-space weight consolidation and Next-Token Diff KL transfer
- zero-label MeanShift/MultiDepth probe transfer, LOFO averaging, and Topic Orthogonalization
- unpaired FastICA + co-activation QAP alignment, Prefix-KV cassettes, pre-RoPE KV tools,
  cross-modal bridges, and gradient-free PK-Audit unlearning diagnostics
"""

from importlib import metadata as _metadata

from platos_key import bench
from platos_key.audit import (
    PKAuditResult,
    classify_unlearning_mechanism,
    run_pk_audit,
)
from platos_key.bank import (
    AssistResult,
    BankAdapter,
    ConceptBank,
    InspectResult,
)
from platos_key.bridge import Bridge, SteeringVector, SwapResult, TrajectoryBridge
from platos_key.consolidate import (
    ConsolidationReport,
    NextTokenDiffRecord,
    apply_next_token_diff_kl,
    consolidate_trajectory_woodbury,
    detect_post_mlp_layernorm,
    extract_next_token_diffs,
    solve_woodbury_nullspace_update,
)
from platos_key.cross_modal import (
    CentroidShiftMap,
    EarlySocketPlug,
    JacobianLensMap,
    fit_centroid_shift_map,
    pool_visual_mean,
    pullback_unembeddings,
    select_early_socket_layers,
)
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
from platos_key.kv_align import (
    TwoBlockPLSMap,
    apply_rope,
    dequantize_unit_sphere_3bit,
    format_words_before_kv_prompt,
    invert_rope,
    quantize_unit_sphere_3bit,
    scale_translated_kv,
    select_high_surprisal_words,
)
from platos_key.kv_cassette import (
    BridgedCassetteRouter,
    KVCassette,
    KVCassetteStore,
    RouteDecision,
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
    pool_mapped_states,
    random_rotation_control,
    validate_hub_disjoint,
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
from platos_key.probes import (
    MeanShiftProbe,
    MultiDepthProbe,
    binary_auroc,
    calibrate_negative_threshold,
    lofo_average_probes,
    orthogonalize_topic,
    random_direction_auroc_bar,
)
from platos_key.runtime import ArtifactStore, ResourceEstimate, RuntimeMode
from platos_key.server import SidecarConfig, SidecarService, create_sidecar_server
from platos_key.subject_bank import (
    InHookUncertaintyGate,
    SubjectDeltaBank,
    extract_subject_states,
)
from platos_key.trajectory import TrajectoryMap, select_layer_band
from platos_key.unpaired import (
    UnpairedAlignmentResult,
    fit_unpaired_procrustes,
    unpaired_confidence_score,
)
from platos_key.utils import (
    CoordinateOutlierReport,
    audit_coordinate_outliers,
    clamp_coordinate_outliers,
    filter_norm_outliers,
    filter_position_mask,
)

__version__ = _metadata.version("platos-key-for-humans")

__all__ = ['AffineMap', 'ArtifactStore', 'AssistResult', 'BankAdapter', 'Bridge', 'BridgedCassetteRouter', 'COUNTERFACT_SHA256', 'COUNTERFACT_URL', 'CentroidShiftMap', 'ConceptBank', 'ConsolidationReport', 'ContextGateDecision', 'ContextGatedMatcher', 'CoordinateOutlierReport', 'DEFAULT_COMMON_STOPWORDS', 'DEFAULT_COMPLETION_EXCLUDED_ANSWERS', 'DEFAULT_COMPLETION_EXCLUDED_SUBJECTS', 'DEFAULT_COMPLETION_PREFIX', 'DEFAULT_HF_CUDA_IMAGE', 'DEFAULT_HF_PACKAGE_SPEC', 'DeviationNormRidgeMap', 'DistillConfig', 'EarlySocketPlug', 'EvalBankConfig', 'ExtractedKeys', 'Fact', 'FlavorSelection', 'GeneralizedProcrustesHub', 'HFModelAdapter', 'HFPipelinePlan', 'InHookUncertaintyGate', 'InspectResult', 'JacobianLensMap', 'KVCassette', 'KVCassetteStore', 'KeyMap', 'LocalProcrustesMap', 'MeanShiftProbe', 'MultiDepthProbe', 'NextTokenDiffRecord', 'OrthogonalDampedMap', 'PCACompressedMap', 'PKAuditResult', 'PipelineConfig', 'PipelineProgress', 'ProcrustesMap', 'ResourceEstimate', 'RouteDecision', 'RuntimeMode', 'ScaleMode', 'SidecarConfig', 'SidecarService', 'StagePlan', 'StateArchive', 'SteeringVector', 'SubjectCatalog', 'SubjectDeltaBank', 'SubjectMatch', 'SubjectMatcher', 'SufficientStats', 'SwapResult', 'TIERED_COMMON_WORDS', 'TrajectoryBridge', 'TrajectoryMap', 'TwoBlockPLSMap', 'UnpairedAlignmentResult', '__version__', 'answer_in_subject', 'apply_next_token_diff_kl', 'apply_rope', 'audit_coordinate_outliers', 'bench', 'binary_auroc', 'build_few_shot_prompt', 'build_hf_job_commands', 'calibrate_negative_threshold', 'catalog_fingerprint', 'clamp_coordinate_outliers', 'classify_unlearning_mechanism', 'compute_read_aware_scales', 'consolidate_trajectory_woodbury', 'create_sidecar_server', 'dampen_orthogonal_residual', 'default_recipient_layer', 'dequantize_unit_sphere_3bit', 'detect_artifact_type', 'detect_post_mlp_layernorm', 'distill_subject_bank', 'download_counterfact', 'ensure_facts', 'evaluate_subject_bank', 'extract_keys_for_facts', 'extract_next_token_diffs', 'extract_subject_states', 'fact_matches', 'filter_answer_in_subject', 'filter_norm_outliers', 'filter_position_mask', 'finalize_bio_judge_artifact', 'fit_bures_wasserstein_map', 'fit_centroid_shift_map', 'fit_deviation_norm_ridge', 'fit_full_rank_anchors', 'fit_read_aware_procrustes', 'fit_ridge_map', 'fit_soft_whitened_procrustes', 'fit_subject_space_map', 'fit_unpaired_procrustes', 'fit_whitened_rotation_map', 'format_duration', 'format_hf_plan_table', 'format_pipeline_error', 'format_words_before_kv_prompt', 'from_hub', 'invert_rope', 'is_abstention', 'is_answer_settled', 'is_mcq_collapse', 'is_qualified_symbol', 'list_hub_artifacts', 'load_aliases_file', 'load_artifact', 'load_counterfact', 'load_facts_jsonl', 'load_popqa', 'load_subject_catalog', 'load_subject_list', 'lofo_average_probes', 'matches_answer', 'needs_neutral_prefix', 'orthogonalize_topic', 'parse_donor_spec', 'plan_hf_pipeline', 'pool_mapped_states', 'pool_visual_mean', 'proportional_layer', 'publish_artifacts_to_space', 'pullback_unembeddings', 'push_to_hub', 'quantize_unit_sphere_3bit', 'random_direction_auroc_bar', 'random_rotation_control', 'random_semi_orthogonal', 'resolve_neutral_prefix', 'retrieval_top1', 'run_hf_pipeline', 'run_pipeline', 'run_pk_audit', 'same_relation_candidates', 'sample_swap_partners', 'save_facts_jsonl', 'scale_translated_kv', 'select_early_socket_layers', 'select_high_surprisal_words', 'select_layer_band', 'select_optimal_hf_flavor', 'solve_woodbury_nullspace_update', 'split_by_answer', 'split_by_subject', 'stage_pipeline_inputs', 'unpaired_confidence_score', 'validate_hub_disjoint']
