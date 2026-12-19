"""Hugging Face Hub integration for sharing & loading pre-calibrated maps, Bridges, ConceptBanks, and GPA Hubs.

Example:
    import platos_key as pk

    # Load a pre-calibrated Bridge, ConceptBank, BankAdapter, or GPA Hub in one line:
    bridge = pk.from_hub("StephenGenusa/platos-key-maps", "bridges/llama3_8b-to-qwen25_1.5b.npz")
    bank   = pk.from_hub("StephenGenusa/platos-key-maps", "banks/counterfact_llama3_256d.npz")

    # Publish your own artifact:
    pk.push_to_hub(bridge, "your-user/your-maps", "bridges/my_bridge.npz")
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from platos_key.bank import BankAdapter, ConceptBank
from platos_key.bridge import Bridge, SteeringVector
from platos_key.maps import (
    AffineMap,
    GeneralizedProcrustesHub,
    LocalProcrustesMap,
    PCACompressedMap,
    ProcrustesMap,
    SufficientStats,
)
from platos_key.pipeline import StateArchive
from platos_key.subject_bank import InHookUncertaintyGate, SubjectDeltaBank

DEFAULT_HUB_REPO = "StephenGenusa/platos-key-maps"

HubArtifact = (
    Bridge
    | ConceptBank
    | BankAdapter
    | ProcrustesMap
    | AffineMap
    | PCACompressedMap
    | LocalProcrustesMap
    | GeneralizedProcrustesHub
    | SteeringVector
    | SufficientStats
    | SubjectDeltaBank
    | InHookUncertaintyGate
    | StateArchive
)


def detect_artifact_type(path: str | Path) -> str:
    """Inspect an ``.npz`` archive's keys and identify the Plato's Key artifact class."""
    with np.load(path, allow_pickle=False) as d:
        files = set(d.files)
        map_type = str(d["map_type"]) if "map_type" in files else None
    if "subject_bank_kind" in files:
        return "SubjectDeltaBank"
    if "archive_kind" in files and "meta_json" in files:
        return "StateArchive"
    if "gate_kind" in files:
        return "InHookUncertaintyGate"
    if "bridge_kind" in files:
        return "Bridge"
    if "steering_kind" in files:
        return "SteeringVector"
    if "stats_kind" in files:
        return "SufficientStats"
    if map_type == "pca_compressed" or {"basis_a", "basis_b", "core_rotation"}.issubset(files):
        return "PCACompressedMap"
    if map_type == "affine" or ({"weight", "bias"}.issubset(files) and "probe_kind" not in files):
        return "AffineMap"
    if {"vectors", "subjects", "dim"}.issubset(files):
        return "ConceptBank"
    if {"to_R", "from_R", "model_id", "layer"}.issubset(files):
        return "BankAdapter"
    if {"consensus", "model_names", "dim"}.issubset(files):
        return "GeneralizedProcrustesHub"
    if {"centroids", "n_clusters", "g_R"}.issubset(files):
        return "LocalProcrustesMap"
    if {"rotation", "scale", "mu_a", "mu_b"}.issubset(files):
        return "ProcrustesMap"
    raise ValueError(f"Unrecognized Plato's Key .npz archive at {path}; keys={sorted(files)}")


def load_artifact(path: str | Path) -> HubArtifact:
    """Load any Plato's Key ``.npz`` artifact by automatically detecting its type."""
    kind = detect_artifact_type(path)
    loaders: dict[str, Any] = {
        "Bridge": Bridge.load,
        "ConceptBank": ConceptBank.load,
        "BankAdapter": BankAdapter.load,
        "GeneralizedProcrustesHub": GeneralizedProcrustesHub.load,
        "LocalProcrustesMap": LocalProcrustesMap.load,
        "PCACompressedMap": PCACompressedMap.load,
        "AffineMap": AffineMap.load,
        "ProcrustesMap": ProcrustesMap.load,
        "SteeringVector": SteeringVector.load,
        "SufficientStats": SufficientStats.load,
        "SubjectDeltaBank": SubjectDeltaBank.load,
        "InHookUncertaintyGate": InHookUncertaintyGate.load,
    }
    if kind == "StateArchive":
        from platos_key.pipeline import load_state_archive

        return load_state_archive(path)
    return loaders[kind](path)


def from_hub(
    repo_id: str = DEFAULT_HUB_REPO,
    filename: str = "",
    *,
    repo_type: str = "dataset",
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    token: str | None = None,
) -> HubArtifact:
    """Download (with local caching) and load any Plato's Key ``.npz`` artifact from Hugging Face Hub."""
    if not filename:
        raise ValueError("filename is required (e.g. 'bridges/llama3_8b-to-qwen25_1.5b.npz').")
    from huggingface_hub import hf_hub_download

    local_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type=repo_type,
        revision=revision,
        cache_dir=str(cache_dir) if cache_dir is not None else None,
        local_files_only=local_files_only,
        token=token,
    )
    return load_artifact(local_path)


def push_to_hub(
    artifact: HubArtifact | str | Path,
    repo_id: str,
    path_in_repo: str,
    *,
    repo_type: str = "dataset",
    commit_message: str | None = None,
    private: bool = False,
    token: str | None = None,
) -> str:
    """Upload a Plato's Key artifact (or local ``.npz`` file) to a Hugging Face Hub repository."""
    from huggingface_hub import HfApi
    from platos_key.runtime import ensure_hf_repo

    api = HfApi(token=token)
    ensure_hf_repo(api, repo_id, repo_type=repo_type, private=private)
    msg = commit_message or f"Upload {path_in_repo}"

    if isinstance(artifact, (str, Path)):
        p = Path(artifact)
        if not p.exists():
            raise FileNotFoundError(f"Artifact file not found: {p}")
        info: Any = api.upload_file(
            path_or_fileobj=str(p),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type=repo_type,
            commit_message=msg,
        )
        return str(getattr(info, "commit_url", f"https://huggingface.co/{repo_type}s/{repo_id}/blob/main/{path_in_repo}"))

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir) / Path(path_in_repo).name
        saved_path = artifact.save(tmp_path)
        info = api.upload_file(
            path_or_fileobj=str(saved_path),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type=repo_type,
            commit_message=msg,
        )
        return str(getattr(info, "commit_url", f"https://huggingface.co/{repo_type}s/{repo_id}/blob/main/{path_in_repo}"))


def list_hub_artifacts(
    repo_id: str = DEFAULT_HUB_REPO,
    *,
    repo_type: str = "dataset",
    revision: str | None = None,
    token: str | None = None,
) -> list[str]:
    """List all ``.npz`` Plato's Key artifacts available in a Hugging Face Hub repo."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    files = api.list_repo_files(repo_id=repo_id, repo_type=repo_type, revision=revision)
    return sorted(f for f in files if f.endswith(".npz"))
