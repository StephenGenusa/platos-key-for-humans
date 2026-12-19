"""Unit tests for Hugging Face Hub artifact auto-detection, push/pull, and CLI hub subcommands."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import huggingface_hub

from platos_key import (
    BankAdapter,
    Bridge,
    ConceptBank,
    GeneralizedProcrustesHub,
    InHookUncertaintyGate,
    LocalProcrustesMap,
    ProcrustesMap,
    detect_artifact_type,
    from_hub,
    list_hub_artifacts,
    load_artifact,
    push_to_hub,
    random_semi_orthogonal,
)
from platos_key.cli import build_parser


def test_detect_and_load_all_six_artifact_types(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    n, r, d_a, d_b = 80, 10, 20, 16
    L = rng.standard_normal((n, r))
    Za = L @ random_semi_orthogonal(d_a, r, rng=rng).T
    Zb = L @ random_semi_orthogonal(d_b, r, rng=rng).T
    subjs = [f"S_{i}" for i in range(n)]

    mp = ProcrustesMap.fit(Za, Zb, metadata={"layer_a": 8, "layer_b": 7})
    p_mp = mp.save(tmp_path / "map.npz")
    assert detect_artifact_type(p_mp) == "ProcrustesMap"
    assert isinstance(load_artifact(p_mp), ProcrustesMap)

    br = Bridge("org/a", "org/b", 8, 7, mp)
    p_br = br.save(tmp_path / "bridge.npz")
    assert detect_artifact_type(p_br) == "Bridge"
    assert isinstance(load_artifact(p_br), Bridge)

    bank = ConceptBank.from_model_keys(Za, subjs, dim=r)
    p_bk = bank.save(tmp_path / "bank.npz")
    assert detect_artifact_type(p_bk) == "ConceptBank"
    assert isinstance(load_artifact(p_bk), ConceptBank)

    adapter = bank.calibrate(Zb, subjs, model_id="org/b", layer=7)
    p_ad = adapter.save(tmp_path / "adapter.npz")
    assert detect_artifact_type(p_ad) == "BankAdapter"
    assert isinstance(load_artifact(p_ad), BankAdapter)

    hub = GeneralizedProcrustesHub.fit({"a": Za, "b": Zb}, dim=r)
    p_hb = hub.save(tmp_path / "hub.npz")
    assert detect_artifact_type(p_hb) == "GeneralizedProcrustesHub"
    assert isinstance(load_artifact(p_hb), GeneralizedProcrustesHub)

    lmp = LocalProcrustesMap.fit(Za, Zb, n_clusters=2, min_cluster_size=20, seed=0)
    p_lm = lmp.save(tmp_path / "local.npz")
    assert detect_artifact_type(p_lm) == "LocalProcrustesMap"
    assert isinstance(load_artifact(p_lm), LocalProcrustesMap)

    gate = InHookUncertaintyGate.fit(
        rng.standard_normal((24, 16)),
        rng.standard_normal((24, 16)),
        rng.uniform(0.0, 1.0, size=24),
        layer=12,
    )
    p_gt = gate.save(tmp_path / "gate.npz")
    assert detect_artifact_type(p_gt) == "InHookUncertaintyGate"
    loaded_gt = load_artifact(p_gt)
    assert isinstance(loaded_gt, InHookUncertaintyGate)
    assert loaded_gt.layer == 12 and loaded_gt.hidden_size == 16


def test_push_and_from_hub_mocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(3)
    mp = ProcrustesMap.fit(rng.standard_normal((30, 12)), rng.standard_normal((30, 16)))
    br = Bridge("org/donor", "org/recip", 8, 7, mp)

    stored: dict[tuple[str, str], Path] = {}

    class _FakeHfApi:
        def __init__(self, token: str | None = None) -> None:
            self.token = token

        def create_repo(self, repo_id: str, repo_type: str = "dataset", private: bool = False, exist_ok: bool = True) -> None:
            return None

        def upload_file(
            self,
            *,
            path_or_fileobj: str,
            path_in_repo: str,
            repo_id: str,
            repo_type: str = "dataset",
            commit_message: str = "",
        ) -> Any:
            dst = tmp_path / "remote" / path_in_repo
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(Path(path_or_fileobj).read_bytes())
            stored[(repo_id, path_in_repo)] = dst

            class _Info:
                commit_url = f"https://huggingface.co/datasets/{repo_id}/blob/main/{path_in_repo}"

            return _Info()

        def list_repo_files(self, repo_id: str, repo_type: str = "dataset", revision: str | None = None) -> list[str]:
            return ["README.md"] + [fn for (r, fn) in stored if r == repo_id]

    def _fake_download(repo_id: str, filename: str, **kwargs: Any) -> str:
        return str(stored[(repo_id, filename)])

    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeHfApi)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_download)

    url = push_to_hub(br, "user/maps", "bridges/a_to_b.npz")
    assert "user/maps" in url

    files = list_hub_artifacts("user/maps")
    assert files == ["bridges/a_to_b.npz"]

    loaded = from_hub("user/maps", "bridges/a_to_b.npz")
    assert isinstance(loaded, Bridge)
    assert loaded.donor_model_id == "org/donor"
    assert loaded.layer_a == 8 and loaded.layer_b == 7


def test_cli_hub_parser() -> None:
    parser = build_parser()
    a1 = parser.parse_args(["hub", "list", "--repo", "StephenGenusa/platos-key-maps"])
    assert a1.cmd == "hub" and a1.hub_cmd == "list"

    a2 = parser.parse_args(["hub", "pull", "--file", "bridges/a_to_b.npz", "--out", "local.npz"])
    assert a2.hub_cmd == "pull" and a2.out == "local.npz"

    a3 = parser.parse_args(["hub", "push", "--file", "local.npz", "--repo", "u/r", "--path-in-repo", "bridges/a.npz"])
    assert a3.hub_cmd == "push" and a3.path_in_repo == "bridges/a.npz"

    a4 = parser.parse_args([
        "serve",
        "--bank-hub-file",
        "subject_banks/test.npz",
        "--inhook-gate-hub-file",
        "gates/qwen25_3b_it_L12_inhook_gate.npz",
        "--tiered-case",
    ])
    assert a4.cmd == "serve"
    assert a4.inhook_gate_hub_file == "gates/qwen25_3b_it_L12_inhook_gate.npz"
    assert a4.tiered_case is True
