"""TDD tests for out-of-sample calibration q95 norm cap in platos_key.pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from platos_key.pipeline import (
    PipelineConfig,
    StateArchive,
    _select_oos_calibration_indices,
    run_donor_stage,
    run_merge_stage,
)
from platos_key.runtime import LocalStore, cal_deltas_filename, donor_state_filename, recipient_state_filename
from platos_key.subject_bank import SubjectDeltaBank


def test_select_oos_calibration_indices_deterministic_and_disjoint_from_jepa() -> None:
    cal_subjects = [f"Cal {i}" for i in range(200)]
    jepa_subjs = {f"Cal {i}" for i in range(0, 40)}

    fit_a, oos_a = _select_oos_calibration_indices(cal_subjects, excluded_subjects=jepa_subjs, seed=42)
    fit_b, oos_b = _select_oos_calibration_indices(cal_subjects, excluded_subjects=jepa_subjs, seed=42)

    assert np.array_equal(fit_a, fit_b)
    assert np.array_equal(oos_a, oos_b)
    assert len(oos_a) >= 4
    assert len(set(fit_a.tolist()) & set(oos_a.tolist())) == 0
    assert len(set(fit_a.tolist()) | set(oos_a.tolist())) == len(cal_subjects)
    # No JEPA training subject may leak into the OOS norm-cap slice
    oos_names = {cal_subjects[int(i)] for i in oos_a}
    assert len(oos_names & jepa_subjs) == 0


def test_high_dim_donor_stage_uses_heldout_oos_q95_preventing_overclipping(tmp_path: Path) -> None:
    """In the N_cal / d_in ~ 1.5 frontier regime, held-out OOS q95 clips ~5% of OOS targets instead of 40%+."""
    rng = np.random.default_rng(7)
    n_cal = 180
    n_tgt = 300
    d_in = 120
    d_out = 64

    cal_subjects = [f"Cal Entity {i}" for i in range(n_cal)]
    tgt_subjects = [f"Target Entity {i}" for i in range(n_tgt)]
    cat_file = tmp_path / "catalog.txt"
    cat_file.write_text("\n".join(tgt_subjects) + "\n", encoding="utf-8")
    cal_file = tmp_path / "cal.txt"
    cal_file.write_text("\n".join(cal_subjects) + "\n", encoding="utf-8")

    # Shared latent + realistic residual noise (so Procrustes overfits in-sample when N/d ~ 1.5)
    latent_cal = rng.standard_normal((n_cal, d_out)).astype(np.float32)
    latent_tgt = rng.standard_normal((n_tgt, d_out)).astype(np.float32)
    recip_cal = latent_cal + 0.35 * rng.standard_normal((n_cal, d_out)).astype(np.float32)
    recip_tgt = latent_tgt + 0.35 * rng.standard_normal((n_tgt, d_out)).astype(np.float32)

    store = LocalStore(tmp_path / "work")
    cfg = PipelineConfig(
        recipient_model="org/Recip-4B",
        recipient_layer=12,
        donors=[("org/DonorA-70B", 24), ("org/DonorB-31B", 18)],
        catalog_path=cat_file,
        catalog_name="hdcat",
        calibration_path=cal_file,
        min_agreement=-1.0,
        clip_quantile=0.95,
        mode="local",
        local_files_only=True,
        seed=42,
    )
    from platos_key.distill import load_subject_catalog
    from platos_key.pipeline import catalog_fingerprint

    cat = load_subject_catalog(cat_file)
    cat_sha = catalog_fingerprint(cat.subjects)
    pfp = cfg.prompt_fingerprint()

    r_rel = recipient_state_filename(cfg.recipient_model, cfg.recipient_layer, cfg.catalog_name)
    r_tmp = tmp_path / "r.npz"
    StateArchive(
        kind="recipient",
        model_id=cfg.recipient_model,
        layer=cfg.recipient_layer,
        subjects=cat.subjects,
        states=recip_tgt,
        cal_subjects=cal_subjects,
        cal_states=recip_cal,
        catalog_sha256=cat_sha,
        metadata={"prompt_fingerprint": pfp, "catalog_name": cfg.catalog_name},
    ).save(r_tmp)
    store.put(r_tmp, r_rel)

    for idx, (d_model, d_layer) in enumerate(cfg.donors):
        q_proj, _ = np.linalg.qr(rng.standard_normal((d_in, d_out)))
        d_cal = (latent_cal @ q_proj.T + 0.35 * rng.standard_normal((n_cal, d_in))).astype(np.float32)
        d_tgt = (latent_tgt @ q_proj.T + 0.35 * rng.standard_normal((n_tgt, d_in))).astype(np.float32)
        d_rel = donor_state_filename(d_model, d_layer, cfg.catalog_name)
        d_tmp = tmp_path / f"d{idx}.npz"
        StateArchive(
            kind="donor",
            model_id=d_model,
            layer=d_layer,
            subjects=cat.subjects,
            states=d_tgt,
            cal_subjects=cal_subjects,
            cal_states=d_cal,
            catalog_sha256=cat_sha,
            metadata={"catalog_name": cfg.catalog_name, "donor_prompt_prefix": cfg.donor_prompt_prefix},
        ).save(d_tmp)
        store.put(d_tmp, d_rel)

    d_rep_0 = run_donor_stage(cfg, cfg.donors[0], store)
    d_rep_1 = run_donor_stage(cfg, cfg.donors[1], store)

    b0 = SubjectDeltaBank.load(store.get(d_rep_0["bank_rel_path"]))
    b1 = SubjectDeltaBank.load(store.get(d_rep_1["bank_rel_path"]))
    assert b0.metadata["cal_norm_q95_split"] == "heldout_oos"
    assert b1.metadata["cal_norm_q95_split"] == "heldout_oos"

    # Both CD_ sidecars must store the exact same held-out OOS slice (< n_cal)
    cd0_rel = cal_deltas_filename(cfg.donors[0][0], cfg.donors[0][1], cfg.recipient_model, cfg.recipient_layer, "procrustes")
    cd1_rel = cal_deltas_filename(cfg.donors[1][0], cfg.donors[1][1], cfg.recipient_model, cfg.recipient_layer, "procrustes")
    with np.load(store.get(cd0_rel), allow_pickle=False) as z0, np.load(store.get(cd1_rel), allow_pickle=False) as z1:
        assert z0["q_deltas"].shape == z1["q_deltas"].shape
        assert z0["q_deltas"].shape[0] < n_cal

    m_out: dict[str, Any] = run_merge_stage(cfg, store, method="procrustes")
    clip = m_out["norm_clipping"]
    assert clip["source"] == "merged_calibration_q95"
    clipped_frac = clip["clipped_count"] / n_tgt
    # With true held-out OOS q95, clipped_frac should stay near ~5% (well below 20%), NOT 40-60%!
    assert clipped_frac < 0.20, f"Over-clipped {clipped_frac*100:.1f}% of OOS target deltas (cap={clip['norm_cap']})"
