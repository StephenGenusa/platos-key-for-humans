"""Command-line interface for Plato's Key."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from platos_key.bank import BankAdapter, ConceptBank
from platos_key.bridge import Bridge
from platos_key.datasets import (
    DEFAULT_COMPLETION_PREFIX,
    download_counterfact,
    ensure_facts,
    load_counterfact,
    save_facts_jsonl,
    split_by_subject,
)
from platos_key.distill import (
    DistillConfig,
    distill_subject_bank,
    load_aliases_file,
    load_subject_catalog,
    parse_donor_spec,
)
from platos_key.hf_jobs import (
    DEFAULT_HF_CUDA_IMAGE,
    DEFAULT_HF_PACKAGE_SPEC,
    format_hf_plan_table,
    format_pipeline_error,
    plan_hf_pipeline,
    run_hf_pipeline,
)
from platos_key.hub import DEFAULT_HUB_REPO, from_hub, list_hub_artifacts, push_to_hub
from platos_key.eval_bank import (
    DEFAULT_BIO_JUDGE_MODEL,
    QA_SYS_PROMPT,
    EvalBankConfig,
    evaluate_subject_bank,
    finalize_bio_judge_artifact,
)
from platos_key.maps import ProcrustesMap
from platos_key.matcher import ContextGatedMatcher
from platos_key.model import ExtractedKeys, HFModelAdapter, extract_keys_for_facts
from platos_key.pipeline import (
    PipelineConfig,
    build_hf_job_commands,
    discover_matching_banks,
    preflight_pipeline,
    run_merge_stage,
    run_pipeline,
    stage_pipeline_inputs,
)
from platos_key.runtime import (
    RuntimeProfile,
    build_artifact_store,
    parse_artifact_filename,
    recipient_key,
)
from platos_key.server import SidecarConfig, SidecarService, create_sidecar_server
from platos_key.subject_bank import InHookUncertaintyGate, SubjectDeltaBank


def _load_facts(path: str, limit: int | None = None, *, download: bool = False):
    return ensure_facts(path, download=download, limit=limit)


def _cmd_extract(args: argparse.Namespace) -> None:
    facts = _load_facts(args.facts, limit=args.limit, download=args.download_facts)
    prompt_prefix = args.prompt_prefix if args.prompt_prefix is not None else (
        DEFAULT_COMPLETION_PREFIX if args.completion_prefix else ""
    )
    adapter = HFModelAdapter(
        args.model,
        device=args.device,
        local_files_only=args.local_only,
        load_in_4bit=args.load_in_4bit,
        load_in_8bit=args.load_in_8bit,
        chat_mode=args.chat,
        system_prompt=args.system_prompt,
        prompt_prefix=prompt_prefix,
    )
    try:
        layers = (
            [int(x) for x in args.layers.split(",")]
            if args.layers
            else adapter.candidate_layers(low_frac=args.low_frac, high_frac=args.high_frac)
        )
        extracted = extract_keys_for_facts(
            adapter,
            facts,
            name=args.name,
            layers=layers,
            out_dir=args.out_dir,
            batch_size=args.batch_size,
            position=args.position,
            match_mode=args.match_mode,
        )
    finally:
        adapter.unload()
    print(
        json.dumps(
            {
                "name": extracted.name,
                "model_id": extracted.model_id,
                "layers": extracted.layers,
                "facts": len(facts),
                "recalled": int(extracted.recalled.sum()),
                "recall_rate": round(float(extracted.recalled.mean()), 4),
                "out_dir": str(args.out_dir),
            },
            indent=2,
        )
    )


def _cmd_swap(args: argparse.Namespace) -> None:
    from platos_key.hub import load_artifact

    art = load_artifact(args.map_path)
    if isinstance(art, Bridge):
        mp = art.key_map
        layer_a = args.layer_a or art.layer_a
        layer_b = args.layer_b or art.layer_b
        art_meta = art.metadata
    else:
        mp = art
        art_meta = getattr(art, "metadata", {})
        layer_a = args.layer_a or int(art_meta["layer_a"])
        layer_b = args.layer_b or int(art_meta["layer_b"])

    chat_mode = bool(args.chat or art_meta.get("chat_mode", False))
    sys_prompt = args.system_prompt if args.system_prompt is not None else art_meta.get("system_prompt")
    prompt_prefix = args.prompt_prefix if args.prompt_prefix is not None else str(art_meta.get("prompt_prefix") or "")

    donor = HFModelAdapter(
        args.donor_model,
        device=args.device,
        local_files_only=args.local_only,
        chat_mode=chat_mode,
        system_prompt=sys_prompt,
        prompt_prefix=prompt_prefix,
    )
    try:
        d_res = donor.run(
            args.donor_prompt,
            args.donor_subject,
            max_new_tokens=args.max_new_tokens,
            extract_layers=[layer_a],
        )
        assert d_res.keys is not None
        donor_key = d_res.keys[layer_a]
    finally:
        donor.unload()

    recipient = HFModelAdapter(
        args.recipient_model,
        device=args.device,
        local_files_only=args.local_only,
        chat_mode=chat_mode,
        system_prompt=sys_prompt,
        prompt_prefix=prompt_prefix,
    )
    try:
        before = recipient.run(args.recipient_prompt, args.recipient_subject, max_new_tokens=args.max_new_tokens)
        after = recipient.run(
            args.recipient_prompt,
            args.recipient_subject,
            max_new_tokens=args.max_new_tokens,
            patch=(layer_b, mp.transform(donor_key)),
            patch_span=args.patch_span,
        )
    finally:
        recipient.unload()
    print(
        json.dumps(
            {
                "donor_prompt": args.donor_prompt,
                "donor_output": d_res.text.strip(),
                "recipient_prompt": args.recipient_prompt,
                "recipient_before": before.text.strip(),
                "recipient_after": after.text.strip(),
                "layer_a": layer_a,
                "layer_b": layer_b,
            },
            indent=2,
        )
    )


def _cmd_build_facts(args: argparse.Namespace) -> None:
    cf_path = Path(args.counterfact)
    if not cf_path.exists() and args.download_facts:
        download_counterfact(cf_path)
    facts = load_counterfact(cf_path, max_mode_share=args.max_mode_share)
    out = save_facts_jsonl(facts, args.out)
    n_eval = sum(1 for f in facts if f.is_eval)
    n_rels = len({f.relation for f in facts})
    n_eval_rels = len({f.relation for f in facts if f.is_eval})
    print(
        json.dumps(
            {
                "out": str(out),
                "total_facts": len(facts),
                "total_relations": n_rels,
                "eval_facts": n_eval,
                "eval_relations": n_eval_rels,
            },
            indent=2,
        )
    )


def _slice_keys(ek: ExtractedKeys, n: int) -> ExtractedKeys:
    """Slice ExtractedKeys to the first ``n`` rows when ``--limit`` is smaller than stored keys."""
    if len(ek.recalled) == n:
        return ek
    return ExtractedKeys(
        name=ek.name,
        model_id=ek.model_id,
        num_layers=ek.num_layers,
        hidden_size=ek.hidden_size,
        layers=ek.layers,
        keys={l: arr[:n] for l, arr in ek.keys.items()},
        recalled=ek.recalled[:n],
        metadata=ek.metadata,
    )


def _cmd_bank_build(args: argparse.Namespace) -> None:
    facts = _load_facts(args.facts, limit=args.limit, download=args.download_facts)
    ek = _slice_keys(ExtractedKeys.load(args.keys_dir, args.donor, layers=[args.layer]), len(facts))
    mask = ek.recalled if args.recalled_only else None
    bank = ConceptBank.from_model_keys(
        ek.keys[args.layer],
        [f.subject for f in facts],
        dim=args.dim,
        mask=mask,
        metadata={"donor": ek.model_id, "donor_name": args.donor, "layer": args.layer},
    )
    out = bank.save(args.out)
    print(
        json.dumps(
            {
                "out": str(out),
                "dim": bank.dim,
                "entities": len(bank),
                "size_kb": round(out.stat().st_size / 1024.0, 1),
            },
            indent=2,
        )
    )


def _cmd_bank_calibrate(args: argparse.Namespace) -> None:
    facts = _load_facts(args.facts, limit=args.limit, download=args.download_facts)
    bank = ConceptBank.load(args.bank)
    ek = _slice_keys(ExtractedKeys.load(args.keys_dir, args.model_name, layers=[args.layer]), len(facts))
    mask = ek.recalled.copy() if args.recalled_only else np.ones(len(facts), dtype=bool)
    if args.train_only:
        splits = split_by_subject(facts, seed=args.split_seed)
        mask &= np.array([s == "train" for s in splits], dtype=bool)
    adapter = bank.calibrate(
        ek.keys[args.layer],
        [f.subject for f in facts],
        model_id=ek.model_id,
        layer=args.layer,
        mask=mask,
    )
    out = adapter.save(args.out)
    print(
        json.dumps(
            {
                "out": str(out),
                "model_id": adapter.model_id,
                "layer": adapter.layer,
                "bank_dim": bank.dim,
                "to_bank_scale": round(adapter.to_bank.scale, 6),
                "from_bank_scale": round(adapter.from_bank.scale, 6),
            },
            indent=2,
        )
    )


def _cmd_bank_assist(args: argparse.Namespace) -> None:
    bank = ConceptBank.load(args.bank)
    adapter = BankAdapter.load(args.adapter)
    model_id = args.model or adapter.model_id
    recip = HFModelAdapter(model_id, device=args.device, local_files_only=args.local_only)
    try:
        res = bank.assist(
            recip,
            prompt=args.prompt,
            subject=args.subject,
            adapter=adapter,
            alpha=args.alpha,
            disagreement_threshold=args.threshold,
            max_new_tokens=args.max_new_tokens,
            top_k_nearest=args.top_k,
        )
    finally:
        recip.unload()
    print(json.dumps(asdict(res), indent=2))


def _cmd_subject_bank_info(args: argparse.Namespace) -> None:
    bank = SubjectDeltaBank.load(args.bank)
    p = Path(args.bank)
    estats = bank.entity_stats()
    payload: dict[str, Any] = {
        "path": str(p),
        "file_bytes": p.stat().st_size,
        "subjects": len(bank),
        "loaded_entities": estats["loaded_entities"],
        "nonzero_delta_entities": estats["nonzero_delta_entities"],
        "matcher_reachable_entities": estats["matcher_reachable_entities"],
        "matcher_surface_patterns": estats["matcher_surface_patterns"],
        "aliases_count": len(bank.aliases),
        "storage": bank.storage,
        "recipient_layer": bank.recipient_layer,
        "donor_layer": bank.donor_layer,
        "hidden_size": bank.hidden_size,
        "pca_rank": bank.pca_rank,
        "bytes_per_entry": bank.bytes_per_entry,
        "memory_bytes": bank.memory_bytes,
        "ram_mb": estats["ram_mb"],
        "alpha": bank.alpha,
        "confidence_threshold": bank.confidence_threshold,
        "donor_model": bank.donor_model,
        "recipient_model": bank.recipient_model,
        "metadata": bank.metadata,
    }
    if getattr(args, "estimate_firing", 0) and int(args.estimate_firing) > 0:
        model_id = args.model or bank.recipient_model
        if not model_id:
            raise ValueError("Pass --model or use a SubjectDeltaBank with recipient_model metadata.")
        recip = HFModelAdapter(
            model_id,
            device=args.device,
            local_files_only=args.local_only,
            chat_mode=bool(args.chat or bank.metadata.get("recipient_chat_mode", False)),
        )
        try:
            payload["firing_estimate"] = bank.estimate_firing(
                recip,
                sample_size=int(args.estimate_firing),
                batch_size=int(args.batch_size),
            )
        finally:
            recip.unload()
    print(json.dumps(payload, indent=2))


def _cmd_subject_bank_convert(args: argparse.Namespace) -> None:
    bank = SubjectDeltaBank.load(args.bank)
    converted = bank.quantize(args.storage)
    out = converted.save(args.out)
    print(
        json.dumps(
            {
                "out": str(out),
                "subjects": len(converted),
                "storage": converted.storage,
                "bytes_per_entry": converted.bytes_per_entry,
                "file_bytes": out.stat().st_size,
            },
            indent=2,
        )
    )


def _cmd_subject_bank_serve(args: argparse.Namespace) -> None:
    bank = SubjectDeltaBank.load(args.bank)
    model_id = args.model or bank.recipient_model
    if not model_id:
        raise ValueError("Pass --model or use a SubjectDeltaBank with recipient_model metadata.")
    chat_mode = bool(args.chat or bank.metadata.get("recipient_chat_mode", False))
    prompt_prefix = args.prompt_prefix if args.prompt_prefix is not None else (
        "" if chat_mode else (DEFAULT_COMPLETION_PREFIX if args.completion_prefix else "")
    )
    recip = HFModelAdapter(
        model_id,
        device=args.device,
        local_files_only=args.local_only,
        gguf_file=args.gguf_file,
        chat_mode=chat_mode,
        system_prompt=args.system_prompt,
        prompt_prefix=prompt_prefix,
    )
    gate = "none" if args.ungated else args.gate
    tau = None if args.ungated else (bank.confidence_threshold if args.threshold is None else args.threshold)
    try:
        res = bank.serve(
            recip,
            prompt=args.prompt,
            subject=args.subject,
            mention_policy=args.mention_policy,
            max_new_tokens=args.max_new_tokens,
            alpha=args.alpha,
            confidence_threshold=tau,
            gate=gate,
            alpha_schedule=args.alpha_schedule,
            alpha_gamma=args.alpha_gamma,
            prefix_mask=args.prefix_mask,
        )
    finally:
        recip.unload()
    print(json.dumps(asdict(res), indent=2))


def _cmd_serve(args: argparse.Namespace) -> None:
    if not args.bank and not args.bank_hub_file:
        raise SystemExit("Pass --bank <path.npz> or --bank-hub-file <repo_path.npz>.")
    bank_path: Path | None = None
    if args.bank:
        bank_path = Path(args.bank)
        bank = SubjectDeltaBank.load(bank_path)
    else:
        obj = from_hub(args.hub_repo, args.bank_hub_file)
        if not isinstance(obj, SubjectDeltaBank):
            raise SystemExit(
                f"Expected a SubjectDeltaBank from {args.hub_repo}/{args.bank_hub_file}, got {type(obj).__name__}."
            )
        bank = obj

    model_id = args.model or bank.recipient_model
    if not model_id:
        raise SystemExit("Pass --model or use a SubjectDeltaBank with recipient_model metadata.")

    recip = HFModelAdapter(
        model_id,
        device=args.device,
        local_files_only=args.local_only,
        load_in_4bit=args.load_in_4bit,
        load_in_8bit=args.load_in_8bit,
        gguf_file=args.gguf_file,
    )
    inhook_gate: InHookUncertaintyGate | None = None
    if args.inhook_gate and args.inhook_gate_hub_file:
        raise ValueError("Pass only one of --inhook-gate or --inhook-gate-hub-file.")
    if args.inhook_gate:
        inhook_gate = InHookUncertaintyGate.load(args.inhook_gate)
    elif args.inhook_gate_hub_file:
        art = from_hub(args.hub_repo, args.inhook_gate_hub_file, local_files_only=args.local_only)
        if not isinstance(art, InHookUncertaintyGate):
            raise TypeError(f"Hub file {args.inhook_gate_hub_file!r} is a {type(art).__name__}, not an InHookUncertaintyGate.")
        inhook_gate = art

    if args.ungated:
        gate = "none"
    elif args.gate is None:
        gate = "inhook_probe" if inhook_gate is not None else "first_token_prob"
    else:
        gate = args.gate
    tau = None if args.ungated else (bank.confidence_threshold if args.threshold is None else args.threshold)
    cfg = SidecarConfig(
        mention_policy=args.mention_policy,
        alpha=args.alpha,
        gate=gate,
        confidence_threshold=tau,
        alpha_schedule=args.alpha_schedule,
        alpha_gamma=args.alpha_gamma,
        patch_span=args.patch_span,
        default_max_tokens=args.max_tokens,
        prefix_mask=args.prefix_mask,
        auto_reload=args.watch,
        served_model_name=args.served_model_name,
        context_gate_mode=args.context_gate_mode,
        context_gate_threshold=args.context_gate_threshold,
        case_sensitive_matcher=bool(args.case_sensitive),
        tiered_case_matcher=bool(args.tiered_case),
    )
    matcher = bank.build_matcher(
        case_sensitive=bool(args.case_sensitive),
        tiered_case=bool(args.tiered_case),
    )
    ctx_gate = ContextGatedMatcher.load_gate(args.context_gate, matcher) if args.context_gate else None
    service = SidecarService(
        recip,
        bank,
        bank_path=bank_path,
        config=cfg,
        matcher=matcher,
        context_gate=ctx_gate,
        inhook_gate=inhook_gate,
    )
    firing_est = None
    if getattr(args, "estimate_firing", 0) and int(args.estimate_firing) > 0:
        firing_est = service.estimate_firing(sample_size=int(args.estimate_firing))
    server = create_sidecar_server(service, host=args.host, port=args.port)
    bound_host, bound_port = server.server_address[:2]
    estats = bank.entity_stats(matcher)
    banner: dict[str, Any] = {
        "status": "serving",
        "url": f"http://{bound_host}:{bound_port}",
        "model": service.model_name,
        "gguf_file": recip.gguf_file,
        "bank_subjects": len(bank),
        "loaded_entities": estats["loaded_entities"],
        "nonzero_delta_entities": estats["nonzero_delta_entities"],
        "matcher_reachable_entities": estats["matcher_reachable_entities"],
        "bank_aliases": len(bank.aliases),
        "bank_storage": bank.storage,
        "ram_mb": estats["ram_mb"],
        "recipient_layer": bank.recipient_layer,
        "auto_reload": args.watch,
        "endpoints": [
            "GET  /health",
            "GET  /v1/models",
            "GET  /v1/sidecar/stats",
            "POST /v1/sidecar/reload",
            "POST /v1/chat/completions",
            "POST /v1/completions",
        ],
    }
    if firing_est is not None:
        banner["firing_estimate"] = firing_est
    print(json.dumps(banner, indent=2), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        recip.unload()


def _cmd_distill(args: argparse.Namespace) -> None:
    if not args.calibration_subjects and not args.subjects:
        raise ValueError("Provide --subjects <file> and/or --calibration-subjects <file>.")

    parsed_donors = [parse_donor_spec(d) for d in args.donor]
    donor_models = [m for m, _ in parsed_donors]
    donor_layers: dict[str, int] = {}
    for m, dl in parsed_donors:
        if dl is not None:
            donor_layers[m] = dl
    if args.donor_layer is not None:
        for m in donor_models:
            donor_layers.setdefault(m, int(args.donor_layer))

    prebuilt_maps: dict[str, str] | None = None
    if args.bridge:
        prebuilt_maps = {}
        if len(args.bridge) == len(donor_models) and all("=" not in b for b in args.bridge):
            for m, bp in zip(donor_models, args.bridge, strict=True):
                prebuilt_maps[m] = bp
        else:
            for item in args.bridge:
                if "=" in item:
                    m, bp = item.split("=", 1)
                    prebuilt_maps[m.strip()] = bp.strip()
                elif len(donor_models) == 1:
                    prebuilt_maps[donor_models[0]] = item.strip()
                else:
                    raise ValueError(
                        "Pass one --bridge per --donor in order, or use 'donor_model=/path/to/bridge.npz'."
                    )

    cal_cat = load_subject_catalog(args.calibration_subjects) if args.calibration_subjects else None
    tgt_cat = load_subject_catalog(args.subjects) if args.subjects else cal_cat
    assert tgt_cat is not None

    if args.aliases:
        tgt_cat = tgt_cat.merged_with(load_aliases_file(args.aliases))

    if cal_cat is None and not (prebuilt_maps and all(m in prebuilt_maps for m in donor_models)):
        cal_cat = tgt_cat

    weights = [float(x) for x in args.merge_weights.split(",")] if args.merge_weights else None
    cstd_val: bool | str = "auto"
    if args.channel_standardize == "on":
        cstd_val = True
    elif args.channel_standardize == "off":
        cstd_val = False
    jepa_specs = None
    cfg = DistillConfig(
        donor_models=donor_models,
        recipient_model=args.recipient,
        storage=args.storage,
        alpha=args.alpha,
        confidence_threshold=None if args.ungated else args.threshold,
        scale_mode=args.scale_mode,
        channel_standardize=cstd_val,  # type: ignore[arg-type]
        merge_mode=args.merge_mode,
        merge_weights=weights,
        min_agreement=args.min_agreement,
        recipient_layer=args.recipient_layer,
        donor_layers=donor_layers or None,
        donor_device_map=None if args.donor_device_map == "none" else args.donor_device_map,
        donor_load_in_4bit=args.donor_4bit,
        donor_load_in_8bit=args.donor_8bit,
        recipient_device=args.device,
        recipient_chat_mode=args.chat,
        recipient_system_prompt=args.system_prompt,
        pca_rank_cap=args.pca_rank_cap,
        batch_size=args.batch_size,
        seed=args.seed,
        local_files_only=args.local_only,
        aliases=tgt_cat.aliases or None,
        clip_quantile=args.clip_quantile,
        prebuilt_maps=prebuilt_maps,
    )
    bank, report = distill_subject_bank(
        cal_cat,
        tgt_cat,
        cfg,
        work_dir=args.work_dir,
    )
    saved = bank.save(args.out)
    report["out"] = str(saved)
    report["file_bytes"] = saved.stat().st_size
    if args.report_out:
        rp = Path(args.report_out)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))



def _cmd_hub_list(args: argparse.Namespace) -> None:
    files = list_hub_artifacts(args.repo, repo_type=args.repo_type)
    print(json.dumps({"repo": args.repo, "artifacts": files}, indent=2))


def _cmd_hub_pull(args: argparse.Namespace) -> None:
    obj = from_hub(args.repo, args.file, repo_type=args.repo_type)
    if args.out:
        saved = obj.save(args.out)
        print(json.dumps({"repo": args.repo, "file": args.file, "type": type(obj).__name__, "out": str(saved)}, indent=2))
    else:
        print(json.dumps({"repo": args.repo, "file": args.file, "type": type(obj).__name__}, indent=2))


def _cmd_hub_push(args: argparse.Namespace) -> None:
    url = push_to_hub(
        args.file,
        args.repo,
        args.path_in_repo,
        repo_type=args.repo_type,
        private=args.private,
        commit_message=args.message,
    )
    print(json.dumps({"repo": args.repo, "path_in_repo": args.path_in_repo, "url": url}, indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="platos-key", description="Plato's Key factual key transfer toolkit")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_bf = sub.add_parser("build-facts", help="Deduplicate CounterFact JSON into facts.jsonl")
    p_bf.add_argument("counterfact", help="Path to counterfact.json")
    p_bf.add_argument("out", help="Output path for facts.jsonl")
    p_bf.add_argument("--max-mode-share", type=float, default=0.15)
    p_bf.add_argument("--download-facts", action="store_true", help="Auto-download CounterFact JSON if missing")
    p_bf.set_defaults(func=_cmd_build_facts)

    p_ex = sub.add_parser("extract", help="Extract subject-token keys and recall flags for one LLM")
    p_ex.add_argument("--model", required=True, help="HF model ID or local path")
    p_ex.add_argument("--name", required=True, help="Short alias for output files")
    p_ex.add_argument("--facts", required=True, help="Path to counterfact.json or facts.jsonl")
    p_ex.add_argument("--download-facts", action="store_true", help="Auto-download CounterFact JSON if missing")
    p_ex.add_argument("--out-dir", required=True, help="Directory to store extracted keys")
    p_ex.add_argument("--layers", default=None, help="Comma-separated 1-indexed layers (default: 22-38% depth)")
    p_ex.add_argument("--low-frac", type=float, default=0.22)
    p_ex.add_argument("--high-frac", type=float, default=0.38)
    p_ex.add_argument("--limit", type=int, default=None)
    p_ex.add_argument("--batch-size", type=int, default=32)
    p_ex.add_argument("--device", default=None)
    p_ex.add_argument("--local-only", action="store_true")
    p_ex.add_argument("--load-in-4bit", action="store_true", help="Load model in NF4 4-bit (requires bitsandbytes)")
    p_ex.add_argument("--load-in-8bit", action="store_true", help="Load model in INT8 8-bit (requires bitsandbytes)")
    p_ex.add_argument("--chat", action="store_true", help="Format prompts with model's chat template (Instruct models)")
    p_ex.add_argument("--system-prompt", default=None, help="Optional system prompt when --chat is set")
    p_ex.add_argument("--prompt-prefix", default=None, help="Optional raw text prefix prepended to every prompt")
    p_ex.add_argument("--completion-prefix", action="store_true",
                      help="Prepend universal 3-shot factual completion prefix (prevents base-model MCQ collapse)")
    p_ex.add_argument("--position", choices=["subject", "last"], default="subject",
                      help="Token to extract: last subject token (entity key) or last prompt token (answer state)")
    p_ex.add_argument("--match-mode", choices=["prefix", "contains", "first_clause"], default=None,
                      help="How recall is scored (default: prefix, or contains with --chat)")
    p_ex.set_defaults(func=_cmd_extract)




    p_sw = sub.add_parser("swap", help="Swap one donor subject key into a recipient prompt")
    p_sw.add_argument("--donor-model", required=True)
    p_sw.add_argument("--recipient-model", required=True)
    p_sw.add_argument("--map-path", required=True)
    p_sw.add_argument("--donor-prompt", required=True)
    p_sw.add_argument("--donor-subject", required=True)
    p_sw.add_argument("--recipient-prompt", required=True)
    p_sw.add_argument("--recipient-subject", required=True)
    p_sw.add_argument("--layer-a", type=int, default=None)
    p_sw.add_argument("--layer-b", type=int, default=None)
    p_sw.add_argument("--max-new-tokens", type=int, default=8)
    p_sw.add_argument("--chat", action="store_true", help="Format prompts with model chat templates")
    p_sw.add_argument("--system-prompt", default=None, help="Optional system prompt when --chat is active")
    p_sw.add_argument("--prompt-prefix", default=None, help="Optional raw text prefix prepended to every prompt")
    p_sw.add_argument("--patch-span", choices=["last", "all"], default="last",
                      help="Patch last subject token ('last') or every subject token ('all')")
    p_sw.add_argument("--device", default=None)
    p_sw.add_argument("--local-only", action="store_true")
    p_sw.set_defaults(func=_cmd_swap)

    # --- bank (build / calibrate / assist) ---
    p_bank = sub.add_parser("bank", help="Build, calibrate, or assist with a portable ConceptBank")
    bank_sub = p_bank.add_subparsers(dest="bank_cmd", required=True)

    p_bb = bank_sub.add_parser("build", help="Build a compact fp16 ConceptBank from extracted donor keys")
    p_bb.add_argument("--keys-dir", required=True)
    p_bb.add_argument("--donor", required=True, help="Donor model alias in keys-dir")
    p_bb.add_argument("--layer", type=int, required=True)
    p_bb.add_argument("--facts", required=True)
    p_bb.add_argument("--download-facts", action="store_true", help="Auto-download CounterFact JSON if missing")
    p_bb.add_argument("--out", required=True, help="Output .npz path for ConceptBank")
    p_bb.add_argument("--dim", type=int, default=256)
    p_bb.add_argument("--recalled-only", action=argparse.BooleanOptionalAction, default=True)
    p_bb.add_argument("--all-facts", dest="recalled_only", action="store_false")
    p_bb.add_argument("--limit", type=int, default=None)
    p_bb.set_defaults(func=_cmd_bank_build)

    p_bc = bank_sub.add_parser("calibrate", help="Fit an O(1) BankAdapter connecting a model to a ConceptBank")
    p_bc.add_argument("--bank", required=True)
    p_bc.add_argument("--keys-dir", required=True)
    p_bc.add_argument("--model-name", required=True, help="Model alias in keys-dir")
    p_bc.add_argument("--layer", type=int, required=True)
    p_bc.add_argument("--facts", required=True)
    p_bc.add_argument("--download-facts", action="store_true", help="Auto-download CounterFact JSON if missing")
    p_bc.add_argument("--out", required=True, help="Output .npz path for BankAdapter")
    p_bc.add_argument("--recalled-only", action=argparse.BooleanOptionalAction, default=True)
    p_bc.add_argument("--all-facts", dest="recalled_only", action="store_false")
    p_bc.add_argument("--train-only", action=argparse.BooleanOptionalAction, default=True)
    p_bc.add_argument("--split-seed", type=int, default=0)
    p_bc.add_argument("--limit", type=int, default=None)
    p_bc.set_defaults(func=_cmd_bank_calibrate)

    p_ba = bank_sub.add_parser("assist", help="Assist a model prompt using a ConceptBank and BankAdapter")
    p_ba.add_argument("--bank", required=True)
    p_ba.add_argument("--adapter", required=True)
    p_ba.add_argument("--prompt", required=True)
    p_ba.add_argument("--subject", required=True)
    p_ba.add_argument("--model", default=None, help="Override HF model ID (defaults to adapter.model_id)")
    p_ba.add_argument("--alpha", type=float, default=0.85)
    p_ba.add_argument("--threshold", type=float, default=None, help="Only assist when disagreement >= threshold")
    p_ba.add_argument("--max-new-tokens", type=int, default=8)
    p_ba.add_argument("--top-k", type=int, default=5)
    p_ba.add_argument("--device", default=None)
    p_ba.add_argument("--local-only", action="store_true")
    p_ba.set_defaults(func=_cmd_bank_assist)

    # --- subject-bank (info / convert / serve) ---
    p_sb = sub.add_parser(
        "subject-bank",
        help="Inspect, quantize, or serve a donor-absent SubjectDeltaBank (R7/R8 int8_L8)",
    )
    sb_sub = p_sb.add_subparsers(dest="subject_bank_cmd", required=True)

    p_sbi = sb_sub.add_parser("info", help="Inspect SubjectDeltaBank size, layers, storage, entity counts, and optional firing rate")
    p_sbi.add_argument("--bank", required=True)
    p_sbi.add_argument("--estimate-firing", type=int, default=0, help="Probe N sampled entities on --model to estimate how many loaded entities will fire")
    p_sbi.add_argument("--model", default=None, help="Recipient model ID for --estimate-firing (defaults to bank.recipient_model)")
    p_sbi.add_argument("--chat", action="store_true", help="Probe in chat_mode=True when running --estimate-firing")
    p_sbi.add_argument("--batch-size", type=int, default=32)
    p_sbi.add_argument("--device", default=None)
    p_sbi.add_argument("--local-only", action="store_true")
    p_sbi.set_defaults(func=_cmd_subject_bank_info)

    p_sbc = sb_sub.add_parser("convert", help="Convert a SubjectDeltaBank between int8, int4, fp16, and fp32")
    p_sbc.add_argument("--bank", required=True)
    p_sbc.add_argument("--storage", choices=("int8", "int4", "fp16", "fp32"), default="int8")
    p_sbc.add_argument("--out", required=True)
    p_sbc.set_defaults(func=_cmd_subject_bank_convert)

    p_sbs = sb_sub.add_parser("serve", help="Serve a prompt with a donor-absent SubjectDeltaBank")
    p_sbs.add_argument("--bank", required=True)
    p_sbs.add_argument("--prompt", required=True)
    p_sbs.add_argument("--subject", default=None, help="Subject substring (omit to auto-detect with SubjectMatcher)")
    p_sbs.add_argument("--mention-policy", choices=("last", "first", "longest", "all"), default="last")
    p_sbs.add_argument("--model", default=None, help="Override HF recipient model ID or local .gguf path (defaults to bank.recipient_model)")
    p_sbs.add_argument("--gguf-file", default=None, help="Optional .gguf filename when --model is a HF repo or directory")
    p_sbs.add_argument("--alpha", type=float, default=None, help="Additive delta scale (defaults to bank.alpha)")
    p_sbs.add_argument("--gate", choices=("first_token_prob", "prefill_delta_ratio", "nll_or_refusal", "none"), default="first_token_prob")
    p_sbs.add_argument("--alpha-schedule", choices=("fixed", "power", "linear", "sigmoid"), default="fixed",
                       help="Continuous uncertainty schedule for first_token_prob gate (R12; e.g. 'power')")
    p_sbs.add_argument("--alpha-gamma", type=float, default=0.5, help="Exponent gamma for --alpha-schedule power")
    p_sbs.add_argument("--threshold", type=float, default=None, help="Gate threshold tau (defaults to bank.confidence_threshold)")
    p_sbs.add_argument("--ungated", action="store_true", help="Always inject when subject is in bank (ignore gate)")
    p_sbs.add_argument("--chat", action="store_true", help="Serve recipient in chat_mode=True")
    p_sbs.add_argument("--system-prompt", default=None, help="Optional system prompt when --chat is set")
    p_sbs.add_argument("--max-new-tokens", type=int, default=8)
    p_sbs.add_argument("--prefix-mask", action="store_true", help="Mask subject-prefix tokens without moving positions")
    p_sbs.add_argument("--completion-prefix", action=argparse.BooleanOptionalAction, default=True,
                       help="Prepend canonical 3-shot completion prefix in base mode (default: True)")
    p_sbs.add_argument("--prompt-prefix", default=None, help="Custom raw prefix overriding --completion-prefix")
    p_sbs.add_argument("--device", default=None)
    p_sbs.add_argument("--local-only", action="store_true")
    p_sbs.set_defaults(func=_cmd_subject_bank_serve)

    # --- serve (OpenAI-compatible local sidecar HTTP server) ---
    p_srv = sub.add_parser(
        "serve",
        help="Start an OpenAI-compatible local HTTP server wrapping a model + SubjectDeltaBank sidecar",
    )
    p_srv.add_argument("--bank", default=None, help="Local SubjectDeltaBank .npz path")
    p_srv.add_argument("--bank-hub-file", default=None, help="Or pull a SubjectDeltaBank from Hugging Face Hub")
    p_srv.add_argument("--hub-repo", default=DEFAULT_HUB_REPO, help="HF Hub repo for --bank-hub-file")
    p_srv.add_argument("--model", default=None, help="HF model ID, local dir, or direct .gguf file (defaults to bank.recipient_model)")
    p_srv.add_argument("--gguf-file", default=None, help="Optional .gguf filename when --model is a HF repo or directory")
    p_srv.add_argument("--served-model-name", default=None, help="Optional model ID advertised by /v1/models")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8080)
    p_srv.add_argument("--mention-policy", choices=("all", "last", "first", "longest"), default="all")
    p_srv.add_argument("--alpha", type=float, default=None, help="Additive delta scale (defaults to bank.alpha)")
    p_srv.add_argument("--gate", choices=("first_token_prob", "inhook_probe", "prefill_delta_ratio", "nll_or_refusal", "none"), default=None, help="Uncertainty gate (defaults to 'inhook_probe' when an in-hook gate is passed, else 'first_token_prob')")
    p_srv.add_argument("--inhook-gate", default=None, help="Optional local InHookUncertaintyGate .npz path for 1-pass confidence gating (R22b)")
    p_srv.add_argument("--inhook-gate-hub-file", default=None, help="Or pull a pre-fitted InHookUncertaintyGate from Hugging Face Hub")
    p_srv.add_argument("--patch-span", choices=("last", "all"), default="last", help="Inject delta on last subject token ('last') or all tokens of the subject span ('all', R22a)")
    p_srv.add_argument("--alpha-schedule", choices=("power", "fixed", "linear", "sigmoid"), default="power")
    p_srv.add_argument("--alpha-gamma", type=float, default=0.5)
    p_srv.add_argument("--threshold", type=float, default=None, help="Gate threshold tau (defaults to bank.confidence_threshold)")
    p_srv.add_argument("--ungated", action="store_true", help="Always inject on bank matches (ignore confidence gate)")
    p_srv.add_argument("--max-tokens", type=int, default=128, help="Default max_tokens when omitted by client")
    p_srv.add_argument("--prefix-mask", action="store_true", help="Mask subject-prefix tokens without moving positions")
    p_srv.add_argument("--watch", action="store_true", help="Auto hot-reload --bank whenever its file mtime changes")
    p_srv.add_argument("--context-gate", default=None, help="Optional ContextGatedMatcher .npz path for polysemy filtering (R18c)")
    p_srv.add_argument("--context-gate-mode", choices=("hybrid", "domain", "entity"), default="hybrid")
    p_srv.add_argument("--context-gate-threshold", type=float, default=None)
    p_srv.add_argument("--case-sensitive", action="store_true", help="Strict exact-case matching on all entries")
    p_srv.add_argument(
        "--tiered-case",
        action="store_true",
        help="Tiered case-sensitivity (R21c): case-insensitive on unambiguous multi-word proper names & lowercase specialist terms, exact-case on single-word / common-word titles",
    )
    p_srv.add_argument("--estimate-firing", type=int, default=0, help="Probe N sampled entities at startup to estimate how many loaded entities will fire on this model")
    p_srv.add_argument("--load-in-4bit", action="store_true", help="Load recipient in NF4 4-bit (requires bitsandbytes)")
    p_srv.add_argument("--load-in-8bit", action="store_true", help="Load recipient in INT8 8-bit (requires bitsandbytes)")
    p_srv.add_argument("--device", default=None)
    p_srv.add_argument("--local-only", action="store_true")
    p_srv.set_defaults(func=_cmd_serve)

    # --- distill (any-size single or multi-donor offline bank distillation) ---
    p_dist = sub.add_parser(
        "distill",
        help="Offline distill one or more donors of any size into a compact int8 SubjectDeltaBank",
    )
    p_dist.add_argument("--donor", action="append", required=True, help="Donor HF model ID (optional @layer suffix; repeatable for multi-donor ensemble)")
    p_dist.add_argument("--recipient", required=True, help="Recipient HF model ID")
    p_dist.add_argument("--subjects", default=None, help="Target domain entity catalog (.txt/.tsv/.csv/.jsonl/.json, with optional aliases)")
    p_dist.add_argument("--calibration-subjects", default=None, help="Calibration subjects (.txt/.tsv/.csv/.jsonl/.json); optional if --bridge is supplied or --subjects is large enough")
    p_dist.add_argument("--aliases", default=None, help="Optional standalone aliases file (.json/.csv/.tsv/.txt) merged onto --subjects")
    p_dist.add_argument("--bridge", action="append", default=None, help="Optional pre-calibrated Bridge/ProcrustesMap .npz (repeatable in --donor order or 'donor_id=path')")
    p_dist.add_argument("--clip-quantile", type=float, default=None, help="Optional R12 calibration delta norm clipping quantile (e.g. 0.95)")
    p_dist.add_argument("--jepa-refine", default=None, help="Optional JSONL/JSON file of {subject, student_prompt, teacher_prompt} (or {subject, fact, question}) notes for offline Cayley-Stiefel refinement")
    p_dist.add_argument("--jepa-objective", choices=("jepa", "teacher_kl", "contrastive_jepa"), default="jepa", help="Offline refinement objective (default: jepa, universal cross-family winner; use teacher_kl for peak lift on >=3B recipients)")
    p_dist.add_argument("--jepa-bridge", choices=("global", "tokendyn"), default="global", help="Stiefel bridge geometry for offline refinement (default: global ProcrustesMap)")
    p_dist.add_argument("--jepa-epochs", type=int, default=4, help="Offline refinement epochs (default: 4)")
    p_dist.add_argument("--jepa-lr", type=float, default=3e-4, help="Offline refinement learning rate (default: 3e-4)")
    p_dist.add_argument("--out", required=True, help="Output SubjectDeltaBank .npz path")
    p_dist.add_argument("--report-out", default=None, help="Optional JSON summary report path")
    p_dist.add_argument("--work-dir", default=None, help="Optional cache directory for resumable extraction")
    p_dist.add_argument("--storage", choices=("int8", "int4", "fp16", "fp32"), default="int8")
    p_dist.add_argument("--alpha", type=float, default=0.75)
    p_dist.add_argument("--threshold", type=float, default=0.50)
    p_dist.add_argument("--ungated", action="store_true")
    p_dist.add_argument("--scale-mode", choices=("projected_frobenius", "frobenius", "least_squares", "unit"), default="projected_frobenius")
    p_dist.add_argument(
        "--channel-standardize",
        choices=("auto", "on", "off"),
        default="auto",
        help="Diagonal-metric per-channel Procrustes standardization (auto-fixes Gemma-4 micro-channel LayerNorm outliers)",
    )
    p_dist.add_argument("--merge-mode", choices=("norm_matched", "mean", "agreement"), default="norm_matched")
    p_dist.add_argument("--merge-weights", default=None, help="Comma-separated donor weights for multi-donor merge")
    p_dist.add_argument(
        "--min-agreement",
        type=float,
        default=None,
        help="Optional natural cross-donor consensus pruning floor in [-1, 1] (R21a; e.g. 0.50 drops low-consensus noisy stubs)",
    )
    p_dist.add_argument("--recipient-layer", type=int, default=None)
    p_dist.add_argument("--donor-layer", type=int, default=None)
    p_dist.add_argument("--donor-device-map", default="auto", help="HF device_map for donor ('auto' or 'none')")
    p_dist.add_argument("--donor-4bit", action="store_true")
    p_dist.add_argument("--donor-8bit", action="store_true")
    p_dist.add_argument("--chat", action="store_true", help="Extract recipient states in chat_mode=True")
    p_dist.add_argument("--system-prompt", default=None)
    p_dist.add_argument("--pca-rank-cap", type=int, default=None, help="Optional PCACompressedMap rank cap")
    p_dist.add_argument("--batch-size", type=int, default=32)
    p_dist.add_argument("--seed", type=int, default=0)
    p_dist.add_argument("--device", default=None)
    p_dist.add_argument("--local-only", action="store_true")
    p_dist.set_defaults(func=_cmd_distill)

    # --- diff ---
    # --- steer ---
    # --- pipeline (run / merge / list / hf-cmd) ---
    p_pipe = sub.add_parser(
        "pipeline",
        help="Adaptive Local / Hugging Face staged distillation with canonical R_ / D_...-to-R_ / M_...-to-R_ .npz naming",
    )
    pipe_sub = p_pipe.add_subparsers(dest="pipeline_cmd", required=True)

    p_pr = pipe_sub.add_parser("run", help="Run all stages or a single stage (recipient / donor / merge / gate)")
    p_pr.add_argument("--recipient", required=True, help="Recipient HF model ID (optionally MODEL@LAYER)")
    p_pr.add_argument("--donor", action="append", default=[], help="Donor HF model ID (optionally MODEL@LAYER; repeatable)")
    p_pr.add_argument("--catalog", default=None, help="Target entity catalog (.txt/.tsv/.csv/.jsonl/.json); optional for --stage gate")
    p_pr.add_argument("--catalog-name", default=None, help="Short catalog label used in R_/D_ filenames")
    p_pr.add_argument("--calibration-subjects", default=None, help="Optional disjoint calibration catalog")
    p_pr.add_argument("--aliases", default=None, help="Optional standalone aliases file")
    p_pr.add_argument("--exclude-subjects", default=None, help="Optional head-entity exclusion list")
    p_pr.add_argument("--gate-prompts", default=None, help="Optional JSONL/JSON (prompt, subject) pairs for 1-pass gate stage")
    p_pr.add_argument("--gate-ridge-lambda", type=float, default=1000.0)
    p_pr.add_argument("--curate", action="store_true", help="Apply Stage-1 lexical long-tail catalog curation")
    p_pr.add_argument("--stage", choices=("all", "recipient", "donor", "merge", "gate"), default="all")
    p_pr.add_argument("--mode", choices=("auto", "local", "hf"), default="auto")
    p_pr.add_argument("--work-dir", default="runs/pipeline")
    p_pr.add_argument("--staging-repo", default=None, help="Private HF dataset repo for cross-job/cloud staging")
    p_pr.add_argument("--staging-repo-type", choices=("dataset", "space"), default="dataset")
    p_pr.add_argument("--public-staging", action="store_true", help="Create staging repo as public instead of private")
    p_pr.add_argument("--chat", action="store_true")
    p_pr.add_argument("--system-prompt", default=None)
    p_pr.add_argument("--recipient-prompt-prefix", default=None)
    p_pr.add_argument("--donor-prompt-prefix", default=None)
    p_pr.add_argument("--scale-mode", choices=("frobenius", "projected_frobenius", "least_squares", "unit"), default="projected_frobenius")
    p_pr.add_argument("--jepa-refine", default=None, help="Optional calibration notes JSONL for Cayley-Stiefel refinement")
    p_pr.add_argument("--jepa-objective", choices=("jepa", "teacher_kl"), default="teacher_kl")
    p_pr.add_argument("--jepa-epochs", type=int, default=4)
    p_pr.add_argument("--jepa-lr", type=float, default=3e-4)
    p_pr.add_argument("--jepa-alpha", type=float, default=None, help="Patch alpha for JEPA/Teacher-KL refinement (defaults to --alpha)")
    p_pr.add_argument("--single-storage", choices=("fp32", "fp16", "int8", "int4"), default="int8")
    p_pr.add_argument("--storage", choices=("fp32", "fp16", "int8", "int4"), default="int4")
    p_pr.add_argument("--merge-mode", choices=("mean", "norm_matched", "agreement"), default="norm_matched")
    p_pr.add_argument("--min-agreement", type=float, default=0.50)
    p_pr.add_argument("--max-recipient-confidence", type=float, default=None, help="Stage-3 recipient-gap pruning threshold")
    p_pr.add_argument("--clip-quantile", type=float, default=0.95)
    p_pr.add_argument("--alpha", type=float, default=0.80)
    p_pr.add_argument("--confidence-threshold", type=float, default=0.70)
    p_pr.add_argument("--chunk-size", type=int, default=None)
    p_pr.add_argument("--batch-size", type=int, default=None)
    p_pr.add_argument("--load-in-4bit", action="store_true")
    p_pr.add_argument("--local-only", action="store_true")
    p_pr.add_argument("--skip-preflight", action="store_true", help="Skip disk/VRAM pre-flight resource check")
    p_pr.add_argument("--seed", type=int, default=0)
    p_pr.set_defaults(func=_cmd_pipeline_run)

    p_pm = pipe_sub.add_parser("merge", help="Auto-match and merge D_*-to-R_<Recip>_L<L> banks on CPU")
    p_pm.add_argument("--recipient", required=True, help="Recipient MODEL@LAYER (e.g. Qwen/Qwen4-35B-A3B@12)")
    p_pm.add_argument("--bank", action="append", default=[], help="Optional explicit bank store path(s) to merge")
    p_pm.add_argument("--catalog", default=None, help="Optional catalog path for strict catalog_sha256 filtering")
    p_pm.add_argument("--catalog-name", default=None)
    p_pm.add_argument("--exclude-subjects", default=None, help="Optional head-entity exclusion list matching Stage 1-2")
    p_pm.add_argument("--curate", action="store_true", help="Apply Stage-1 curation before hashing --catalog")
    p_pm.add_argument("--work-dir", default="runs/pipeline")
    p_pm.add_argument("--staging-repo", default=None)
    p_pm.add_argument("--staging-repo-type", choices=("dataset", "space"), default="dataset")
    p_pm.add_argument("--public-staging", action="store_true")
    p_pm.add_argument("--merge-mode", choices=("mean", "norm_matched", "agreement"), default="norm_matched")
    p_pm.add_argument("--method", default=None, help="Filter/tag method (e.g. procrustes)")
    p_pm.add_argument("--chat", action="store_true", help="Filter banks matching chat-mode prompt fingerprint")
    p_pm.add_argument("--system-prompt", default=None, help="System prompt for prompt-fingerprint filtering")
    p_pm.add_argument("--recipient-prompt-prefix", default=None, help="Recipient prompt prefix for prompt-fingerprint filtering")
    p_pm.add_argument("--prompt-fingerprint", default=None, help="Explicit 16-hex prompt fingerprint filter")
    p_pm.add_argument("--min-agreement", type=float, default=0.50)
    p_pm.add_argument("--max-recipient-confidence", type=float, default=None)
    p_pm.add_argument("--clip-quantile", type=float, default=0.95)
    p_pm.add_argument("--storage", choices=("fp32", "fp16", "int8", "int4"), default="int4")
    p_pm.add_argument("--tag", default=None)
    p_pm.set_defaults(func=_cmd_pipeline_merge)

    p_pl = pipe_sub.add_parser("list", help="List and match R_ / D_ / B_ / D_...-to-R_ / M_...-to-R_ artifacts")
    p_pl.add_argument("--recipient", default=None, help="Optional MODEL@LAYER filter")
    p_pl.add_argument("--work-dir", default="runs/pipeline")
    p_pl.add_argument("--staging-repo", default=None)
    p_pl.add_argument("--staging-repo-type", choices=("dataset", "space"), default="dataset")
    p_pl.add_argument("--fast", action="store_true", help="Filename-only listing without downloading remote .npz files")
    p_pl.set_defaults(func=_cmd_pipeline_list)

    p_ph = pipe_sub.add_parser("hf-cmd", help="Print ready-to-run `hf jobs run` commands for cloud fan-out")
    p_ph.add_argument("--recipient", required=True)
    p_ph.add_argument("--donor", action="append", required=True)
    p_ph.add_argument("--catalog", required=True)
    p_ph.add_argument("--catalog-name", default=None)
    p_ph.add_argument("--calibration-subjects", default=None)
    p_ph.add_argument("--aliases", default=None)
    p_ph.add_argument("--exclude-subjects", default=None)
    p_ph.add_argument("--gate-prompts", default=None)
    p_ph.add_argument("--curate", action="store_true")
    p_ph.add_argument("--staging-repo", required=True)
    p_ph.add_argument("--staging-repo-type", choices=("dataset", "space"), default="dataset")
    p_ph.add_argument("--chat", action="store_true")
    p_ph.add_argument("--system-prompt", default=None)
    p_ph.add_argument("--jepa-refine", default=None)
    p_ph.add_argument("--jepa-objective", choices=("jepa", "teacher_kl"), default="teacher_kl")
    p_ph.add_argument("--jepa-epochs", type=int, default=4)
    p_ph.add_argument("--jepa-lr", type=float, default=3e-4)
    p_ph.add_argument("--jepa-alpha", type=float, default=None)
    p_ph.add_argument("--gate-ridge-lambda", type=float, default=1000.0)
    p_ph.add_argument("--scale-mode", choices=("frobenius", "projected_frobenius", "least_squares", "unit"), default="projected_frobenius")
    p_ph.add_argument("--alpha", type=float, default=0.80)
    p_ph.add_argument("--confidence-threshold", type=float, default=0.70)
    p_ph.add_argument("--min-agreement", type=float, default=0.50)
    p_ph.add_argument("--max-recipient-confidence", type=float, default=None)
    p_ph.add_argument("--load-in-4bit", action="store_true")
    p_ph.add_argument("--local-only", action="store_true")
    p_ph.add_argument("--storage", choices=("fp32", "fp16", "int8", "int4"), default="int4")
    p_ph.add_argument("--image", default=DEFAULT_HF_CUDA_IMAGE)
    p_ph.add_argument("--package-spec", default=DEFAULT_HF_PACKAGE_SPEC, help="Pip package or git+https URL to install inside HF Jobs")
    p_ph.add_argument("--upload-inputs", action="store_true", help="Stage catalog/cal/jepa inputs into --staging-repo now")
    p_ph.add_argument("--work-dir", default="runs/pipeline")
    p_ph.add_argument("--public-staging", action="store_true")
    p_ph.set_defaults(func=_cmd_pipeline_hf_cmd)

    p_psi = pipe_sub.add_parser("stage-inputs", help="Upload local catalog/calibration/JEPA files into HF staging repo")
    p_psi.add_argument("--catalog", required=True)
    p_psi.add_argument("--calibration-subjects", default=None)
    p_psi.add_argument("--aliases", default=None)
    p_psi.add_argument("--exclude-subjects", default=None)
    p_psi.add_argument("--gate-prompts", default=None)
    p_psi.add_argument("--jepa-refine", default=None)
    p_psi.add_argument("--staging-repo", required=True)
    p_psi.add_argument("--staging-repo-type", choices=("dataset", "space"), default="dataset")
    p_psi.add_argument("--work-dir", default="runs/pipeline")
    p_psi.add_argument("--public-staging", action="store_true")
    p_psi.set_defaults(func=_cmd_pipeline_stage_inputs)

    p_pp = pipe_sub.add_parser("preflight", help="Estimate GPU VRAM and peak disk requirements before running")
    p_pp.add_argument("--recipient", required=True)
    p_pp.add_argument("--donor", action="append", default=[])
    p_pp.add_argument("--catalog", default=None)
    p_pp.add_argument("--catalog-name", default=None)
    p_pp.add_argument("--n-subjects", type=int, default=None)
    p_pp.add_argument("--mode", choices=("auto", "local", "hf"), default="auto")
    p_pp.add_argument("--work-dir", default="runs/pipeline")
    p_pp.add_argument("--staging-repo", default=None)
    p_pp.add_argument("--staging-repo-type", choices=("dataset", "space"), default="dataset")
    p_pp.add_argument("--hf-hardware", action="store_true", help="Query live HF Jobs API for flavor VRAM/RAM/disk & USD cost estimates")
    p_pp.add_argument("--jepa-refine", default=None)
    p_pp.add_argument("--max-recipient-confidence", type=float, default=None)
    p_pp.add_argument("--load-in-4bit", action="store_true")
    p_pp.add_argument("--local-only", action="store_true")
    p_pp.set_defaults(func=_cmd_pipeline_preflight)

    p_hr = pipe_sub.add_parser(
        "hf-run",
        help="Plan, estimate USD cost, allocate HF Jobs hardware, run the full DAG, and optionally publish to an HF Space",
    )
    p_hr.add_argument("--recipient", required=True, help="Recipient HF model ID (optionally MODEL@LAYER)")
    p_hr.add_argument("--donor", action="append", default=[], help="Donor HF model ID (optionally MODEL@LAYER; repeatable; omit for recipient-only run)")
    p_hr.add_argument("--catalog", required=True, help="Target entity catalog (.txt/.tsv/.csv/.jsonl/.json)")
    p_hr.add_argument("--catalog-name", default=None)
    p_hr.add_argument("--calibration-subjects", default=None)
    p_hr.add_argument("--aliases", default=None)
    p_hr.add_argument("--exclude-subjects", default=None)
    p_hr.add_argument("--gate-prompts", default=None)
    p_hr.add_argument("--gate-ridge-lambda", type=float, default=1000.0)
    p_hr.add_argument("--curate", action="store_true")
    p_hr.add_argument("--staging-repo", required=True, help="HF staging repo for R_/D_/B_/banks/gates")
    p_hr.add_argument("--staging-repo-type", choices=("dataset", "space"), default="dataset")
    p_hr.add_argument("--public-staging", action="store_true")
    p_hr.add_argument("--publish-space", default=None, help="Optional HF Space repo ID to publish final M_...npz + G_...npz")
    p_hr.add_argument("--publish-space-dir", default="banks", help="Subdirectory inside --publish-space (default: banks)")
    p_hr.add_argument("--publish-space-private", action="store_true")
    p_hr.add_argument("--chat", action="store_true")
    p_hr.add_argument("--system-prompt", default=None)
    p_hr.add_argument("--jepa-refine", default=None)
    p_hr.add_argument("--jepa-objective", choices=("jepa", "teacher_kl"), default="teacher_kl")
    p_hr.add_argument("--jepa-epochs", type=int, default=4)
    p_hr.add_argument("--jepa-lr", type=float, default=3e-4)
    p_hr.add_argument("--jepa-alpha", type=float, default=None)
    p_hr.add_argument("--scale-mode", choices=("frobenius", "projected_frobenius", "least_squares", "unit"), default="projected_frobenius")
    p_hr.add_argument("--alpha", type=float, default=0.80)
    p_hr.add_argument("--confidence-threshold", type=float, default=0.70)
    p_hr.add_argument("--merge-mode", choices=("mean", "norm_matched", "agreement"), default="norm_matched")
    p_hr.add_argument("--min-agreement", type=float, default=0.50)
    p_hr.add_argument("--max-recipient-confidence", type=float, default=None)
    p_hr.add_argument("--clip-quantile", type=float, default=0.95)
    p_hr.add_argument("--single-storage", choices=("fp32", "fp16", "int8", "int4"), default="int8")
    p_hr.add_argument("--storage", choices=("fp32", "fp16", "int8", "int4"), default="int4")
    p_hr.add_argument("--load-in-4bit", action="store_true")
    p_hr.add_argument("--local-only", action="store_true")
    p_hr.add_argument("--image", default=DEFAULT_HF_CUDA_IMAGE)
    p_hr.add_argument("--package-spec", default=DEFAULT_HF_PACKAGE_SPEC, help="Pip package or git+https URL to install inside HF Jobs")
    p_hr.add_argument("--max-cost-usd", type=float, default=None, help="Abort before launching if expected cost exceeds this USD cap")
    p_hr.add_argument("--max-parallel-jobs", type=int, default=4, help="Maximum concurrent donor/gate HF Jobs")
    p_hr.add_argument("--merge-locally", action="store_true", help="Run final CPU merge locally ($0) instead of as an HF Job")
    p_hr.add_argument("--dry-run", action="store_true", help="Print live hardware/disk/cost plan and exit without launching jobs")
    p_hr.add_argument("--yes", action="store_true", help="Skip interactive confirmation before launching paid HF Jobs")
    p_hr.add_argument("--timeout", type=int, default=None, help="Optional per-job timeout in seconds")
    p_hr.add_argument("--poll-interval", type=float, default=10.0)
    p_hr.add_argument("--namespace", default=None, help="Optional HF Jobs namespace / org")
    p_hr.add_argument("--manifest", default=None, help="Optional path to save hf_jobs_manifest.json")
    p_hr.add_argument("--work-dir", default="runs/pipeline")
    p_hr.set_defaults(func=_cmd_pipeline_hf_run)

    # --- hub (list / pull / push) ---
    p_hub = sub.add_parser("hub", help="List, pull, or push pre-calibrated artifacts on Hugging Face Hub")
    hub_sub = p_hub.add_subparsers(dest="hub_cmd", required=True)

    p_hl = hub_sub.add_parser("list", help="List available .npz artifacts in a Hugging Face Hub repo")
    p_hl.add_argument("--repo", default=DEFAULT_HUB_REPO)
    p_hl.add_argument("--repo-type", default="dataset")
    p_hl.set_defaults(func=_cmd_hub_list)

    p_hp = hub_sub.add_parser("pull", help="Download a pre-calibrated artifact from Hugging Face Hub")
    p_hp.add_argument("--repo", default=DEFAULT_HUB_REPO)
    p_hp.add_argument("--file", required=True, help="Path in HF repo (e.g. bridges/llama3_8b-to-qwen25_1.5b.npz)")
    p_hp.add_argument("--out", default=None, help="Optional local path to save a copy")
    p_hp.add_argument("--repo-type", default="dataset")
    p_hp.set_defaults(func=_cmd_hub_pull)

    p_hu = hub_sub.add_parser("push", help="Upload a local .npz artifact to Hugging Face Hub")
    p_hu.add_argument("--file", required=True, help="Local .npz file path")
    p_hu.add_argument("--repo", required=True, help="Target HF repo ID (e.g. StephenGenusa/platos-key-maps)")
    p_hu.add_argument("--path-in-repo", required=True, help="Destination path inside the HF repo")
    p_hu.add_argument("--repo-type", default="dataset")
    p_hu.add_argument("--private", action="store_true")
    p_hu.add_argument("--message", default=None)
    p_hu.set_defaults(func=_cmd_hub_push)


    p_eb = sub.add_parser(
        "eval-bank",
        help="Model-agnostic 3-suite SubjectDeltaBank benchmark (natural PopQA + blinded rare bios + ARC/HS/WikiText safety)",
    )
    p_eb.add_argument("--bank", default=None, help="Local path or staging-repo path to SubjectDeltaBank .npz")
    p_eb.add_argument("--gate", default=None, help="Optional 1-pass InHookUncertaintyGate .npz path")
    p_eb.add_argument("--recipient", default=None, help="Recipient HF model ID (defaults to bank metadata)")
    p_eb.add_argument("--layer", type=int, default=None, help="Recipient layer override (defaults to bank metadata)")
    p_eb.add_argument("--popqa-tsv", default=None, help="Local PopQA TSV path (falls back to HF akariasai/PopQA)")
    p_eb.add_argument("--safety-inputs-json", default=None, help="Optional pre-built MC + WikiText safety inputs JSON")
    p_eb.add_argument("--staging-repo", default=None, help="HF staging repo ID for downloading --bank/--gate/--raw-in")
    p_eb.add_argument("--staging-repo-type", default="dataset", choices=["dataset", "model", "space"])
    p_eb.add_argument("--alphas", default="0.40,0.60,0.80", help="Comma-separated PopQA alpha sweep (matched shuffled run for each)")
    p_eb.add_argument("--bio-alpha", type=float, default=0.80, help="Steering alpha for Suite 2 ultra-rare biographies")
    p_eb.add_argument("--alpha-schedule", default="power", choices=["fixed", "linear", "power"])
    p_eb.add_argument("--alpha-gamma", type=float, default=0.5)
    p_eb.add_argument("--confidence-threshold", type=float, default=0.70)
    p_eb.add_argument("--bio-confidence-threshold", type=float, default=0.35)
    p_eb.add_argument("--max-bios", type=int, default=100)
    p_eb.add_argument("--max-popqa", type=int, default=None)
    p_eb.add_argument("--chat", action=argparse.BooleanOptionalAction, default=True)
    p_eb.add_argument("--system-prompt", default=QA_SYS_PROMPT)
    p_eb.add_argument("--assistant-prefix", default="", help="Optional assistant prefix (e.g. '</think>\\n' for thinking models)")
    p_eb.add_argument("--tiered-case", action=argparse.BooleanOptionalAction, default=True)
    p_eb.add_argument("--batch-size", type=int, default=32)
    p_eb.add_argument("--bio-batch-size", type=int, default=16)
    p_eb.add_argument("--judge-batch-size", type=int, default=16)
    p_eb.add_argument("--bio-judge-model", default=DEFAULT_BIO_JUDGE_MODEL)
    p_eb.add_argument("--skip-bio-judge", action="store_true", help="Save raw bio generations without running LLM judge")
    p_eb.add_argument("--judge-only", action="store_true", help="Run only the blinded bio judge on --raw-in")
    p_eb.add_argument("--raw-in", default=None, help="Raw artifact from --skip-bio-judge for --judge-only mode")
    p_eb.add_argument("--skip-safety", action="store_true")
    p_eb.add_argument("--local-only", action="store_true")
    p_eb.add_argument("--load-in-4bit", action="store_true")
    p_eb.add_argument("--device", default=None)
    p_eb.add_argument("--seed", type=int, default=42)
    p_eb.add_argument("--out", default="benchmarks/eval_bank.json")
    p_eb.set_defaults(func=_cmd_eval_bank)

    return p


def _cmd_pipeline_run(args: argparse.Namespace) -> None:
    recip_model, recip_layer = parse_donor_spec(args.recipient)
    donors = [parse_donor_spec(d) for d in (args.donor or [])]
    jepa_path = None
    store = build_artifact_store(
        work_dir=args.work_dir,
        staging_repo=args.staging_repo,
        staging_repo_type=args.staging_repo_type,
        private=not args.public_staging,
    )
    jepa_pairs = None
    cat_path = Path(args.catalog) if args.catalog else None
    if cat_path is None and args.stage != "gate":
        raise SystemExit("--catalog is required unless --stage gate is selected.")
    cat_name = args.catalog_name or (cat_path.stem if cat_path is not None else "catalog")
    cfg = PipelineConfig(
        recipient_model=recip_model,
        recipient_layer=recip_layer,
        donors=donors,
        catalog_path=cat_path,
        catalog_name=cat_name,
        calibration_path=Path(args.calibration_subjects) if args.calibration_subjects else None,
        aliases_path=Path(args.aliases) if args.aliases else None,
        exclude_subjects_path=Path(args.exclude_subjects) if args.exclude_subjects else None,
        gate_prompts_path=Path(args.gate_prompts) if args.gate_prompts else None,
        gate_ridge_lambda=args.gate_ridge_lambda,
        curate_catalog=bool(args.curate),
        mode=args.mode,
        staging_repo=args.staging_repo,
        staging_repo_type=args.staging_repo_type,
        chat_mode=bool(args.chat),
        system_prompt=args.system_prompt,
        recipient_prompt_prefix=args.recipient_prompt_prefix,
        donor_prompt_prefix=args.donor_prompt_prefix if args.donor_prompt_prefix is not None else DEFAULT_COMPLETION_PREFIX,
        scale_mode=args.scale_mode,
        single_donor_storage=args.single_storage,
        merged_storage=args.storage,
        merge_mode=args.merge_mode,
        min_agreement=args.min_agreement,
        max_recipient_confidence=args.max_recipient_confidence,
        clip_quantile=args.clip_quantile,
        alpha=args.alpha,
        confidence_threshold=args.confidence_threshold,
        chunk_size=args.chunk_size,
        batch_size=args.batch_size,
        local_files_only=bool(args.local_only),
        force_4bit=bool(args.load_in_4bit),
        skip_preflight=bool(args.skip_preflight),
        seed=args.seed,
    )
    prof = RuntimeProfile.detect(mode=cfg.mode, staging_repo=cfg.staging_repo, work_dir=args.work_dir)
    report = run_pipeline(cfg, store, stage=args.stage, profile=prof)
    print(json.dumps(report, indent=2))


def _cmd_pipeline_merge(args: argparse.Namespace) -> None:
    recip_model, recip_layer = parse_donor_spec(args.recipient)
    if recip_layer is None:
        raise SystemExit("Pass --recipient as MODEL@LAYER (e.g. Qwen/Qwen4-35B-A3B@12) for pipeline merge.")
    cat_path = Path(args.catalog) if args.catalog else None
    cat_name = args.catalog_name or (cat_path.stem if cat_path is not None else "catalog")
    cfg = PipelineConfig(
        recipient_model=recip_model,
        recipient_layer=recip_layer,
        catalog_path=cat_path,
        catalog_name=cat_name,
        exclude_subjects_path=Path(args.exclude_subjects) if args.exclude_subjects else None,
        curate_catalog=bool(args.curate),
        staging_repo=args.staging_repo,
        staging_repo_type=args.staging_repo_type,
        chat_mode=bool(args.chat),
        system_prompt=args.system_prompt,
        recipient_prompt_prefix=args.recipient_prompt_prefix,
        merged_storage=args.storage,
        merge_mode=args.merge_mode,
        min_agreement=args.min_agreement,
        max_recipient_confidence=args.max_recipient_confidence,
        clip_quantile=args.clip_quantile,
    )
    store = build_artifact_store(
        work_dir=args.work_dir,
        staging_repo=cfg.staging_repo,
        staging_repo_type=cfg.staging_repo_type,
        private=not args.public_staging,
    )
    pfp = args.prompt_fingerprint or (
        cfg.prompt_fingerprint()
        if (args.chat or args.system_prompt is not None or args.recipient_prompt_prefix is not None)
        else None
    )
    report = run_merge_stage(
        cfg,
        store,
        bank_paths=args.bank or None,
        method=args.method,
        tag=args.tag,
        prompt_fingerprint=pfp,
    )
    print(json.dumps(report, indent=2))


def _cmd_pipeline_list(args: argparse.Namespace) -> None:
    store = build_artifact_store(
        work_dir=args.work_dir,
        staging_repo=args.staging_repo,
        staging_repo_type=args.staging_repo_type,
    )
    if args.recipient:
        recip_model, recip_layer = parse_donor_spec(args.recipient)
        if recip_layer is None:
            raise SystemExit("Pass --recipient as MODEL@LAYER (e.g. Qwen/Qwen4-35B-A3B@12).")
        rkey = recipient_key(recip_model, recip_layer)
        matched_banks = discover_matching_banks(
            store, recip_model, recip_layer, verify_metadata=not bool(args.fast)
        )
        all_files = [f for f in store.list() if rkey in f]
        print(json.dumps({"recipient_key": rkey, "matching_single_donor_banks": matched_banks, "related_files": all_files}, indent=2))
    else:
        files = store.list()
        parsed = [{"path": f, "parsed": parse_artifact_filename(f)} for f in files]
        print(json.dumps({"files": parsed}, indent=2))


def _cmd_pipeline_stage_inputs(args: argparse.Namespace) -> None:
    cfg = PipelineConfig(
        recipient_model="placeholder/model",
        catalog_path=Path(args.catalog),
        calibration_path=Path(args.calibration_subjects) if args.calibration_subjects else None,
        aliases_path=Path(args.aliases) if args.aliases else None,
        exclude_subjects_path=Path(args.exclude_subjects) if args.exclude_subjects else None,
        gate_prompts_path=Path(args.gate_prompts) if args.gate_prompts else None,
        staging_repo=args.staging_repo,
        staging_repo_type=args.staging_repo_type,
    )
    store = build_artifact_store(
        work_dir=args.work_dir,
        staging_repo=args.staging_repo,
        staging_repo_type=args.staging_repo_type,
        private=not args.public_staging,
    )
    staged = stage_pipeline_inputs(cfg, store)
    print(json.dumps({"staged_files": staged, "staging_repo": args.staging_repo}, indent=2))


def _cmd_pipeline_preflight(args: argparse.Namespace) -> None:
    recip_model, recip_layer = parse_donor_spec(args.recipient)
    donors = [parse_donor_spec(d) for d in (args.donor or [])]
    cat_path = Path(args.catalog) if args.catalog else None
    cat_name = getattr(args, "catalog_name", None) or (cat_path.stem if cat_path is not None else "catalog")
    cfg = PipelineConfig(
        recipient_model=recip_model,
        recipient_layer=recip_layer,
        donors=donors,
        catalog_path=cat_path,
        catalog_name=cat_name,
        mode=args.mode,
        staging_repo=args.staging_repo,
        staging_repo_type=args.staging_repo_type,
        max_recipient_confidence=args.max_recipient_confidence,
        local_files_only=bool(args.local_only),
        force_4bit=bool(args.load_in_4bit),
    )
    prof = RuntimeProfile.detect(mode=cfg.mode, staging_repo=cfg.staging_repo, work_dir=args.work_dir)
    rep = preflight_pipeline(cfg, profile=prof, n_subjects=args.n_subjects)
    if args.hf_hardware:
        store = (
            build_artifact_store(
                work_dir=args.work_dir,
                staging_repo=cfg.staging_repo,
                staging_repo_type=cfg.staging_repo_type,
            )
            if cfg.staging_repo
            else None
        )
        hf_plan = plan_hf_pipeline(
            cfg,
            store=store,
            n_subjects_override=args.n_subjects,
            allow_hardware_fallback=bool(args.local_only),
        )
        sys.stderr.write(format_hf_plan_table(hf_plan) + "\n")
        sys.stderr.flush()
        rep["hf_hardware_plan"] = hf_plan.to_dict()
    print(json.dumps(rep, indent=2))


def _cmd_pipeline_hf_cmd(args: argparse.Namespace) -> None:
    recip_model, recip_layer = parse_donor_spec(args.recipient)
    donors = [parse_donor_spec(d) for d in (args.donor or [])]
    cat_path = Path(args.catalog) if args.catalog else None
    cat_name = args.catalog_name or (cat_path.stem if cat_path is not None else "catalog")
    cfg = PipelineConfig(
        recipient_model=recip_model,
        recipient_layer=recip_layer,
        donors=donors,
        catalog_path=cat_path,
        catalog_name=cat_name,
        calibration_path=Path(args.calibration_subjects) if args.calibration_subjects else None,
        aliases_path=Path(args.aliases) if args.aliases else None,
        exclude_subjects_path=Path(args.exclude_subjects) if args.exclude_subjects else None,
        gate_prompts_path=Path(args.gate_prompts) if args.gate_prompts else None,
        curate_catalog=bool(args.curate),
        staging_repo=args.staging_repo,
        staging_repo_type=args.staging_repo_type,
        chat_mode=bool(args.chat),
        system_prompt=args.system_prompt,
        gate_ridge_lambda=args.gate_ridge_lambda,
        alpha=args.alpha,
        confidence_threshold=args.confidence_threshold,
        scale_mode=args.scale_mode,
        merged_storage=args.storage,
        min_agreement=args.min_agreement,
        max_recipient_confidence=args.max_recipient_confidence,
        force_4bit=bool(args.load_in_4bit),
        local_files_only=bool(args.local_only),
    )
    staged: list[str] = []
    if args.upload_inputs:
        store = build_artifact_store(
            work_dir=args.work_dir,
            staging_repo=args.staging_repo,
            staging_repo_type=args.staging_repo_type,
            private=not args.public_staging,
        )
        staged = stage_pipeline_inputs(cfg, store)
    cmds = build_hf_job_commands(cfg, image=args.image, package_spec=args.package_spec)
    out: dict[str, Any] = {"jobs": cmds}
    if staged:
        out["staged_inputs"] = staged
    else:
        out["note"] = "Run `platos-key pipeline stage-inputs ...` (or pass --upload-inputs) before launching remote HF Jobs."
    print(json.dumps(out, indent=2))


def _cmd_pipeline_hf_run(args: argparse.Namespace) -> None:
    recip_model, recip_layer = parse_donor_spec(args.recipient)
    donors = [parse_donor_spec(d) for d in (args.donor or [])]
    cat_path = Path(args.catalog) if args.catalog else None
    cat_name = args.catalog_name or (cat_path.stem if cat_path is not None else "catalog")
    cfg = PipelineConfig(
        recipient_model=recip_model,
        recipient_layer=recip_layer,
        donors=donors,
        catalog_path=cat_path,
        catalog_name=cat_name,
        calibration_path=Path(args.calibration_subjects) if args.calibration_subjects else None,
        aliases_path=Path(args.aliases) if args.aliases else None,
        exclude_subjects_path=Path(args.exclude_subjects) if args.exclude_subjects else None,
        gate_prompts_path=Path(args.gate_prompts) if args.gate_prompts else None,
        gate_ridge_lambda=args.gate_ridge_lambda,
        curate_catalog=bool(args.curate),
        mode="hf",
        staging_repo=args.staging_repo,
        staging_repo_type=args.staging_repo_type,
        chat_mode=bool(args.chat),
        system_prompt=args.system_prompt,
        scale_mode=args.scale_mode,
        single_donor_storage=args.single_storage,
        merged_storage=args.storage,
        merge_mode=args.merge_mode,
        min_agreement=args.min_agreement,
        max_recipient_confidence=args.max_recipient_confidence,
        clip_quantile=args.clip_quantile,
        alpha=args.alpha,
        confidence_threshold=args.confidence_threshold,
        local_files_only=bool(args.local_only),
        force_4bit=bool(args.load_in_4bit),
    )
    store = build_artifact_store(
        work_dir=args.work_dir,
        staging_repo=args.staging_repo,
        staging_repo_type=args.staging_repo_type,
        private=not args.public_staging,
    )

    def _interactive_confirm(plan: Any) -> bool:
        if not sys.stdin.isatty():
            return False
        sys.stderr.write(
            f"Launch HF Jobs above (expected ~${plan.total_expected_cost_usd:.2f}, "
            f"wall-clock ~{plan.wall_clock_expected_minutes:.1f} min)? [y/N]: "
        )
        sys.stderr.flush()
        ans = sys.stdin.readline().strip().lower()
        return ans in ("y", "yes")

    manifest = Path(args.manifest) if args.manifest else (Path(args.work_dir) / "hf_jobs_manifest.json")
    out = run_hf_pipeline(
        cfg,
        store,
        dry_run=bool(args.dry_run),
        assume_yes=bool(args.yes),
        max_cost_usd=args.max_cost_usd,
        max_parallel_jobs=args.max_parallel_jobs,
        merge_locally=bool(args.merge_locally),
        publish_space=args.publish_space,
        publish_space_dir=args.publish_space_dir,
        publish_space_private=bool(args.publish_space_private),
        image=args.image,
        package_spec=args.package_spec,
        timeout_s=args.timeout,
        poll_interval_s=args.poll_interval,
        namespace=args.namespace,
        manifest_path=manifest,
        confirm_fn=_interactive_confirm,
    )
    print(json.dumps(out, indent=2))


def _cmd_eval_bank(args: argparse.Namespace) -> None:
    if args.judge_only:
        if not args.raw_in:
            raise SystemExit("--judge-only requires --raw-in <path-to-raw-json>.")
        payload = finalize_bio_judge_artifact(
            args.raw_in,
            out_path=Path(args.out),
            bio_judge_model=args.bio_judge_model,
            batch_size=args.judge_batch_size,
            staging_repo=args.staging_repo,
            staging_repo_type=args.staging_repo_type,
            local_files_only=bool(args.local_only),
            seed=args.seed,
        )
        print(json.dumps({"out": str(args.out), "suite2_bio_judge": payload["results"]["suite2_bio_judge"]}, indent=2))
        return

    if not args.bank:
        raise SystemExit("--bank is required unless --judge-only is set.")
    alphas = tuple(float(x.strip()) for x in str(args.alphas).split(",") if x.strip())
    cfg = EvalBankConfig(
        bank_path=args.bank,
        gate_path=args.gate,
        recipient_model=args.recipient,
        recipient_layer=args.layer,
        popqa_tsv=args.popqa_tsv,
        safety_inputs_json=args.safety_inputs_json,
        staging_repo=args.staging_repo,
        staging_repo_type=args.staging_repo_type,
        alphas=alphas,
        bio_alpha=float(args.bio_alpha),
        alpha_schedule=args.alpha_schedule,
        alpha_gamma=float(args.alpha_gamma),
        confidence_threshold=float(args.confidence_threshold),
        bio_confidence_threshold=float(args.bio_confidence_threshold),
        max_bios=int(args.max_bios),
        max_popqa=args.max_popqa,
        chat_mode=bool(args.chat),
        system_prompt=args.system_prompt,
        assistant_prefix=args.assistant_prefix,
        tiered_case=bool(args.tiered_case),
        batch_size=int(args.batch_size),
        bio_batch_size=int(args.bio_batch_size),
        judge_batch_size=int(args.judge_batch_size),
        bio_judge_model=args.bio_judge_model,
        skip_bio_judge=bool(args.skip_bio_judge),
        skip_safety=bool(args.skip_safety),
        local_files_only=bool(args.local_only),
        load_in_4bit=bool(args.load_in_4bit),
        device=args.device,
        seed=int(args.seed),
        out_path=Path(args.out),
    )
    payload = evaluate_subject_bank(cfg)
    print(json.dumps({"out": str(args.out), "dataset": payload["dataset"], "elapsed_s": payload["protocol"]["elapsed_s"]}, indent=2))


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "cmd", None) == "pipeline" and not os.environ.get("PLATOS_KEY_DEBUG"):
        try:
            args.func(args)
        except Exception as exc:
            stage_hint = getattr(args, "stage", None) or getattr(args, "pipeline_cmd", None)
            sys.stderr.write(format_pipeline_error(exc, stage=stage_hint) + "\n")
            sys.stderr.flush()
            raise SystemExit(1) from None
    else:
        args.func(args)
