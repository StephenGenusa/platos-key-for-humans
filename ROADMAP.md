# Roadmap

## Current scope

Plato's Key for Humans is now a **donor-absent entity sidecar** tool only:

- Build `SubjectDeltaBank` sidecars from one or more donor LLMs.
- Pack sidecars as compact `int4`/`int8` `.npz` files.
- Match entities in prompts via Aho–Corasick + optional context gating.
- Inject mapped donor hidden states with uncertainty gating.
- Serve via an OpenAI-compatible HTTP endpoint.

## Active lines

1. **Sidecar quality**: better entity curation, gating thresholds, and per-domain calibration maps.
2. **Serving**: lower latency, multi-turn context, hot reload.
3. **Distribution**: pre-built Hub sidecars for common recipient models.

## Out of scope (archived)

Whole-text stitching, JEPA/Stiefel refinement, weight-space programming, behavioral-steering porting, safety-probe porting, and SAE feature matching are preserved in `archive/` and are not being developed further.
