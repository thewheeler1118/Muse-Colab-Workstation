# BRAIN_HANDOFF — v0.5.0-dev dual-engine (offline)

> Template: `templates/BRAIN_HANDOFF.template.md`. No credentials or
> real Drive IDs in this file (`EXAMPLE_*` placeholders only).

## State

- Date (UTC): 2026-12-25
- Branch: `feat/v0.5.0-dual-engine`, baseline `cac4191` (v0.4.3)
- Issue: #34; PR: opened from this branch, **not merged** — merge,
  tag, Release, and production sync all wait for the user's decision
- Release status: `V050_DEV_OFFLINE_ONLY` / live dual-engine
  execution `NOT_VERIFIED`; **no `v0.5.0` tag exists**
- Production touched: no (independent workspace; the production
  directory and its live batch queue were not read or written)
- GPU sessions created / CU spent in this task: 0 / 0.00 CU

## What was done

- `dual_engine_manifest.py` — `pipeline_manifest_v2` validator:
  H3 `frames % 17 == 5` + 1–2 refs + `<Picture N>` consistency;
  Wan `frames % 4 == 1`, I2V exactly 1 first-frame ref, F2V requires
  `end_image`; unique IDs, priority/numeric bounds reusing
  `h3_task_spec` constants.
- `wan22_adapter.py` — depot probe from filesystem evidence,
  `vram_strategy` tiers, path-safe local stage/purge, fail-closed
  `load_model`/`generate_unit` (`DepotNotReadyError` /
  `NotVerifiedError`).
- `h3_engine_adapter.py` — H3 validation wrapper; generation remains
  solely in the v0.4.3 `h3_controller.py`.
- `dual_bucket_runner.py` — dry-run only: Bucket 1 H3 → Clean
  Boundary → Bucket 2 Wan (labelled `wan22_f2v` → `wan22_i2v`
  fallback without an interpolation LoRA) → P3 Bonus Pool gated on
  remaining CU > 20 and remaining wall > 30 min; CU cap / balance
  floor / hard deadline / wall-clock valves; `RUN_LEDGER.jsonl`
  append+fsync resume. Wall clock defaults to 4.0 h, per-task up to
  12.0 h; > 4.0 h prints a WARNING (original 14400 s ceiling, long
  live session NOT_VERIFIED, backstopped by batch CU cap / balance
  floor / hard deadline / per-unit Drive checkpoints).
- `review_reroll.py` — contact-sheet plan (first/25/50/75/last),
  real ffmpeg extraction, `REVIEW_QUEUE.json` re-roll export with
  re-validation.
- `schemas/` (JSON Schema + mixed sample manifest), `templates/`,
  `docs/ARCHITECTURE_V05_DUAL_ENGINE.md`, 37 new unittest tests.

## Evidence

- New tests: 37 ran, 0 failures
  (`test_dual_engine_manifest`, `test_wan22_adapter`,
  `test_dual_bucket_dryrun`, `test_review_reroll`).
- Full suite: `python tests/run_ci_tests.py` → ran=1456
  failures=0 errors=0 skipped_asset_gated=2 (baseline 1419 + 37).
- Dry-run sample: Bucket1 → CLEAN_BOUNDARY → Bucket2 with
  `FALLBACK wan-interp-p2` → `BONUS_POOL open` → 5 simulated DONE,
  estimated 17.50 CU / 5700 s; re-run skips all 5 via ledger.
- Wan2.2 depot: 2026-12-23 probe found manifest only
  (`CACHE_INITIALIZED`, 0 weights, no LoRA). **2026-12-25 update:**
  Drive-side `Wan2.2-I2V-A14B-Diffusers@596658fd` + Morphic LoRA
  synced 51/51 dual-verified, manifest `READY`, 126.62 GB, probe
  ready / dual_expert / LoRA DETECTED / mode `wan22_f2v`. Live
  loading, generation, LoRA compatibility still `NOT_VERIFIED`.

## Known gaps / NOT_VERIFIED

- Wan2.2 weights present in Drive depot (READY, see above); no Wan
  workflow (ComfyUI/Diffusers) pinned or live-verified yet;
  `wan22_f2v` LoRA loadability `NOT_VERIFIED`.
- Single-acquisition bucket execution, clean-boundary VRAM/NVMe
  purge, and per-unit Drive sync are designed/planned only — never
  observed on a GPU.
- Session wall clock: runner accepts up to 12 h with a WARNING
  (default 4 h), but the H3 controller-side 14400 s ceiling and its
  mirrors are unchanged and a longer live session is NOT_VERIFIED.
- v0.4.3 itself is still `V043_LIVE_E2E_NOT_YET_RUN`.

## Prerequisites for the next step ("Prompt 2")

See `docs/ARCHITECTURE_V05_DUAL_ENGINE.md` § Prerequisites. In
short: verified Wan weights in depot, interpolation decision,
pinned+verified Wan workflow in its own PR, controller integration
with existing budget/lease/watchdog gates, wall-clock decision, and
explicit user authorisation (new task ID, CU budget, absolute
deadline) before any live run. **Prompt 2 preconditions are NOT met.**

## Do not do

- Do not merge this PR, cut a `v0.5.0` tag, publish a Release, or
  sync production without the user's explicit decision.
- Do not request a GPU or spend CU under this task's authorisation.
- Do not commit real Drive IDs or credentials; do not treat a
  manifest as proof of a depot.
