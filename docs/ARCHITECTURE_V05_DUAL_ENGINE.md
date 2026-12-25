# v0.5.0-dev dual-engine architecture (offline, Issue #34)

Status: `V050_DEV_OFFLINE_ONLY` — contract, probe, and dry-run
orchestration are implemented and unit-tested offline. Live
dual-engine execution is **NOT_VERIFIED**: no GPU session was created,
no CU was spent, no tag was cut, and production was not touched.
Baseline: v0.4.3 (`cac4191`).

## Why this exists

Grabbing one Colab GPU is the bottleneck (see the 2026-12-17..20
queue records: hundreds of allocation attempts, zero GPUs). The
dual-engine design aims to spend one acquired session on two buckets:
MiniMax-H3-Ref2VA for Chinese-dialogue / audio-visual units, then
Wan2.2 for action / interpolation / pure-visual units, with a clean
boundary (VRAM + local NVMe purge) between them. This PR builds the
offline contract and planning layer for that design; it does not yet
run either engine.

## Modules (flat root, ADR-003)

| Module | Role |
|---|---|
| `dual_engine_manifest.py` | `pipeline_manifest_v2` validator (authoritative contract) |
| `h3_engine_adapter.py` | H3 unit validation wrapper; generation stays in `h3_controller.py` |
| `wan22_adapter.py` | Wan2.2 depot probe, VRAM strategy, fail-closed load/generate, path-safe local staging/purge |
| `dual_bucket_runner.py` | Dry-run dual-bucket orchestrator with safety valves + `RUN_LEDGER.jsonl` resume |
| `review_reroll.py` | Contact-sheet frame plan / ffmpeg extraction, `REVIEW_QUEUE.json` re-roll export |
| `schemas/pipeline_manifest_v2.schema.json` | Structural JSON Schema (frame rules live in the validator) |
| `schemas/sample_v05_dual_manifest.json` | Mixed H3/Wan sample, P0–P3, one `wan22_f2v` fallback demo |

## Contract

Units carry `id`, `engine` (`h3_ref2va` | `wan22_i2v` | `wan22_f2v`),
`frames`, `priority` (`P0`–`P3`), `prompt`, and optionally
`reference_images`, `end_image`, `seed`, `width`, `height`, `fps`,
`estimated_cu`, `estimated_seconds`. Validation is fail-closed:

- H3: `frames % 17 == 5`, 1–2 reference images, every `<Picture N>`
  in the prompt must exist in `reference_images`, no `end_image`.
- Wan I2V: `frames % 4 == 1`, exactly 1 first-frame reference, no
  `end_image`.
- Wan F2V: `frames % 4 == 1`, exactly 1 first-frame reference plus a
  required `end_image`.
- IDs unique; numeric bounds reuse `h3_task_spec` constants so the
  contracts cannot drift silently; unknown fields are rejected.

## Dual-bucket dry-run flow

```
python -m dual_bucket_runner --dry-run \
    --sample-manifest schemas/sample_v05_dual_manifest.json
```

1. Validate the manifest; read `RUN_LEDGER.jsonl` and skip `DONE`
   units (idempotent resume).
2. Bucket 1: H3 units, P0 → P1 → P2.
3. Clean Boundary: VRAM/NVMe purge checkpoint (dry-run record only;
   no GPU exists in this mode).
4. Bucket 2: Wan units, P0 → P1 → P2. A `wan22_f2v` unit falls back
   to `wan22_i2v`, labelled `FALLBACK` in the log and ledger, when
   the depot probe found no interpolation LoRA.
5. Bonus Pool: P3 units only when the main queue is done **and**
   remaining CU headroom > 20 **and** remaining wall clock > 30 min.
6. Each simulated unit writes a `*.dryrun.json` marker (never a fake
   MP4) and appends a `DONE` entry to `RUN_LEDGER.jsonl`
   (append + fsync).

Safety valves, checked before every unit: `--batch-cu-cap`,
`--min-balance-floor-cu` (with `--starting-balance-cu`),
`--hard-deadline-iso`, `--session-wallclock-hours`. The wall clock
defaults to 4.0 h and may be specified per task up to 12.0 h; above
4.0 h a `WARNING` is printed (original 14400 s ceiling, long live
session NOT_VERIFIED, backstopped jointly by `--batch-cu-cap`, the
balance floor `--min-balance-floor-cu`, `--hard-deadline-iso` and
per-unit Drive checkpoints). Values <= 0 or > 12.0 h are refused.
Non-dry-run invocation fails closed with exit code 2.

## Wan2.2 depot probe (2026-12-23, zero CU, sanitised)

The user's Drive folder `Wan2.2-I2V-A14B-Diffusers` (real folder ID
resolved from gitignored local config at live-run time; committed
placeholder: `EXAMPLE_WAN22_FOLDER_ID`) was probed read-only:

- Contents: exactly **1 file**, `model_cache_manifest.json`
  (3,183 bytes). **Zero weight files. No interpolation LoRA.**
- Manifest: `status: CACHE_INITIALIZED` (not `READY`),
  `model_id: Wan-AI/Wan2.2-I2V-A14B-Diffusers`,
  `revision: 596658fd9ca6b7b71d5057529bbf319ecbc61d74` (pinned).
- Listed structure (50 files): `scheduler`, `text_encoder`
  (3 shards), `tokenizer`, `transformer` (12 shards),
  `transformer_2` (12 shards — the dual high/low-noise experts),
  `vae`, plus `model_index.json`, configs, README/assets/examples.

Conclusion: the depot is **not ready**. `wan22_adapter.probe_depot`
reproduces this verdict from filesystem evidence (manifest-only →
`ready=False` with the full missing-file list), and
`load_model`/`generate_unit` raise `DepotNotReadyError`. Even with a
complete-looking depot they raise `NotVerifiedError`, because no
Wan2.2 workflow has been live-verified in this workstation. A
manifest alone is never treated as proof of a depot.

VRAM strategy (`vram_strategy`, pure function): ≤24 GB and ≤40 GB →
`t5_cpu` + `model_cpu_offload` + `vae_tiling`; ≤96 GB (covers A100
80 GB and G4 96 GB; dual 14B MoE experts + T5-XXL fully resident is
~80–90+ GB) → `model_cpu_offload` + `vae_tiling`, `full_speed=False`;
only >96 GB → full speed. These are planning suggestions, not
measured results.

Update 2026-12-25: the weights sync completed. Drive-side
`Wan2.2-I2V-A14B-Diffusers@596658fd` plus the Morphic interpolation
LoRA are 51/51 dual-verified (SHA-256 vs Hugging Face, MD5 vs Drive
server), manifest `READY`, 126.62 GB; probe `ready=True`,
`dual_expert=True`, LoRA DETECTED, mode `wan22_f2v`. Live loading,
generation, and LoRA compatibility remain `NOT_VERIFIED`.

Local staging/purge (`stage_weights_to_nvme`, `purge_staged`) are
implemented for local filesystems with an allowed-root path gate and
symlink refusal, and are unit-tested. Using them against a Colab
NVMe mount is NOT_VERIFIED.

## Differences from the original v0.5.0 task specification

The uploaded Prompt 1 asked for several things that conflict with
this repository's rules or with measured reality. The user approved
the independent-workspace route on 2026-12-23; differences:

1. **Independent workspace, production untouched.** The spec said to
   branch inside the production directory; production is not a git
   repository and a live batch queue was running from it. Development
   happens on `feat/v0.5.0-dual-engine` from `cac4191`.
2. **Flat root modules, no `engines/` + `orchestrator/` packages.**
   ADR-003: production `.py` files stay flat so imports keep working;
   no package refactor in a drive-by commit.
3. **No real Drive IDs in git.** The Wan folder ID is an
   `EXAMPLE_*` placeholder in committed files (v0.3.2 R4).
4. **Wall clock: default 4 h, per-task up to 12 h with WARNING**
   (user decision 2026-12-23, updating this PR). 14400 s
   (`h3_budget.MAX_SESSION_SECONDS`) remains the H3 controller-side
   safety ceiling mirrored in `config/budget_policy.yaml`,
   `jobs/minimax_h3_ab/job.yaml`, and `adapters/muse/adapter.py`;
   this parameter does not change it. `--session-wallclock-hours`
   accepts 0 < hours <= 12.0; above 4.0 h it prints a WARNING that a
   longer live session is NOT_VERIFIED and must be backstopped
   jointly by `--batch-cu-cap`, `--min-balance-floor-cu`,
   `--hard-deadline-iso` and per-unit Drive checkpoints.
5. **No tag, no Release, no merge.** Flow is Issue → branch → PR →
   review → merge. A `v0.5.0` tag on an unmerged branch would claim
   a release that does not exist. No `VERSION` file either (the repo
   has never had one).
6. **Generation paths are NOT_VERIFIED, not stubbed.** The spec's
   `generate_unit` implementations cannot be honest while the Wan
   weights are absent and no workflow is verified; they fail closed
   with named errors instead of simulating success. H3 generation
   remains solely in the v0.4.3 controller.
7. **Tests are unittest, not pytest.** The repo entry point is
   `python tests/run_ci_tests.py` (discover, minus the two
   asset-gated poster tests).

## Prerequisites before any live dual-engine run ("Prompt 2")

None of these are satisfied yet:

1. Wan2.2 weights actually present and verified in the depot
   (manifest status `READY`, every listed file present with sizes /
   hashes checked server-side), at the pinned revision above.
2. A decision on interpolation: obtain and pin a morphic
   frames-to-video LoRA, or accept `wan22_i2v` fallback for all
   first/last-frame units.
3. A verified Wan2.2 inference workflow (ComfyUI nodes or Diffusers
   pipeline) with a pinned revision and its own PR (ADR-004/005:
   no model substitution without a pinned revision and its own PR).
4. Controller integration: single-acquisition bucket execution,
   clean-boundary VRAM/NVMe purge measured on a real GPU
   (residual VRAM < 500 MB claim must be observed, not asserted),
   per-unit Drive sync + ledger wired into the existing budget /
   lease / watchdog gates.
5. Live proof for any session longer than 14400 s: the runner now
   accepts up to 12 h with a WARNING (see difference 4), but actual
   Colab session lifetime beyond 4 h is NOT_VERIFIED.
6. Explicit user authorisation for the live task: new task ID, CU
   budget, queue window and absolute deadline (per-task budget
   rules, ADR-001). Live E2E acceptance with a recorded run ID
   before any `v0.5.0` tag or production sync.
