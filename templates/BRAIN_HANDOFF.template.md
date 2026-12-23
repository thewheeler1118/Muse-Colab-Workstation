# BRAIN_HANDOFF — <task / version>

> Cross-brain handoff template. Fill every field from measured
> evidence; write `NOT_VERIFIED` / `unknown` rather than guessing.
> Never paste credentials, tokens, or real Drive IDs into this file
> (use `EXAMPLE_*` placeholders; real IDs live in gitignored local
> config).

## State

- Date (UTC):
- Branch / commit:
- Issue / PR:
- Release status: (e.g. OFFLINE_VERIFIED / NOT_VERIFIED / released)
- Production touched: yes/no (if yes, how and with whose approval)
- GPU sessions created / CU spent in this task:

## What was done

- <change 1, with file paths>
- <change 2>

## Evidence

- Tests: `<command>` → ran=<n> failures=<n>
- Dry-run / probe output (key lines):
- CI: <check results>

## Known gaps / NOT_VERIFIED

- <anything claimed by design but not observed live>

## Prerequisites for the next step

1. <gate that must pass before the next brain proceeds>

## Do not do

- <explicit prohibitions inherited from the task authorisation>
