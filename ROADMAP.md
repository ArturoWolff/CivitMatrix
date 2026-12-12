# Roadmap

CivitMatrix starts as a sharp CLI. Here’s where it’s headed.

**Current package version: 1.0.0** (v0.2–v0.5 + QoL rate-limit = 1.0).

## v1.0.0 — shipped

v1.0 packages everything below as the first stable release:

- [x] v0.1 core CLI + SM sidecars + control plane + heal / resume / verify  
- [x] v0.2 filters (tags, stats floors, base-only, NSFW level, presets, …)  
- [x] v0.3 categorize + recursive local index  
- [x] v0.4 Win95 browser UI  
- [x] v0.5 SM helpers (`--update-only`, `--sm-parity`, `--import-sm-manifest`, refresh hints)  
- [x] QoL bandwidth / rate limits (`DOWNLOAD_RATE_LIMIT_MBS` / `--download-rate-limit`)

Translations started after 1.0; see the status below.

## v0.1 — shipped

- [x] Cross-platform CLI (`python -m civitmatrix`, `run.sh`, `run.ps1`)
- [x] Stability Matrix–native sidecars (`.cm-info.json` + preview; `SourceUrl` + `.swarm.json` with `modelspec.architecture` for SwarmUI)
- [x] Preserve Stability Matrix 2.17 user metadata (`User` block) across download and heal sidecar rewrites
- [x] Preview extension from content (JPEG / PNG / WebP / MP4, …)
- [x] BLAKE3 / version skip + resume
- [x] `failed.jsonl` + `manifest.jsonl` (with `sortHints`)
- [x] Configurable base model, type, sort, NSFW, concurrency
- [x] Showcase defaults for Anima LoRAs
- [x] Live control plane: `logs/job.json` + `logs/events.jsonl`
- [x] Exclusive output-dir lock (`.civitmatrix.lock`)
- [x] Cooperative `--cancel` / Ctrl+C (exit 4)
- [x] Cooperative `--pause` / `--resume`
- [x] `--status` / `--status --json` with stable exit codes
- [x] Separately authorized startup temp cleanup (`--allow-deletions`); preserve resumable weight partials
- [x] `--heal` library consolidate (BLAKE3 by-hash sidecars, orphan purge, bad-weight repair; `remoteUnavailable` / `hashMismatchKept` / `hashUnresolved` stop redownload thrash; index `.sft`; collapse same-hash unique-stem duplicates; heal never replaces a live weight with unverified bytes; `--dry-run` does not purge temps)
- [x] Richer local index log (missingBlake3 / orphanInfo / …)
- [x] HTTP Range resume for interrupted weight downloads
- [x] Post-download BLAKE3 verify (`--skip-verify` to opt out)
- [x] Stream process while listing (bounded in-flight pool; phase `running`)
- [x] Disk floor + soft size warn (`--disk-floor-gib`, runner exit 5)
- [x] Byte download progress (CLI + events)
- [x] Global download rate limit (`DOWNLOAD_RATE_LIMIT_MBS` / `--download-rate-limit`)
- [x] `failed.jsonl` ↔ `eventId` on fail events

## v0.2 — Filters

- [x] Tag include / exclude  
- [x] Min downloads / likes  
- [x] Creator allow / deny (`--users` / `--users-deny`)  
- [x] True **base-only** (exclude multi-base models)  
- [x] Date range (`--updated-from` / `--updated-to`) + NSFW level caps (`--max-nsfw-level`)  
- [x] Filter presets (JSON under `logs/filter-presets/`; `--filter-preset` + UI Save/Load)  
- [x] Category and file format filters (CLI + UI); match base and format together in preview and download
- [x] Preserve explicit version picks and retry failures by version

## v0.3 — Categorizing

- [x] Auto-sort into `characters/` · `styles/` · `concepts/` · `clothes/` (+ `uncategorized/`) via `--categorize`  
- [x] Use cm-info `Tags` + `sort_hints_from_tags` heuristics (priority: character → clothes → style → concept)  
- [x] Recursive local index (subfolder installs still skip / heal / prune / diagnostics)  
- [x] Dry-run move plan by default; `--categorize --apply` writes (weight + sidecars + preview)

## v0.4 — GUI

- [x] Lightweight local **browser** UI (Win95-flavored; no Electron)  
- [x] Poll batch status and events; show Categorize’s own process result rather than the last batch status
- [x] Keep UI retries separate from full-catalog launches and preserve batch restrictions and disk-space guards
- [x] Main / Directories / Logs; Start / Cancel / Pause / Resume  
- [x] Populate + select models; version latest / multi  
- [x] Filter dims: tags include/exclude, category, users, format, min stats, base-only, NSFW level, presets  
- [x] Per-type output directories + Browse… + portable models root + theme stub + failures list + Help
- [x] Failure browser polish (all/retryable, search, export) + Main table search
- [x] Saved filter presets UX (Load/Save)

## v0.5 — Deeper SM integration

- [x] Post-run “refresh index” guidance / helpers (`sm_refresh_hint` after batch/heal)  
- [x] Update-only mode (newer version than installed) — `--update-only`  
- [x] Parity checks vs SM connected metadata — `--sm-parity`  
- [x] Optional import of existing SM libraries into the manifest — `--import-sm-manifest`

## Crash recovery (next)

- [x] HTTP **Range** resume for `*.safetensors.partial` (`download_resume` / `--no-resume-partials`)  
- [x] Start sweep keeps weight partials; preview/temp purging requires `--allow-deletions` (`partial_purged`)
- [x] Post-download BLAKE3 verify against CivitAI file hash  
- [x] Safe restart mid-catalog without re-downloading verified files (stream + skip/index)

## Maintenance Aug 2026 follow-ups — shipped

From [Maintenance Report - August 2026](docs/superpowers/reports/Maintenance-Report-2026-08.md):

- [x] Default `UNet` out dir → SM `DiffusionModels/` (Comfy `diffusion_models`)  
- [x] Format-aware destinations (preserve `.gguf` / weight extension; index/heal both)  
- [x] Civit types `CLIP` / `CLIPVision` / `VisionLanguage` in CLI + UI  
- [x] Listing pagination: `nextCursor` fallback and HTTP 429 backoff with numeric or HTTP-date `Retry-After` (one-hour ceiling per wait)
- [x] Docs: opt-in `--write-swarm`; FILTERS types/sort notes  
- [x] Swarm `modelspec.architecture` write + `--fix-swarm-architecture` backfill  

## Verified working-library maintenance

- [x] Publish staged downloads without overwriting competing files; require a full advertised BLAKE3 and enabled verification for weight resume
- [x] Preserve Stability Matrix’s `User`, `UserTitle` and `InferenceDefaults` on sidecar rewrites; keep conflicting copies separate
- [x] Default verified clone removal and proven same-item predecessor replacement; explicit archiving via `--keep-old-versions` and cleanup opt-out via `--no-library-cleanup`
- [x] Preserve collection characters, alternate variants, personal weights and partial downloads; no supersession from version-ID order alone
- [x] Identity-bound stale-hash receipts, actual-payload verification, remote validators and a finite 24-hour refresh when validators are unavailable
- [x] Preserve a cached publisher and accepted-payload receipt only across a verified matching selected-file identity; keep receipt timestamps and reject conflicting publishers or changed advertised hashes
- [x] Reuse an exact selected upload with missing publisher name only after fresh SHA256/BLAKE3 and supported source-variant checks; no invented publisher, anonymous receipt or pruning authority

## QoL forever

- [x] Preflight / free-disk floor (`--disk-floor-gib`, soft size warn, exit 5)  
- [x] Byte-level download progress (CLI + `download_progress` events)  
- [x] `failed.jsonl` linked to control-plane `eventId`  
- [x] Bandwidth / rate limits (`DOWNLOAD_RATE_LIMIT_MBS` / `--download-rate-limit`)  
- [x] Listing cache (opt-in page blobs; `--use-listing-cache` / `--refresh-listing`)  
- [x] Better Windows path UX (Browse/UI path separators)  

## Translations — in progress

- [x] Mexican Spanish (`es-MX`): browser language selector, navigation, and main download screen
- [x] Japanese (`ja`): navigation and main download screen
- [x] Russian (`ru`): navigation and main download screen
- [x] French (`fr`): navigation and main download screen
- [ ] Directories, Logs, and built-in help in all four locales
- [ ] CLI and application diagnostics

---

Ideas welcome via GitHub Issues.  
Support: [Ko-fi](https://ko-fi.com/arturowolff) · [Linktree](https://linktr.ee/ArturoWolff)
