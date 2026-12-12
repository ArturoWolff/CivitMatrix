# CivitMatrix User Guide

Cross-platform setup, personalization, and Stability Matrix paths.

## Requirements

- Python **3.10+**
- A [CivitAI API key](https://civitai.com/user/account)
- Disk space (large base-model sweeps can be terabytes)
- Optional: [Stability Matrix](https://github.com/LykosAI/StabilityMatrix) installed

## Install

### Option A — wrappers (recommended)

```bash
git clone https://github.com/ArturoWolff/CivitMatrix.git
cd CivitMatrix
cp .env.example .env
# edit .env
```

| OS | Command |
|----|---------|
| Linux / macOS | `chmod +x run.sh && ./run.sh --help` |
| Windows | `.\run.ps1 --help` |

Wrappers create `.venv`, install the package editable, and run `python -m civitmatrix`.

### Option B — manual venv

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -e .
python -m civitmatrix --help
```

## Point at Stability Matrix

Set `LORA_DIR` (or `--out`) to the folder SM already indexes.

### Typical locations

| Platform | Example |
|----------|---------|
| Portable / Linux | `/path/to/StabilityMatrix/Data/Models/Lora` |
| Windows portable | `C:\StabilityMatrix\Data\Models\Lora` |
| macOS | `~/Library/Application Support/...` or your portable `Data/Models/Lora` |

For checkpoints use `Data/Models/StableDiffusion` (and `--type Checkpoint`).  
For UNet-only / diffusion weights use `Data/Models/DiffusionModels` (API type `UNet`; Comfy folder `diffusion_models`). Existing `Models/UNet` trees are not auto-migrated; saved `logs/directories.json` path overrides keep old folders until you reset them.  
For LoRA, keep `Data/Models/Lora`.

After a run: **refresh the model index in SM** (or restart the app). Green **Installed** appears when BLAKE3 matches.

## Personalization cheatsheet

```env
CIVITAI_API_KEY=           # required
CIVITAI_BASE_URL=https://civitai.red
LORA_DIR=./downloads/Lora
BASE_MODEL=Anima
MODEL_TYPE=LORA
SORT=Highest Rated
MAX_CONCURRENT=2
NSFW=true
MATCH_BASE_VERSION=true
KEEP_PARTIALS=false
RESUME_PARTIALS=true
SKIP_VERIFY=false
```

CLI overrides env for a single run:

```bash
./run.sh --cli --base-model Pony --type LORA --sort Newest --concurrency 3 --limit 50
./run.sh --cli --no-nsfw --dry-run
./run.sh --cli --no-match-base-version   # take newest version regardless of base
```

## Recommended workflow

1. `--dry-run --limit 20` — sanity check listing + skips (does not write skip-state or delete temps)  
2. Point `LORA_DIR` at SM  
3. Full run (or `--limit` while testing)  
4. Watch `logs/failed.jsonl` for gated files  
5. `./run.sh --cli --retry-failed` later  
6. Refresh SM index  

## Control plane (long runs)

While a batch is running, open a **second terminal** in the same repo folder:

| Command | Effect |
|---------|--------|
| `./run.sh --status` | Print phase, counts, current model, flags, lock |
| `./run.sh --status --json` | Same data as JSON (for scripts / UI) |
| `./run.sh --pause` | Finish the current download, then wait |
| `./run.sh --resume` | Clear pause and continue |
| `./run.sh --cancel` | Cooperative stop after in-flight work |
| `Ctrl+C` (in the runner) | Same as `--cancel`; second Ctrl+C force-exits |

These commands do **not** need `CIVITAI_API_KEY`. They read/write under `logs/`:

- `job.json` — live status (`phase`: `running` · `paused` · `done` · `cancelled` · `error`; legacy `listing` / `downloading` still recognized)
- `events.jsonl` — append-only event stream (`stream_start`, `listing_progress`, …)
- `cancel.request` / `pause.request` — request flags
- Output and shared-log directories use kernel-held writer leases, including overlapping directory aliases. Lock status files remain after release.

Batch runs **stream** models as API pages arrive (phase `running`, `streamMode: true` in `job.json`). Workers stay bounded (`concurrency * 2` in flight) so large catalogs are not held in RAM. Skip / Range resume / BLAKE3 verify still apply per model — restarting a run does not re-download already verified files (local index is recursive under `--out`, so SM category subfolders still skip).

### `--status` exit codes

| Code | Meaning |
|------|---------|
| 0 | `done` |
| 1 | missing / unreadable `job.json` |
| 2 | `error` |
| 4 | `cancelled` |
| 5 | `paused` |
| 6 | active (`starting` / `running` / `listing` / `downloading` / `healing`) |

### Runner exit codes

| Code | Meaning |
|------|---------|
| 0 | run completed; check counts and `failed.jsonl` for individual catalog failures |
| 1 | error, including failed explicit downloads or retries |
| 2 | missing API key |
| 3 | another run holds the output-folder lock |
| 4 | cooperative cancel |
| 5 | disk / preflight failure (free space below `--disk-floor-gib`) |
| 130 | forced exit (second Ctrl+C) |

Note: runner exit **5** (disk) is unrelated to `--status` exit **5** (paused).

The first Ctrl+C requests a cooperative stop. In-flight network and filesystem calls can take time to return. A disk stop takes precedence over cancellation. A second Ctrl+C exits immediately, so partial files and a stale `job.json` can remain. Neither a status file nor a leftover lock filename proves a writer is running.

### API rate limits

For HTTP 429 on JSON requests, CivitMatrix accepts `Retry-After` as seconds or an HTTP date. Absolute dates depend on the host clock. Elapsed dates require no wait; malformed headers use exponential backoff. A delay above one hour stops that request with the original 429 instead of retrying early. The limit applies per wait, not to the whole job.

### Disk floor

Default free-space floor is **2 GiB** on the output directory (`--disk-floor-gib` / `DISK_FLOOR_GIB`; `0` disables hard checks). At start the runner emits `disk_status` and aborts with exit 5 if below floor. Mid-run downloads recheck and may emit `disk_full` / stop with exit 5. Soft `disk_warn` when a known file size exceeds free space but the floor is still met.

### Download rate limit

Cap total download bandwidth (weights, heal redownloads, previews) with a **global** shared limiter:

```bash
# .env
DOWNLOAD_RATE_LIMIT_MBS=5

# or one-shot
./run.sh --cli --download-rate-limit 5
./run.sh --cli --download-rate-limit 0   # unlimited
```

Units are **MiB/s** (1024² bytes). With `--concurrency 2`, both workers share the same budget (not 5+5).

### Byte progress

Weight downloads print a throttled `\r` progress line on stderr and emit `download_progress` events about every **max(5%, 8 MiB)**. `job.json` `current` may include `bytes` / `total` / `pct` for `--status`.

### Fail ↔ event ids

Each failure writes the same `eventId` on the `fail` (or `verify_fail`) event and the `failed.jsonl` row so the UI can join them. Old rows without `eventId` remain valid.

`--retry-failed` considers the last valid failure for each model and version separately. A `not_found` for version 9 does not cancel a retryable timeout for version 2. Older model-only failures use Latest; malformed version IDs are ignored, not converted to Latest.

If the requested version exists but the base or format excludes it, the attempt fails and the version remains retryable. The same applies when the file’s declared model or version contradicts its parent. Correct the filters or retry after the publisher fixes the metadata. A confirmed missing version is different: CivitMatrix does not substitute Latest or keep retrying it.

### Fish shell note

`source .venv/bin/activate` is bash-only. Prefer:

```fish
source .venv/bin/activate.fish
# or
./run.sh --status
```

## Preview files

Previews are saved as `{stem}.preview.<ext>` where `<ext>` is sniffed from **file content** (`.jpeg` / `.png` / `.webp` / `.gif` / `.mp4` / `.webm` / `.bin`). Heal, prune, and categorize only touch those names — never another install whose filename happens to start with `{stem}.preview.`.

## Crash leftovers & Range resume

Batch downloads stage weights in `.safetensors.partial`, `.gguf.partial` or `.sft.partial`. With verification enabled and a full 64-hex-digit BLAKE3 from the API, the next run can request `Range: bytes={offset}-` (`download_resume`). Otherwise it starts fresh. The client checks the returned range and lengths. If the server ignores Range (HTTP 200), it uses the full response. HTTP 416 triggers a fresh request if retries remain.

**The output filesystem must support hard links.** Batch installs link staged files into place without overwriting an existing destination and publish `.cm-info.json` last. If metadata fails, a verified weight can remain for repair. An unverified install is provisional: on failure CivitMatrix rolls back only files it can still identify as its own. Avoid editing a bundle during a run; another program can still change a file between the last check and a filesystem operation.

```bash
./run.sh --cli                      # resume weight partials by default
./run.sh --cli --no-resume-partials # delete/ignore partials; full re-get
./run.sh --cli --keep-partials      # also keep preview download temps on start
```

With `--allow-deletions`, a real run can recursively purge files ending in `.preview.download` and non-weight `.partial` files (including `.heal-new.partial`). The startup sweep preserves weight partials regardless of extension case. A name like `my.preview.download.safetensors` is not a preview temp. Without that separate authorization, startup preserves temps. Normal duplicate/revision cleanup also preserves partial and staging files. `--dry-run` does not delete temps.

## Listing cache (opt-in)

By default every run fetches a **fresh** catalog from the CivitAI API — no cache read or write. Opt in when repeat runs should skip listing HTTP for the same filters.

| Flag | Behavior |
|------|----------|
| *(default)* | Fresh list from API; do not read or write `logs/listing-cache/` |
| `--use-listing-cache` | Reuse a matching **complete** page cache, or fetch from API and build one while listing |
| `--refresh-listing` | Always fetch from API (ignores any existing cache) |
| `--use-listing-cache --refresh-listing` | Fetch from API and overwrite the cache for current filters |

Cache files live under `logs/listing-cache/` as `<key>.meta.json` + `<key>.jsonl` (one API page per line). There is no TTL — refresh on demand with `--refresh-listing` or delete the pair.

**Freshness:** only caches with `complete: true` are reused. A run stopped early by `--limit` or cancel leaves `complete: false`, so the next `--use-listing-cache` run still hits the API. A cache **hit** still respects `--limit` (only the first N models are processed). `--retry-failed` never uses the listing cache.

```bash
./run.sh --cli --dry-run --use-listing-cache          # build cache while listing (no limit → complete)
./run.sh --cli --dry-run --use-listing-cache          # second run: cache hit, no listing HTTP
./run.sh --cli --dry-run --use-listing-cache --refresh-listing   # force fresh list + rewrite cache
./run.sh --cli --dry-run --limit 5 --use-listing-cache           # partial cache; next run still re-lists
```

Events: `listing_cache_hit`, `listing_cache_miss`, `listing_cache_write` in `logs/events.jsonl`.

## Post-download BLAKE3 verify

By default, when CivitAI supplies a BLAKE3, CivitMatrix hashes the staged weight (including any resumed bytes) and compares it with the advertised digest **before** writing `.cm-info.json`.

| Result | What happens |
|--------|----------------|
| Match | `verify_ok` → write sidecars as usual |
| Unresolved mismatch after retry | delete the newly fetched weight; `verify_fail` (retryable); no new sidecar |
| No remote hash | `verify_skipped` (`no_remote_hash`); a successful install keeps the unverified weight |
| `--skip-verify` | `verify_skipped` (`flag`); a successful install keeps the weight without recording an unverified BLAKE3 as proof |
| Stale API BLAKE3 but `by-hash(local)` establishes the complete selected file identity | `verify_ok_stale_meta`; file kept with a bound acceptance receipt |

```bash
./run.sh --cli                # verify on (default)
./run.sh --cli --skip-verify        # opt out
```

Stale-API acceptance binds the publisher, model/version/file, architecture and
file variant to both advertised and actual hashes. Reusing it rehashes the
selected local payload; a version-ID-only lookup is insufficient. An identical
fresh download can be discarded only in favor of an existing verified payload
with the **same actual hash**, never merely a compatible acceptance receipt.

When available, a strong remote ETag and content length detect changed payloads.
Without a usable remote validator, stale-API acceptance expires after **24 hours**
and requires a fresh verified download; old timestamp-less receipts refresh once.
A silent remote change with unchanged advertised metadata cannot be detected
immediately without such a validator. Ordinary advertised-hash matches retain
their fast skip path. `--skip-verify` disables automatic model cleanup, including
the startup pass.

If the current selected API record has no publisher name, `skip_source` can reuse
an existing exact upload without fabricating an author. It requires matching
Civitai model/version/file IDs, base/type, supported format/precision/size metadata
and both freshly computed SHA256 and BLAKE3 matching the current selected file.
Missing/null optional precision and size labels remain unspecified and must match;
they are never guessed. The API's literal `isRequired: false` endpoint default is
not a weight variant.
Unknown variant fields, incompatible or malformed file types, and conflicting
publisher evidence reject this fallback. Files and sidecars must remain stable,
regular, single-link files. This skip performs no cleanup and creates no
anonymous acceptance receipt; generic deletion rules still require a complete
publisher identity.

## Working-library defaults and optional archiving

CivitMatrix defaults to a non-archival collection. It removes verified same-release
clones and proven superseded revisions after verifying a complete surviving copy.
Distinct versions are not duplicates: replacing v1 with v2 additionally requires
same-item revision evidence in the same publisher/base/type/file-variant scope.
A larger version ID alone is insufficient; collection pages can hold different
characters. Ambiguous branches, alternate variants and unknown provenance stay.
Shared triggers do not override different filename/item branches. Bare numeric
suffixes are not assumed to be bookkeeping unless they match the recorded remote
file or version ID; explicit version/epoch/step markers can establish lineage.
Failed, pending or unverified downloads never authorize cleanup.
Even a malformed sidecar can block cleanup of a matching publication if its model, version and file IDs are readable. Check conflicting copies before repairing their metadata.

`--keep-old-versions` explicitly archives older releases while still allowing
verified clone removal. `--no-library-cleanup` disables both automatic cleanup
operations. `--prune-old-versions` remains a compatibility alias for the default
non-archival policy. In the UI, **Automatic library cleanup** and **Keep old versions**
on Main also apply to Heal. Skipping verification disables automatic cleanup.

Orphan/temp deletion and replacement of an existing damaged weight remain
separate operations requiring `--allow-deletions`. `--dry-run` never deletes.

## Update-only + SM library tools

Keep an existing folder current without downloading brand-new models:

```bash
./run.sh --cli --update-only
./run.sh --cli --update-only --dry-run --limit 100
```

Skips `skip_not_installed` / `skip_uptodate`; downloads only when the remote picked version is newer than the maximum installed `VersionId` for that `ModelId` **and base model**. Proven superseded same-item revisions are removed after survivor verification unless archiving is explicitly enabled.

After a successful batch or heal, CivitMatrix logs an SM refresh reminder and emits `sm_refresh_hint`.

Offline library helpers (no API key):

```bash
./run.sh --cli --sm-parity                 # exit 1 if SourceUrl/hash/field issues
./run.sh --cli --import-sm-manifest        # append cm-info rows into logs/manifest.jsonl
```

Details: [STABILITY-MATRIX.md](STABILITY-MATRIX.md).

## Local Win95 UI (default)

`./run.sh` opens a localhost UI (`127.0.0.1:7860`) with three views. Use `--ui --no-open` to start the server without launching a browser. Do not combine UI flags with `--cli` or batch options.

| View | Purpose |
|------|---------|
| **Main** | Filters → **Populate** preview → **search bar** (name / id / creator, client-side) → per-row **latest / pick…** versions → **Start**. “Download all matching filters” = full catalog (ignores preview cap). Uncheck it to download only checked rows + version picks. Optional **Update only** (`--update-only`). |
| **Directories** | Models root + per-type folders (**Browse…**), API key (masked), base URL, disk floor → Save (atomic `.env`; syncs `LORA_DIR`). On **Windows**, Browse results and path fields use backslash separators. |
| **Logs** | Job counts; failure browser (retryable/all, search, export txt/jsonl); event console; Help; **Retry failed + resume**; Heal; Categorize dry-run / apply (`POST /api/categorize`) |

Theme: Win95 (default) or Modern stub (CSS variables). Bound to `127.0.0.1` only.

**Check the target in Logs before using Heal or Categorize.** Both use the model type selected on Main. **All** targets the entire models root, not just checked rows. `LORA_DIR` supplies the initial LoRA folder when no saved override exists. Changing the root does not overwrite explicitly saved per-type folders.

**Retry failed + resume** takes model and version IDs from the shared failure log, not the preview. It uses one batch’s settings, not a separate destination for each historical failure. Check the last batch before retrying across libraries. Retry preserves dry-run, update-only and cleanup restrictions, enables verification and keeps the stricter of the saved and current disk floors. The current Swarm checkbox applies even when `WRITE_SWARM=1`.

If the last job is Heal or the saved job lacks a destination, UI Retry refuses to guess. With no `job.json`, it can use the last successful UI batch’s unchanged settings while that child record is still available. An intervening maintenance command rules out that fallback. With neither a job file nor a child record, legacy defaults apply with automatic cleanup off. UI-generated retry manifests require `--retry-failed`; they cannot launch a full catalog run.

### Language

Choose **Español (México)**, **日本語**, **Русский**, or **Français** from **Language** in the top bar. The menu becomes **Idioma**, **言語**, **Язык**, or **Langue**, respectively. Select **English** to switch back. The change takes effect without a reload or resetting filters, checked models, or version picks. The preference is saved in that browser for the current UI address.

This first pass covers navigation, the main download screen, and its status messages. The Directories and Logs views, built-in help, CLI, and raw diagnostics are not translated yet. Model names, usernames, tags, and API filter values are unchanged.

### Windows paths

When picking folders with **Browse…**, the UI normalizes Windows drive paths to backslashes (`C:\StabilityMatrix\Data\Models\Lora`). Forward slashes still work when pasting; Save persists whatever you enter.

Headless / scripts:

```bash
./run.sh --cli --limit 10
./run.sh --cli --retry-failed
```

Tag filters: empty include = all tags; empty exclude = exclude none; both set = must match include and avoid exclude. Format / Category / Users / Users deny / Min downloads & likes / Base only / Max NSFW level / Updated from–to are separate dimensions (AND with tags). See [FILTERS.md](FILTERS.md); presets save to `logs/filter-presets/`.

## Categorize library (`--categorize`)

Sort installed weights into flat bucket folders under `--out` using `.cm-info.json` `Tags` (same vocabulary as `sortHints` / `sort_hints_from_tags`):

| Bucket | Tag hints (any match) |
|--------|------------------------|
| `characters/` | character, characters |
| `clothes/` | clothing, clothes, costume |
| `styles/` | style, styles |
| `concepts/` | concept, concepts |
| `uncategorized/` | no category tag |

Priority when several match: **character → clothes → style → concept**. Each move keeps basename files together (weight + `.cm-info.json` + `.swarm.json` + preview) in the bucket root — not nested further. Already-correct bucket installs are skipped. Recursive scan (same as local index).

```bash
./run.sh --cli --categorize              # dry-run plan + counts (default)
./run.sh --cli --categorize --apply      # perform moves
./run.sh --cli --categorize --out ./downloads/Lora
```

In Logs, use **Categorize dry-run** to review the plan before **Categorize apply** moves files. The UI sends the selected type and `apply` flag to `POST /api/categorize`. A PID means the command started. The UI reports its exit separately from the previous batch’s `job.json`; this result does not persist across UI restarts.

If index counts don’t match (`blake3` / `versions` / `stems`), some files are missing metadata or have orphan sidecars. Heal consolidates the folder:

```bash
./run.sh --cli --heal --dry-run          # report what would change
./run.sh --cli --heal                    # repair incomplete .cm-info.json (+ preview)
./run.sh --cli --heal --purge-orphans    # report orphan cleanup without deleting by default
./run.sh --cli --heal --refresh-sidecars --write-swarm
# re-fetch API metadata for complete installs; rewrite SourceUrl + optional .swarm.json
```

**SwarmUI sidecars** are opt-in (default off):

```bash
./run.sh --cli --write-swarm …           # downloads also write *.swarm.json
# or WRITE_SWARM=1 in .env
```

With `--write-swarm`, new `.swarm.json` files include `modelspec.architecture` (mapped from Civit base model + type) so SwarmUI classifies LoRAs correctly (e.g. Anima → `anima/lora`).

To backfill / correct architecture on an existing tree (local `.cm-info.json` only — no API, no weight changes):

```bash
./run.sh --cli --fix-swarm-architecture --dry-run
./run.sh --cli --fix-swarm-architecture
```

GUI: **Write SwarmUI .swarm.json** on Main; **Refresh sidecars on heal** + **Heal library** on Logs.

What it does:

1. Scans `--out` for incomplete sidecars (missing ModelId / VersionId / BLAKE3)
2. Hashes those weights (BLAKE3), looks up `GET /api/v1/model-versions/by-hash/{hash}`  
   (falls back to existing `VersionId` when by-hash 404s — common for some hosts)
3. Rewrites `.cm-info.json` (always writing the computed local BLAKE3; sets `SourceUrl` when ids are known); writes `.swarm.json` only with `--write-swarm`; fetches a preview when missing
   Rewrites preserve the latest readable Stability Matrix 2.17 `User` block, including `Categories`, `ExcludeFromMetadataSearch` and unknown keys, plus `UserTitle` and `InferenceDefaults`. This includes category-only sidecars. Conflicting user settings on copies of the same publication prevent automatic consolidation.
4. With `--refresh-sidecars`, also re-fetches and rewrites complete installs that already have ModelId/VersionId
5. **Hash mismatch** (recorded or remote BLAKE3 ≠ file): existing weights are preserved unless replacement is explicitly authorized. Authorized replacements stage and verify the exact recorded file; they never replace it with unverified bytes or an unrelated primary variant. `remoteUnavailable` / `hashMismatchKept` / `hashUnresolved` stems are left alone.
6. Existing empty files are preserved without deletion authorization. Authorized repair keeps the sidecar until a verified re-download succeeds; supported weight formats are `.safetensors` / `.gguf` / `.sft` (never jpeg/zip fallbacks).
7. Orphan sidecars: Heal targets the recorded file. If its downloaded bytes disagree with the API digest, Heal marks the old sidecar `staleRemoteMeta` before making the weight visible. A failed repair can leave this flag in place to prevent automatic cleanup from treating the old metadata as proof. Deleting an orphan requires both `--purge-orphans` and `--allow-deletions`.
8. Verified clones, including renamed copies, are removed by default only when actual bytes and complete publisher/file identity match. Proven superseded same-item revisions are separate from duplicate cleanup. Use `--keep-old-versions` to archive revisions or `--no-library-cleanup` to disable both; unknown identity and distinct collection items stay.
9. A by-hash API response must contain a file with the exact local BLAKE3. If it only returns an associated version (for example a checkpoint associated with a VAE), heal keeps the weight and reports it unresolved; it never substitutes that version's primary file.
10. Local/private weights whose by-hash lookup **404s** get `CivitMatrix.hashUnresolved` so later heals do not re-query forever. Transport errors (429/timeouts) are not persisted; the next heal retries. `--refresh-sidecars` also retries `hashUnresolved`

The local index counts `.sft` weights the same as `.safetensors` / `.gguf`. If those files are ignored, catalog/heal treat complete installs as missing and re-download (or unique-stem) extra copies.

Normal batch runs also print a richer index line, e.g.  
`Local index: 7156 blake3, 7162 versions, 7163 stems (missingBlake3=7, orphanInfo=2)`.

## Security

- Keep API keys in `.env` only (gitignored)  
- Rotate keys if they leak  
- Details: [SECURITY.md](../SECURITY.md)

## Support

- [Linktree](https://linktr.ee/ArturoWolff)  
- [Ko-fi](https://ko-fi.com/arturowolff)

### Conservative maintenance (no weight changes)

Use this separate command when you want health checks and missing metadata filled
without requesting any duplicate cleanup or weight replacement:

```bash
python -m civitmatrix.maintenance /path/to/Models
python -m civitmatrix.maintenance /path/to/Models --civit --apply
```

The default is read-only. Multiple roots are accepted; directory symlinks are
followed once, including models stored on another drive. The command reports
broken links, empty weights, partial downloads, malformed sidecars, and invalid
SafeTensors dtype/shape sizes and data offsets. These are structural checks, not a full tensor
content or numerical-quality test. Legacy `.pth`, `.pt`, `.ckpt`, `.bin`, `.onnx`,
and `.gguf` files are inventoried without executing or unpickling them.

`--apply` adds missing `.cm-info.json` and `.swarm.json` metadata and fills empty
fields while preserving populated values. Non-Civit files receive available
embedded information and explicitly identified local filename/format/size facts;
unknown authors, Civit IDs, licenses, and base models are not invented. Embedded
hashes are not treated as whole-file hashes. Embedded Civit page references can
supply a source link without asserting an exact Civit file match.

`--civit` uses your existing `.env` settings to look up incomplete sidecars by a
computed whole-file BLAKE3. Only an exact API file-hash match supplies Civit IDs.
Existing hash or identity conflicts are reported and left untouched. API errors
remain retryable. Complete Civit records are not re-downloaded or rehashed.

Weights, duplicates, orphan files, and existing partial downloads are never
removed, moved, rewritten, or replaced by this command. Sidecar additions use an
atomic write with a concurrent-change check. Apply runs take CivitMatrix directory
locks. Keep other library writers idle during maintenance. Output is JSON Lines;
redirect it to `logs/maintenance.jsonl` for a local, gitignored record. A nonzero
exit means a scan error, empty weight, broken link, or metadata/hash conflict needs
attention. Review these before considering standard heal or any destructive action.
