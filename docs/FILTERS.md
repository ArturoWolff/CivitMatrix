# Filters

## Available today

| Filter | How |
|--------|-----|
| Base model | `--base-model` / `BASE_MODEL` |
| Model type | `--type` / `MODEL_TYPE` |
| Sort | `--sort` / `SORT` |
| NSFW on/off | `--nsfw` / `--no-nsfw` / `NSFW` |
| Max NSFW level | `--max-nsfw-level N` (keep `nsfwLevel <= N`; missing level fails closed) |
| Match base version | `--match-base-version` (newest version whose `baseModel` equals the filter) |
| Base only | `--base-only` — every `modelVersions[].baseModel` must equal `--base-model` (drops multi-base) |
| Tag include / exclude | `--tag-include` / `--tag-exclude` (comma lists; empty include = any; empty exclude = none; both AND) |
| Category | `--category` (separate dim, not tags) |
| Users / creators | `--users` (comma allow-list; single user also sent to API) |
| Users deny | `--users-deny` (comma block-list) |
| Min downloads / likes | `--min-downloads` / `--min-likes` (`stats.downloadCount` / `thumbsUpCount`, `likeCount` fallback; `0` = no floor) |
| Updated date range | `--updated-from` / `--updated-to` (inclusive `YYYY-MM-DD` on last-updated day) |
| Format | `--format` SafeTensor / GGUF / All |
| Filter preset | `--filter-preset NAME` → `logs/filter-presets/NAME.json` |
| Job manifest | `--job-manifest` (UI selection + filters JSON) |
| Limit | `--limit N` |
| Concurrency | `--concurrency` |
| Retry failures | `--retry-failed` |
| Dry run | `--dry-run` |

UI Main view exposes the same filter dimensions (Populate preview + Start / Download all), plus Save/Load presets.

### Sort values

`Highest Rated` · `Most Downloaded` · `Newest` · `Most Liked` · `Most Discussed` · `Most Collected` · `Most Images` · `Oldest`

(Site Meilisearch labels like “Most Buzz” / “Relevancy” are **not** REST `--sort` values.)

### Model types (common)

`LORA` · `LoCon` · `DoRA` · `Checkpoint` · `VAE` · `TextualInversion` · `UNet` · `CLIP` · `CLIPVision` · `VisionLanguage` · `TextEncoder` · `LLM` · …

### Base models (examples)

`Anima` · `Flux.2` · `ZImageTurbo` · `SDXL` · `Pony` · … (live list from `/api/v1/enums` → `ActiveBaseModel`)

### Formats

`SafeTensor` accepts `.safetensors` and `.sft`; `GGUF` accepts `.gguf`. `All` accepts either, not arbitrary files. A missing filename, unsupported extension or conflicting format declaration disqualifies the file even under `All`. A missing declaration is fine when the filename identifies a supported format.

The base and format must match together. For example, a version with a primary SafeTensor and a second GGUF file uses the GGUF file for `--format GGUF`. A GGUF file on a different base does not satisfy an Anima-only selection.

### Version selection

In the UI, **Download all matching filters** means the whole matching catalog, not just the preview. For individual versions, turn it off, check the rows and choose **Latest** or **Pick**. An empty pick is not a request for Latest. Missing requested versions are reported rather than silently replaced with another version.

For CLI job manifests, a filters-only file still works. An explicit empty or malformed selection is not a shortcut for downloading the catalog.

Direct selections and retries fetch models by ID. CivitMatrix checks the returned model against the filters before downloading. A specific model type requires a matching `type`. A specific checkpoint subtype requires a Checkpoint with a matching `checkpointType`. With NSFW off, the API must explicitly return `nsfw: false`. A model filtered out at this step stays in the retry log if it was already retryable.

### Important nuance

`baseModels=Anima` (API) means “has **at least one** Anima version,” not “Anima-only.”  
With `--match-base-version` (default), CivitMatrix still downloads the newest **Anima** (or chosen base) version of that model.  
Use `--base-only` to drop models that also have other bases.

### Filter presets

JSON files under `logs/filter-presets/<name>.json` (safe names: alnum + `.` `_` `-`).

```bash
# after saving from the UI, or hand-writing JSON:
./run.sh --cli --filter-preset anima-sfw --dry-run --limit 5
```

CLI args / job manifest override preset fields when set.
