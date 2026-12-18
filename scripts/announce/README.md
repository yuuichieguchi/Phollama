# Release Announcement Assets

Reusable release-announcement renderers for X and SNS posts.
These scripts are separate from `scripts/demo-video.sh`, which records strict `1.0x` real-time terminal benchmarks for `assets/phollama-demo.gif`.

## Release Summary Card GIF (`announce-card.sh`)

Generates a supersampled `864x1080` (2x internal capture downscaled via Lanczos) animated GIF plus companion MP4 from a JSON config.

### Quick Start for Future Releases (Comparison Mode)

`scripts/announce/card-template.json` comes pre-seeded with `v0.8.2`'s official cold 3-turn Apple M1 Pro 32 GB metrics (`2.90 tok/s` decode, `36.95 s` prefill) as the baseline for `v0.8.3+`:

```bash
cp scripts/announce/card-template.json scripts/announce/card-v0.8.3.json
# Edit scripts/announce/card-v0.8.3.json with your verbatim cold 3-turn gate numbers and fixes
./scripts/announce-card.sh scripts/announce/card-v0.8.3.json
```

Outputs are written by default to `dist/announce/phollama-v<VER>-x-announce.gif` and `dist/announce/phollama-v<VER>-x-announce.mp4`.
When no config argument is passed, `scripts/announce-card.sh` automatically selects the highest semver `scripts/announce/card-v*.json` file.

### CLI Options

- `--config <path>` (or positional `<path>`): Card JSON config path.
- `--out-gif <path>`: Output GIF path override.
- `--out-mp4 <path>`: Output MP4 path override.
- `--fps <int>`: Frame rate override (default: `20`).
- `--duration <sec>`: Animation duration override in seconds (default: `11.0`).
- `--no-mp4`: Skip companion MP4 generation.
- Environment overrides: `CHROME_BIN` and `FFMPEG_BIN`.

### Card JSON Schema Summary

- `hero`: `eyebrow`, `statusPill`, `versionPrefix`, `headline`, `highlightPill`, and `spec` (`kicker`, `title`, `lines[]`).
- `sectionBar`: `left` and `right` header labels above the Bento grid.
- `cards[]`:
  - `type: "bars"` with `compare` (recommended for `v0.8.3+`): Supply `compare: { prevLabel, prevValue, newLabel, newValue, decimals, unit, higherIsBetter, tone }` and `"badge": { "text": "auto" }`. The renderer automatically computes bar widths, animated counter interpolation, and the `X.XXx FASTER` badge. Also accepts optional `chips[]`, `okPills[]`, and `note`.
  - `type: "bars"` with explicit `bars[]` (e.g., per-turn breakdown when no prior release baseline exists, as in `card-v0.8.2.json`): Each bar supports `label`, `valueText`, optional animated `startNum`/`endNum`/`decimals`/`unit`, `pct` or `startPct`/`endPct`, `tone`, and `strong`.
  - `type: "memory"`: Supports `bar`, `stats[]` (`label`, `value`), and `banner` (`left`, `right`).
  - `type: "checklist"`: Supports `items[]` (`name`, `detail`) with staggered check-in animations.
- Badge tones: `"blue"`, `"emerald"`, `"orange"`. Bar fill tones: `"blue"`, `"emerald"`, `"sky"`, `"gray"`.
- `footer`: `command`, `typingWindow` (`[startSec, endSec]`), `cursorStopSec`, `platforms`, `leftMeta`, and `rightMeta`.

All benchmark metrics placed in `card-v<VER>.json` must match the verbatim output of the official cold 3-turn `--tui` gate.

## Web UI Chat Overview Video & README GIF (`announce-video.sh`)

Renders a 1080p MP4 (and optional adaptive `<= 6 MiB` GIF via `--out-gif`) featuring the embedded Web UI camera pan-and-zoom walkthrough (`scripts/announce/render-webui-chat.mjs`):

```bash
./scripts/announce-video.sh scripts/announce/v0.8.2.json --out-gif assets/phollama-demo.gif
```
