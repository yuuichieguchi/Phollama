# Release Announcement Assets

Reusable release-announcement renderer for X and SNS posts.
This script is separate from `scripts/demo-video.sh`, which records strict `1.0x` real-time terminal benchmarks for `assets/phollama-demo.gif`.

## Web UI Chat Overview Video & README GIF (`announce-video.sh`)

Renders a 1080p MP4 (and optional adaptive `<= 6 MiB` GIF via `--out-gif`) featuring the embedded Web UI camera pan-and-zoom walkthrough (`scripts/announce/render-webui-chat.mjs`):

```bash
./scripts/announce-video.sh scripts/announce/v0.8.2.json --out-gif assets/phollama-demo.gif
```
