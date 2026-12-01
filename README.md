# Clearframe

Remove the visible Google Flow watermark from video clips you own. Clearframe finds the mark, cleans every frame and keeps the original audio.

- **Frontend:** React 19, TypeScript, Vite and React Router (`frontend/`)
- **Backend:** FastAPI, SQLAlchemy, PostgreSQL, OpenCV, ffmpeg and Google Gemini (`backend/`)

## How it works

1. **Detect.** The detector samples frames and looks for edges that stay in the same place while the scene changes. It gives extra weight to the corners, because Flow usually puts the mark bottom-right. A second pass over every frame uses template matching to build the per-frame presence track (the blue bar in the editor), the motion offsets and an opacity estimate.
2. **Inpaint.** Only a crop around the mark is processed, so even 4K clips stay light on memory.
   - **Fast** uses OpenCV Telea inpainting on each frame.
   - **Balanced / Studio** send a few keyframe crops to Gemini. The masked area is painted magenta, and Gemini is asked to fill it in. A sanity check rejects outputs that change anything outside the mask; those keyframes use OpenCV instead.
   - For the frames in between, the blend takes texture from the nearest Gemini keyframes and lighting from the current frame. It also blends lightly with the previous frame's output to stop flicker.
3. **Export.** Frames are piped back through ffmpeg, which re-encodes to the source format (or H.264 / HEVC). The audio stream is copied untouched whenever the container allows.

Invisible provenance data such as SynthID is not touched. Media files are deleted 24 hours after processing finishes.

## Prerequisites (macOS)

```bash
brew install postgresql@16 uv ffmpeg node
```

On this machine Postgres runs on port **5433**, because port 5432 is taken by another server. The setup was:

```bash
sed -i '' 's/^#\{0,1\}port = 5432/port = 5433/' /opt/homebrew/var/postgresql@16/postgresql.conf
brew services start postgresql@16
createdb -h localhost -p 5433 clearframe
createdb -h localhost -p 5433 clearframe_test   # for the API tests
```

## Setup

```bash
# backend
cd backend
cp .env.example .env        # then set DATABASE_URL and GEMINI_API_KEY
uv sync                     # Python 3.12 venv + deps

# frontend
cd ../frontend
npm install
```

`GEMINI_API_KEY` comes from [Google AI Studio](https://aistudio.google.com/apikey). Without a key, Balanced and Studio fall back to the local OpenCV fill, and the UI says so. You can change the image model with `GEMINI_IMAGE_MODEL` and `GEMINI_STUDIO_MODEL`.

The tables are created automatically the first time the API starts.

## Run

```bash
./scripts/dev.sh
```

Then open http://localhost:5173. The API runs on http://127.0.0.1:8000, with interactive docs at `/docs`. Vite proxies `/api` to the API.

## Tests

```bash
cd backend && uv run pytest        # engine tests + end-to-end API test (uses clearframe_test DB)
cd frontend && npm run build && npm run lint
```

`uv run python -m tests.make_sample out.mp4 --width 1920 --height 1080` generates a synthetic clip with a Flow-style mark, so you can test without a real clip.

## Configuration (`backend/.env`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | none | `postgresql+psycopg://USER@localhost:5433/clearframe` |
| `GEMINI_API_KEY` | empty | Turns on Gemini fills for Balanced and Studio |
| `GEMINI_IMAGE_MODEL` | `gemini-2.5-flash-image` | Model for Balanced |
| `GEMINI_STUDIO_MODEL` | `gemini-2.5-flash-image` | Model for Studio and flagged-frame re-runs |
| `MONTHLY_CREDIT_LIMIT` | `60` | Credits per calendar month (Fast 1, Balanced 2, Studio 5 per minute of video) |
| `MAX_UPLOAD_MB` | `2048` | Upload size limit |
| `FILE_TTL_HOURS` | `24` | Media retention |

## Scope notes

- Single local user, with no login. Credits are tracked in Postgres.
- These features appear in the UI but are disabled: "Paste a link", "Copy link", "Save to Drive" and the "Other formats" exports. The H.264 / HEVC choice in the editor's **Format** menu does work.
- Jobs run one at a time on a background thread. A job interrupted by a server restart is marked failed, and its credits are refunded.

## API

| Method | Path | |
| --- | --- | --- |
| `POST` | `/api/projects` | Upload a video (multipart `file`, `rights_confirmed=true`), then detection starts |
| `GET` | `/api/projects` / `/api/projects/{id}` | List or read projects (poll this for progress) |
| `PATCH` | `/api/projects/{id}/settings` | Change model, mask padding, audio, resolution or format |
| `POST` | `/api/projects/{id}/detect` | Re-run auto-detect |
| `GET/PUT` | `/api/projects/{id}/mask` | Read or replace the mask (PNG) |
| `POST` | `/api/projects/{id}/preview` | Clean a 5-second preview from `start` |
| `POST` | `/api/projects/{id}/process` | Charge credits and clean the full video |
| `POST` | `/api/projects/{id}/flag` | Re-run a time range with Studio at no extra cost |
| `GET` | `/api/projects/{id}/output?download=true` | Download the result |
| `GET` | `/api/account`, `/api/usage` | Credits and history |
