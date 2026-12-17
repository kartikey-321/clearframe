# Clearframe

Remove the visible Google Flow watermark from video clips you own, and optionally upscale them to 720p or 1080p. Clearframe finds the mark, cleans every frame and keeps the original audio.

- **Frontend:** React 19, TypeScript, Vite and React Router (`frontend/`)
- **Backend:** FastAPI, SQLAlchemy, PostgreSQL, ffmpeg, numpy/scipy/Pillow, the inpainting engines (local LaMa via PyTorch, optional Google Gemini) and the enhancement models (Real-ESRGAN, GFPGAN) (`backend/`). OpenCV is used only by face restoration, to align faces and paste them back; the watermark remover does not use it.

## How it works

1. **The Flow sparkle is removed exactly.** The four-point sparkle that Flow / Veo adds is a fixed white shape blended at about 30% opacity. Its per-pixel coverage was measured from real clips and is stored in `backend/app/assets/flow_sparkle.npz`. For each video the app locates it, fits its centre, size and opacity, and then subtracts the overlay: `original = (shown − a·A·255) / (1 − a·A)`. No pixels are invented, so no ghost, outline or dot is left. This takes about 2 s per 8 s clip and uses no AI model. The fit is accepted only if the star's outline disappears into the surrounding scene; otherwise, or if you edit the mask by hand, the generic path below is used.
2. **Detect (other marks).** The detector samples frames and looks for edges that stay in the same place while the scene changes. It gives extra weight to the corners, because Flow usually puts the mark bottom-right. A second pass over every frame uses template matching to build the per-frame presence track (the blue bar in the editor), the motion offsets and an opacity estimate.
3. **Inpaint.** Only a crop around the mark is processed, so even 4K clips stay light on memory. The model fills *keyframes*:
   - **Local LaMa** is the default. It's the big-lama model, running with PyTorch on the Apple GPU (MPS), at about 1.2 s per keyframe on an M2. Nothing leaves the machine.
   - **Gemini** is optional, enabled with `INPAINT_ENGINE=gemini`, and used for Balanced and Studio. The masked area is painted magenta and Gemini fills it in. Outputs that change anything outside the mask are rejected, and those keyframes, along with any API errors, fall back to local LaMa.
   - **Tiers:** Fast uses a keyframe every 1 s, Balanced every 0.5 s, and Studio every 0.25 s. With Gemini, Balanced and Studio use every 2 s and 0.75 s, to limit API cost.
   - **Frames in between** take texture from the nearest model keyframes and lighting from the current frame. They also get a light temporal blend so they don't flicker.
4. **Enhance resolution (optional).** After a frame is cleaned it can be upscaled to 720p or 1080p. The short side becomes 720 or 1080 px, the aspect ratio is kept, and near-16:9 sources snap to 1280×720 / 1920×1080. This runs after cleaning, so the watermark models are not affected.
   - **Upscaler model.** There are two Real-ESRGAN models, both 4× followed by a resample to the exact target size:
     - **Fast** (default) is `realesr-animevideov3`, Real-ESRGAN's light video model with 16 layers. On real footage it rebuilds edges about as well as the full model, with slightly less fine texture.
     - **Best quality** is `realesr-general-x4v3`, the full real-world model with 32 layers. It has a **Detail strength** setting (Low / Medium / High) that blends in its weak-denoise twin (`realesr-general-wdn-x4v3`), the same way Real-ESRGAN's own `-dn` option works. Low is smoother with less compression noise; High keeps grain.
   - **Neural Engine.** On a Mac the upscaler runs on the Apple Neural Engine through Core ML (`coremltools`), in fp16, about 3× faster than the GPU through PyTorch. Core ML needs fixed input shapes, so frames are cut into equal overlapping tiles. A model is compiled once per video size and model choice, which takes about 5–10 s and is shown as "Preparing the upscaler". It is then cached in `backend/models/coreml/`. If Core ML fails, the job falls back to PyTorch on the GPU.
   - **Speed** on an M2, per frame:

     | | Fast | Best | Old GPU path (Best) |
     | --- | --- | --- | --- |
     | 480p → 1080p | 0.18 s | 0.27 s | 0.84 s |
     | 720p → 1080p | 0.50 s | 0.80 s | 2.0 s |

     A 4 s, 30 fps 480p clip upscales to 1080p in about 27 s with Fast (it took 169 s on the old GPU path).
   - **Restore faces** (off by default, because it adds about 0.7 s for every frame with a face) uses RetinaFace (facexlib) to find faces in the cleaned frame. GFPGAN v1.4 restores each aligned 512×512 face, which is then blended into the upscaled frame. Detection jitter is smoothed between frames and GFPGAN's noise is fixed, so faces don't shimmer. GFPGAN's network is re-implemented in `app/services/gfpgan_arch.py`, which avoids depending on `basicsr` (it no longer imports on current torchvision).
   - **Other resolutions:** an upscaled run also saves a cleaned copy at the original size. Smaller sizes, such as 720p from a 1080p result, are made on request by downscaling the result with ffmpeg, which takes a few seconds and costs no extra credits.
   - **Cost:** 2 credits per minute for 720p and 3 for 1080p, on top of the cleaning tier.
5. **Export.** Frames are piped back through ffmpeg, which re-encodes to the source format (or H.264 / HEVC). The audio stream is copied untouched whenever the container allows.

Invisible provenance data such as SynthID is not touched. Media files are deleted 24 hours after processing finishes.

## Prerequisites (macOS)

```bash
brew install postgresql@16 uv ffmpeg node
./scripts/download_models.sh   # LaMa + Real-ESRGAN + GFPGAN/RetinaFace, ~645 MB, checksum-verified
                               # (--no-faces skips the two face models, ~440 MB)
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

Inpainting works out of the box with the local LaMa model; no API key is needed. To use Gemini for Balanced and Studio, set `INPAINT_ENGINE=gemini` and a `GEMINI_API_KEY` from [Google AI Studio](https://aistudio.google.com/apikey). Gemini's image models need billing enabled, because the free-tier quota for them is 0.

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
| `INPAINT_ENGINE` | `lama` | `lama` (local) or `gemini` for Balanced/Studio; Fast always uses local LaMa |
| `LAMA_DEVICE` | `auto` | `mps` (Apple GPU), `cpu`, or `auto` |
| `LAMA_MAX_SIDE` | `768` | Crops larger than this are downscaled before going into LaMa |
| `MODELS_DIR` | `backend/models` | Where the upscaling and face models are read from |
| `ENHANCE_DEVICE` | `auto` | `auto` (Apple GPU if available), `mps` or `cpu` for face restoration and the PyTorch upscaler fallback |
| `ENHANCE_BACKEND` | `auto` | `auto` runs the upscaler on the Neural Engine via Core ML on a Mac; `torch` forces PyTorch |
| `GEMINI_API_KEY` | empty | Needed only when `INPAINT_ENGINE=gemini` |
| `GEMINI_IMAGE_MODEL` | `gemini-2.5-flash-image` | Model for Balanced |
| `GEMINI_STUDIO_MODEL` | `gemini-2.5-flash-image` | Model for Studio and flagged-frame re-runs |
| `MONTHLY_CREDIT_LIMIT` | `60` | Credits per calendar month (Fast 1, Balanced 2, Studio 5 per minute of video; upscaling adds 2 for 720p or 3 for 1080p) |
| `MAX_UPLOAD_MB` | `2048` | Upload size limit |
| `FILE_TTL_HOURS` | `24` | Media retention |

## Scope notes

- Single local user, with no login. Credits are tracked in Postgres.
- **Paste a link** imports a direct video link (`…/clip.mp4`) or a public Google Drive share link. Links that need a sign-in, such as Google Flow project pages, can't be fetched, so download the clip and upload it instead. The importer refuses addresses on this machine or the local network.
- These features appear in the UI but are disabled: "Copy link", "Save to Drive" and the "Other formats" exports. The H.264 / HEVC choice in the editor's **Format** menu does work, and so do the "Other resolutions" exports after an upscale.
- Jobs run one at a time on a background thread. A job interrupted by a server restart is marked failed, and its credits are refunded.

## API

| Method | Path | |
| --- | --- | --- |
| `POST` | `/api/projects` | Upload a video (multipart `file`, optional `enhance` = `720p` / `1080p`), then detection starts |
| `POST` | `/api/projects/from-url` | Import from a link (`{"url": …, "enhance": …}`), then detection starts |
| `GET` | `/api/projects` / `/api/projects/{id}` | List or read projects (poll this for progress) |
| `PATCH` | `/api/projects/{id}/settings` | Change model, mask padding, audio, format, or enhancement (`enhance`, `upscaler` = `fast` / `best`, `restore_faces`, `detail`) |
| `POST` | `/api/projects/{id}/detect` | Re-run auto-detect |
| `GET/PUT` | `/api/projects/{id}/mask` | Read or replace the mask (PNG) |
| `POST` | `/api/projects/{id}/preview` | Clean a 5-second preview from `start` |
| `POST` | `/api/projects/{id}/process` | Charge credits and clean the full video |
| `POST` | `/api/projects/{id}/cancel` | Stop a queued or running clean (credits are refunded; the previous result, if any, is kept). Add `?preview=true` to stop a running preview |
| `POST` | `/api/projects/{id}/flag` | Re-run a time range with Studio at no extra cost |
| `GET` | `/api/projects/{id}/output?download=true` | Download the result |
| `POST` | `/api/projects/{id}/exports/{key}` | Prepare another resolution of an upscaled result (`720p` or `original`) |
| `GET` | `/api/projects/{id}/exports/{key}` | Download that resolution |
| `GET` | `/api/account`, `/api/usage` | Credits and history |
