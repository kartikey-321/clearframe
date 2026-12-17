import { Brush, Check, ChevronLeft, Eraser, Pause, Play, SquareDashed, Star, X } from 'lucide-react'
import { useCallback, useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { Progress, Spinner } from '../components/common'
import { api, ApiError, media, type Enhance, type ModelTier, type Project, type ProjectSettings, type UpscaleModel } from '../lib/api'
import { DETAIL_LEVELS, detailLevel, pLabel, targetSize } from '../lib/enhance'
import { clock, credits, duration } from '../lib/format'
import { refreshAccount, useAccount, useProject } from '../lib/hooks'

type Tool = 'auto' | 'box' | 'brush' | 'erase'
type Pt = { x: number; y: number }

const MASK_RGB = [123, 156, 255] as const
const MODELS: { id: ModelTier; name: string; desc: string; rate: string }[] = [
  { id: 'fast', name: 'Fast', desc: 'Local LaMa · keyframe every 1 s', rate: '1 cr/min' },
  { id: 'balanced', name: 'Balanced', desc: 'Temporal fill · no flicker', rate: '2 cr/min' },
  { id: 'studio', name: 'Studio', desc: 'Dense keyframes · best on textures', rate: '5 cr/min' },
]

export default function EditorPage() {
  const { id } = useParams<{ id: string }>()
  const navigate = useNavigate()
  const { project, setProject, error, reload } = useProject(id)
  const account = useAccount()

  if (error && !project) return <CenterMessage title="Couldn't load project" body={error} />
  if (!project) return <CenterMessage title="Loading…" />
  if (project.status === 'expired')
    return <CenterMessage title="This project has expired" body="Files are deleted from our servers after 24 hours." />

  return (
    <Editor
      key={project.id}
      project={project}
      setProject={setProject}
      reload={reload}
      engine={account?.inpaint_engine ?? 'lama'}
      lamaReady={account?.lama_ready ?? true}
      enhanceReady={account?.enhance_ready ?? true}
      facesReady={account?.faces_ready ?? true}
      onProcessed={() => navigate(`/projects/${project.id}/result`)}
    />
  )
}

function CenterMessage({ title, body }: { title: string; body?: string }) {
  return (
    <div style={{ display: 'grid', placeItems: 'center', height: '100vh', textAlign: 'center' }}>
      <div>
        <h2>{title}</h2>
        {body && <p style={{ color: 'var(--muted)' }}>{body}</p>}
        <Link to="/">Back to uploads</Link>
      </div>
    </div>
  )
}

interface EditorProps {
  project: Project
  setProject: (p: Project) => void
  reload: () => void
  engine: 'lama' | 'gemini'
  lamaReady: boolean
  enhanceReady: boolean
  facesReady: boolean
  onProcessed: () => void
}

function Editor({ project: p, setProject, reload, engine, lamaReady, enhanceReady, facesReady, onProcessed }: EditorProps) {
  const video = useRef<HTMLVideoElement>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const [tool, setTool] = useState<Tool>('auto')
  const [brush, setBrush] = useState(() => Math.max(8, Math.round(p.width / 80)))
  const [time, setTime] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [selectRect, setSelectRect] = useState<{ a: Pt; b: Pt } | null>(null)
  const [showPreview, setShowPreview] = useState(false)
  const [previewVersion, setPreviewVersion] = useState(0)
  const [busyAction, setBusyAction] = useState<string | null>(null)
  const [actionError, setActionError] = useState<string | null>(null)
  const [settings, setSettings] = useState<ProjectSettings>(p.settings)
  const drawing = useRef<{ last: Pt; start: Pt } | null>(null)
  const previewRequested = useRef(false)

  const detecting = p.status === 'detecting' || p.status === 'uploaded'
  const processing = p.status === 'processing'
  const editable = !detecting && !processing
  const det = p.detection

  // ---------------------------------------------------------------- mask load / save
  const loadMask = useCallback(async () => {
    const c = canvas.current
    if (!c) return
    const img = new Image()
    img.src = media.mask(p.id, Date.now())
    try {
      await img.decode()
    } catch {
      c.getContext('2d')!.clearRect(0, 0, c.width, c.height)
      return
    }
    const off = document.createElement('canvas')
    off.width = c.width
    off.height = c.height
    const octx = off.getContext('2d', { willReadFrequently: true })!
    octx.drawImage(img, 0, 0, c.width, c.height)
    const data = octx.getImageData(0, 0, c.width, c.height)
    const px = data.data
    for (let i = 0; i < px.length; i += 4) {
      const on = px[i]! > 127
      px[i] = MASK_RGB[0]
      px[i + 1] = MASK_RGB[1]
      px[i + 2] = MASK_RGB[2]
      px[i + 3] = on ? 255 : 0
    }
    c.getContext('2d')!.putImageData(data, 0, 0)
  }, [p.id])

  const maskKey = `${p.status}|${det?.source}|${det?.bbox.join(',')}`
  useEffect(() => {
    if (!detecting) loadMask()
  }, [maskKey, detecting, loadMask])

  async function saveMask() {
    const c = canvas.current
    if (!c) return
    const blob = await new Promise<Blob | null>((r) => c.toBlob(r, 'image/png'))
    if (!blob) return
    try {
      setProject(await api.saveMask(p.id, blob))
    } catch (e) {
      setActionError((e as Error).message)
    }
  }

  // ---------------------------------------------------------------- drawing
  function toCanvas(e: ReactPointerEvent): Pt {
    const r = canvas.current!.getBoundingClientRect()
    return { x: ((e.clientX - r.left) / r.width) * p.width, y: ((e.clientY - r.top) / r.height) * p.height }
  }

  function stroke(a: Pt, b: Pt) {
    const ctx = canvas.current!.getContext('2d')!
    ctx.globalCompositeOperation = tool === 'erase' ? 'destination-out' : 'source-over'
    ctx.strokeStyle = ctx.fillStyle = `rgb(${MASK_RGB.join(',')})`
    ctx.lineWidth = brush
    ctx.lineCap = ctx.lineJoin = 'round'
    ctx.beginPath()
    ctx.moveTo(a.x, a.y)
    ctx.lineTo(b.x, b.y)
    ctx.stroke()
    ctx.globalCompositeOperation = 'source-over'
  }

  function onPointerDown(e: ReactPointerEvent) {
    if (!editable || tool === 'auto') return
    e.currentTarget.setPointerCapture(e.pointerId)
    video.current?.pause()
    const pt = toCanvas(e)
    drawing.current = { last: pt, start: pt }
    if (tool === 'box') setSelectRect({ a: pt, b: pt })
    else stroke(pt, pt)
  }

  function onPointerMove(e: ReactPointerEvent) {
    if (!drawing.current) return
    const pt = toCanvas(e)
    if (tool === 'box') setSelectRect({ a: drawing.current.start, b: pt })
    else stroke(drawing.current.last, pt)
    drawing.current.last = pt
  }

  function onPointerUp(e: ReactPointerEvent) {
    if (!drawing.current) return
    const start = drawing.current.start
    drawing.current = null
    if (tool === 'box') {
      const end = toCanvas(e)
      setSelectRect(null)
      const x = Math.min(start.x, end.x)
      const y = Math.min(start.y, end.y)
      const w = Math.abs(end.x - start.x)
      const h = Math.abs(end.y - start.y)
      if (w < 4 || h < 4) return
      const ctx = canvas.current!.getContext('2d')!
      ctx.clearRect(0, 0, p.width, p.height)
      ctx.fillStyle = `rgb(${MASK_RGB.join(',')})`
      ctx.fillRect(x, y, w, h)
    }
    saveMask()
  }

  // ---------------------------------------------------------------- playback
  useEffect(() => {
    if (!playing) return
    let raf = 0
    const tick = () => {
      if (video.current) setTime(video.current.currentTime)
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [playing])

  function togglePlay() {
    const v = video.current
    if (!v) return
    if (v.paused) v.play()
    else v.pause()
  }

  function seek(fraction: number) {
    const v = video.current
    if (!v) return
    const t = Math.min(Math.max(fraction, 0), 1) * p.duration
    v.currentTime = t
    setTime(t)
  }

  // ---------------------------------------------------------------- actions
  async function patchSettings(patch: Partial<ProjectSettings>) {
    setSettings((s) => ({ ...s, ...patch }))
    try {
      setProject(await api.updateSettings(p.id, patch))
    } catch (e) {
      setActionError((e as Error).message)
    }
  }

  const paddingTimer = useRef<number | undefined>(undefined)
  function onPadding(v: number) {
    setSettings((s) => ({ ...s, mask_padding: v }))
    window.clearTimeout(paddingTimer.current)
    paddingTimer.current = window.setTimeout(() => patchSettings({ mask_padding: v }), 300)
  }

  async function run(label: string, fn: () => Promise<Project>) {
    setBusyAction(label)
    setActionError(null)
    try {
      setProject(await fn())
      reload()
    } catch (e) {
      setActionError(e instanceof ApiError ? e.message : String(e))
    } finally {
      setBusyAction(null)
    }
  }

  async function autoDetect() {
    setTool('auto')
    await run('detect', () => api.detect(p.id))
  }

  async function preview() {
    video.current?.pause()
    previewRequested.current = true
    setShowPreview(false)
    await run('preview', () => api.preview(p.id, time))
  }

  async function cancelPreview() {
    previewRequested.current = false
    await run('cancel-preview', () => api.cancel(p.id, true))
  }

  useEffect(() => {
    if (previewRequested.current && p.preview_status === 'done') {
      previewRequested.current = false
      setPreviewVersion(Date.now())
      setShowPreview(true)
    }
  }, [p.preview_status])

  async function process() {
    setBusyAction('process')
    setActionError(null)
    try {
      await api.process(p.id)
      refreshAccount()
      onProcessed()
    } catch (e) {
      setActionError((e as Error).message)
      setBusyAction(null)
    }
  }

  // ---------------------------------------------------------------- render
  const frame = Math.min(p.frame_count, Math.floor(time * p.fps) + 1)
  const aspect = `${p.width} / ${p.height}`
  const bbox = det?.bbox
  const previewBusy = p.preview_status === 'processing'
  const target = targetSize(p.width, p.height, settings.enhance ?? 'original')
  const est = p.estimate

  return (
    <div className="workspace">
      <header className="topbar">
        <Link to="/" className="icon-btn" aria-label="Back">
          <ChevronLeft size={18} />
        </Link>
        <div>
          <div className="title">{p.filename}</div>
          <div className="meta">
            {p.width}×{p.height} · {Math.round(p.fps)} fps · {clock(p.duration)} · {p.frame_count} frames
          </div>
        </div>
        <div className="spacer" />
        <DetectionChip p={p} />
        {p.status === 'done' && (
          <Link className="btn" to={`/projects/${p.id}/result`}>
            View result
          </Link>
        )}
        {previewBusy ? (
          <>
            <span className="pill pill-lg pill-blue">
              <Spinner size={13} /> Preview {Math.round(p.preview_progress * 100)}%
            </span>
            <button className="btn" onClick={cancelPreview} disabled={busyAction !== null}>
              <X size={14} /> Cancel preview
            </button>
          </>
        ) : (
          <button className="btn" onClick={preview} disabled={!editable || !det || busyAction !== null}>
            Preview 5 s
          </button>
        )}
        <button className="btn btn-primary" onClick={process} disabled={!editable || !det || busyAction !== null}>
          {busyAction === 'process' ? <Spinner size={14} /> : null}
          {target ? `Clean & upscale to ${pLabel(target[0], target[1])}` : 'Remove watermark'}
        </button>
      </header>

      <div className="workspace-body">
        <section className="canvas-col">
          <div className="toolbar">
            <button className={`tool${tool === 'auto' ? ' active' : ''}`} onClick={autoDetect} disabled={!editable}>
              <Star size={15} /> Auto-detect
            </button>
            <button className={`tool${tool === 'box' ? ' active' : ''}`} onClick={() => setTool('box')} disabled={!editable}>
              <SquareDashed size={15} /> Box select
            </button>
            <button
              className={`tool${tool === 'brush' ? ' active' : ''}`}
              onClick={() => setTool('brush')}
              disabled={!editable}
              title="Paint over anything else you want removed"
            >
              <Brush size={15} /> Brush
            </button>
            <button
              className={`tool${tool === 'erase' ? ' active' : ''}`}
              onClick={() => setTool('erase')}
              disabled={!editable}
              title="Shrinks the red mask. Only erase areas you want left untouched, not the watermark itself"
            >
              <Eraser size={15} /> Erase mask
            </button>
            {(tool === 'brush' || tool === 'erase') && (
              <label className="brush-size">
                Size
                <input
                  type="range"
                  className="range"
                  style={{ width: 110 }}
                  min={4}
                  max={Math.round(p.width / 12)}
                  value={brush}
                  onChange={(e) => setBrush(+e.target.value)}
                />
                {brush}px
              </label>
            )}
          </div>

          <div className="stage-wrap">
            <div className="stage" style={{ aspectRatio: aspect, height: '100%' }}>
              <video
                ref={video}
                src={media.source(p.id)}
                preload="auto"
                playsInline
                onPlay={() => setPlaying(true)}
                onPause={() => setPlaying(false)}
                onEnded={() => setPlaying(false)}
                onTimeUpdate={(e) => !playing && setTime(e.currentTarget.currentTime)}
              />
              <canvas
                ref={canvas}
                width={p.width}
                height={p.height}
                style={{ cursor: editable && tool !== 'auto' ? 'crosshair' : 'default', zIndex: 1 }}
                onPointerDown={onPointerDown}
                onPointerMove={onPointerMove}
                onPointerUp={onPointerUp}
              />
              {bbox && bbox[2] > 0 && !detecting && (
                <div
                  className="mark-box"
                  style={{
                    left: `${(bbox[0] / p.width) * 100}%`,
                    top: `${(bbox[1] / p.height) * 100}%`,
                    width: `${(bbox[2] / p.width) * 100}%`,
                    height: `${(bbox[3] / p.height) * 100}%`,
                  }}
                >
                  <span className="tag">{det?.source === 'manual' ? 'Mask · manual' : 'Mask · tracked'}</span>
                </div>
              )}
              {selectRect && (
                <div
                  className="select-rect"
                  style={{
                    left: `${(Math.min(selectRect.a.x, selectRect.b.x) / p.width) * 100}%`,
                    top: `${(Math.min(selectRect.a.y, selectRect.b.y) / p.height) * 100}%`,
                    width: `${(Math.abs(selectRect.b.x - selectRect.a.x) / p.width) * 100}%`,
                    height: `${(Math.abs(selectRect.b.y - selectRect.a.y) / p.height) * 100}%`,
                  }}
                />
              )}
              <span className="badge" style={{ left: 14, top: 14 }}>
                Frame {frame} / {p.frame_count}
              </span>
              {detecting && (
                <div className="stage-overlay">
                  <div style={{ width: 280 }}>
                    <Spinner size={22} />
                    <p>{p.stage ?? 'Locating the Flow mark'}…</p>
                    <Progress value={p.progress} />
                  </div>
                </div>
              )}
              {showPreview && (
                <div className="layer" style={{ zIndex: 6, background: '#000' }}>
                  <video
                    src={media.preview(p.id, previewVersion)}
                    autoPlay
                    loop
                    playsInline
                    controls={false}
                    style={{ objectFit: 'contain' }}
                  />
                  <span className="badge" style={{ left: 14, top: 14 }}>
                    Cleaned preview · {clock(p.preview_start, true)}–{clock(Math.min(p.duration, p.preview_start + 5), true)}
                  </span>
                  <button
                    className="icon-btn"
                    style={{ position: 'absolute', right: 14, top: 14, zIndex: 7, width: 34, height: 34 }}
                    onClick={() => setShowPreview(false)}
                    aria-label="Close preview"
                  >
                    <X size={16} />
                  </button>
                </div>
              )}
            </div>
          </div>

          <div className="transport">
            <button className="play" onClick={togglePlay} aria-label={playing ? 'Pause' : 'Play'}>
              {playing ? <Pause size={16} fill="currentColor" /> : <Play size={16} fill="currentColor" />}
            </button>
            <span className="time">
              {clock(time, true)} / {clock(p.duration, true)}
            </span>
            <Timeline p={p} time={time} onSeek={seek} />
          </div>
          <div className="caption">
            {det
              ? `Blue track = frames where the mark was found (${det.found_frames} of ${det.total_frames})`
              : 'Analysing frames…'}
          </div>
          {actionError && <div className="note red">{actionError}</div>}
          {p.status === 'failed' && p.error && <div className="note red">{p.error}</div>}
          {p.preview_status === 'failed' && p.preview_error && <div className="note red">Preview failed: {p.preview_error}</div>}
          {p.preview_status === 'done' && p.preview_error && (
            <div className="note">Preview finished with a fallback. {p.preview_error}.</div>
          )}
        </section>

        <aside className="panel">
          <div>
            <h3>Detection</h3>
            <div className="stat-grid">
              <Stat k="Position" v={det?.position ?? '—'} />
              <Stat k="Size" v={bbox ? `${bbox[2]}×${bbox[3]} px` : '—'} />
              <Stat k="Motion" v={det?.motion ?? '—'} />
              <Stat k="Opacity" v={det && det.opacity > 0 ? `~${Math.round(det.opacity * 100)}%` : '—'} />
            </div>
            <div style={{ marginTop: 14 }}>
              <div className="field-row" style={{ minHeight: 24 }}>
                <span className="field-label">Mask padding</span>
                <span className="field-label">{settings.mask_padding} px</span>
              </div>
              <input
                type="range"
                className="range"
                min={0}
                max={24}
                value={settings.mask_padding}
                disabled={!editable}
                onChange={(e) => onPadding(+e.target.value)}
              />
            </div>
          </div>

          <div>
            <h3>Inpainting model</h3>
            <div className="models">
              {MODELS.map((m) => (
                <button
                  key={m.id}
                  className={`model${settings.model === m.id ? ' selected' : ''}`}
                  onClick={() => patchSettings({ model: m.id })}
                  disabled={!editable}
                  aria-pressed={settings.model === m.id}
                >
                  <span className="radio" />
                  <span>
                    <div className="name">{m.name}</div>
                    <div className="desc">{m.desc}</div>
                  </span>
                  <span className="rate">{m.rate}</span>
                </button>
              ))}
            </div>
            <div className="caption" style={{ marginTop: 10 }}>
              Engine:{' '}
              {det?.method === 'exact'
                ? 'exact overlay removal for the Flow sparkle (no AI fill, runs locally)'
                : engine === 'gemini' && settings.model !== 'fast'
                ? 'Gemini keyframes (local LaMa as fallback)'
                : 'local LaMa on this Mac, no data leaves your machine'}
            </div>
            {!lamaReady && (
              <div className="note red" style={{ marginTop: 10 }}>
                LaMa model not found. Run <code>scripts/download_models.sh</code> and restart the API.
              </div>
            )}
          </div>

          <EnhanceCard
            p={p}
            settings={settings}
            editable={editable}
            enhanceReady={enhanceReady}
            facesReady={facesReady}
            onChange={patchSettings}
          />

          <div>
            <h3>Output</h3>
            <label className="field-row">
              <span className="field-label">Keep original audio</span>
              <input
                type="checkbox"
                checked={settings.keep_audio && p.has_audio}
                disabled={!p.has_audio || !editable}
                title={p.has_audio ? undefined : 'This video has no audio track'}
                onChange={(e) => patchSettings({ keep_audio: e.target.checked })}
              />
            </label>
            <div className="field-label" style={{ margin: '10px 0 8px' }}>
              Format
            </div>
            <select
              className="select"
              value={settings.format}
              disabled={!editable}
              onChange={(e) => patchSettings({ format: e.target.value as ProjectSettings['format'] })}
            >
              <option value="source">Same as source ({p.ext.toUpperCase()})</option>
              <option value="mp4_h264">MP4 · H.264</option>
              <option value="mp4_hevc">MP4 · HEVC (smaller)</option>
            </select>
          </div>

          <div className="estimate">
            Estimated cost
            <strong>
              {est.upscale_credits > 0
                ? `${credits(est.clean_credits)} + ${credits(est.upscale_credits)} upscale = ${credits(est.credits)}`
                : credits(est.credits)}{' '}
              credits · {duration(est.seconds)}
            </strong>
          </div>
        </aside>
      </div>
    </div>
  )
}

const ENHANCE_OPTIONS: { id: Enhance; name: string }[] = [
  { id: 'original', name: 'Original' },
  { id: '720p', name: '720p' },
  { id: '1080p', name: '1080p' },
]

interface EnhanceCardProps {
  p: Project
  settings: ProjectSettings
  editable: boolean
  enhanceReady: boolean
  facesReady: boolean
  onChange: (patch: Partial<ProjectSettings>) => void
}

const UPSCALE_MODELS: { id: UpscaleModel; name: string; hint: string }[] = [
  { id: 'fast', name: 'Fast', hint: 'Light video model · about 2× quicker' },
  { id: 'best', name: 'Best quality', hint: 'Full model · sharper fine detail' },
]

function EnhanceCard({ p, settings, editable, enhanceReady, facesReady, onChange }: EnhanceCardProps) {
  const chosen = settings.enhance ?? 'original'
  const target = targetSize(p.width, p.height, chosen)
  const scale = target ? (target[0] * target[1]) / (p.width * p.height) : 1
  return (
    <div className={`enhance-card${target ? ' active' : ''}`}>
      <div className="enhance-head">
        <h3>Enhance resolution</h3>
        <span className="pill pill-blue">AI upscale</span>
      </div>
      <div className="res-options">
        {ENHANCE_OPTIONS.map((o) => {
          const t = targetSize(p.width, p.height, o.id)
          const possible = o.id === 'original' || t !== null
          return (
            <button
              key={o.id}
              className={`res-opt${chosen === o.id ? ' selected' : ''}`}
              disabled={!editable || !possible}
              title={possible ? undefined : `This video is already ${pLabel(p.width, p.height)} or larger`}
              onClick={() => onChange({ enhance: o.id })}
              aria-pressed={chosen === o.id}
            >
              <span className="name">{o.name}</span>
              <span className="dims">{o.id === 'original' ? pLabel(p.width, p.height) : t ? `${t[0]}×${t[1]}` : 'n/a'}</span>
            </button>
          )
        })}
      </div>
      {target ? (
        <>
          <div className="upscale-line">
            {p.width}×{p.height} <span>→</span>{' '}
            <strong>
              {target[0]}×{target[1]} · {Number.isInteger(scale) ? scale : scale.toFixed(2)}× upscale
            </strong>
          </div>
          <div className="field-label" style={{ marginTop: 12 }}>
            Upscaler
          </div>
          <div className="res-options compact">
            {UPSCALE_MODELS.map((m) => (
              <button
                key={m.id}
                className={`res-opt${(settings.upscaler ?? 'fast') === m.id ? ' selected' : ''}`}
                disabled={!editable}
                onClick={() => onChange({ upscaler: m.id })}
                aria-pressed={(settings.upscaler ?? 'fast') === m.id}
              >
                <span className="name">{m.name}</span>
                <span className="dims">{m.hint}</span>
              </button>
            ))}
          </div>
          {settings.upscaler === 'best' && (
            <>
              <div className="field-label" style={{ marginTop: 12 }}>
                Detail strength
              </div>
              <div className="res-options compact">
                {DETAIL_LEVELS.map((l) => (
                  <button
                    key={l.value}
                    className={`res-opt${detailLevel(settings.detail ?? 0.5) === l.value ? ' selected' : ''}`}
                    disabled={!editable}
                    title={l.hint}
                    onClick={() => onChange({ detail: l.value })}
                    aria-pressed={detailLevel(settings.detail ?? 0.5) === l.value}
                  >
                    <span className="name">{l.name}</span>
                  </button>
                ))}
              </div>
            </>
          )}
          <label className="field-row" style={{ marginTop: 6 }}>
            <span className="field-label" title="Detects faces and restores them with GFPGAN while upscaling">
              Restore faces
            </span>
            <input
              type="checkbox"
              checked={settings.restore_faces && facesReady}
              disabled={!editable || !facesReady}
              title={facesReady ? undefined : 'Face models missing: run scripts/download_models.sh'}
              onChange={(e) => onChange({ restore_faces: e.target.checked })}
            />
          </label>
          <div className="caption">Slower: adds about 0.7 s for every frame that shows a face.</div>
          {!enhanceReady && (
            <div className="note red" style={{ marginTop: 10 }}>
              Upscaling model not found. Run <code>scripts/download_models.sh</code> and restart the API.
            </div>
          )}
        </>
      ) : (
        <div className="caption" style={{ marginTop: 10 }}>
          {chosen === 'original' ? 'Keeps the source resolution.' : `This video is already ${pLabel(p.width, p.height)}, so it isn't upscaled.`}{' '}
          Upscaling runs locally with Real-ESRGAN.
        </div>
      )}
    </div>
  )
}

function DetectionChip({ p }: { p: Project }) {
  if (p.status === 'detecting' || p.status === 'uploaded')
    return (
      <span className="pill pill-lg pill-blue">
        <Spinner size={13} /> Detecting… {Math.round(p.progress * 100)}%
      </span>
    )
  const det = p.detection
  if (!det) return null
  if (det.source === 'manual')
    return (
      <span className="pill pill-lg pill-green">
        <Check size={14} /> Mask set manually
      </span>
    )
  if (det.method === 'exact')
    return (
      <span
        className="pill pill-lg pill-green"
        title="The Flow sparkle is a known semi-transparent overlay, so it is subtracted exactly: no AI fill, no leftover mark. Editing the mask switches to AI inpainting."
      >
        <Check size={14} /> Flow sparkle found · exact removal
      </span>
    )
  if (p.status === 'needs_review' || det.confidence < 0.6)
    return (
      <span className="pill pill-lg pill-amber" title="Check the mask; adjust with Box select or Brush">
        Low confidence · {Math.round(det.confidence * 100)}% · check the mask
      </span>
    )
  return (
    <span className="pill pill-lg pill-green">
      <Check size={14} /> Watermark detected · {Math.round(det.confidence * 100)}% confidence
    </span>
  )
}

function Stat({ k, v }: { k: string; v: string }) {
  return (
    <div className="stat">
      <div className="k">{k}</div>
      <div className="v">{v}</div>
    </div>
  )
}

function Timeline({ p, time, onSeek }: { p: Project; time: number; onSeek: (f: number) => void }) {
  const track = useRef<HTMLCanvasElement>(null)
  const dragging = useRef(false)
  const presence = p.detection?.presence ?? ''

  useEffect(() => {
    const c = track.current
    if (!c) return
    const w = (c.width = c.clientWidth * devicePixelRatio)
    const h = (c.height = c.clientHeight * devicePixelRatio)
    const ctx = c.getContext('2d')!
    ctx.clearRect(0, 0, w, h)
    if (!presence) return
    ctx.fillStyle = '#7b9cff'
    const n = presence.length
    let run = -1
    for (let i = 0; i <= n; i++) {
      const on = presence[i] === '1'
      if (on && run < 0) run = i
      if (!on && run >= 0) {
        ctx.fillRect((run / n) * w, 0, Math.max(1, ((i - run) / n) * w), h)
        run = -1
      }
    }
  }, [presence])

  const frac = (e: ReactPointerEvent) => {
    const r = e.currentTarget.getBoundingClientRect()
    return (e.clientX - r.left) / r.width
  }

  return (
    <div
      className="timeline"
      onPointerDown={(e) => {
        dragging.current = true
        e.currentTarget.setPointerCapture(e.pointerId)
        onSeek(frac(e))
      }}
      onPointerMove={(e) => dragging.current && onSeek(frac(e))}
      onPointerUp={() => (dragging.current = false)}
    >
      <div className="filmstrip">
        {Array.from({ length: 12 }, (_, i) => (
          <img key={i} src={media.filmstrip(p.id, i)} alt="" draggable={false} onError={(e) => (e.currentTarget.style.opacity = '0')} />
        ))}
      </div>
      <div className="playhead" style={{ left: `${(time / Math.max(p.duration, 0.001)) * 100}%` }} />
      <canvas ref={track} className="presence" />
    </div>
  )
}
