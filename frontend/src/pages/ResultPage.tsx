import { ChevronLeft, ChevronsLeftRight, Download, Pause, Play, X } from 'lucide-react'
import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react'
import { Link, useParams } from 'react-router-dom'
import { Progress, Spinner } from '../components/common'
import { api, media, type ExportOption, type Project } from '../lib/api'
import { pLabel, upscaledTo } from '../lib/enhance'
import { bytes, clock } from '../lib/format'
import { refreshAccount, useAccount, useProject } from '../lib/hooks'

type Mode = 'slider' | 'side' | 'zoom'

export default function ResultPage() {
  const { id } = useParams<{ id: string }>()
  const { project: p, setProject, error } = useProject(id)
  const account = useAccount()

  useEffect(() => {
    if (p?.status && p.status !== 'processing') refreshAccount()
  }, [p?.status])

  if (!p) return <div style={{ padding: 40 }}>{error ?? 'Loading…'}</div>

  return (
    <div className="workspace">
      <header className="topbar">
        <Link to={`/projects/${p.id}`} className="icon-btn" aria-label="Back to editor">
          <ChevronLeft size={18} />
        </Link>
        <div className="title">{p.filename}</div>
        {p.status === 'done' && <span className="pill pill-green">Cleaned</span>}
        {upscaledTo(p) && <span className="pill pill-blue">Upscaled to {upscaledTo(p)}</span>}
        {p.status === 'processing' && <span className="pill pill-blue">Processing {Math.round(p.progress * 100)}%</span>}
        {p.status === 'failed' && <span className="pill pill-red">Failed</span>}
        <div className="spacer" />
        <Link to="/">New upload</Link>
      </header>
      <div className="workspace-body wide-panel">
        <section className="canvas-col">
          {p.status === 'done' ? (
            <Compare p={p} onFlagged={setProject} />
          ) : (
            <Pending p={p} onChange={setProject} />
          )}
        </section>
        <aside className="panel">
          <ResultPanel p={p} ttl={account?.file_ttl_hours ?? 24} onChange={setProject} />
        </aside>
      </div>
    </div>
  )
}

function Pending({ p, onChange }: { p: Project; onChange: (p: Project) => void }) {
  const [cancelling, setCancelling] = useState(false)
  const [cancelError, setCancelError] = useState<string | null>(null)
  if (p.status === 'failed')
    return (
      <div className="empty" style={{ margin: 'auto', maxWidth: 520 }}>
        <h2 style={{ color: 'var(--text)', marginBottom: 8 }}>Processing failed</h2>
        <p>{p.error}</p>
        <p>Any credits charged for this run were refunded.</p>
        <Link to={`/projects/${p.id}`}>Back to the editor</Link>
      </div>
    )
  if (p.status !== 'processing')
    return (
      <div className="empty" style={{ margin: 'auto', maxWidth: 520 }}>
        <h2 style={{ color: 'var(--text)', marginBottom: 8 }}>{cancelling ? 'Cancelled' : 'Not processed yet'}</h2>
        {cancelling && <p>The run was stopped and its credits were refunded.</p>}
        <Link to={`/projects/${p.id}`}>Back to the editor</Link>
      </div>
    )

  async function cancel() {
    setCancelling(true)
    setCancelError(null)
    try {
      onChange(await api.cancel(p.id))
    } catch (e) {
      setCancelling(false)
      setCancelError((e as Error).message)
    }
  }

  const stopping = cancelling || p.stage === 'Cancelling…'
  return (
    <div style={{ margin: 'auto', width: 420, textAlign: 'center' }}>
      <Spinner size={28} />
      <h2 style={{ margin: '14px 0 6px' }}>{p.estimate.target_width ? 'Cleaning and upscaling…' : 'Removing the watermark…'}</h2>
      <p style={{ color: 'var(--muted)', marginTop: 0 }}>{p.stage ?? 'Queued'}</p>
      <Progress value={p.progress} />
      <p style={{ color: 'var(--muted)', fontSize: 13 }}>{Math.round(p.progress * 100)}% · you can leave this page; it keeps running.</p>
      <button className="btn" onClick={cancel} disabled={stopping}>
        {stopping ? <Spinner size={14} /> : <X size={14} />} {stopping ? 'Cancelling…' : 'Cancel'}
      </button>
      {cancelError && <div className="note red" style={{ marginTop: 10 }}>{cancelError}</div>}
    </div>
  )
}

function Compare({ p, onFlagged }: { p: Project; onFlagged: (p: Project) => void }) {
  const [mode, setMode] = useState<Mode>('slider')
  const [split, setSplit] = useState(0.86)
  const [time, setTime] = useState(0)
  const [playing, setPlaying] = useState(false)
  const original = useRef<HTMLVideoElement>(null)
  const cleaned = useRef<HTMLVideoElement>(null)
  const stage = useRef<HTMLDivElement>(null)
  const dragging = useRef(false)
  const version = p.completed_at

  // keep the two videos in lockstep; "cleaned" is the clock
  useEffect(() => {
    let raf = 0
    const tick = () => {
      const a = cleaned.current
      const b = original.current
      if (a && b) {
        if (Math.abs(a.currentTime - b.currentTime) > 0.08) b.currentTime = a.currentTime
        setTime(a.currentTime)
      }
      raf = requestAnimationFrame(tick)
    }
    if (playing) raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [playing])

  function toggle() {
    const a = cleaned.current
    const b = original.current
    if (!a || !b) return
    if (a.paused) {
      b.currentTime = a.currentTime
      a.play()
      b.play()
    } else {
      a.pause()
      b.pause()
    }
  }

  function seek(f: number) {
    const t = Math.min(Math.max(f, 0), 1) * p.duration
    if (cleaned.current) cleaned.current.currentTime = t
    if (original.current) original.current.currentTime = t
    setTime(t)
  }

  function dragSplit(e: ReactPointerEvent) {
    if (!dragging.current || !stage.current) return
    const r = stage.current.getBoundingClientRect()
    setSplit(Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)))
  }

  const bbox = p.detection?.bbox
  const origin = bbox ? `${((bbox[0] + bbox[2] / 2) / p.width) * 100}% ${((bbox[1] + bbox[3] / 2) / p.height) * 100}%` : '85% 88%'
  const zoom = mode === 'zoom' ? { transform: 'scale(4)', transformOrigin: origin } : undefined
  const videoProps = { playsInline: true, muted: true, preload: 'auto' as const }
  const up = upscaledTo(p)
  const originalLabel = up ? `Original · ${pLabel(p.width, p.height)}` : 'Original'
  const cleanedLabel = up ? `Cleaned · ${up}` : 'Cleaned'

  const originalVideo = (
    <video ref={original} src={media.source(p.id)} {...videoProps} style={{ ...zoom, objectFit: 'fill' }} />
  )
  const cleanedVideo = (
    <video
      ref={cleaned}
      src={media.output(p.id, version)}
      {...videoProps}
      muted={false}
      onPlay={() => setPlaying(true)}
      onPause={() => setPlaying(false)}
      onEnded={() => {
        setPlaying(false)
        original.current?.pause()
      }}
      onTimeUpdate={(e) => !playing && setTime(e.currentTarget.currentTime)}
      style={{
        ...zoom,
        objectFit: 'fill',
        clipPath: mode === 'side' ? undefined : `inset(0 0 0 ${split * 100}%)`,
      }}
    />
  )

  return (
    <>
      <div className="compare-head">
        <h2>Compare before and after</h2>
        <div className="segmented" role="tablist">
          {(
            [
              ['slider', 'Slider'],
              ['side', 'Side by side'],
              ['zoom', 'Zoom 4×'],
            ] as const
          ).map(([m, label]) => (
            <button key={m} className={mode === m ? 'on' : ''} onClick={() => setMode(m)} role="tab" aria-selected={mode === m}>
              {label}
            </button>
          ))}
        </div>
      </div>

      <div className="stage-wrap">
        {mode === 'side' ? (
          <div className="side-by-side">
            <div className="stage" style={{ aspectRatio: `${p.width} / ${p.height}` }}>
              {originalVideo}
              <span className="badge" style={{ left: 14, top: 14 }}>
                {originalLabel}
              </span>
            </div>
            <div className="stage" style={{ aspectRatio: `${p.width} / ${p.height}` }}>
              {cleanedVideo}
              <span className="badge" style={{ left: 14, top: 14 }}>
                {cleanedLabel}
              </span>
            </div>
          </div>
        ) : (
          <div
            ref={stage}
            className="stage"
            style={{ aspectRatio: `${p.width} / ${p.height}`, height: '100%' }}
            onPointerMove={dragSplit}
            onPointerUp={() => (dragging.current = false)}
          >
            {originalVideo}
            {cleanedVideo}
            <span className="badge" style={{ left: 14, top: 14 }}>
              {originalLabel}
            </span>
            <span className="badge" style={{ right: 14, top: 14 }}>
              {cleanedLabel}
            </span>
            <div
              className="compare-split"
              style={{ left: `${split * 100}%` }}
              onPointerDown={(e) => {
                dragging.current = true
                stage.current?.setPointerCapture(e.pointerId)
              }}
            >
              <div className="compare-handle">
                <ChevronsLeftRight size={18} />
              </div>
            </div>
          </div>
        )}
      </div>

      <div className="transport">
        <button className="play" onClick={toggle} aria-label={playing ? 'Pause' : 'Play'}>
          {playing ? <Pause size={16} fill="currentColor" /> : <Play size={16} fill="currentColor" />}
        </button>
        <div
          className="scrub"
          onPointerDown={(e) => {
            const r = e.currentTarget.getBoundingClientRect()
            seek((e.clientX - r.left) / r.width)
          }}
        >
          <div style={{ width: `${(time / Math.max(p.duration, 0.001)) * 100}%` }} />
        </div>
        <span className="time">
          {clock(time, true)} / {clock(p.duration, true)}
        </span>
      </div>

      <FlagBar p={p} time={time} onFlagged={onFlagged} />
    </>
  )
}

function FlagBar({ p, time, onFlagged }: { p: Project; time: number; onFlagged: (p: Project) => void }) {
  const [open, setOpen] = useState(false)
  const [range, setRange] = useState({ start: 0, end: 0 })
  const [error, setError] = useState<string | null>(null)
  const [sending, setSending] = useState(false)

  function openForm() {
    setRange({ start: Math.max(0, +(time - 1).toFixed(1)), end: Math.min(p.duration, +(time + 1).toFixed(1)) })
    setError(null)
    setOpen(true)
  }

  async function submit() {
    setSending(true)
    try {
      onFlagged(await api.flag(p.id, range.start, range.end))
      setOpen(false)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setSending(false)
    }
  }

  if (!open)
    return (
      <div className="flag-bar">
        <span>Spotted a smudge? Flag the frames and we will re-run them with the Studio model at no extra cost.</span>
        <button className="btn" onClick={openForm}>
          Flag frames
        </button>
      </div>
    )

  return (
    <div className="flag-bar">
      <div className="flag-form">
        Re-run from
        <input type="number" step={0.1} min={0} max={p.duration} value={range.start} onChange={(e) => setRange({ ...range, start: +e.target.value })} />
        s to
        <input type="number" step={0.1} min={0} max={p.duration} value={range.end} onChange={(e) => setRange({ ...range, end: +e.target.value })} />
        s with Studio
        {error && <span className="danger">{error}</span>}
      </div>
      <div style={{ display: 'flex', gap: 8 }}>
        <button className="btn" onClick={() => setOpen(false)}>
          Cancel
        </button>
        <button className="btn btn-primary" onClick={submit} disabled={sending || range.end <= range.start}>
          Re-run frames
        </button>
      </div>
    </div>
  )
}

function ResultPanel({ p, ttl, onChange }: { p: Project; ttl: number; onChange: (p: Project) => void }) {
  const done = p.status === 'done'
  const ext = (p.output_ext ?? 'mp4').toUpperCase()
  const up = upscaledTo(p)
  return (
    <>
      <h3 style={{ fontSize: 19, marginBottom: 0 }}>{done ? 'Your clean video is ready' : 'Processing your video'}</h3>
      <div className="stat-grid">
        <div className="stat stat-lg">
          <div className="k">Frames cleaned</div>
          <div className="v">
            {done ? p.frames_cleaned : Math.round(p.progress * p.frame_count)} / {p.frame_count}
          </div>
        </div>
        <div className="stat stat-lg">
          <div className="k">Quality score</div>
          <div className="v">{p.quality_score != null && done ? Math.round(p.quality_score) : '—'}</div>
        </div>
        <div className="stat stat-lg">
          <div className="k">Resolution</div>
          <div className="v">{done && p.output_width ? `${p.output_width}×${p.output_height}` : `${p.width}×${p.height}`}</div>
          {up && (
            <div className="k" style={{ marginTop: 2 }}>
              from {p.width}×{p.height}
            </div>
          )}
        </div>
        <div className="stat stat-lg">
          <div className="k">File size</div>
          <div className="v">{done ? bytes(p.output_size_bytes) : '—'}</div>
        </div>
      </div>

      <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
        <a className={`btn btn-primary btn-lg btn-block${done ? '' : ' disabled'}`} href={done ? media.download(p.id) : undefined} aria-disabled={!done} style={done ? undefined : { opacity: 0.5, pointerEvents: 'none' }}>
          <Download size={17} /> Download {ext}
          {up ? ` · ${up}` : ''}
        </a>
        <div className="btn-pair">
          <button className="btn" disabled title="Coming soon">
            Copy link
          </button>
          <button className="btn" disabled title="Coming soon">
            Save to Drive
          </button>
        </div>
      </div>

      {done && p.exports.length > 0 && <OtherResolutions p={p} onChange={onChange} />}

      <div>
        <h3 style={{ fontSize: 14, marginBottom: 8 }}>Other formats</h3>
        <div className="formats">
          {['MP4 · HEVC · smaller file', 'MOV · ProRes 422', 'GIF · 720p preview'].map((f) => (
            <div className="format-row" key={f}>
              {f}
              <span style={{ color: 'var(--faint)' }} title="Coming soon">
                Soon
              </span>
            </div>
          ))}
        </div>
      </div>

      {done && p.engine?.includes('(fallback:') && (
        <div className="note">Some keyframes couldn't use Gemini and were filled by local LaMa instead.</div>
      )}
      {done && p.engine && (
        <div className="caption">
          Engine: {p.engine}
          {p.flagged_ranges.length > 0 && ` · ${p.flagged_ranges.length} flagged span(s) re-run with Studio`}
        </div>
      )}

      <p className="fineprint">
        Files are deleted from our servers after {ttl} hours. Invisible provenance data (e.g. SynthID) is not altered.
      </p>
    </>
  )
}

function OtherResolutions({ p, onChange }: { p: Project; onChange: (p: Project) => void }) {
  const [working, setWorking] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  async function exportOne(o: ExportOption) {
    setError(null)
    if (!o.ready) {
      setWorking(o.key)
      try {
        onChange(await api.makeExport(p.id, o.key))
      } catch (e) {
        setError((e as Error).message)
        return
      } finally {
        setWorking(null)
      }
    }
    window.location.href = media.exportFile(p.id, o.key)
  }

  return (
    <div>
      <h3 style={{ fontSize: 14, marginBottom: 8 }}>Other resolutions</h3>
      <div className="formats">
        {p.exports.map((o) => (
          <div className="format-row" key={o.key}>
            {o.label}
            <button className="link-btn" onClick={() => exportOne(o)} disabled={working !== null}>
              {working === o.key ? <Spinner size={13} /> : 'Export'}
            </button>
          </div>
        ))}
      </div>
      {error && <div className="note red" style={{ marginTop: 8 }}>{error}</div>}
    </div>
  )
}
