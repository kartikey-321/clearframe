import { Bell, Link2, Upload } from 'lucide-react'
import { useRef, useState, type DragEvent, type FormEvent } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { Progress, Spinner } from '../components/common'
import ProjectsTable from '../components/ProjectsTable'
import { api, type Enhance } from '../lib/api'
import { bytes } from '../lib/format'
import { useAccount, useDisplayName, useProjects } from '../lib/hooks'

const ACCEPT = '.mp4,.mov,.webm,video/mp4,video/quicktime,video/webm'
const EXT = /\.(mp4|mov|webm)$/i

const STEPS = [
  {
    kicker: '01 · Detect',
    title: 'Auto-locates the Flow mark',
    body: 'Tracks its position across every frame, even when it moves or fades.',
  },
  {
    kicker: '02 · Inpaint',
    title: 'AI fills the area',
    body: 'Temporal inpainting keeps texture and motion consistent, no flicker.',
  },
  {
    kicker: '03 · Enhance',
    title: 'Upscale to 720p or 1080p',
    body: 'AI super-resolution rebuilds fine detail instead of just stretching pixels.',
  },
  {
    kicker: '04 · Export',
    title: 'Original audio kept',
    body: 'Download in the original format or as MP4 (H.264 / HEVC).',
  },
]

const ENHANCE_CHOICES: { id: Enhance; label: string }[] = [
  { id: 'original', label: 'Keep original' },
  { id: '720p', label: '720p HD' },
  { id: '1080p', label: '1080p Full HD' },
]
const ENHANCE_KEY = 'clearframe.enhance'

function savedEnhance(): Enhance {
  const v = localStorage.getItem(ENHANCE_KEY)
  return v === '720p' || v === '1080p' ? v : 'original'
}

export default function UploadPage() {
  const navigate = useNavigate()
  const account = useAccount()
  const { initials } = useDisplayName()
  const { projects } = useProjects(5)
  const input = useRef<HTMLInputElement>(null)
  const abortRef = useRef<() => void>(() => {})
  const [linkMode, setLinkMode] = useState(false)
  const [link, setLink] = useState('')
  const [importing, setImporting] = useState(false)
  const [drag, setDrag] = useState(false)
  const [upload, setUpload] = useState<{ name: string; size: number; progress: number } | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [enhance, setEnhanceState] = useState<Enhance>(savedEnhance)

  function setEnhance(v: Enhance) {
    setEnhanceState(v)
    localStorage.setItem(ENHANCE_KEY, v)
  }

  const maxBytes = (account?.max_upload_mb ?? 2048) * 1024 * 1024

  async function start(file: File) {
    setError(null)
    if (!EXT.test(file.name)) return setError('Only MP4, MOV or WebM files are supported.')
    if (file.size > maxBytes) return setError(`That file is ${bytes(file.size)}; the limit is ${bytes(maxBytes)}.`)

    setUpload({ name: file.name, size: file.size, progress: 0 })
    const { promise, abort } = api.upload(file, (progress) => setUpload((u) => u && { ...u, progress }), enhance)
    abortRef.current = abort
    try {
      const project = await promise
      navigate(`/projects/${project.id}`)
    } catch (e) {
      setError((e as Error).message)
      setUpload(null)
    }
  }

  async function importLink(e: FormEvent) {
    e.preventDefault()
    const url = link.trim()
    if (!/^https?:\/\//i.test(url)) return setError('Paste a full link starting with http:// or https://')
    setError(null)
    setImporting(true)
    try {
      const project = await api.importLink(url, enhance)
      navigate(`/projects/${project.id}`)
    } catch (err) {
      setError((err as Error).message)
      setImporting(false)
    }
  }

  function onDrop(e: DragEvent) {
    e.preventDefault()
    setDrag(false)
    const file = e.dataTransfer.files[0]
    if (file && !upload && !importing) start(file)
  }

  return (
    <>
      <header className="page-head">
        <div>
          <h1>Remove a watermark, sharpen the picture</h1>
          <p>Upload a Google Flow clip. We find the mark, clean every frame, and can upscale it to 720p or 1080p.</p>
        </div>
        <div className="head-actions">
          <button className="icon-btn" aria-label="Notifications" title="No new notifications">
            <Bell size={18} />
          </button>
          <Link to="/settings" className="avatar" title="Settings">
            {initials}
          </Link>
        </div>
      </header>

      <section
        className={`dropzone${drag ? ' drag' : ''}`}
        onDragOver={(e) => {
          e.preventDefault()
          setDrag(true)
        }}
        onDragLeave={() => setDrag(false)}
        onDrop={onDrop}
      >
        <div className="dropzone-icon">
          <Upload size={26} />
        </div>
        {upload ? (
          <>
            <h2>Uploading {upload.name}</h2>
            <p className="hint">{bytes(upload.size)}</p>
            <div className="upload-progress">
              <div className="row">
                <span>{upload.progress < 1 ? 'Uploading…' : 'Reading video…'}</span>
                <span>{Math.round(upload.progress * 100)}%</span>
              </div>
              <Progress value={upload.progress} />
            </div>
            {upload.progress < 1 && (
              <button className="link-btn" style={{ marginTop: 16 }} onClick={() => abortRef.current()}>
                Cancel
              </button>
            )}
          </>
        ) : importing ? (
          <>
            <h2>Importing from link</h2>
            <p className="hint" style={{ maxWidth: 520, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
              {link.trim()}
            </p>
            <div className="upload-progress" style={{ display: 'flex', justifyContent: 'center', gap: 10, color: 'var(--text-2)' }}>
              <Spinner /> Downloading the video…
            </div>
          </>
        ) : (
          <>
            <h2>Drop your video here</h2>
            <p className="hint">MP4, MOV or WebM · up to 4K · max {bytes(maxBytes)}</p>
            {linkMode ? (
              <form className="link-form" onSubmit={importLink}>
                <Link2 size={17} className="link-icon" />
                <input
                  className="link-input"
                  type="url"
                  autoFocus
                  placeholder="https://… direct video link or public Google Drive link"
                  value={link}
                  onChange={(e) => setLink(e.target.value)}
                  aria-label="Video link"
                />
                <button className="btn btn-primary" type="submit" disabled={!link.trim()}>
                  Import
                </button>
                <button
                  className="btn"
                  type="button"
                  onClick={() => {
                    setLinkMode(false)
                    setError(null)
                  }}
                >
                  Cancel
                </button>
              </form>
            ) : (
              <div className="actions">
                <button className="btn btn-primary btn-lg" onClick={() => input.current?.click()}>
                  Choose file
                </button>
                <button className="btn btn-lg" onClick={() => setLinkMode(true)}>
                  Paste a link
                </button>
              </div>
            )}
            <div className="enhance-choice">
              <span>Enhance resolution</span>
              <div className="segmented" role="radiogroup" aria-label="Enhance resolution">
                {ENHANCE_CHOICES.map((c) => (
                  <button
                    key={c.id}
                    className={enhance === c.id ? 'on' : ''}
                    onClick={() => setEnhance(c.id)}
                    role="radio"
                    aria-checked={enhance === c.id}
                  >
                    {c.label}
                  </button>
                ))}
              </div>
            </div>
          </>
        )}
        {error && <div className="error-text">{error}</div>}
        <input
          ref={input}
          type="file"
          accept={ACCEPT}
          hidden
          onChange={(e) => {
            const f = e.target.files?.[0]
            e.target.value = ''
            if (f) start(f)
          }}
        />
      </section>

      <div className="steps">
        {STEPS.map((s) => (
          <div className="step" key={s.kicker}>
            <div className="kicker">{s.kicker}</div>
            <h3>{s.title}</h3>
            <p>{s.body}</p>
          </div>
        ))}
      </div>

      <div className="section-head">
        <h2>Recent projects</h2>
        <Link to="/projects">View all</Link>
      </div>
      {projects ? <ProjectsTable projects={projects} /> : <div className="empty">Loading…</div>}
    </>
  )
}
