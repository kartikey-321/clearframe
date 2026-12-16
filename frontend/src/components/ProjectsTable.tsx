import { Trash2 } from 'lucide-react'
import { useState } from 'react'
import { Link } from 'react-router-dom'
import { api, BUSY, media, type Project } from '../lib/api'
import { enhanceLabel } from '../lib/enhance'
import { clock, relativeTime } from '../lib/format'
import { projectHref } from '../lib/routes'
import { StatusPill } from './common'

interface Props {
  projects: Project[]
  showCreated?: boolean
  onDeleted?: () => void
}

export default function ProjectsTable({ projects, showCreated = false, onDeleted }: Props) {
  const [deleting, setDeleting] = useState<string | null>(null)

  if (!projects.length) {
    return <div className="empty">No projects yet. Upload a Flow clip to get started.</div>
  }

  async function remove(p: Project) {
    if (!window.confirm(`Delete “${p.filename}” and its files? This can't be undone.`)) return
    setDeleting(p.id)
    try {
      await api.remove(p.id)
      onDeleted?.()
    } catch (e) {
      window.alert((e as Error).message)
    } finally {
      setDeleting(null)
    }
  }

  return (
    <table className="table">
      <thead>
        <tr>
          <th style={{ width: '40%' }}>Video</th>
          <th>Length</th>
          <th>Resolution</th>
          <th>Enhance</th>
          <th>Status</th>
          {showCreated && <th>Created</th>}
          <th />
        </tr>
      </thead>
      <tbody>
        {projects.map((p) => (
          <tr key={p.id}>
            <td>
              <div className="video-cell">
                {p.status === 'expired' ? (
                  <div className="thumb" />
                ) : (
                  <img className="thumb" src={media.thumbnail(p.id)} alt="" onError={(e) => (e.currentTarget.style.visibility = 'hidden')} />
                )}
                <span>{p.filename}</span>
              </div>
            </td>
            <td>{clock(p.duration)}</td>
            <td>
              {p.width}×{p.height}
            </td>
            <td className={enhanceLabel(p) === '—' ? 'muted' : undefined}>{enhanceLabel(p)}</td>
            <td>
              <StatusPill project={p} />
            </td>
            {showCreated && <td>{relativeTime(p.created_at)}</td>}
            <td>
              <div className="row-actions">
                {p.status !== 'expired' && <Link to={projectHref(p)}>Open</Link>}
                {onDeleted && (
                  <button
                    className="link-btn danger"
                    title="Delete project"
                    aria-label={`Delete ${p.filename}`}
                    disabled={deleting === p.id || BUSY.includes(p.status)}
                    onClick={() => remove(p)}
                  >
                    <Trash2 size={15} />
                  </button>
                )}
              </div>
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}
