import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api, type UsageEvent } from '../lib/api'
import { credits } from '../lib/format'
import { useAccount } from '../lib/hooks'

export default function HistoryPage() {
  const account = useAccount()
  const [events, setEvents] = useState<UsageEvent[] | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api.usage().then(setEvents, (e) => setError(e.message))
  }, [])

  return (
    <>
      <header className="page-head">
        <div>
          <h1>History</h1>
          <p>
            Credit activity
            {account && ` · ${credits(account.credits_used)} of ${credits(account.credits_limit)} used since ${new Date(account.period_start).toLocaleDateString(undefined, { month: 'long', day: 'numeric' })}`}
          </p>
        </div>
      </header>
      {error && <div className="note red">{error}</div>}
      {!events ? (
        <div className="empty">Loading…</div>
      ) : events.length === 0 ? (
        <div className="empty">No credit activity yet.</div>
      ) : (
        <table className="table">
          <thead>
            <tr>
              <th>Date</th>
              <th>Project</th>
              <th>Details</th>
              <th className="num">Credits</th>
            </tr>
          </thead>
          <tbody>
            {events.map((e) => (
              <tr key={e.id}>
                <td>{new Date(e.created_at).toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })}</td>
                <td>{e.project_id && e.project_name ? <Link to={`/projects/${e.project_id}/result`}>{e.project_name}</Link> : <span style={{ color: 'var(--muted)' }}>Deleted project</span>}</td>
                <td>{e.note}</td>
                <td className="num" style={{ color: e.kind === 'refund' ? 'var(--green)' : undefined }}>
                  {e.kind === 'refund' ? '+' : '−'}
                  {credits(Math.abs(e.credits))}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </>
  )
}
