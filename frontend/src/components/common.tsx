import { LoaderCircle } from 'lucide-react'
import type { Project } from '../lib/api'

export function LogoMark({ size = 22 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" aria-hidden>
      <rect x="2" y="3" width="20" height="18" rx="4" stroke="#7b9cff" strokeWidth="2" />
      <path d="M6 15l4-4 3 3 5-5" stroke="#7b9cff" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}

export function StatusPill({ project, large = false }: { project: Project; large?: boolean }) {
  const cls = large ? 'pill pill-lg' : 'pill'
  switch (project.status) {
    case 'done':
      return <span className={`${cls} pill-green`}>Done</span>
    case 'processing':
      return <span className={`${cls} pill-blue`}>Processing {Math.round(project.progress * 100)}%</span>
    case 'uploaded':
    case 'detecting':
      return <span className={`${cls} pill-blue`}>Detecting {Math.round(project.progress * 100)}%</span>
    case 'ready':
      return <span className={`${cls} pill-blue`}>Ready</span>
    case 'needs_review':
      return <span className={`${cls} pill-red`}>Needs review</span>
    case 'failed':
      return <span className={`${cls} pill-red`}>Failed</span>
    case 'expired':
      return <span className={`${cls} pill-grey`}>Expired</span>
  }
}

export function Spinner({ size = 16 }: { size?: number }) {
  return <LoaderCircle size={size} className="spin" />
}

export function Progress({ value }: { value: number }) {
  return (
    <div className="meter" role="progressbar" aria-valuenow={Math.round(value * 100)} aria-valuemin={0} aria-valuemax={100}>
      <div style={{ width: `${Math.round(value * 100)}%` }} />
    </div>
  )
}
