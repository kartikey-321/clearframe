import type { Project } from './api'

/** Where "Open" should take you for a project's current state. */
export function projectHref(p: Project): string {
  return p.status === 'done' || (p.status === 'processing' && p.credits_charged > 0)
    ? `/projects/${p.id}/result`
    : `/projects/${p.id}`
}
