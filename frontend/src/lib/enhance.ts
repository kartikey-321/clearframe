import type { Enhance, Project } from './api'

export const RESOLUTIONS: Record<Exclude<Enhance, 'original'>, number> = { '720p': 720, '1080p': 1080 }

/** Mirrors backend enhance.target_size: keep the aspect ratio, snap near-16:9 to the standard size. */
export function targetSize(w: number, h: number, res: Enhance): [number, number] | null {
  if (res === 'original') return null
  const short = RESOLUTIONS[res]
  if (Math.min(w, h) >= short) return null
  const s = short / Math.min(w, h)
  let tw = Math.round((w * s) / 2) * 2
  let th = Math.round((h * s) / 2) * 2
  const std = Math.floor((short * 16) / 9)
  if (tw > th && Math.abs(tw - std) <= 0.005 * std) tw = std
  else if (th > tw && Math.abs(th - std) <= 0.005 * std) th = std
  return [tw, th]
}

/** "480p" style label from a frame size (short side). */
export function pLabel(w: number, h: number): string {
  return `${Math.min(w, h)}p`
}

/** Was this finished project upscaled, and to what? */
export function upscaledTo(p: Project): string | null {
  if (p.status !== 'done' || !p.output_width || !p.output_height) return null
  if (p.output_width * p.output_height <= p.width * p.height) return null
  return pLabel(p.output_width, p.output_height)
}

/** What the projects table shows in its "Enhance" column. */
export function enhanceLabel(p: Project): string {
  const done = upscaledTo(p)
  if (done) return `→ ${done}`
  if (p.status !== 'done' && p.estimate.target_width && p.estimate.target_height)
    return `→ ${pLabel(p.estimate.target_width, p.estimate.target_height)}`
  return '—'
}

export const DETAIL_LEVELS: { value: number; name: string; hint: string }[] = [
  { value: 0.2, name: 'Low', hint: 'Smoother, removes compression noise' },
  { value: 0.5, name: 'Medium', hint: 'Balanced' },
  { value: 0.8, name: 'High', hint: 'Keeps fine texture and grain' },
]

/** Nearest of the three detail levels (mirrors backend enhance.quantize_detail). */
export function detailLevel(d: number): number {
  return DETAIL_LEVELS.reduce((a, b) => (Math.abs(b.value - d) < Math.abs(a.value - d) ? b : a)).value
}

export function detailLabel(d: number): string {
  return DETAIL_LEVELS.find((l) => l.value === detailLevel(d))!.name
}
