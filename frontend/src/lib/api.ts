export type Status =
  | 'uploaded'
  | 'detecting'
  | 'ready'
  | 'needs_review'
  | 'processing'
  | 'done'
  | 'failed'
  | 'expired'

export type ModelTier = 'fast' | 'balanced' | 'studio'
export type OutputFormat = 'source' | 'mp4_h264' | 'mp4_hevc'

export interface ProjectSettings {
  model: ModelTier
  mask_padding: number
  keep_audio: boolean
  match_resolution: boolean
  format: OutputFormat
}

export interface Detection {
  source: 'auto' | 'manual' | 'fallback'
  /** 'exact': the Flow sparkle is removed by reverse alpha blending (no AI fill) */
  method?: 'exact' | 'inpaint'
  bbox: [number, number, number, number]
  confidence: number
  position: string
  motion: string
  opacity: number
  presence: string
  found_frames: number
  total_frames: number
}

export interface Project {
  id: string
  filename: string
  ext: string
  status: Status
  stage: string | null
  progress: number
  error: string | null
  width: number
  height: number
  fps: number
  duration: number
  frame_count: number
  has_audio: boolean
  size_bytes: number
  has_proxy: boolean
  detection: Detection | null
  settings: ProjectSettings
  estimate: { credits: number; seconds: number }
  preview_status: 'processing' | 'done' | 'failed' | null
  preview_progress: number
  preview_start: number
  preview_error: string | null
  output_ext: string | null
  output_width: number | null
  output_height: number | null
  output_size_bytes: number | null
  frames_cleaned: number
  quality_score: number | null
  engine: string | null
  flagged_ranges: [number, number][]
  credits_charged: number
  created_at: string
  completed_at: string | null
  expires_at: string
}

export interface Account {
  credits_used: number
  credits_limit: number
  period_start: string
  inpaint_engine: 'lama' | 'gemini'
  lama_ready: boolean
  gemini_enabled: boolean
  gemini_model: string
  file_ttl_hours: number
  max_upload_mb: number
}

export interface UsageEvent {
  id: number
  project_id: string | null
  project_name: string | null
  kind: 'charge' | 'refund'
  credits: number
  note: string | null
  created_at: string
}

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init)
  if (!res.ok) {
    let message = res.statusText
    try {
      const body = await res.json()
      message = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
    } catch {
      /* not JSON */
    }
    throw new ApiError(res.status, message)
  }
  return res.status === 204 ? (undefined as T) : res.json()
}

const json = (body: unknown): RequestInit => ({
  body: JSON.stringify(body),
  headers: { 'Content-Type': 'application/json' },
})

export const api = {
  account: () => request<Account>('/api/account'),
  usage: () => request<UsageEvent[]>('/api/usage'),
  projects: (limit = 50) => request<Project[]>(`/api/projects?limit=${limit}`),
  project: (id: string) => request<Project>(`/api/projects/${id}`),
  updateSettings: (id: string, patch: Partial<ProjectSettings>) =>
    request<Project>(`/api/projects/${id}/settings`, { method: 'PATCH', ...json(patch) }),
  detect: (id: string) => request<Project>(`/api/projects/${id}/detect`, { method: 'POST' }),
  preview: (id: string, start: number) =>
    request<Project>(`/api/projects/${id}/preview`, { method: 'POST', ...json({ start }) }),
  process: (id: string) => request<Project>(`/api/projects/${id}/process`, { method: 'POST' }),
  flag: (id: string, start: number, end: number) =>
    request<Project>(`/api/projects/${id}/flag`, { method: 'POST', ...json({ start, end }) }),
  importLink: (url: string) => request<Project>('/api/projects/from-url', { method: 'POST', ...json({ url }) }),
  remove: (id: string) => request<void>(`/api/projects/${id}`, { method: 'DELETE' }),
  saveMask: (id: string, png: Blob) => {
    const form = new FormData()
    form.append('file', png, 'mask.png')
    return request<Project>(`/api/projects/${id}/mask`, { method: 'PUT', body: form })
  },

  /** Multipart upload with progress (fetch has no upload progress events). */
  upload(file: File, onProgress: (fraction: number) => void): { promise: Promise<Project>; abort: () => void } {
    const xhr = new XMLHttpRequest()
    const promise = new Promise<Project>((resolve, reject) => {
      xhr.open('POST', '/api/projects')
      xhr.responseType = 'json'
      xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total)
      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) resolve(xhr.response as Project)
        else reject(new ApiError(xhr.status, xhr.response?.detail ?? `Upload failed (${xhr.status})`))
      }
      xhr.onerror = () => reject(new ApiError(0, 'Network error during upload'))
      xhr.onabort = () => reject(new ApiError(0, 'Upload cancelled'))
      const form = new FormData()
      form.append('file', file)
      xhr.send(form)
    })
    return { promise, abort: () => xhr.abort() }
  },
}

export const media = {
  source: (id: string) => `/api/projects/${id}/source`,
  output: (id: string, v?: string | null) => `/api/projects/${id}/output?v=${encodeURIComponent(v ?? '')}`,
  download: (id: string) => `/api/projects/${id}/output?download=true`,
  preview: (id: string, v: number) => `/api/projects/${id}/preview.mp4?v=${v}`,
  thumbnail: (id: string) => `/api/projects/${id}/thumbnail`,
  filmstrip: (id: string, i: number) => `/api/projects/${id}/filmstrip/${i}`,
  mask: (id: string, v: number) => `/api/projects/${id}/mask?v=${v}`,
}

export const BUSY: Status[] = ['uploaded', 'detecting', 'processing']
