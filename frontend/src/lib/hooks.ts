import { useCallback, useEffect, useRef, useState } from 'react'
import { api, ApiError, BUSY, type Account, type Project } from './api'

/** Poll a project while it (or its preview) is busy. */
export function useProject(id: string | undefined) {
  const [project, setProject] = useState<Project | null>(null)
  const [error, setError] = useState<string | null>(null)
  const timer = useRef<number | undefined>(undefined)

  const load = useCallback(() => {
    async function tick() {
      if (!id) return
      window.clearTimeout(timer.current)
      try {
        const p = await api.project(id)
        setProject(p)
        setError(null)
        const busy = BUSY.includes(p.status) || p.preview_status === 'processing'
        if (busy) timer.current = window.setTimeout(tick, 1000)
      } catch (e) {
        setError((e as Error).message)
        if (!(e instanceof ApiError && e.status === 404)) timer.current = window.setTimeout(tick, 3000)
      }
    }
    return tick()
  }, [id])

  useEffect(() => {
    load()
    return () => window.clearTimeout(timer.current)
  }, [load])

  return { project, setProject, error, reload: load }
}

/** Recent projects, polling while any is busy. */
export function useProjects(limit = 50) {
  const [projects, setProjects] = useState<Project[] | null>(null)
  const timer = useRef<number | undefined>(undefined)

  const load = useCallback(() => {
    async function tick() {
      window.clearTimeout(timer.current)
      try {
        const list = await api.projects(limit)
        setProjects(list)
        if (list.some((p) => BUSY.includes(p.status))) timer.current = window.setTimeout(tick, 2000)
      } catch {
        setProjects((prev) => prev ?? [])
        timer.current = window.setTimeout(tick, 5000)
      }
    }
    return tick()
  }, [limit])

  useEffect(() => {
    load()
    return () => window.clearTimeout(timer.current)
  }, [load])

  return { projects, reload: load }
}

type Listener = (a: Account) => void
const listeners = new Set<Listener>()
let lastAccount: Account | null = null

export async function refreshAccount() {
  try {
    lastAccount = await api.account()
    listeners.forEach((l) => l(lastAccount!))
  } catch {
    /* backend down: keep last value */
  }
}

export function useAccount() {
  const [account, setAccount] = useState<Account | null>(lastAccount)
  useEffect(() => {
    listeners.add(setAccount)
    refreshAccount()
    return () => void listeners.delete(setAccount)
  }, [])
  return account
}

const NAME_KEY = 'clearframe.displayName'

export function useDisplayName() {
  const [name, setName] = useState(() => localStorage.getItem(NAME_KEY) ?? '')
  const save = (value: string) => {
    localStorage.setItem(NAME_KEY, value)
    setName(value)
    window.dispatchEvent(new Event('clearframe:name'))
  }
  useEffect(() => {
    const sync = () => setName(localStorage.getItem(NAME_KEY) ?? '')
    window.addEventListener('clearframe:name', sync)
    return () => window.removeEventListener('clearframe:name', sync)
  }, [])
  const initials =
    name
      .split(/\s+/)
      .filter(Boolean)
      .slice(0, 2)
      .map((w) => w[0]!.toUpperCase())
      .join('') || 'ME'
  return { name, initials, save }
}
