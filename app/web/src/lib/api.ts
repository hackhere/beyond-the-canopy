import { useEffect, useState } from 'react'

/** Locally every request goes to the FastAPI server (app/api.py) and nothing leaves the machine. */
/** Online demo (npm run build:static): a read-only snapshot of saved API answers under /data, written by app/export_static.py. */
export const STATIC = import.meta.env.VITE_STATIC === '1'
const EXT: [string, string][] = [['/spectrogram/', '.jpg'], ['/image/', '.jpg'], ['/audio/', '.mp3'], ['/fusion/frame', '.jpg'], ['/reviews.csv', '.csv']]
/** Same rule as staticKey() in app/export_static.py: one size per photo, every other character but [A-Za-z0-9._-] -> '_'. */
export const staticKey = (path: string) => (path.startsWith('/image/') ? path.replace(/\?w=\d+$/, '') : path).replace(/[^A-Za-z0-9._-]/g, '_')
export const api = (path: string) => (STATIC ? `/data/${staticKey(path)}${EXT.find(([p]) => path.startsWith(p))?.[1] ?? '.json'}` : `/api${path}`)

export type Decision = 'known' | 'potentially unfamiliar' | 'ambiguous' | 'noise / false detection'

export interface AudioWindow {
  time: number
  decision: Decision
  labels: string | null
  reason: string
  p_noise: number
  p_bio: number
  novelty: number
  snr_db: number
  quality_flags: string | null
  nearest: string | null
  file: string
  source: string
  split: string
  truth: string | null
  rain_mm: number | null
  weather: string | null
  eco_plausibility: number | null
  eco_reasons: string | null
  cluster: number | null
  priority: number
  priority_reasons: string | null
  model: string
  [k: `p_${string}`]: number
}

export interface Annotation { start: number; end: number; low: number; high: number; species: string }

export interface RecordingDetail {
  file: string
  source: string
  split: string
  weather: string | null
  duration: number
  classes: string[]
  windows: AudioWindow[]
  annotations: Annotation[]
  mel_hz: [number, number]
}

export interface RecordingRow {
  file: string; source: string; split: string; windows: number; duration: number
  known: number; unfamiliar: number; ambiguous: number; noise: number; max_priority: number; annotated: number
}

export interface Detection { score: number; box: [number, number, number, number]; decision?: Decision; top?: string; confidence?: number; novelty?: number; reason?: string }

export interface ImageRow {
  collection: string; file: string; decision: Decision; labels: string | null; reason: string; top: string
  confidence: number; novelty: number; quality_flags: string | null; sharpness: number; brightness: number
  nearest: string | null; truth: string; split: string; boxes: [number, number, number, number][]
  detections: Detection[] | null; animals: number | null; priority: number; width: number; height: number
  [k: `p_${string}`]: number
}

export interface Cluster {
  cluster: number; size: number; recordings: number; mean_novelty: number; mean_noise: number; mean_biophony: number
  mean_snr_db: number; likely_artefact: number | boolean; artefact_reasons: string | null
  truth_majority: string | null; truth_purity: number | null; truth_labelled: number
}

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) { super(message); this.status = status }
}

export async function getJSON<T>(path: string, init?: RequestInit): Promise<T> {
  if (STATIC && init?.method && init.method !== 'GET') throw new ApiError(503, 'This online copy is read-only. Save reviews in the offline app.')
  const r = await fetch(api(path), STATIC ? { cache: 'no-cache' } : init)   // revalidate: an earlier deploy let browsers keep 404s
  if (STATIC && !r.ok) throw new ApiError(r.status, 'This item is not in the online demo. Run the offline app to open every recording and photo.')
  if (!r.ok) {
    let msg = r.statusText
    try { msg = (await r.json()).detail ?? msg } catch { /* not JSON */ }
    throw new ApiError(r.status, msg)
  }
  return r.json() as Promise<T>
}

const cache = new Map<string, unknown>()

/** Fetch once per path (responses are cached for the session; the data only changes when the pipeline reruns). */
export function useApi<T>(path: string | null) {
  const [state, setState] = useState<{ data: T | null; error: string | null; loading: boolean }>(() => ({
    data: path && cache.has(path) ? (cache.get(path) as T) : null, error: null, loading: !!path && !cache.has(path),
  }))
  useEffect(() => {
    if (!path) return
    if (cache.has(path)) { setState({ data: cache.get(path) as T, error: null, loading: false }); return }
    let live = true
    setState(s => ({ ...s, loading: true, error: null }))
    getJSON<T>(path)
      .then(d => { cache.set(path, d); if (live) setState({ data: d, error: null, loading: false }) })
      .catch((e: Error) => live && setState({ data: null, error: e.message, loading: false }))
    return () => { live = false }
  }, [path])
  return state
}

export const fmt = {
  int: (n: number | null | undefined) => (n == null ? '–' : Math.round(n).toLocaleString('en-IN')),
  pct: (n: number | null | undefined, d = 0) => (n == null ? '–' : `${(n * 100).toFixed(d)}%`),
  num: (n: number | null | undefined, d = 2) => (n == null ? '–' : n.toFixed(d)),
  time: (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`,
}

/** WGH_0934_036_20201211_064500.flac -> site 036, 11 Dec 2020 06:45 */
export function wghMeta(file: string) {
  const m = /^WGH_\d+_(\d+)_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})/.exec(file)
  if (!m) return null
  const month = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'][+m[3] - 1]
  return { site: m[1], date: `${+m[4]} ${month} ${m[2]}`, hour: +m[5], clock: `${m[5]}:${m[6]}` }
}

export interface ImageCluster {
  collection: string; cluster: number; size: number; cameras: number; mean_novelty: number; closest_known: string
  closest_share: number; likely_artefact: number | boolean; artefact_reasons: string | null; files: string[]
  truth_majority: string | null; truth_purity: number | null
}

export type ReviewStatus = 'confirmed' | 'rejected' | 'investigate'
export interface Review { id: number; kind: string; item: string; status: ReviewStatus; label: string; note: string; reviewer: string; model: string; created: string }

/** Species code -> common name ("rewbul" -> "Red-whiskered Bulbul"). Unknown codes pass through. */
export function useNames() {
  const { data } = useApi<Record<string, string>>('/names')
  return (codes?: string | null) => (codes ? codes.split('+').map(c => data?.[c] ?? c.replace(/_/g, ' ')).join(' + ') : '')
}
