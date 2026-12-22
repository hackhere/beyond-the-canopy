const root = '/assets/inference/'
export type Model = { file: string; version: string; shape: [number, number, number] }
export type Classifier = Model & { classes: string[]; weight: number }
export type AudioNet = Classifier & {
  thresholds: { class: number[]; novelty: number; bio: number; noise: number; bio_low: number }
}
export type ImageNet = Classifier & { thresholds: { confidence: number; novelty: number } }
export type Detector = Model & { thresholds: number }
export type Scores = Record<string, number>
export type Context = {
  checks: Record<string, [number, string[]][]>
  profiles?: Record<string, [Scores, number]>
  names?: Record<number, string>
}
export type Manifest = {
  models: { audio: AudioNet; detector: Detector; swg: ImageNet; caltech: ImageNet; inaturalist: ImageNet }
  mel: [number, number][][]
  decimate: number[]
  context: Context
}
export type Progress = (percent: number, message: string) => void

let config: Manifest | undefined
let worker: Worker | undefined

export async function asset(file: string) {
  const response = await fetch(root + file)
  if (!response.ok || response.headers.get('Content-Type')?.includes('text/html'))
    throw new Error('Could not download the analysis files. Check your connection and try again.')
  return response
}

export async function manifest(): Promise<Manifest> {
  if (!config) config = await (await asset('manifest.json')).json() as Manifest
  return config
}

export async function predict(model: Model, data: Float32Array, batch = 1) {
  // schedule() in report.ts guarantees a single pending batch. Keep the UI responsive on long recordings.
  const engine = worker ??= new Worker(new URL('./engine.worker.ts', import.meta.url), { type: 'module' })
  const out = await new Promise<Record<string, Float32Array>>((resolve, reject) => {
    engine.onmessage = ({ data }) => data.error ? reject(new Error(data.error)) : resolve(data.output)
    engine.onerror = () => {
      engine.terminate()
      worker = undefined
      reject(new Error('The analysis engine could not start. Reload this page in a current browser.'))
    }
    engine.postMessage({ model, data, batch, url: new URL(root + model.file, location.href).href })
  })
  return (key: string) => out[key]
}

export function canvas(width: number, height: number) {
  const c = document.createElement('canvas')
  c.width = width
  c.height = height
  const ctx = c.getContext('2d', { willReadFrequently: true })
  if (!ctx) throw new Error('This browser cannot draw the preview.')
  return ctx
}

export const pause = () => new Promise<void>(resolve => setTimeout(resolve, 0))
export const NOISE = 'noise / false detection'
export const UNKNOWN = 'potentially unfamiliar'
export const pct = (v: number) => Math.round(v * 100) + '%'
export const rank = (scores: Scores) => Object.entries(scores).sort((a, b) => b[1] - a[1])
export const scores = (m: Classifier, p: Float32Array) =>
  Object.fromEntries(m.classes.map((name, i) => [name, p[i]])) as Scores
