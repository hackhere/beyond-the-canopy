import type { Decision } from '@/lib/api'
import type { Combined, Fused } from '@/pages/Analyse'
import { sound } from './audio'
import { photo, type Collection } from './photo'
import { asset, canvas, manifest, NOISE, UNKNOWN, pct, rank, type Context, type Progress, type Scores } from './runtime'

// Serialize checks to bound memory when a whole queue of files is selected.
let pending: Promise<void> = Promise.resolve()
function schedule<T>(task: () => Promise<T>) {
  const result = pending.then(task)
  pending = result.then(() => {}, () => {})
  return result
}

function validate(file: File, audio: boolean) {
  const ext = audio ? /\.(wav|flac|mp3|ogg|m4a)$/i : /\.(jpg|jpeg|png)$/i
  if (!ext.test(file.name)) throw new Error(audio ? 'Choose WAV, FLAC, MP3, OGG or M4A audio.' : 'Choose a JPG or PNG photo.')
  if (!file.size) throw new Error('The file is empty.')
  if (file.size > 60 * 1024 * 1024) throw new Error('Choose files up to 60 MB each.')
}

function collection(key: string): Collection {
  if (key === 'inaturalist' || key === 'caltech' || key === 'swg') return key
  throw new Error('Choose a photo model.')
}

export function checkFile(file: File, key: string, progress: Progress, signal: AbortSignal) {
  return schedule(async () => {
    signal.throwIfAborted()
    const image = /\.(jpg|jpeg|png)$/i.test(file.name)
    validate(file, !image)
    progress(5, 'Loading analysis…')
    const config = await manifest()
    const data = image ? await photo(file, collection(key), config, progress, signal)
      : await sound(file, config, progress, signal)
    signal.throwIfAborted()
    progress(100, 'Done')
    return data.result
  })
}

// Fetch the same regional map for every site. Coordinates stay inside the browser.
async function habitat(context: Context, lat: number, lon: number) {
  if (!context.names || lat < 9 || lat >= 12 || lon < 75 || lon >= 78) return null
  const map = await createImageBitmap(await (await asset('cover.png')).blob(), { colorSpaceConversion: 'none' })
  const ctx = canvas(13, 13)
  const x = Math.floor((lon - 75) * map.width / 3), y = Math.floor((12 - lat) * map.height / 3)
  ctx.drawImage(map, x - 6, y - 6, 13, 13, 0, 0, 13, 13)
  map.close()
  const pixels = ctx.getImageData(0, 0, 13, 13).data, mix: Scores = {}
  let n = 0
  for (let j = -6; j <= 6; j++) for (let i = -6; i <= 6; i++) {
    if (j * j + (i * Math.cos(lat * Math.PI / 180)) ** 2 > (500 / 92.6) ** 2) continue
    const name = context.names[pixels[4 * ((j + 6) * 13 + i + 6)]]
    if (name) { mix[name] = (mix[name] ?? 0) + 1; n++ }
  }
  for (const k in mix) mix[k] /= n
  return n ? mix : null
}

function assess(context: Context, name: string, hour: number | null, site: Scores | null) {
  const [base, details] = context.checks[name]?.[hour ?? 24] ?? [1, []]
  let score = base
  const reasons = [...details]
  if (site && name !== 'empty') {
    const [profile, count] = context.profiles?.[name] ?? [{}, 0]
    if (count < 3) reasons.push('Too few regional records to judge habitat.')
    else {
      const overlap = Object.keys(site).reduce((v, k) => v + Math.min(site[k], profile[k] ?? 0), 0)
      score *= .5 + .5 * Math.min(1, 2 * overlap)
      reasons.push('Estimated habitat overlap with ' + count + ' regional records is ' + pct(overlap) + '.')
    }
  }
  return { score, reasons }
}

type Evidence = { source: string; probs: Scores; weight: number; decision: Decision }

// Mirror canopy/analysis/fusion.py. Only models trained on a label vote for it.
function fuse(evidence: Evidence[], ecology: Combined['ecology']): Fused {
  const weighted: Scores = {}, total: Scores = {}, reasons: string[] = []
  const confident = new Set<string>()
  for (const { source, probs, weight, decision } of evidence) {
    const [best, value] = rank(probs)[0]
    reasons.push(source + ' suggests ' + best + ' (' + pct(value) + '). Decision was ' + decision + ', model weight ' + weight.toFixed(2) + '.')
    if (value >= .5) confident.add(best)
    for (const [label, p] of Object.entries(probs)) {
      weighted[label] = (weighted[label] ?? 0) + p * weight
      total[label] = (total[label] ?? 0) + weight
    }
  }
  for (const k in weighted) weighted[k] = weighted[k] / total[k] * (ecology[k]?.score ?? 1)
  const ranked = rank(weighted), [label, score] = ranked[0]
  const margin = score - (ranked[1]?.[1] ?? 0)
  const conflict = confident.size > 1
  if (conflict) reasons.push('Sound and photo disagree.')
  let decision: Decision = 'ambiguous'
  if (margin < .15) reasons.push('The two best matches are less than 0.15 apart.')
  else if (score >= Math.min(.5, 2 / ranked.length)) decision = 'known'
  else if (evidence.some(e => e.decision === UNKNOWN)) decision = UNKNOWN
  else if (evidence.every(e => e.decision === NOISE)) decision = NOISE
  return { label, score, decision, conflict, reasons, ecology: ecology[label], fused: Object.fromEntries(ranked.slice(0, 5)) }
}

export function checkReport(fd: FormData, status: (text: string) => void) {
  return schedule(async (): Promise<Combined> => {
    const field = (key: string) => String(fd.get(key) ?? '').trim()
    const audio = fd.get('audio'), image = fd.get('image')
    if (!(audio instanceof File || image instanceof File)) throw new Error('Add a sound, a photo, or both.')
    if (audio instanceof File) validate(audio, true)
    if (image instanceof File) validate(image, false)
    const key = collection(field('collection'))
    const hour = field('when') ? Number(field('when').slice(11, 13)) : null
    const weather = field('weather') || null, same_event = field('same_event') === 'true'
    const lat = field('lat'), lon = field('lon')
    if ((lat || lon) && (!lat || !lon || !(Math.abs(+lat) <= 90 && Math.abs(+lon) <= 180)))
      throw new Error('Enter both latitude (−90 to 90) and longitude (−180 to 180).')
    const at = field('at') ? Number(field('at')) : null
    if (at != null && (!Number.isFinite(at) || at < 0)) throw new Error('Enter a valid photo time in seconds.')
    const config = await manifest()
    const site = lat ? await habitat(config.context, +lat, +lon) : null
    const place = site ? 'approx. within 500 m, ' + rank(site).slice(0, 3).map(([k, v]) => pct(v) + ' ' + k).join(', ') +
      ' (ESA WorldCover 2021, sampled every 93 m)' : lat ? 'outside the available map' : 'no place given'
    const notes: string[] = [], evidence: Evidence[] = []
    const report: Combined = { inputs: { hour, weather, place, same_event }, notes, combined: null, ecology: {} }
    const progress: Progress = (_, text) => status(text)
    if (audio instanceof File) {
      const { result, probabilities } = await sound(audio, config, progress)
      const counts: Record<Decision, number> = { known: 0, [UNKNOWN]: 0, [NOISE]: 0, ambiguous: 0 }
      for (const w of result.windows) counts[w.decision]++
      report.audio = { ...result, counts }
      const average = at == null && result.duration > 10
      if (at != null) {
        if (at > result.duration + .04) throw new Error('The photo time is past the end of the recording.')
        report.inputs.photo_at = at
      } else if (image && average) notes.push('No photo time given. Averaging the whole recording may obscure brief calls.')
      const bio = result.windows.filter(w => w.decision !== NOISE && (at == null || (w.time >= at - 3 && w.time <= at + 1)))
      if (bio.length) {
        const probs: Scores = {}
        for (const c of result.classes) {
          const values = bio.map(w => probabilities[w.time][c])
          probs[c] = average ? values.reduce((a, b) => a + b) / bio.length : Math.max(...values)
        }
        const main = (['known', UNKNOWN, 'ambiguous'] as Decision[]).sort((a, b) => counts[b] - counts[a])[0]
        evidence.push({ source: 'Sound', probs, weight: config.models.audio.weight, decision: main })
      } else if (image && same_event) notes.push('No usable animal sound in the selected interval. Only the photo contributes a score.')
      if (weather && ['light rain', 'heavy rain', 'windy'].includes(weather) && counts[NOISE] > result.windows.length / 2)
        notes.push('Most clips contain background noise, consistent with the reported weather.')
      else if ((weather === 'heavy rain' || weather === 'windy') && counts[UNKNOWN])
        notes.push('Rain or wind can distort calls. Review unfamiliar sounds carefully.')
    }
    if (image instanceof File) {
      const { result, probabilities } = await photo(image, key, config, progress)
      report.image = result
      evidence.push({ source: 'Photo', probs: probabilities, weight: config.models[key].weight, decision: result.result.decision })
    }
    for (const e of evidence) for (const c in e.probs) {
      if (c !== 'empty') report.ecology[c] = assess(config.context, c, hour, site)
    }
    if (audio && image && !same_event) notes.push('Separate events. Sound and photo are shown independently.')
    else if (evidence.length) {
      const combined = fuse(evidence, report.ecology)
      report.combined = combined
      if (evidence.length > 1) notes.push('An animal in the photo may not be the source of the call.')
      if (combined.decision === 'known' && (combined.ecology?.score ?? 1) < .55)
        notes.push('The time or place is unusual for this match. Review the evidence.')
    }
    return report
  })
}
