import { useState, type FormEvent } from 'react'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { ContinuousTabs } from '@/components/continuous-tabs'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import FileUpload, { type UploadHelpers } from '@/components/kokonutui/file-upload'
import { BoxedImage } from '@/components/app/BoxedImage'
import { DecisionBadge, DecisionLegend, Note, PageHeader, Panel } from '@/components/app/ui'
import { STATIC, api, fmt, getJSON, useNames, type Decision, type Detection } from '@/lib/api'
import { DECISIONS } from '@/lib/decisions'

export type AudioResult = { kind: 'audio'; model: string; classes: string[]; duration: number; spectrogram: string
  windows: { time: number; decision: Decision; labels: string; reason: string; p_bio: number; p_noise: number; novelty: number; nearest: string }[] }
export type ImageResult = { kind: 'image'; model: string; preview: string
  result: { decision: Decision; top: string; confidence: number; reason: string; novelty: number; width: number; height: number; animals?: Detection[]; quality_flags: string; nearest: string } }
type Result = (AudioResult | ImageResult) & { name: string }
export type Fused = { label: string | null; score: number; decision: Decision; conflict: boolean; reasons: string[]; fused?: Record<string, number>; ecology?: { score: number; reasons: string[] } }
export type Combined = {
  inputs: { hour: number | null; weather: string | null; place: string; same_event: boolean; photo_at?: number }
  notes: string[]; combined: Fused | null; ecology: Record<string, { score: number; reasons: string[] }>
  audio?: AudioResult & { counts: Record<Decision, number> }; image?: ImageResult
}

/** XHR rather than fetch so the upload queue can show real progress. */
function upload(file: File, collection: string, { onProgress, signal }: UploadHelpers): Promise<AudioResult | ImageResult> {
  if (import.meta.env.VITE_STATIC === '1') return import('@/lib/inference/report').then(m => m.checkFile(file, collection, onProgress, signal))
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', api(`/analyse?collection=${collection}`))
    xhr.upload.onprogress = e => e.lengthComputable && onProgress(Math.round((e.loaded / e.total) * 90))
    xhr.onload = () => {
      let body: { detail?: string } & Record<string, unknown> = {}
      try { body = JSON.parse(xhr.responseText) } catch { /* not JSON */ }
      if (xhr.status === 200) { onProgress(100); resolve(body as unknown as AudioResult | ImageResult) } else reject(new Error(body.detail ?? `HTTP ${xhr.status}`))
    }
    xhr.onerror = () => reject(new Error('The local API is not reachable'))
    signal.addEventListener('abort', () => { xhr.abort(); reject(new DOMException('Aborted', 'AbortError')) })
    const fd = new FormData(); fd.append('file', file); xhr.send(fd)
  })
}

function AudioView({ r }: { r: AudioResult & { name: string } }) {
  const name = useNames()
  const counts: Record<string, number> = {}
  r.windows.forEach(w => { counts[w.decision] = (counts[w.decision] ?? 0) + 1 })
  const flagged = r.windows.filter(w => w.decision !== 'noise / false detection')
  return (
    <Panel title={r.name} subtitle={`${fmt.time(r.duration)} · ${r.windows.length} two-second clips · model ${r.model}`}>
      <img src={r.spectrogram} alt={`Spectrogram of ${r.name}`} className="h-40 w-full rounded-md border object-fill" />
      <div className="mt-1.5 flex h-5 items-end gap-px" aria-hidden>
        {r.windows.map(w => <span key={w.time} className="flex-1 rounded-t-[2px]" style={{ height: `${DECISIONS[w.decision].strip * 100}%`, background: DECISIONS[w.decision].color }} />)}
      </div>
      <div className="mt-3"><DecisionLegend counts={counts} /></div>
      <div className="mt-4 max-h-96 overflow-auto rounded-lg border">
        <Table>
          <TableHeader><TableRow><TableHead>Time</TableHead><TableHead>Decision</TableHead><TableHead>Species</TableHead><TableHead>Why</TableHead></TableRow></TableHeader>
          <TableBody>{(flagged.length ? flagged : r.windows).map(w => (
            <TableRow key={w.time}><TableCell className="num text-xs">{fmt.time(w.time)}</TableCell><TableCell><DecisionBadge d={w.decision} compact /></TableCell>
              <TableCell className="text-xs">{name(w.labels) || '–'}</TableCell><TableCell className="max-w-md text-xs whitespace-normal text-muted-foreground">{w.reason}</TableCell></TableRow>))}
          </TableBody>
        </Table>
      </div>
      {flagged.length > 0 && flagged.length < r.windows.length && <p className="mt-2 text-[11px] text-muted-foreground">{r.windows.length - flagged.length} noise clips hidden.</p>}
    </Panel>
  )
}

function ImageView({ r }: { r: ImageResult & { name: string } }) {
  const name = useNames()
  const x = r.result
  return (
    <Panel title={r.name} subtitle={`model ${r.model}`}>
      <div className="grid gap-5 md:grid-cols-[3fr_2fr]">
        <BoxedImage src={r.preview} width={x.width} height={x.height} detections={x.animals ?? null} alt={`Selected image ${r.name}`} />
        <div className="space-y-3">
          <div className="flex flex-wrap items-center gap-2"><DecisionBadge d={x.decision} /><span className="text-sm">{name(x.top)} <span className="num text-muted-foreground">{fmt.pct(x.confidence)}</span></span></div>
          <p className="text-sm">{x.reason}</p>
          {x.quality_flags && <p className="text-xs text-muted-foreground">Photo problems: {x.quality_flags}</p>}
          {x.animals && (
            <div>
              <h3 className="mb-1 font-sans text-xs font-semibold text-muted-foreground">{x.animals.length} animal{x.animals.length === 1 ? '' : 's'} found</h3>
              <ul className="space-y-1">{x.animals.map((a, i) => <li key={i} className="flex items-center gap-2 text-xs"><span className="num text-muted-foreground">{i + 1}</span>{a.decision && <DecisionBadge d={a.decision} compact />}{name(a.top)}<span className="num text-muted-foreground">box {fmt.pct(a.score)}</span></li>)}</ul>
            </div>
          )}
        </div>
      </div>
    </Panel>
  )
}

const field = 'block text-xs text-muted-foreground'
const fileInput = 'mt-1 block w-full text-xs file:mr-3 file:rounded-md file:border file:bg-surface-2 file:px-2.5 file:py-1.5 file:text-xs file:text-foreground'

function ModelPicker({ value, onChange }: { value: string; onChange: (v: string) => void }) {
  return (
    <Select value={value} onValueChange={onChange}>
      <SelectTrigger aria-label="Photo model" className="mt-1 w-full"><SelectValue /></SelectTrigger>
      <SelectContent><SelectItem value="inaturalist">Bird photos (iNaturalist)</SelectItem><SelectItem value="swg">Camera traps, Asian forest (SWG)</SelectItem><SelectItem value="caltech">Camera traps, North America (Caltech)</SelectItem></SelectContent>
    </Select>
  )
}

function CombinedForm({ onResult }: { onResult: (r: Combined) => void }) {
  const [collection, setCollection] = useState('inaturalist')
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const [status, setStatus] = useState('')
  async function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault()
    const fd = new FormData(e.currentTarget)
    fd.set('collection', collection)
    fd.set('same_event', fd.get('same_event') ? 'true' : 'false')
    for (const k of ['audio', 'image']) { const v = fd.get(k); if (v instanceof File && !v.name) fd.delete(k) }
    setBusy(true); setErr('')
    setStatus('Preparing analysis…')
    try {
      const report = import.meta.env.VITE_STATIC === '1'
        ? await (await import('@/lib/inference/report')).checkReport(fd, setStatus)
        : await getJSON<Combined>('/analyse/combined', { method: 'POST', body: fd })
      onResult(report)
    }
    catch (x) { setErr((x as Error).message) } finally { setBusy(false) }
  }
  return (
    <form onSubmit={submit} className="space-y-3">
      <Panel title="Evidence" subtitle={STATIC ? 'Up to 60 MB per file and 30 minutes of audio' : 'Add a sound, a photo, or both'}>
        <div className="space-y-3">
          <label className={field}>Sound recording (.wav, .flac, .mp3, .ogg, .m4a)<input name="audio" type="file" accept=".wav,.flac,.mp3,.ogg,.m4a" className={fileInput} /></label>
          <label className={field}>Photo (.jpg, .png)<input name="image" type="file" accept=".jpg,.jpeg,.png" className={fileInput} /></label>
          <div className={field}>Photo model<ModelPicker value={collection} onChange={setCollection} /></div>
          <label className="flex items-start gap-2 text-xs"><input name="same_event" type="checkbox" className="mt-0.5 accent-[var(--lichen)]" />
            <span>The sound and photo come from the same moment. <span className="text-muted-foreground">Only then are they combined.</span></span></label>
          <label className={field}>Photo taken at (seconds into the recording, optional)<Input name="at" inputMode="decimal" placeholder="e.g. 12" className="mt-1 h-8" /></label>
        </div>
      </Panel>
      <Panel title="Context" subtitle="All optional. Used to judge whether a result makes sense.">
        <div className="space-y-3">
          <label className={field}>Date and time<Input name="when" type="datetime-local" className="mt-1 h-8" /></label>
          <div className="grid grid-cols-2 gap-2">
            <label className={field}>Latitude<Input name="lat" inputMode="decimal" placeholder="11.41" className="mt-1 h-8" /></label>
            <label className={field}>Longitude<Input name="lon" inputMode="decimal" placeholder="76.70" className="mt-1 h-8" /></label>
          </div>
          <label className={field}>Weather
            <select name="weather" className="mt-1 h-8 w-full rounded-md border bg-background px-2 text-sm text-foreground">
              <option value="">Not known</option><option>clear</option><option>cloudy</option><option>light rain</option><option>heavy rain</option><option>windy</option>
            </select>
          </label>
          <p className="text-[11px] text-muted-foreground">The place is only used to look up land cover on this machine. Habitat is known for roughly 9–12° N, 75–78° E (Nilgiris and Western Ghats).</p>
        </div>
      </Panel>
      <Button type="submit" className="w-full" disabled={busy}>{busy ? 'Analysing…' : 'Make the report'}</Button>
      {busy && STATIC && <p role="status" className="text-xs text-muted-foreground">{status}</p>}
      {err && <p role="alert" className="text-xs text-destructive">{err}</p>}
    </form>
  )
}

function CombinedView({ r }: { r: Combined }) {
  const name = useNames()
  const c = r.combined
  const hour = r.inputs.hour != null ? `${String(r.inputs.hour).padStart(2, '0')}:00` : 'not given'
  return (
    <div className="space-y-4">
      <Panel title="Evidence report" subtitle={`Time ${hour} · weather ${r.inputs.weather ?? 'not given'} · place ${r.inputs.place}`}>
        {c ? (
          <div className="space-y-3">
            <div className="flex flex-wrap items-center gap-2">
              <DecisionBadge d={c.decision} />
              {c.label && <span className="text-base font-medium">{name(c.label)}</span>}
              <span className="num text-sm text-muted-foreground">{fmt.pct(c.score)} combined score</span>
              {c.conflict && <span className="text-xs text-unfamiliar">sound and photo disagree</span>}
            </div>
            <div><h3 className="font-sans text-xs font-semibold text-muted-foreground">Why</h3>
              <ul className="mt-1 list-disc space-y-0.5 pl-5 text-sm">{c.reasons.map(x => <li key={x}>{x}</li>)}</ul></div>
            {c.ecology && <div><h3 className="font-sans text-xs font-semibold text-muted-foreground">Does it make sense here? <span className="num font-normal">({fmt.pct(c.ecology.score)} plausible)</span></h3>
              <ul className="mt-1 list-disc space-y-0.5 pl-5 text-sm">{(c.ecology.reasons.length ? c.ecology.reasons : ['no time, place or regional record to check against']).map(x => <li key={x}>{x}</li>)}</ul></div>}
          </div>
        ) : <p className="text-sm">{r.image ? 'The sound and photo are shown separately below.' : 'No animal sound was detected in the selected interval.'}</p>}
        {r.notes.length > 0 && <div className="mt-3 space-y-1.5">{r.notes.map(n => <Note key={n} tone="warn">{n}</Note>)}</div>}
      </Panel>
      {r.audio && <AudioView r={{ ...r.audio, name: 'Sound' }} />}
      {r.image && <ImageView r={{ ...r.image, name: 'Photo' }} />}
    </div>
  )
}

export default function Analyse() {
  const [mode, setMode] = useState('combined')
  const [collection, setCollection] = useState('swg')
  const [results, setResults] = useState<Result[]>([])
  const [combined, setCombined] = useState<Combined | null>(null)
  return (
    <div>
      <PageHeader eyebrow="Analyse" title="Check your own sound or photo">
        {STATIC ? 'Analysis runs in your browser. The first check downloads the models. Your files and coordinates stay on this device. '
          : 'Analysis runs on this machine. Your files are removed after the check. '}
        Use the combined report to put a sound, a photo, the time, the place and the weather together into one answer.
      </PageHeader>
      <div className="mb-4"><ContinuousTabs groupId="analyse" tabs={[{ id: 'combined', label: 'Combined report' }, { id: 'quick', label: 'Quick check, one file at a time' }]} defaultActiveId="combined" onChange={setMode} /></div>
      {mode === 'combined' ? (
        <div className="grid gap-4 lg:grid-cols-[380px_1fr]">
          <CombinedForm onResult={setCombined} />
          <div className="min-w-0">{combined ? <CombinedView r={combined} /> : <Panel><p className="py-16 text-center text-sm text-muted-foreground">Your report will appear here. Choose a recording, a photo or both, then select “Make the report”.</p></Panel>}</div>
        </div>
      ) : (
      <div className="grid gap-4 lg:grid-cols-[380px_1fr]">
        <div className="space-y-3">
          <Panel title="Photo model" subtitle="Pick the one closest to your camera">
            <ModelPicker value={collection} onChange={setCollection} />
          </Panel>
          <FileUpload multiple maxFiles={6} maxFileSize={60 * 1024 * 1024}
            acceptedFileTypes={['.wav', '.flac', '.mp3', '.ogg', '.m4a', '.jpg', '.jpeg', '.png']}
            onUpload={async (file, helpers) => {
              const r = await upload(file, collection, helpers)
              setResults(prev => [{ ...r, name: file.name } as Result, ...prev])
            }} />
          <Note>{STATIC && 'Choose up to 30 minutes of audio per file. '}Results are suggestions. &ldquo;Potentially unfamiliar&rdquo; means nothing the models know is close, which is exactly where an expert should listen or look.</Note>
        </div>
        <div className="min-w-0 space-y-4">
          {results.length === 0 ? (
            <Panel><p className="py-16 text-center text-sm text-muted-foreground">Results appear here as each file is checked.</p></Panel>
          ) : results.map((r, i) => r.kind === 'audio' ? <AudioView key={i} r={r} /> : <ImageView key={i} r={r} />)}
        </div>
      </div>
      )}
    </div>
  )
}
