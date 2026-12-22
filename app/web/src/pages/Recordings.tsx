import { useEffect, useMemo, useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { ChevronLeft, ChevronRight, CloudRain, MapPin, Search } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { ScrollArea } from '@/components/ui/scroll-area'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Slider } from '@/components/ui/slider'
import { AudioPlay, Spectrogram } from '@/components/app/Spectrogram'
import { DecisionBadge, DecisionLegend, ErrorBox, Loading, Meter, Note, PageHeader, Panel, toDetail } from '@/components/app/ui'
import { STATIC, fmt, useApi, wghMeta, type AudioWindow, type RecordingDetail, type RecordingRow } from '@/lib/api'
import { DECISIONS } from '@/lib/decisions'
import { cn } from '@/lib/utils'

const SPANS = [10, 20, 30, 60]

function ShareBar({ r }: { r: RecordingRow }) {
  const parts = [['known', r.known], ['potentially unfamiliar', r.unfamiliar], ['ambiguous', r.ambiguous], ['noise / false detection', r.noise]] as const
  return (
    <div className="flex h-1.5 w-full gap-px overflow-hidden rounded-full bg-muted" aria-hidden>
      {parts.map(([d, n]) => n > 0 && <span key={d} style={{ flexGrow: n, background: DECISIONS[d].color }} />)}
    </div>
  )
}

function RecordingList({ current }: { current?: string }) {
  const [source, setSource] = useState('wgh'), [split, setSplit] = useState('all'), [sort, setSort] = useState('priority'), [search, setSearch] = useState('')
  const [debounced, setDebounced] = useState('')
  useEffect(() => { const t = setTimeout(() => setDebounced(search), 250); return () => clearTimeout(t) }, [search])
  const path = `/recordings?source=${source === 'all' ? '' : source}&split=${split === 'all' ? '' : split}&sort=${sort}&search=${STATIC ? '' : encodeURIComponent(debounced)}&limit=300`  // online demo: lists saved unfiltered, filtered here
  const { data, loading, error } = useApi<{ rows: RecordingRow[]; total: number }>(path)
  return (
    <Panel title="Recordings" subtitle={data ? `${fmt.int(data.total)} match · showing ${data.rows.length}` : ' '} bodyClass="p-0" className="flex h-full flex-col">
      <div className="space-y-2 border-b p-3">
        <div className="relative">
          <Search className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-muted-foreground" aria-hidden />
          <Input value={search} onChange={e => setSearch(e.target.value)} placeholder="Filter by file, site or date…" className="pl-8" aria-label="Filter recordings" />
        </div>
        <div className="grid grid-cols-3 gap-2">
          <Select value={source} onValueChange={setSource}>
            <SelectTrigger aria-label="Source" size="sm"><SelectValue /></SelectTrigger>
            <SelectContent>{[['all', 'All sources'], ['wgh', 'WGH'], ['wgh-unlabelled', 'Unlabelled'], ['esc50', 'ESC-50 noise'], ['starter-video', 'Video']].map(([v, l]) => <SelectItem key={v} value={v}>{l}</SelectItem>)}</SelectContent>
          </Select>
          <Select value={split} onValueChange={setSplit}>
            <SelectTrigger aria-label="Split" size="sm"><SelectValue /></SelectTrigger>
            <SelectContent>{['all', 'train', 'val', 'test', 'new'].map(v => <SelectItem key={v} value={v}>{v === 'all' ? 'All splits' : v}</SelectItem>)}</SelectContent>
          </Select>
          <Select value={sort} onValueChange={setSort}>
            <SelectTrigger aria-label="Sort" size="sm"><SelectValue /></SelectTrigger>
            <SelectContent><SelectItem value="priority">Priority</SelectItem><SelectItem value="unfamiliar">Unfamiliar</SelectItem><SelectItem value="name">Name</SelectItem></SelectContent>
          </Select>
        </div>
      </div>
      {error ? <div className="p-3"><ErrorBox error={error} /></div> : loading && !data ? <Loading className="p-3" rows={8} /> : (
        <ScrollArea className="h-[42vh] min-h-60 lg:h-[calc(100vh-330px)] lg:min-h-80">
          <ul className="divide-y">
            {data!.rows.filter(r => !STATIC || r.file.toLowerCase().includes(debounced.toLowerCase())).map(r => {
              const meta = wghMeta(r.file)
              return (
                <li key={r.file}>
                  <Link to={`/recordings/${encodeURIComponent(r.file)}`} onClick={() => toDetail('recording-detail')} aria-current={current === r.file ? 'page' : undefined}
                    className={cn('block px-3 py-2.5 transition-colors hover:bg-accent/60', current === r.file && 'bg-accent')}>
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate text-xs text-foreground">{meta ? `Site ${meta.site} · ${meta.date} · ${meta.clock}` : r.file}</span>
                      <span className="num shrink-0 text-[11px] text-muted-foreground">{r.split}</span>
                    </div>
                    <div className="mt-1.5 flex items-center gap-2">
                      <ShareBar r={r} />
                      {r.unfamiliar > 0 && <span className="num shrink-0 text-[11px] text-unfamiliar">{r.unfamiliar}</span>}
                    </div>
                  </Link>
                </li>
              )
            })}
          </ul>
        </ScrollArea>
      )}
    </Panel>
  )
}

function Timeline({ rec, t0, span, onJump }: { rec: RecordingDetail; t0: number; span: number; onJump: (t: number) => void }) {
  const n = rec.windows.length
  return (
    <div>
      <div className="relative flex h-6 cursor-pointer overflow-hidden rounded-md bg-muted" role="slider" tabIndex={0}
        aria-label="Whole recording timeline" aria-valuemin={0} aria-valuemax={rec.duration} aria-valuenow={t0}
        onKeyDown={e => { if (e.key === 'ArrowRight') onJump(t0 + span); if (e.key === 'ArrowLeft') onJump(t0 - span) }}
        onClick={e => { const b = e.currentTarget.getBoundingClientRect(); onJump(((e.clientX - b.left) / b.width) * rec.duration - span / 2) }}>
        {rec.windows.map(w => (
          <span key={w.time} className="flex h-full items-end" style={{ width: `${100 / n}%` }}>
            <span className="block w-full" style={{ height: `${DECISIONS[w.decision].strip * 100}%`, background: DECISIONS[w.decision].color }} />
          </span>
        ))}
        <span className="pointer-events-none absolute inset-y-0 rounded-sm border-2 border-lichen" style={{ left: `${(t0 / rec.duration) * 100}%`, width: `${(span / rec.duration) * 100}%` }} />
      </div>
      <div className="mt-1 flex justify-between text-[10px] text-muted-foreground"><span className="num">0:00</span><span>Click anywhere to jump</span><span className="num">{fmt.time(rec.duration)}</span></div>
    </div>
  )
}

function Inspector({ w, classes }: { w: AudioWindow; classes: string[] }) {
  const scores = classes.map(c => [c, w[`p_${c}`] as number] as const).sort((a, b) => b[1] - a[1])
  const nearest = (w.nearest ?? '').split(' | ').filter(Boolean)
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-2">
        <span className="num text-sm">{fmt.time(w.time)}–{fmt.time(w.time + 2)}</span>
        <DecisionBadge d={w.decision} />
        {w.labels && <Badge variant="secondary">{w.labels}</Badge>}
        {w.priority > 0 && <Badge variant="outline" className="num">priority {fmt.num(w.priority, 0)}</Badge>}
      </div>
      <p className="text-sm leading-relaxed text-foreground/90">{w.reason}</p>
      {w.truth ? <Note>An expert marked <b className="text-lichen">{w.truth}</b> here. Shown only to check the model; the model never sees it.</Note>
        : <p className="text-xs text-muted-foreground">No expert label for this clip.</p>}
      <div className="grid gap-4 md:grid-cols-2">
        <div>
          <h3 className="mb-2 font-sans text-xs font-semibold text-muted-foreground">Evidence</h3>
          <div className="space-y-1.5 text-xs">
            <div className="grid grid-cols-[6rem_1fr] items-center gap-2"><span>Animal sound</span><Meter value={w.p_bio} label="animal sound score" /></div>
            <div className="grid grid-cols-[6rem_1fr] items-center gap-2"><span>Noise</span><Meter value={w.p_noise} color="var(--noise)" label="noise score" /></div>
            <div className="grid grid-cols-[6rem_1fr] items-center gap-2"><span>Unfamiliar</span><Meter value={Math.min(1, w.novelty)} color="var(--unfamiliar)" label="unfamiliarity" /></div>
            <p className="num pt-1 text-muted-foreground">louder than background by {fmt.num(w.snr_db, 1)} dB{w.quality_flags ? ` · problems: ${w.quality_flags}` : ''}</p>
          </div>
        </div>
        <div>
          <h3 className="mb-2 font-sans text-xs font-semibold text-muted-foreground">How much it sounds like each known species</h3>
          <div className="space-y-1.5 text-xs">
            {scores.map(([c, p]) => <div key={c} className="grid grid-cols-[6rem_1fr] items-center gap-2"><span className="truncate">{c}</span><Meter value={p} color="var(--known)" label={`${c} score`} /></div>)}
          </div>
        </div>
      </div>
      {nearest.length > 0 && (
        <div>
          <h3 className="mb-1.5 font-sans text-xs font-semibold text-muted-foreground">Nearest training references (why it looks familiar)</h3>
          <ul className="space-y-1 text-xs">{nearest.map(n => <li key={n} className="num truncate text-foreground/80">{n}</li>)}</ul>
        </div>
      )}
      {(w.eco_reasons || w.priority_reasons) && (
        <div className="grid gap-3 md:grid-cols-2">
          {w.eco_reasons && <div><h3 className="mb-1 font-sans text-xs font-semibold text-muted-foreground">Ecological context</h3><p className="text-xs text-foreground/80">{w.eco_reasons}</p></div>}
          {w.priority_reasons && <div><h3 className="mb-1 font-sans text-xs font-semibold text-muted-foreground">Why it is in the queue</h3><p className="text-xs text-foreground/80">{w.priority_reasons}</p></div>}
        </div>
      )}
    </div>
  )
}

function Detail({ file }: { file: string }) {
  const { data: rec, error, loading } = useApi<RecordingDetail>(`/recordings/${encodeURIComponent(file)}`)
  const [t0, setT0] = useState(0), [span, setSpan] = useState(20), [sel, setSel] = useState<AudioWindow | null>(null), [play, setPlay] = useState<number | null>(null)
  useEffect(() => {
    if (!rec) return
    const first = [...rec.windows].sort((a, b) => b.priority - a.priority)[0]
    const start = first && first.priority > 0 ? Math.max(0, first.time - 4) : 0
    setT0(start); setSel(first && first.priority > 0 ? first : rec.windows[0])
  }, [rec])
  const counts = useMemo(() => {
    const c: Record<string, number> = {}
    rec?.windows.forEach(w => { c[w.decision] = (c[w.decision] ?? 0) + 1 })
    return c
  }, [rec])
  if (error) return <ErrorBox error={error} />
  if (loading || !rec) return <Loading rows={6} />
  const meta = wghMeta(file)
  const maxT0 = Math.max(0, rec.duration - span)
  const jump = (t: number) => setT0(Math.max(0, Math.min(maxT0, Math.round(t))))
  return (
    <div className="space-y-4">
      <Panel title={<span className="flex flex-wrap items-center gap-2"><span className="num">{file}</span><Badge variant="outline">{rec.split}</Badge><Badge variant="secondary">{rec.source}</Badge></span>}
        subtitle={<span className="flex flex-wrap gap-x-4 gap-y-1">
          {meta && <span className="inline-flex items-center gap-1"><MapPin className="size-3" aria-hidden />Site {meta.site} · {meta.date} · {meta.clock} (location withheld)</span>}
          {rec.weather && <span className="inline-flex items-center gap-1"><CloudRain className="size-3" aria-hidden />{rec.weather}</span>}
          <span className="num">{fmt.time(rec.duration)} · {rec.windows.length} windows · {rec.annotations.length} expert boxes</span>
        </span>}>
        <Timeline rec={rec} t0={t0} span={span} onJump={jump} />
        <div className="mt-3"><DecisionLegend counts={counts} /></div>
      </Panel>

      <Panel title="Picture of the sound" subtitle="Time runs left to right, pitch bottom (low) to top (high), brighter = louder. Dashed boxes: calls an expert marked. Strip below: the decision for each moment."
        actions={<div className="flex flex-wrap items-center gap-2">
          <Button size="icon-sm" variant="ghost" onClick={() => jump(t0 - span)} aria-label="Earlier"><ChevronLeft /></Button>
          <Button size="icon-sm" variant="ghost" onClick={() => jump(t0 + span)} aria-label="Later"><ChevronRight /></Button>
          <Select value={String(span)} onValueChange={v => setSpan(+v)}>
            <SelectTrigger size="sm" aria-label="Visible span" className="w-24"><SelectValue /></SelectTrigger>
            <SelectContent>{SPANS.map(s => <SelectItem key={s} value={String(s)}>{s} s</SelectItem>)}</SelectContent>
          </Select>
          <AudioPlay file={file} t0={t0} dur={Math.min(span, 60)} onTime={setPlay} />
        </div>}>
        <Spectrogram file={file} t0={t0} span={span} windows={rec.windows} annotations={rec.annotations} selected={sel?.time} onSelect={setSel} playhead={play} />
        <div className="mt-3 ml-10"><Slider value={[t0]} min={0} max={maxT0 || 1} step={1} onValueChange={([v]) => setT0(v)} aria-label="Start time" /></div>
      </Panel>

      <Panel title="This moment" subtitle="Everything the decision is based on">
        {sel ? <Inspector w={sel} classes={rec.classes} /> : <p className="text-sm text-muted-foreground">Select a step on the strip.</p>}
      </Panel>
    </div>
  )
}

export default function Recordings() {
  const { file } = useParams()
  const navigate = useNavigate()
  const first = useApi<{ rows: RecordingRow[] }>(file ? null : '/recordings?source=wgh&split=test&sort=priority&limit=1')
  useEffect(() => { if (!file && first.data?.rows[0]) navigate(`/recordings/${encodeURIComponent(first.data.rows[0].file)}`, { replace: true }) }, [file, first.data, navigate])
  return (
    <div>
      <PageHeader eyebrow="Sounds" title="Listen, look, and check the reasoning">
        Each recording is cut into 2-second clips. When several birds call at once a clip gets several names; when the
        evidence is weak the system says &ldquo;not sure&rdquo; instead of guessing. Start with the test recordings: the
        models never heard them while learning.
      </PageHeader>
      <div className="grid gap-4 lg:grid-cols-[320px_1fr]">
        <div className="lg:sticky lg:top-20 lg:self-start"><RecordingList current={file} /></div>
        <div id="recording-detail" className="min-w-0 scroll-mt-20">{file ? <Detail key={file} file={decodeURIComponent(file)} /> : <Loading rows={6} />}</div>
      </div>
    </div>
  )
}
