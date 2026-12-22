import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { ArrowRight, Download } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { ScrollArea } from '@/components/ui/scroll-area'
import { ContinuousTabs } from '@/components/continuous-tabs'
import { BoxedImage } from '@/components/app/BoxedImage'
import { AudioPlay, Spectrogram } from '@/components/app/Spectrogram'
import { DecisionBadge, ErrorBox, Loading, Note, PageHeader, Panel, toDetail } from '@/components/app/ui'
import { ReviewBox } from '@/components/app/ReviewBox'
import { STATIC, api, fmt, getJSON, useApi, useNames, wghMeta, type Decision, type ImageRow, type Review } from '@/lib/api'
import { cn } from '@/lib/utils'

type AudioItem = { kind: 'audio'; file: string; time: number; decision: Decision; labels: string | null; reason: string; priority: number; priority_reasons: string; cluster: number | null; truth: string | null; novelty: number; nearest: string | null; source: string }
type ImageItem = { kind: 'image'; collection: string; file: string; decision: Decision; top: string; confidence: number; reason: string; priority: number; nearest: string | null; truth: string; animals: number | null }

function AudioDetail({ it, onSaved }: { it: AudioItem; onSaved: (r: Review) => void }) {
  const name = useNames()
  const t0 = Math.max(0, it.time - 3)
  const rec = useApi<{ windows: never[]; annotations: never[] }>(`/recordings/${encodeURIComponent(it.file)}`)
  const [play, setPlay] = useState<number | null>(null)
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-2">
        <DecisionBadge d={it.decision} />
        <Badge variant="outline" className="num">priority {fmt.num(it.priority, 0)}</Badge>
        {it.cluster != null && it.cluster >= 0 && <Badge variant="secondary">repeating group {it.cluster}</Badge>}
        <span className="num text-xs text-muted-foreground">{it.file} @ {fmt.time(it.time)}</span>
      </div>
      <Spectrogram file={it.file} t0={t0} span={8} windows={rec.data?.windows ?? []} annotations={rec.data?.annotations ?? []} selected={it.time} playhead={play} height={200} />
      <div className="flex flex-wrap gap-2">
        <AudioPlay file={it.file} t0={t0} dur={8} onTime={setPlay} />
        <Button asChild size="sm" variant="ghost"><Link to={`/recordings/${encodeURIComponent(it.file)}`}>Open full recording <ArrowRight /></Link></Button>
      </div>
      <dl className="grid gap-3 text-sm md:grid-cols-2">
        <div><dt className="text-xs text-muted-foreground">Why this decision</dt><dd className="mt-0.5">{it.reason}</dd></div>
        <div><dt className="text-xs text-muted-foreground">Why it ranks here</dt><dd className="mt-0.5">{it.priority_reasons}</dd></div>
        <div><dt className="text-xs text-muted-foreground">Closest training examples</dt><dd className="num mt-0.5 text-xs text-foreground/80">{it.nearest?.split(' | ').map(n => <span key={n} className="block truncate">{n}</span>) ?? '–'}</dd></div>
        <div><dt className="text-xs text-muted-foreground">Expert label (only used to check accuracy)</dt><dd className="mt-0.5 text-lichen">{it.truth ? name(it.truth) : 'none'}</dd></div>
      </dl>
      <ReviewBox kind="audio" item={`${it.file}@${it.time}`} onSaved={onSaved} />
    </div>
  )
}

function ImageDetail({ it, onSaved }: { it: ImageItem; onSaved: (r: Review) => void }) {
  const name = useNames()
  const { data } = useApi<{ rows: ImageRow[] }>(`/images?collection=${it.collection}&limit=500`)
  const row = data?.rows.find(r => r.file === it.file)
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-2"><DecisionBadge d={it.decision} /><Badge variant="outline" className="num">priority {fmt.num(it.priority, 0)}</Badge><span className="text-xs text-muted-foreground">{it.collection}</span></div>
      {row ? <BoxedImage collection={row.collection} file={row.file} width={row.width} height={row.height} boxes={row.boxes} detections={row.detections} alt={`Frame ${row.file}`} w={960} /> : <Loading rows={4} />}
      <p className="text-sm">{it.reason}</p>
      <p className="text-xs text-muted-foreground">Best guess {name(it.top)} ({fmt.pct(it.confidence)}) · source label <span className="text-lichen">{name(it.truth)}</span>{it.animals != null ? ` · ${it.animals} animal(s) found` : ''}</p>
      <ReviewBox kind="image" item={`${it.collection}/${it.file}`} onSaved={onSaved} />
    </div>
  )
}

export default function Queue() {
  const { data, error, loading } = useApi<{ audio: AudioItem[]; images: ImageItem[]; audio_total: number }>('/queue?limit=150')
  const [kind, setKind] = useState('audio')
  const [pick, setPick] = useState(0)
  const [done, setDone] = useState<Record<string, Review>>({})
  useEffect(() => { getJSON<Review[]>('/reviews').then(rs => setDone(Object.fromEntries(rs.map(r => [`${r.kind}:${r.item}`, r])))).catch(() => {}) }, [])
  const keyOf = (x: AudioItem | ImageItem) => x.kind === 'audio' ? `audio:${x.file}@${x.time}` : `image:${x.collection}/${x.file}`
  const saved = (r: Review) => setDone(d => ({ ...d, [`${r.kind}:${r.item}`]: r }))
  if (error) return <ErrorBox error={error} />
  if (loading || !data) return <Loading rows={8} />
  const items: (AudioItem | ImageItem)[] = kind === 'audio' ? data.audio : data.images
  const it = items[Math.min(pick, items.length - 1)]
  return (
    <div>
      <PageHeader eyebrow="Review queue" title="What to check first">
        Items rise to the top when they sound or look unlike anything known, are clearly an animal, are recorded cleanly,
        repeat across recordings, or turn up at an unusual time or place. Confirm, reject or mark each one for
        investigation, and download an evidence report. {fmt.int(data.audio_total)} sound clips qualify; the top 150 are listed.
      </PageHeader>
      <div className="-mt-2 mb-4 flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
        <span>{Object.keys(done).length} item{Object.keys(done).length === 1 ? '' : 's'} reviewed</span>
        {!STATIC && <Button asChild size="sm" variant="outline"><a href={api('/reviews.csv')} download><Download aria-hidden />Export all reviews (CSV)</a></Button>}
      </div>
      <div className="mb-4"><ContinuousTabs groupId="queue" tabs={[{ id: 'audio', label: `Sounds (${data.audio.length})` }, { id: 'image', label: `Photos (${data.images.length})` }]} defaultActiveId="audio" onChange={k => { setKind(k); setPick(0) }} /></div>
      {items.length === 0 ? <Note>Nothing in this queue.</Note> : (
        <div className="grid gap-4 lg:grid-cols-[360px_1fr]">
          <Panel bodyClass="p-0" className="lg:sticky lg:top-20 lg:self-start">
            <ScrollArea className="h-[42vh] min-h-60 lg:h-[calc(100vh-260px)] lg:min-h-80">
              <ol className="divide-y">
                {items.map((x, i) => (
                  <li key={`${x.file}${'time' in x ? x.time : ''}`}>
                    <button type="button" onClick={() => { setPick(i); toDetail('queue-detail') }} aria-current={i === pick ? 'true' : undefined}
                      className={cn('grid w-full grid-cols-[2rem_1fr_auto] items-start gap-2 px-3 py-2.5 text-left transition-colors hover:bg-accent/60', i === pick && 'bg-accent')}>
                      <span className="num pt-0.5 text-xs text-muted-foreground">{i + 1}</span>
                      <span className="min-w-0">
                        <span className="block truncate text-xs text-foreground">
                          {x.kind === 'audio' ? (wghMeta(x.file) ? `Site ${wghMeta(x.file)!.site} · ${wghMeta(x.file)!.date} @ ${fmt.time(x.time)}` : `${x.file} @ ${fmt.time(x.time)}`) : `${x.collection} · ${x.file}`}
                        </span>
                        <span className="mt-1 flex flex-wrap items-center gap-1.5"><DecisionBadge d={x.decision} compact />{done[keyOf(x)] && <span className="text-[10px] text-muted-foreground">· reviewed: {done[keyOf(x)].status}</span>}</span>
                      </span>
                      <span className="num text-sm text-lichen">{fmt.num(x.priority, 0)}</span>
                    </button>
                  </li>
                ))}
              </ol>
            </ScrollArea>
          </Panel>
          <Panel id="queue-detail" className="scroll-mt-20" title={`Item ${Math.min(pick, items.length - 1) + 1}`} subtitle="Listen or look, then decide. The system only suggests.">
            {it.kind === 'audio' ? <AudioDetail key={`${it.file}${it.time}`} it={it} onSaved={saved} /> : <ImageDetail key={it.file} it={it} onSaved={saved} />}
          </Panel>
        </div>
      )}
    </div>
  )
}
