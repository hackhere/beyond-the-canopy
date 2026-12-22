import { useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { Repeat, ShieldAlert } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { EChart, axis } from '@/components/app/EChart'
import { AudioPlay, Spectrogram } from '@/components/app/Spectrogram'
import { DecisionBadge, DecisionLegend, ErrorBox, Loading, Note, PageHeader, Panel } from '@/components/app/ui'
import { ReviewBox } from '@/components/app/ReviewBox'
import { ContinuousTabs } from '@/components/continuous-tabs'
import { api, fmt, useApi, useNames, wghMeta, type Cluster, type Decision, type ImageCluster } from '@/lib/api'
import { DECISION_ORDER, HEX, INK } from '@/lib/decisions'
import { cn } from '@/lib/utils'

type Member = { file: string; time: number; decision: Decision; labels: string | null; truth: string | null; novelty: number; p_bio: number; snr_db: number; reason: string; source: string }
type Point = { pc1: number; pc2: number; decision: Decision; file: string; time: number; labels: string | null; truth: string | null; cluster: number | null }

function Members({ cid }: { cid: number }) {
  const { data, loading, error } = useApi<{ members: Member[]; recordings: { file: string; n: number }[] }>(`/clusters/${cid}?limit=12`)
  if (error) return <ErrorBox error={error} />
  if (loading || !data) return <Loading rows={4} />
  const max = Math.max(...data.recordings.map(r => r.n), 1)
  return (
    <div className="grid gap-4 xl:grid-cols-[1fr_280px]">
      <ul className="grid gap-3 sm:grid-cols-2 2xl:grid-cols-3">
        {data.members.map(m => (
          <li key={`${m.file}${m.time}`} className="rounded-lg border bg-surface-2 p-2.5">
            <Spectrogram file={m.file} t0={m.time} span={2} height={110} showStrip={false} />
            <div className="mt-2 flex items-center justify-between gap-2">
              <DecisionBadge d={m.decision} compact />
              <AudioPlay file={m.file} t0={m.time} dur={2} />
            </div>
            <p className="mt-1.5 truncate text-[11px] text-muted-foreground">
              <Link className="underline-offset-2 hover:text-foreground hover:underline" to={`/recordings/${encodeURIComponent(m.file)}`}>{wghMeta(m.file) ? `Site ${wghMeta(m.file)!.site} · ${wghMeta(m.file)!.date}` : m.file}</Link>
              <span className="num"> @ {fmt.time(m.time)} · unfamiliarity {fmt.num(m.novelty)}</span>
            </p>
            <p className="text-[11px] text-muted-foreground">expert label: {m.truth ? <span className="text-lichen">{m.truth}</span> : 'none'}</p>
          </li>
        ))}
      </ul>
      <div>
        <h3 className="mb-2 font-sans text-xs font-semibold text-muted-foreground">How often it repeats, per recording</h3>
        <ul className="space-y-1.5">
          {data.recordings.slice(0, 16).map(r => (
            <li key={r.file} className="grid grid-cols-[1fr_auto] items-center gap-2 text-[11px]">
              <div className="min-w-0">
                <p className="truncate text-foreground/80">{wghMeta(r.file) ? `Site ${wghMeta(r.file)!.site} · ${wghMeta(r.file)!.date} ${wghMeta(r.file)!.clock}` : r.file}</p>
                <div className="mt-0.5 h-1 rounded-full bg-muted"><div className="h-full rounded-full bg-lichen/70" style={{ width: `${(r.n / max) * 100}%` }} /></div>
              </div>
              <span className="num text-muted-foreground">{r.n}</span>
            </li>
          ))}
        </ul>
      </div>
    </div>
  )
}

function EmbeddingMap() {
  const { data } = useApi<Point[]>('/embedding?n=5000')
  const option = useMemo(() => !data ? null : ({
    tooltip: { trigger: 'item', formatter: (p: { data: [number, number, Point] }) => { const d = p.data[2]; return `<b>${d.decision}</b>${d.labels ? ` · ${d.labels}` : ''}<br/>${d.file} @ ${fmt.time(d.time)}<br/>expert label: ${d.truth || 'none'}${d.cluster != null && d.cluster >= 0 ? `<br/>group ${d.cluster}` : ''}` } },
    grid: { left: 8, right: 12, top: 8, bottom: 8, containLabel: true },
    xAxis: { type: 'value', name: '', ...axis({ splitLine: { show: false } }) },
    yAxis: { type: 'value', name: '', ...axis({ splitLine: { show: false } }) },
    series: [...DECISION_ORDER].reverse().map(d => ({
      name: d, type: 'scatter', symbolSize: d === 'noise / false detection' ? 3 : 4, large: true,
      itemStyle: { color: HEX[d], opacity: d === 'noise / false detection' ? 0.35 : 0.75, borderColor: INK.surface, borderWidth: 0.5 },
      data: data.filter(p => p.decision === d).map(p => [p.pc1, p.pc2, p]),
    })),
  }), [data])
  return option ? <EChart option={option} height={360} label="Map of sounds: similar sounds sit close together, coloured by decision" /> : <Loading rows={5} />
}

function PhotoGroups() {
  const { data, error, loading } = useApi<ImageCluster[]>('/image-clusters')
  const name = useNames()
  const [key, setKey] = useState<string | null>(null)
  if (error) return <ErrorBox error={error} />
  if (loading || !data) return <Loading rows={4} />
  if (data.length === 0) return <Note>No repeating groups of unfamiliar photos yet. Groups need at least three similar photos.</Note>
  const k = (c: ImageCluster) => `${c.collection}/${c.cluster}`
  const active = data.find(c => k(c) === key) ?? data.find(c => !c.likely_artefact) ?? data[0]
  return (
    <>
      <ul className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
        {data.map(c => (
          <li key={k(c)}>
            <button type="button" onClick={() => setKey(k(c))} aria-pressed={active === c}
              className={cn('surface w-full rounded-xl border p-3 text-left transition-[transform,border-color] hover:-translate-y-0.5 hover:border-ring focus-visible:outline-2 focus-visible:outline-lichen',
                active === c && 'border-lichen/60 bg-accent', !!c.likely_artefact && 'opacity-80')}>
              <div className="grid grid-cols-4 gap-1">
                {c.files.slice(0, 4).map(f => <img key={f} src={api(`/image/${c.collection}/${encodeURIComponent(f)}?w=160`)} alt="" loading="lazy" className="aspect-square w-full rounded object-cover" />)}
              </div>
              <div className="mt-2.5 flex items-center justify-between gap-2">
                <h3 className="font-sans text-sm font-semibold">{c.collection} · group {c.cluster}</h3>
                {c.likely_artefact ? <Badge variant="outline" className="gap-1"><ShieldAlert className="size-3" aria-hidden />probably not an animal</Badge>
                  : <Badge className="gap-1 bg-unfamiliar/15 text-foreground"><Repeat className="size-3 text-unfamiliar" aria-hidden />repeats</Badge>}
              </div>
              <p className="mt-1.5 text-xs text-muted-foreground"><span className="num text-foreground">{c.size}</span> photos from <span className="num text-foreground">{c.cameras}</span> camera{c.cameras === 1 ? '' : 's'} · closest known: {name(c.closest_known)}</p>
              <p className="mt-1 text-[11px] text-muted-foreground">{c.artefact_reasons ? `${c.artefact_reasons} · ` : ''}source labels inside: mostly {name(c.truth_majority) || '–'} ({fmt.pct(c.truth_purity)})</p>
            </button>
          </li>
        ))}
      </ul>
      {active && (
        <Panel title={`${active.collection} · group ${active.cluster}`} subtitle="Most unfamiliar photos first. Do they show the same kind of animal?" className="mt-5">
          <ul className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-4 2xl:grid-cols-6">
            {active.files.map(f => <li key={f}><img src={api(`/image/${active.collection}/${encodeURIComponent(f)}?w=480`)} alt={`Photo ${f}`} loading="lazy" className="aspect-[4/3] w-full rounded-md border object-cover" /><p className="num mt-1 truncate text-[10px] text-muted-foreground">{f}</p></li>)}
          </ul>
          <div className="mt-4"><ReviewBox key={k(active)} kind="image-group" item={k(active)} /></div>
        </Panel>
      )}
    </>
  )
}

function SoundGroups() {
  const { data, error, loading } = useApi<Cluster[]>('/clusters')
  const name = useNames()
  const [cid, setCid] = useState<number | null>(null)
  if (error) return <ErrorBox error={error} />
  if (loading || !data) return <Loading rows={6} />
  const active = cid ?? data.find(c => !c.likely_artefact)?.cluster ?? data[0]?.cluster
  return (
    <>
      <ul className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
        {data.map(c => {
          const artefact = !!c.likely_artefact
          return (
            <li key={c.cluster}>
              <button type="button" onClick={() => setCid(c.cluster)} aria-pressed={active === c.cluster}
                className={cn('surface w-full rounded-xl border p-4 text-left transition-[transform,border-color] hover:-translate-y-0.5 hover:border-ring focus-visible:outline-2 focus-visible:outline-lichen',
                  active === c.cluster && 'border-lichen/60 bg-accent', artefact && 'opacity-80')}>
                <div className="flex items-center justify-between gap-2">
                  <h3 className="font-sans text-sm font-semibold">Sound group {c.cluster}</h3>
                  {artefact ? <Badge variant="outline" className="gap-1"><ShieldAlert className="size-3" aria-hidden />probably not an animal</Badge>
                    : <Badge className="gap-1 bg-unfamiliar/15 text-foreground"><Repeat className="size-3 text-unfamiliar" aria-hidden />repeats</Badge>}
                </div>
                <dl className="mt-3 grid grid-cols-3 gap-2 text-xs">
                  <div><dt className="text-muted-foreground">Clips</dt><dd className="num text-base">{fmt.int(c.size)}</dd></div>
                  <div><dt className="text-muted-foreground">Recordings</dt><dd className="num text-base">{fmt.int(c.recordings)}</dd></div>
                  <div><dt className="text-muted-foreground">Unfamiliar</dt><dd className="num text-base">{fmt.num(c.mean_novelty)}</dd></div>
                  <div><dt className="text-muted-foreground">Animal sound</dt><dd className="num">{fmt.num(c.mean_biophony)}</dd></div>
                  <div><dt className="text-muted-foreground">Noise</dt><dd className="num">{fmt.num(c.mean_noise)}</dd></div>
                  <div><dt className="text-muted-foreground">Clarity</dt><dd className="num">{fmt.num(c.mean_snr_db, 1)} dB</dd></div>
                </dl>
                <p className="mt-2 text-[11px] text-muted-foreground">
                  {artefact && c.artefact_reasons ? `${c.artefact_reasons} · ` : ''}check: {c.truth_labelled} have expert labels, mostly {name(c.truth_majority) || '–'} ({fmt.pct(c.truth_purity)})
                </p>
              </button>
            </li>
          )
        })}
      </ul>
      {active != null && (
        <Panel title={`Sound group ${active}: clearest examples`} subtitle="Most unfamiliar first. Play them: do they come from the same kind of animal?" className="mt-5">
          <Members key={active} cid={active} />
          <div className="mt-4"><ReviewBox key={active} kind="audio-group" item={String(active)} /></div>
        </Panel>
      )}
      <Panel title="Map of sounds" subtitle="5,000 clips placed so that similar sounds sit close together. Hover a dot for its file, time and decision." className="mt-4"
        actions={<DecisionLegend />}>
        <EmbeddingMap />
      </Panel>
    </>
  )
}

export default function Discovery() {
  const [tab, setTab] = useState('sound')
  return (
    <div>
      <PageHeader eyebrow="Discovery" title="Unfamiliar things that keep coming back">
        Sounds and photos that match no known species are grouped by how similar they are. Something that repeats across
        many recordings or cameras is a stronger lead than a single odd moment. Groups that are mostly noise, poor photos
        or one short burst are marked as probably not an animal.
      </PageHeader>
      <Note tone="warn">These are leads for an expert, not new species. Expert and source labels are shown only to check how well the grouping works; they were not used to make the groups.</Note>
      <div className="mt-5 mb-4"><ContinuousTabs groupId="discovery" tabs={[{ id: 'sound', label: 'Sound groups' }, { id: 'photo', label: 'Photo groups' }]} defaultActiveId="sound" onChange={setTab} /></div>
      {tab === 'sound' ? <SoundGroups /> : <PhotoGroups />}
    </div>
  )
}
