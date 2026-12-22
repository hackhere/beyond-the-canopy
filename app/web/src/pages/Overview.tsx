import { useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import { ArrowRight, AudioLines, Binoculars, Brain, Camera, Filter, Layers, ListChecks } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { EChart, axis } from '@/components/app/EChart'
import Ridgeline from '@/components/app/Ridgeline'
import { DecisionLegend, ErrorBox, Loading, Note, PageHeader, Panel, Stat, useReveal } from '@/components/app/ui'
import { fmt, useApi, type Decision } from '@/lib/api'
import { DECISIONS, DECISION_ORDER, HEX, INK } from '@/lib/decisions'

type Overview = {
  summary: { audio_windows: number; audio_decisions: Record<Decision, number>; image_decisions: Record<Decision, number>; clusters: number; clusters_not_artefact: number; image_clusters?: number; image_clusters_not_artefact?: number; generated: string; audio_model: string; detector: string | null }
  audio_by_source: { source: string; decision: Decision; n: number }[]
  images_by_collection: { collection: string; decision: Decision; n: number }[]
  files: { source: string; n: number }[]
  models: Record<string, any> // eslint-disable-line @typescript-eslint/no-explicit-any
  openset?: { test?: { after?: Record<string, number | null> } } | null
}

const SOURCE_NAMES: Record<string, string> = {
  wgh: 'Western Ghats recordings', 'wgh-unlabelled': 'Unlabelled WGH', esc50: 'ESC-50 environmental sound',
  'starter-video': 'Field video', caltech: 'Caltech camera traps', swg: 'SWG camera traps', inaturalist: 'iNaturalist birds',
}

function StackedShare({ rows, keyName, label }: { rows: { key: string; decision: Decision; n: number }[]; keyName: string; label: string }) {
  const [table, setTable] = useState(false)
  const groups = useMemo(() => {
    const g = new Map<string, Record<string, number>>()
    rows.forEach(r => { const o = g.get(r.key) ?? {}; o[r.decision] = r.n; g.set(r.key, o) })
    return [...g.entries()].map(([k, v]) => ({ key: k, total: Object.values(v).reduce((a, b) => a + b, 0), ...v } as { key: string; total: number } & Record<string, number>))
      .sort((a, b) => b.total - a.total)
  }, [rows])
  const option = useMemo(() => ({
    legend: { show: false },
    tooltip: {
      trigger: 'axis', axisPointer: { type: 'shadow', shadowStyle: { color: 'rgba(128,128,128,0.08)' } },
      formatter: (ps: { axisValue: string; seriesName: string; value: number; dataIndex: number; marker: string }[]) => {
        const g = groups[ps[0].dataIndex]
        return `<b>${SOURCE_NAMES[g.key] ?? g.key}</b> · ${g.total.toLocaleString('en-IN')}<br/>` +
          ps.map(p => `${p.marker}${p.seriesName}: ${(g[p.seriesName as Decision] ?? 0).toLocaleString('en-IN')} (${(p.value * 100).toFixed(1)}%)`).join('<br/>')
      },
    },
    grid: { left: 8, right: 20, top: 6, bottom: 6, containLabel: true },
    xAxis: { type: 'value', max: 1, interval: 0.25, ...axis({ axisLabel: { color: INK.secondary, fontSize: 11, formatter: (v: number) => `${v * 100}%` } }) },
    yAxis: { type: 'category', inverse: true, data: groups.map(g => SOURCE_NAMES[g.key] ?? g.key), ...axis({ splitLine: { show: false } }) },
    series: DECISION_ORDER.map((d, i) => ({
      name: d, type: 'bar', stack: 's', barWidth: 16,
      itemStyle: { color: HEX[d], borderColor: INK.surface, borderWidth: 1, borderRadius: i === DECISION_ORDER.length - 1 ? [0, 4, 4, 0] : 0 },
      data: groups.map(g => (g[d] ?? 0) / g.total),
    })),
  }), [groups])
  return (
    <div>
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <DecisionLegend />
        <Button variant="ghost" size="sm" onClick={() => setTable(t => !t)} aria-pressed={table}>{table ? 'Show chart' : 'Show table'}</Button>
      </div>
      {table ? (
        <Table>
          <TableHeader><TableRow><TableHead>{keyName}</TableHead>{DECISION_ORDER.map(d => <TableHead key={d} className="text-right">{DECISIONS[d].short}</TableHead>)}<TableHead className="text-right">Total</TableHead></TableRow></TableHeader>
          <TableBody>{groups.map(g => (
            <TableRow key={g.key}><TableCell>{SOURCE_NAMES[g.key] ?? g.key}</TableCell>
              {DECISION_ORDER.map(d => <TableCell key={d} className="num text-right">{fmt.int(g[d] ?? 0)}</TableCell>)}
              <TableCell className="num text-right">{fmt.int(g.total)}</TableCell></TableRow>))}
          </TableBody>
        </Table>
      ) : <EChart option={option} height={Math.max(120, groups.length * 34 + 20)} label={label} />}
    </div>
  )
}

const STEPS = [
  { icon: Layers, title: 'Collect and clean', text: 'Sound recordings, camera photos and video are opened, checked for problems and duplicates. Half-downloaded files are skipped.' },
  { icon: Brain, title: 'Learn from scratch', text: 'The audio model starts with random weights. It learns which sounds are alike from unlabelled clips, then learns species from expert labels.' },
  { icon: Filter, title: 'Sort four ways', text: 'Known species, potentially unfamiliar, noise, or not sure. Every decision comes with a reason in plain words.' },
  { icon: Binoculars, title: 'Group the unfamiliar', text: 'Unfamiliar sounds and photos that look or sound alike are grouped. Something that keeps coming back matters more than a one-off.' },
  { icon: ListChecks, title: 'Hand to an expert', text: 'A ranked list with the evidence, similar known examples, time, weather and habitat. The expert confirms or rejects.' },
]

function ModelCard({ name, r, metrics }: { name: string; r: any; metrics: [string, number | null | undefined, string?][] }) { // eslint-disable-line @typescript-eslint/no-explicit-any
  return (
    <div className="surface flex flex-col rounded-xl border p-4" data-reveal>
      <div className="flex items-baseline justify-between gap-2">
        <h3 className="font-sans text-sm font-semibold">{name}</h3>
        <span className="num text-[11px] text-muted-foreground">{r.seconds != null ? `${Math.round(r.seconds)} s train` : ''}</span>
      </div>
      <p className="mt-0.5 text-[11px] text-muted-foreground">{r.initialization ?? 'random initialisation'} · {r.device ?? ''}</p>
      <dl className="mt-3 grid grid-cols-2 gap-x-3 gap-y-2">
        {metrics.map(([k, v, f]) => (
          <div key={k}><dt className="text-[11px] text-muted-foreground">{k}</dt>
            <dd className="num text-base">{f === 'pct' ? fmt.pct(v, 0) : fmt.num(v)}</dd></div>
        ))}
      </dl>
      {r.warning && <p className="mt-3 border-t pt-2 text-[11px] leading-snug text-muted-foreground">{r.warning}</p>}
    </div>
  )
}

export default function Overview() {
  const { data, error, loading } = useApi<Overview>('/overview')
  const inv = useApi<{ rows: { source: string; complete: string; partial: string; size: string; splits: string }[] }>('/inventory')
  const ref = useReveal([!!data])
  if (error) return <ErrorBox error={error} />
  if (loading || !data) return <Loading rows={8} />
  const s = data.summary, m = data.models
  const recordings = data.files.reduce((a, f) => a + f.n, 0)
  const images = Object.values(s.image_decisions ?? {}).reduce((a, b) => a + b, 0)
  const a = m.audio_cnn?.test, det = m.detector?.test?.all?.known, os = data.openset?.test?.after

  return (
    <div ref={ref}>
      <section className="surface relative mb-6 overflow-hidden rounded-2xl border" data-reveal>
        <div aria-hidden className="absolute inset-x-0 bottom-0 h-36 md:inset-0 md:h-auto"><Ridgeline /></div>
        <div aria-hidden className="absolute inset-0 bg-[linear-gradient(180deg,var(--card)_58%,transparent_68%)] md:bg-[linear-gradient(90deg,var(--card)_0%,var(--card)_38%,transparent_78%)]" />
        <div aria-hidden className="absolute inset-x-0 bottom-0 h-16 bg-gradient-to-t from-card/90 to-transparent" />
        <div className="relative px-5 pt-10 pb-32 md:px-8 md:pt-16 md:pb-14">
      <PageHeader eyebrow="Field station · Western Ghats" title="What the canopy said, and what we can't name yet">
        Every sound clip and camera photo below was checked by models this project trained from scratch, then
        sorted into <b className="text-foreground">known species</b>, <b className="text-foreground">potentially unfamiliar</b>,
        <b className="text-foreground"> noise</b> or <b className="text-foreground">ambiguous</b>. Unfamiliar means
        &ldquo;worth an expert&rsquo;s ear&rdquo;, never &ldquo;new species&rdquo;.
      </PageHeader>
        </div>
      </section>

      <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-5">
        <Stat label="Sound clips checked" value={s.audio_windows} hint="2 seconds each, one every second" />
        <Stat label="Recordings & clips" value={recordings} hint="Forest recordings, noise samples, field video" />
        <Stat label="Camera and bird photos" value={images} hint="Caltech, SWG and iNaturalist" />
        <Stat label="Potentially unfamiliar clips" value={s.audio_decisions?.['potentially unfamiliar']} tone="var(--unfamiliar)" hint="leads for an expert, not claims" />
        <Stat label="Repeating unfamiliar groups" value={s.clusters_not_artefact + (s.image_clusters_not_artefact ?? 0)} hint={`${s.clusters_not_artefact} sound, ${s.image_clusters_not_artefact ?? 0} photo; others look like noise`} />
      </div>

      <div className="mt-6 grid gap-4 xl:grid-cols-5">
        <Panel title="Sound decisions by source" subtitle="Share of clips per source; hover for counts" className="xl:col-span-3">
          <StackedShare rows={data.audio_by_source.map(r => ({ key: r.source, decision: r.decision, n: r.n }))} keyName="Source" label="Stacked bar of audio decision shares by source" />
        </Panel>
        <Panel title="Photo decisions" subtitle="Per collection" className="xl:col-span-2">
          <StackedShare rows={data.images_by_collection.map(r => ({ key: r.collection, decision: r.decision, n: r.n }))} keyName="Collection" label="Stacked bar of image decision shares by collection" />
        </Panel>
      </div>

      <Panel title="How a decision is made" className="mt-4" bodyClass="p-0">
        <ol className="grid divide-y md:grid-cols-5 md:divide-x md:divide-y-0">
          {STEPS.map((st, i) => (
            <li key={st.title} className="p-4">
              <div className="flex items-center gap-2 text-lichen"><st.icon className="size-4" aria-hidden /><span className="num text-[11px] text-muted-foreground">0{i + 1}</span></div>
              <h3 className="mt-2 font-sans text-sm font-semibold">{st.title}</h3>
              <p className="mt-1 text-xs leading-relaxed text-muted-foreground">{st.text}</p>
            </li>
          ))}
        </ol>
      </Panel>

      <div className="mt-8 mb-3 flex items-end justify-between">
        <div><h2 className="text-xl">How well the models do</h2><p className="text-xs text-muted-foreground">Measured on test data from other days, cameras or photographers. Test sets are small, so read these as rough.</p></div>
        <Button asChild variant="ghost" size="sm"><Link to="/models">All results <ArrowRight /></Link></Button>
      </div>
      <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-4">
        {m.audio_cnn && <ModelCard name="Sound model" r={m.audio_cnn} metrics={[['Known species (F1, 0–1)', os?.known_macro_f1 ?? a?.known_macro_f1], ['Noise caught', os?.noise_rejection ?? a?.noise_rejection, 'pct'], ['Unseen birds flagged', os?.heldout_flagged_unfamiliar ?? a?.unknown_flag_rate, 'pct'], ['Unseen kept out of known', os?.heldout_not_forced_known ?? a?.unknown_not_forced_into_known, 'pct']]} />}
        {m.detector && <ModelCard name="Animal finder" r={{ ...m.detector, warning: 'Draws a box round each animal; misses most small animals, so counts are rough.' }} metrics={[['Box quality (0–1)', det?.ap50], ['Animals found', det?.recall, 'pct'], ['Count exactly right', det?.count_exact, 'pct'], ['Empty photo, false box', det?.empty_with_false_box, 'pct']]} />}
        {(['image_swg', 'image_caltech', 'image_inaturalist'] as const).filter(k => m[k]).slice(0, 2).map(k => (
          <ModelCard key={k} name={{ image_swg: 'Camera model (SWG)', image_caltech: 'Camera model (Caltech)', image_inaturalist: 'Bird photo model' }[k]} r={m[k]}
            metrics={[['Correct', m[k].test.test_accuracy, 'pct'], ['F1 (0–1)', m[k].test.test_macro_f1], ['Tells unseen from known', m[k].test.unknown_auroc], ['Empty frames caught', m[k].test.empty_rejection, 'pct']]} />
        ))}
      </div>

      <div className="mt-8 grid gap-4 lg:grid-cols-3">
        <Panel title="Data on this machine" subtitle="Complete files only; half-downloaded files are left out" className="lg:col-span-2" bodyClass="p-0">
          {inv.data ? (
            <Table>
              <TableHeader><TableRow><TableHead className="pl-4">Source</TableHead><TableHead className="text-right">Complete</TableHead><TableHead className="text-right">Partial</TableHead><TableHead className="text-right">Size</TableHead><TableHead>Train / check / test</TableHead></TableRow></TableHeader>
              <TableBody>{inv.data.rows.map(r => (
                <TableRow key={r.source}><TableCell className="pl-4">{r.source}</TableCell><TableCell className="num text-right">{r.complete}</TableCell>
                  <TableCell className="num text-right">{r.partial}</TableCell><TableCell className="num text-right">{r.size}</TableCell>
                  <TableCell className="text-xs text-muted-foreground">{r.splits}</TableCell></TableRow>))}
              </TableBody>
            </Table>
          ) : <Loading className="p-4" />}
        </Panel>
        <div className="space-y-3">
          <Panel title="Start reviewing">
            <div className="grid gap-2">
              {[['/queue', ListChecks, 'Open the ranked review queue'], ['/recordings', AudioLines, 'Listen to a recording'], ['/camera', Camera, 'Look through camera photos'], ['/discovery', Binoculars, 'See unfamiliar things that repeat'], ['/analyse', Layers, 'Check your own sound or photo']].map(([to, Icon, t]) => {
                const I = Icon as typeof ListChecks
                return <Button key={to as string} asChild variant="secondary" className="justify-start"><Link to={to as string}><I /> {t as string}</Link></Button>
              })}
            </div>
          </Panel>
          <Note>Analysis generated {s.generated}. Sound model <code className="num">{s.audio_model}</code>{s.detector && <> · animal finder <code className="num">{s.detector}</code></>}. Rerun <code>python -m canopy.analysis.run</code> after retraining.</Note>
        </div>
      </div>
    </div>
  )
}
