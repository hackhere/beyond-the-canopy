import { useMemo } from 'react'
import { ArrowDownRight, ArrowUpRight, Minus } from 'lucide-react'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { EChart, axis } from '@/components/app/EChart'
import { DecisionBadge, ErrorBox, Loading, Note, PageHeader, Panel, useReveal } from '@/components/app/ui'
import { fmt, useApi, useNames, type Decision } from '@/lib/api'
import { DECISION_ORDER, INK } from '@/lib/decisions'

type Any = any // eslint-disable-line @typescript-eslint/no-explicit-any

/** Sequential single-hue cell fill (magnitude 0..1) on the dark surface; the number is always printed. */
const cell = (v: number | null) => (v == null ? undefined : `color-mix(in oklab, var(--known) ${Math.round(v * 70)}%, var(--card))`)

const METRICS: [string, string, boolean][] = [
  ['known_macro_f1', 'Known species score (F1, 0–1)', true], ['noise_rejection', 'Noise correctly called noise', true],
  ['heldout_flagged_unfamiliar', 'Unseen species flagged unfamiliar', true], ['heldout_not_forced_known', 'Unseen species kept out of known names', true],
  ['known_false_alarm_unfamiliar', 'Known calls wrongly flagged unfamiliar', false], ['known_wrongly_noise', 'Known calls wrongly called noise', false],
  ['unknown_auroc', 'Tells unseen from known (0.5 = chance, 1 = perfect)', true],
]
const GROUPS: Record<string, string> = { known: 'Known species', 'held-out': 'Unseen species (held out)', 'other annotated': 'Other birds the model was not taught', mixed: 'Known and unseen together', noise: 'Noise (ESC-50)', 'ESC animal': 'Other animals (ESC-50)', unannotated: 'No expert label' }

function Delta({ a, b, higher }: { a: number | null; b: number | null; higher: boolean }) {
  if (a == null || b == null) return <Minus className="inline size-3.5 text-muted-foreground" aria-label="not comparable" />
  const d = b - a
  if (Math.abs(d) < 0.005) return <span className="num text-xs text-muted-foreground">±0</span>
  const better = higher ? d > 0 : d < 0
  const Icon = d > 0 ? ArrowUpRight : ArrowDownRight
  return <span className={`num inline-flex items-center gap-0.5 text-xs ${better ? 'text-known' : 'text-unfamiliar'}`}><Icon className="size-3.5" aria-hidden />{d > 0 ? '+' : ''}{d.toFixed(3)} <span className="sr-only">{better ? 'better' : 'worse'}</span></span>
}

export default function Models() {
  const { data, error, loading } = useApi<Any>('/overview')
  const name = useNames()
  const ref = useReveal([!!data])
  const curve = useMemo(() => {
    const c = data?.audio_curves
    if (!c) return null
    const ssl = c.ssl ?? [], sup = c.supervised ?? []
    return {
      tooltip: { trigger: 'axis' },
      legend: { show: false }, grid: { left: 8, right: 16, top: 28, bottom: 8, containLabel: true },
      xAxis: { type: 'category', data: [...ssl.map((_: number, i: number) => `unlabelled ${i + 1}`), ...sup.map((_: number, i: number) => `labelled ${i + 1}`)], ...axis({ axisLabel: { color: INK.secondary, fontSize: 10, interval: 4, hideOverlap: true }, splitLine: { show: false } }) },
      yAxis: { type: 'log', name: 'error', ...axis() },
      series: [{ name: 'training error', type: 'line', symbol: 'none', lineStyle: { width: 2, color: INK.lichen }, data: [...ssl, ...sup],
        markLine: { symbol: 'none', label: { color: INK.secondary, formatter: 'labelled stage starts' }, lineStyle: { color: INK.secondary, type: 'dashed' }, data: [{ xAxis: `labelled 1` }] } }],
    }
  }, [data])
  if (error) return <ErrorBox error={error} />
  if (loading || !data) return <Loading rows={8} />
  const m = data.models, a = m.audio_cnn?.test, cmp = data.compare, os = data.openset
  const after = os?.test?.after
  const truthRows: [string, Record<string, number | null>][] = after
    ? ['known', 'held-out', 'other annotated', 'noise', 'ESC animal'].filter(g => after.decisions_by_group[g]).map(g => [GROUPS[g] ?? g, { ...after.decisions_by_group[g], n: after.windows[g] }])
    : a ? Object.entries(a.decision_rates_by_truth as Record<string, Record<string, number | null>>) : []

  return (
    <div ref={ref}>
      <PageHeader eyebrow="Models & results" title="How well it works, measured on data the models never saw">
        Test data comes from different days and sites (sound), different cameras (camera traps) or different photographers
        (bird photos) than the training data. Three bird species were hidden from training on purpose, to test whether the
        system notices something new. Every setting was chosen on separate validation data, never on the test data.
      </PageHeader>

      {a && (
        <div className="grid gap-4 2xl:grid-cols-2">
          <Panel title="What the sound model decides, by what was really there" subtitle={`${after ? `${os.test.recordings} test recordings, current settings. ` : ''}Each row adds up to 100%. Ideal: known species → Known, unseen species → Unfamiliar, noise → Noise.`}>
            <div className="overflow-x-auto">
              <Table>
                <TableHeader><TableRow><TableHead>What was there</TableHead>{DECISION_ORDER.map(d => <TableHead key={d} className="text-center"><DecisionBadge d={d as Decision} compact /></TableHead>)}<TableHead className="text-right">clips</TableHead></TableRow></TableHeader>
                <TableBody>{truthRows.map(([g, r]) => (
                  <TableRow key={g}><TableCell className="text-xs">{g}</TableCell>
                    {DECISION_ORDER.map(d => <TableCell key={d} className="num text-center text-xs" style={{ background: cell(r[d] as number) }}>{fmt.pct(r[d] as number, 1)}</TableCell>)}
                    <TableCell className="num text-right text-xs">{fmt.int(r.n as number)}</TableCell></TableRow>))}
                </TableBody>
              </Table>
            </div>
            <div className="mt-3"><Note tone="warn">The weak spot: unseen species are still mostly given a known name{after ? ` (${fmt.pct(1 - (after.heldout_not_forced_known ?? 0))} of their clips)` : ''}. Often a known bird is probably calling in the background at the same time, but the expert labels cannot confirm that.</Note></div>
          </Panel>
          <Panel title="How the sound model learned" subtitle={`${m.audio_cnn.counts?.wgh_recordings} recordings · first ${fmt.int(m.audio_cnn.counts?.ssl)} unlabelled clips (learning what sounds alike), then ${fmt.int(m.audio_cnn.counts?.supervised)} labelled clips · ${m.audio_cnn.seconds} s on ${m.audio_cnn.device}`}>
            {curve && <EChart option={curve} height={260} label="Training error falling over time: unlabelled stage, then labelled stage" />}
            <div className="mt-3 grid grid-cols-2 gap-3 md:grid-cols-5">
              {Object.entries(a.per_class as Record<string, { f1: number | null; ap: number | null; test_pos: number }>).map(([c, v]) => (
                <div key={c} className="rounded-lg border bg-surface-2 p-2.5"><p className="text-xs">{name(c)}</p><p className="num text-sm">F1 {fmt.num(v.f1)}</p><p className="num text-[11px] text-muted-foreground">{v.test_pos} test clips</p></div>
              ))}
            </div>
          </Panel>
        </div>
      )}

      {os && (
        <Panel title="Catching more unfamiliar sounds" className="mt-4"
          subtitle={`The "is this an animal?" cut-off moved from ${os.previous.bio} to ${os.thresholds.bio}. Rule, fixed before testing: ${os.rule}.`}>
          <div className="grid gap-4 lg:grid-cols-2">
            <div className="min-w-0">
              <h3 className="mb-2 font-sans text-xs font-semibold text-muted-foreground">Choosing the cut-off on validation ({os.validation.recordings} recordings)</h3>
              <div className="overflow-x-auto"><Table>
                <TableHeader><TableRow><TableHead>Cut-off</TableHead><TableHead className="text-right">Unseen flagged</TableHead><TableHead className="text-right">Known wrongly flagged</TableHead><TableHead className="text-right">Noise rejected</TableHead></TableRow></TableHeader>
                <TableBody>{(os.validation.sweep as Any[]).map(r => (
                  <TableRow key={r.bio} className={r.bio === os.thresholds.bio ? 'bg-accent' : undefined}><TableCell className="num text-xs">{r.bio}{r.bio === os.thresholds.bio && ' ← chosen'}</TableCell>
                    <TableCell className="num text-right text-xs">{fmt.pct(r.heldout_flagged, 1)}</TableCell><TableCell className="num text-right text-xs">{fmt.pct(r.known_false_alarm, 1)}</TableCell><TableCell className="num text-right text-xs">{fmt.pct(r.noise_rejection, 1)}</TableCell></TableRow>))}
                </TableBody>
              </Table></div>
            </div>
            {os.test && (
              <div className="min-w-0">
                <h3 className="mb-2 font-sans text-xs font-semibold text-muted-foreground">Then scored once on test ({os.test.recordings} recordings + ESC-50 noise)</h3>
                <Table>
                  <TableHeader><TableRow><TableHead>Measure</TableHead><TableHead className="text-right">before</TableHead><TableHead className="text-right">after</TableHead><TableHead className="text-right">change</TableHead></TableRow></TableHeader>
                  <TableBody>{METRICS.filter(([k]) => k !== 'unknown_auroc').map(([k, l, hi]) => (
                    <TableRow key={k}><TableCell className="text-xs">{l}</TableCell><TableCell className="num text-right text-xs">{k === 'known_macro_f1' ? fmt.num(os.test.before[k]) : fmt.pct(os.test.before[k], 1)}</TableCell>
                      <TableCell className="num text-right text-xs">{k === 'known_macro_f1' ? fmt.num(os.test.after[k]) : fmt.pct(os.test.after[k], 1)}</TableCell><TableCell className="text-right"><Delta a={os.test.before[k]} b={os.test.after[k]} higher={hi} /></TableCell></TableRow>))}
                  </TableBody>
                </Table>
              </div>
            )}
          </div>
          <div className="mt-3"><Note>Why it helps: real background noise almost never scores above 0.01 on the animal-sound check, but the old cut-off of 0.2 also threw away about half the calls of birds the model had never heard. No model was retrained; only this one setting changed.</Note></div>
        </Panel>
      )}

      {cmp && (
        <Panel title="A bigger retrained sound model vs the current one" className="mt-4"
          subtitle={`Same test clips for both, each with its own checked settings. Species compared: ${cmp.shared_classes.map(name).join(', ')}.`}>
          <div className="grid gap-4 lg:grid-cols-2">
            {Object.entries(cmp.sets as Record<string, Any>).map(([label, s]) => (
              <div key={label} className="min-w-0">
                <h3 className="mb-2 font-sans text-xs font-semibold text-muted-foreground">{label}</h3>
                <Table>
                  <TableHeader><TableRow><TableHead>Measure</TableHead><TableHead className="text-right">current</TableHead><TableHead className="text-right">retrained</TableHead><TableHead className="text-right">change</TableHead></TableRow></TableHeader>
                  <TableBody>{METRICS.map(([k, l, hi]) => (
                    <TableRow key={k}><TableCell className="text-xs">{l}</TableCell><TableCell className="num text-right text-xs">{fmt.num(s.old[k], 3)}</TableCell>
                      <TableCell className="num text-right text-xs">{fmt.num(s.new[k], 3)}</TableCell><TableCell className="text-right"><Delta a={s.old[k]} b={s.new[k]} higher={hi} /></TableCell></TableRow>))}
                  </TableBody>
                </Table>
                <p className="num mt-2 text-[11px] text-muted-foreground">Known species score change {s.macro_f1_delta_bootstrap.mean >= 0 ? '+' : ''}{s.macro_f1_delta_bootstrap.mean.toFixed(3)} (likely range {s.macro_f1_delta_bootstrap.ci95.map((v: number) => v.toFixed(3)).join(' to ')})</p>
              </div>
            ))}
          </div>
          <div className="mt-3"><Note tone="warn"><b>Decision: keep the current model.</b> The retrained model ({cmp.new}, trained with duplicate recordings removed) is better at known species, but it almost never flags unseen species as unfamiliar. An earlier, smaller retrain showed the same. Noticing the unfamiliar is the point of this system, so that loss outweighs the gain.</Note></div>
        </Panel>
      )}

      <div className="mt-4 grid gap-4 xl:grid-cols-2">
        <Panel title="Camera and photo models" subtitle="Small test sets, so treat these as rough" bodyClass="p-0">
          <Table>
            <TableHeader><TableRow><TableHead className="pl-4">Collection</TableHead><TableHead className="text-right">Test photos</TableHead><TableHead className="text-right">Correct</TableHead><TableHead className="text-right">F1 (0–1)</TableHead><TableHead className="text-right">Unseen vs known</TableHead><TableHead className="text-right">Empty caught</TableHead></TableRow></TableHeader>
            <TableBody>{(['image_caltech', 'image_swg', 'image_inaturalist'] as const).filter(k => m[k]).map(k => { const t = m[k].test; return (
              <TableRow key={k}><TableCell className="pl-4 text-xs">{k.replace('image_', '')}</TableCell><TableCell className="num text-right text-xs">{t.test_images}</TableCell>
                <TableCell className="num text-right text-xs">{fmt.pct(t.test_accuracy)}</TableCell><TableCell className="num text-right text-xs">{fmt.num(t.test_macro_f1)}</TableCell>
                <TableCell className="num text-right text-xs">{fmt.num(t.unknown_auroc)}</TableCell><TableCell className="num text-right text-xs">{fmt.pct(t.empty_rejection)}</TableCell></TableRow>) })}
            </TableBody>
          </Table>
        </Panel>
        {m.detector && (
          <Panel title="Animal finder (draws a box round each animal)" subtitle={`Cut-off ${fmt.num(m.detector.threshold)} chosen on validation · ${m.detector.seconds} s training`} bodyClass="p-0">
            <Table>
              <TableHeader><TableRow><TableHead className="pl-4">Test set</TableHead><TableHead className="text-right">Photos / animals</TableHead><TableHead className="text-right">Box quality</TableHead><TableHead className="text-right">Found</TableHead><TableHead className="text-right">Exact count</TableHead></TableRow></TableHeader>
              <TableBody>{([['Caltech, known', m.detector.test.caltech.known], ['SWG, known', m.detector.test.swg.known], ['Unseen species', m.detector.test.all.heldout_species], ['All known', m.detector.test.all.known]] as [string, Any][]).map(([l, t]) => (
                <TableRow key={l}><TableCell className="pl-4 text-xs">{l}</TableCell><TableCell className="num text-right text-xs">{t.images} / {t.boxes}</TableCell>
                  <TableCell className="num text-right text-xs">{fmt.num(t.ap50)}</TableCell><TableCell className="num text-right text-xs">{fmt.pct(t.recall)}</TableCell><TableCell className="num text-right text-xs">{fmt.pct(t.count_exact)}</TableCell></TableRow>))}
              </TableBody>
            </Table>
          </Panel>
        )}
      </div>

      <Panel title="Known limitations" className="mt-4">
        <ul className="grid list-disc gap-x-8 gap-y-2 pl-4 text-sm text-foreground/85 md:grid-cols-2">
          <li>Sound test data comes from other days at the same sites, so how it does at a brand-new site is untested.</li>
          <li>Spotting the unfamiliar is still the weakest part: even after the new cut-off, most clips of unseen birds get a known name.</li>
          <li>Camera models are only modestly better than guessing on new cameras; the Caltech model often misses empty frames.</li>
          <li>The animal finder learned from about 300 photos and misses most small animals, so its counts are rough.</li>
          <li>Sound + video together was measured on only 28 clips, where it did worse than sound alone.</li>
          <li>Weather is estimated regional data. Habitat uses one approximate point for all recordings and only species with 3+ regional sightings.</li>
        </ul>
      </Panel>
    </div>
  )
}
