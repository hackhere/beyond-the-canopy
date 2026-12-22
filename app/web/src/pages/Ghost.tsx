import { useMemo, useState } from 'react'
import { EyeOff, Ghost as GhostIcon, Minus, TrendingDown, TrendingUp, type LucideIcon } from 'lucide-react'
import { EChart, axis } from '@/components/app/EChart'
import { ErrorBox, Loading, Note, PageHeader, Panel, Stat, toDetail, useReveal } from '@/components/app/ui'
import { ReviewBox } from '@/components/app/ReviewBox'
import { fmt, useApi } from '@/lib/api'
import { INK } from '@/lib/decisions'
import { cn } from '@/lib/utils'

const WAVES = ['W0', 'W1', 'W2', 'W3'] as const
const REGIONS = ['CENTRAL', 'NORTH', 'SOUTH'] as const
type Wave = typeof WAVES[number]
type PerWave<P extends string> = { [K in `${P}${Wave}`]: number }

type Trend = { split: 'CAL' | 'BLIND'; region: string; species_id: string; guild: string; sites: number; raw_change: number; change: number
  change_low: number; change_high: number; chance_decline: number; chance_increase: number; expected_losses: number; uncertainty: number
  verdict: string; why_raw_misleads: string | null; true_change?: number | null } & PerWave<'raw_'> & PerWave<'present_'>
type Region = { region: string; priority: number; sites: number; expected_losses: number; uncertainty: number; real_declines: number; misleading_trends: number }
type Visit = { site_id: string; region: string; audit_cost: number; value: number; expected_losses: number; uncertainty: number; top_species: string; chosen: boolean }
type Cond = { split: string; region: string; wave: Wave; effort: number; dead_share: number; new_firmware_share: number; noise: number; rain: number }
type Presence = { species_id: string; guild: string; p_loss: number } & PerWave<'p_'> & PerWave<'naive_'>
type Scores = { presence: { auroc: number; correct: number; naive_correct: number; naive_missed_present: number; naive_false_present: number
  calibration: { bin: string; mean_chance: number; share_present: number; n: number }[] }
  loss: { auroc: number; true_losses: number; expected_losses: number; naive_losses: number; naive_loss_correct: number; found_in_top: number }
  by_wave: Record<Wave, { model_correct: number; naive_correct: number }> }
type GhostData = {
  summary: { evidence_weight: number; validation: Scores; sites: { cal: number; blind: number; species: number }
    trend_check: Record<string, number>; blind_verdicts: Record<string, number>
    verification: { budget: number; per_region: number; sites: string[]; cost: number; value: number; by_region: Record<string, number>; greedy_value: number }
    rules: { change: number; sure: number } }
  trends: Trend[]; regions: Region[]; verification: Visit[]; conditions: Cond[]; cleaning: Record<string, number>
}

/** Every verdict has an icon and a word, so colour is never the only cue. */
const VERDICT: Record<string, { label: string; icon: LucideIcon; color: string; help: string }> = {
  'real decline': { label: 'Real loss', icon: TrendingDown, color: 'var(--unfamiliar)', help: 'Truly present at fewer sites, and the raw counts show it too.' },
  'hidden decline': { label: 'Hidden loss', icon: EyeOff, color: 'var(--unfamiliar)', help: 'Truly present at fewer sites, but the raw counts hide it (often because the new firmware reports more).' },
  'possible decline': { label: 'Maybe a loss', icon: TrendingDown, color: 'var(--muted-foreground)', help: 'Probably fewer sites, but not sure enough to call it.' },
  'false decline': { label: 'Fake loss', icon: GhostIcon, color: 'var(--ambiguous)', help: 'Detected less, but still there: recorders ran less, or it got noisier or rainier.' },
  'false increase': { label: 'Fake gain', icon: GhostIcon, color: 'var(--ambiguous)', help: 'Detected more, but not truly more common: the new firmware reports more, false alarms included.' },
  'real increase': { label: 'Real gain', icon: TrendingUp, color: 'var(--known)', help: 'Truly present at more sites.' },
  'hidden increase': { label: 'Hidden gain', icon: TrendingUp, color: 'var(--known)', help: 'Truly present at more sites, though the raw counts do not show it.' },
  'possible increase': { label: 'Maybe a gain', icon: TrendingUp, color: 'var(--muted-foreground)', help: 'Probably more sites, but not sure enough to call it.' },
  stable: { label: 'Steady', icon: Minus, color: 'var(--noise)', help: 'No clear change.' },
}
const pts = (x: number) => `${x > 0 ? '+' : x < 0 ? '−' : ''}${Math.abs(Math.round(x * 100))}`
const title = (r: string) => r[0] + r.slice(1).toLowerCase()

function Verdict({ v, compact }: { v: string; compact?: boolean }) {
  const d = VERDICT[v] ?? VERDICT.stable
  return (
    <span className="inline-flex items-center gap-1 text-xs whitespace-nowrap" title={d.help}>
      <d.icon className="size-3.5 shrink-0" style={{ color: d.color }} aria-hidden />
      <span className={cn(compact ? 'text-foreground/90' : 'font-medium text-foreground')}>{d.label}</span>
    </span>
  )
}

function RegionTrend({ t, cond }: { t: Trend; cond: Cond[] }) {
  const option = useMemo(() => ({
    tooltip: { trigger: 'axis', valueFormatter: (v: number) => fmt.pct(v) },
    legend: { show: false }, grid: { left: 4, right: 12, top: 10, bottom: 4, containLabel: true },
    xAxis: { type: 'category', data: WAVES, ...axis({ splitLine: { show: false } }) },
    yAxis: { type: 'value', min: 0, max: 1, ...axis({ axisLabel: { color: INK.secondary, fontSize: 10, formatter: (v: number) => `${v * 100}%` } }) },
    series: [
      { name: 'Detected at least once', type: 'line', symbolSize: 8, lineStyle: { width: 2, type: 'dashed', color: 'var(--noise)' }, itemStyle: { color: 'var(--noise)', borderColor: INK.surface, borderWidth: 2 },
        data: WAVES.map(w => t[`raw_${w}`]) },
      { name: 'Truly present (corrected)', type: 'line', symbolSize: 8, lineStyle: { width: 2, color: 'var(--known)' }, itemStyle: { color: 'var(--known)', borderColor: INK.surface, borderWidth: 2 },
        data: WAVES.map(w => t[`present_${w}`]) },
    ],
  }), [t])
  const c = WAVES.map(w => cond.find(x => x.region === t.region && x.wave === w))
  return (
    <div className="rounded-lg border bg-surface-2 p-3" data-reveal>
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <p className="text-sm font-medium text-foreground">{title(t.region)}</p>
        <Verdict v={t.verdict} />
      </div>
      <p className="mt-1 text-xs text-muted-foreground">
        Raw <span className="num text-foreground">{pts(t.raw_change)}</span> points, corrected <span className="num text-foreground">{pts(t.change)}</span>
        {' '}(90% range <span className="num">{pts(t.change_low)}</span> to <span className="num">{pts(t.change_high)}</span>)
      </p>
      <EChart option={option} height={150} label={`${title(t.region)}: share of site-species detected versus truly present, by survey wave`} />
      <table className="mt-1 w-full text-[11px] text-muted-foreground">
        <thead><tr><th className="text-left font-normal">Recorders</th>{WAVES.map(w => <th key={w} className="num text-right font-normal">{w}</th>)}</tr></thead>
        <tbody>
          <tr><td>Ran (of scheduled time)</td>{c.map((x, i) => <td key={i} className="num text-right text-foreground/90">{fmt.pct(x?.effort)}</td>)}</tr>
          <tr><td>New firmware</td>{c.map((x, i) => <td key={i} className="num text-right text-foreground/90">{fmt.pct(x?.new_firmware_share)}</td>)}</tr>
          <tr><td>Dead surveys</td>{c.map((x, i) => <td key={i} className="num text-right text-foreground/90">{fmt.pct(x?.dead_share)}</td>)}</tr>
        </tbody>
      </table>
    </div>
  )
}

function SiteDetail({ v }: { v: Visit }) {
  const { data, loading } = useApi<Presence[]>(`/ghost/presence?site=${encodeURIComponent(v.site_id)}`)
  return (
    <div>
      <p className="text-xs text-muted-foreground">{title(v.region)} · visit cost <span className="num text-foreground">{v.audit_cost}</span> units ·
        visit value <span className="num text-foreground">{fmt.num(v.value, 1)}</span> · {v.chosen ? 'in the plan' : 'not in the plan'}</p>
      {loading || !data ? <Loading rows={4} className="mt-3" /> : (
        <div className="mt-3 overflow-x-auto">
          <table className="w-full min-w-[460px] text-xs">
            <caption className="sr-only">Chance each species is present at {v.site_id} in each wave</caption>
            <thead className="text-muted-foreground"><tr>
              <th className="py-1 text-left font-normal">Species</th>
              {WAVES.map(w => <th key={w} className="num py-1 text-right font-normal">{w}</th>)}
              <th className="py-1 text-right font-normal">Real loss</th><th className="py-1 pl-3 text-left font-normal">Detected</th>
            </tr></thead>
            <tbody className="divide-y">
              {data.map(r => (
                <tr key={r.species_id}>
                  <td className="py-1.5"><span className="num text-foreground">{r.species_id}</span> <span className="text-muted-foreground">{r.guild.replace('_', ' ')}</span></td>
                  {WAVES.map(w => <td key={w} className="num py-1.5 text-right" style={{ color: r[`p_${w}`] >= .5 ? 'var(--foreground)' : 'var(--muted-foreground)' }}>{fmt.pct(r[`p_${w}`])}</td>)}
                  <td className="num py-1.5 text-right" style={{ color: r.p_loss >= .5 ? 'var(--unfamiliar)' : undefined }}>{fmt.pct(r.p_loss)}</td>
                  <td className="num py-1.5 pl-3 text-muted-foreground">{WAVES.map(w => (r[`naive_${w}`] ? '●' : '○')).join(' ')}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-2 text-[11px] text-muted-foreground">● detected at least once in that wave, ○ not detected. A species can be present without being detected.</p>
        </div>
      )}
      <div className="mt-4"><ReviewBox key={v.site_id} kind="ghost-site" item={v.site_id} /></div>
    </div>
  )
}

export default function Ghost() {
  const { data, error, loading } = useApi<GhostData>('/ghost')
  const [split, setSplit] = useState<'BLIND' | 'CAL'>('BLIND')
  const [pick, setPick] = useState<string | null>(null)
  const ref = useReveal([!!data])
  if (error) return <ErrorBox error={error.includes('404') ? 'not built yet; run python -m canopy.ghost.run' : error} />
  if (loading || !data) return <Loading rows={8} />
  const s = data.summary, val = s.validation, tc = s.trend_check
  const rows = data.trends.filter(t => t.split === split)
  const overall = REGIONS.map(r => rows.find(t => t.region === r && t.species_id === 'ALL')!).filter(Boolean)
  const species = [...new Set(rows.filter(t => t.species_id !== 'ALL').map(t => t.species_id))].sort()
  const cell = (r: string, sp: string) => rows.find(t => t.region === r && t.species_id === sp)
  const cond = data.conditions.filter(c => c.split === split)
  const plan = data.verification.filter(v => v.chosen).sort((a, b) => a.region.localeCompare(b.region) || b.value - a.value)
  const active = data.verification.find(v => v.site_id === (pick ?? plan[0]?.site_id))
  const misleading = Object.entries(s.blind_verdicts).filter(([k]) => k.startsWith('false')).reduce((a, [, n]) => a + n, 0)
  return (
    <div ref={ref}>
      <PageHeader eyebrow="The Ghost Population" title="What is truly disappearing, not just harder to detect">
        Recorders and cameras changed over the four survey waves: some ran less, some sites got noisier or rainier, and new
        detector firmware reports more, false alarms included. So raw detection counts can show losses that are not real, and hide
        ones that are. This page corrects for that. Each survey's detector output is weighed against how well that recorder could have
        heard or seen the species, and the result is the chance the species was truly there.
      </PageHeader>

      <div className="mb-4 grid grid-cols-2 gap-3 lg:grid-cols-4">
        <Stat label="Presence called right" value={val.presence.correct * 100} suffix="%" hint={<>raw detections: {fmt.pct(val.presence.naive_correct)}. Checked on held-out CAL sites</>} />
        <Stat label="Real losses ranked right" value={val.loss.auroc * 100} suffix="%" hint="chance a true loss ranks above a non-loss (AUROC)" />
        <Stat label="Misleading species trends" value={misleading} tone="var(--ambiguous)" hint={`of ${species.length * 3} in the BLIND sites: raw counts move, the species does not`} />
        <Stat label="Sites to visit" value={s.verification.sites.length} hint={`${s.verification.cost} of ${s.verification.budget} units, at least ${s.verification.per_region} per region`} />
      </div>

      <div className="mb-4 flex flex-wrap items-center gap-2 text-xs" role="group" aria-label="Which sites">
        {(['BLIND', 'CAL'] as const).map(k => (
          <button key={k} type="button" onClick={() => setSplit(k)} aria-pressed={split === k}
            className={cn('rounded-full border px-3 py-1 transition-colors', split === k ? 'border-lichen bg-accent text-foreground' : 'text-muted-foreground hover:bg-accent/60')}>
            {k === 'BLIND' ? `BLIND sites (${s.sites.blind}, truth hidden)` : `CAL sites (${s.sites.cal}, truth known)`}
          </button>
        ))}
        <span className="text-muted-foreground">{split === 'CAL' ? 'CAL results come from cross-validation: each site was predicted by a model that never saw it.' : 'The model learned on CAL sites only; BLIND truth is never read.'}</span>
      </div>

      <Panel title="Each region, raw versus corrected" subtitle="Share of site-species pairs detected at least once (dashed) and the share truly present after correction (solid)." className="mb-4">
        <div className="mb-3 flex flex-wrap gap-4 text-xs text-muted-foreground">
          <span className="inline-flex items-center gap-1.5"><span className="h-0 w-5 border-t-2 border-dashed" style={{ borderColor: 'var(--noise)' }} />Detected at least once</span>
          <span className="inline-flex items-center gap-1.5"><span className="h-0.5 w-5 rounded" style={{ background: 'var(--known)' }} />Truly present (corrected)</span>
        </div>
        <div className="grid gap-3 md:grid-cols-3">{overall.map(t => <RegionTrend key={t.region} t={t} cond={cond} />)}</div>
        {overall.some(t => t.why_raw_misleads) && (
          <ul className="mt-3 space-y-1 text-xs text-muted-foreground">
            {overall.filter(t => t.why_raw_misleads).map(t => <li key={t.region}><span className="text-foreground">{title(t.region)}:</span> {t.why_raw_misleads}.</li>)}
          </ul>
        )}
      </Panel>

      <Panel title="Every species in every region" subtitle={`A change counts when the share of sites moves by ${s.rules.change * 100} points or more; "real" needs at least a ${s.rules.sure * 100}% chance. Numbers are raw → corrected change, in points.`} className="mb-4">
        <div className="overflow-x-auto">
          <table className="w-full min-w-[640px] text-xs">
            <caption className="sr-only">Verdict per species and region</caption>
            <thead className="text-muted-foreground"><tr>
              <th className="py-1.5 text-left font-normal">Species</th>
              {REGIONS.map(r => <th key={r} className="py-1.5 text-left font-normal">{title(r)}</th>)}
            </tr></thead>
            <tbody className="divide-y">
              {species.map(sp => {
                const g = cell(REGIONS[0], sp)?.guild ?? ''
                return (
                  <tr key={sp}>
                    <td className="py-2 pr-3"><span className="num text-foreground">{sp}</span> <span className="text-muted-foreground">{g.replace('_', ' ')}</span></td>
                    {REGIONS.map(r => {
                      const t = cell(r, sp)
                      return (
                        <td key={r} className="py-2 pr-3" title={t?.why_raw_misleads || VERDICT[t?.verdict ?? 'stable']?.help}>
                          {t && <><Verdict v={t.verdict} compact />
                            <span className="num ml-1.5 text-muted-foreground">{pts(t.raw_change)} → {pts(t.change)}</span>
                            {t.true_change != null && <span className="num ml-1 text-muted-foreground">(true {pts(t.true_change)})</span>}</>}
                        </td>
                      )
                    })}
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
        <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1.5">
          {Object.entries(VERDICT).map(([k, d]) => <span key={k} className="inline-flex items-center gap-1 text-[11px] text-muted-foreground"><d.icon className="size-3" style={{ color: d.color }} aria-hidden />{d.label}: {d.help}</span>)}
        </div>
      </Panel>

      <div className="mb-4 grid gap-4">
        <Panel title="Where to investigate first" subtitle="BLIND sites. Ranked by likely losses and by doubt, both weighted by how much each species matters for conservation.">
          <ol className="grid gap-3 md:grid-cols-3">
            {data.regions.map(r => (
              <li key={r.region} className="rounded-lg border bg-surface-2 p-3" data-reveal>
                <p className="flex items-baseline justify-between text-sm"><span className="text-foreground"><span className="num mr-2 text-lichen">#{r.priority}</span>{title(r.region)}</span>
                  <span className="text-xs text-muted-foreground">{r.sites} sites</span></p>
                <p className="mt-1 text-xs text-muted-foreground">
                  About <span className="num text-foreground">{fmt.num(r.expected_losses, 0)}</span> species-site losses expected since W0 ·
                  doubt <span className="num text-foreground">{fmt.pct(r.uncertainty)}</span> · {r.real_declines} species truly declining · {r.misleading_trends} misleading trends
                </p>
              </li>
            ))}
          </ol>
          <p className="mt-3 text-[11px] text-muted-foreground">Doubt is 0% when the model is sure a species is present or absent now (W3), and 100% for a coin toss.</p>
        </Panel>

        <Panel title="Field-verification plan" subtitle={`The best set of BLIND sites for ${s.verification.budget} units with at least ${s.verification.per_region} per region, found by exact search over every allowed set. A visit is worth more where we are unsure and where a loss looks likely.`}>
          <div className="grid gap-4 md:grid-cols-[220px_1fr]">
            <ol className="max-h-[260px] space-y-1 md:max-h-[520px] overflow-y-auto pr-1" aria-label="Sites in the plan">
              {plan.map(v => (
                <li key={v.site_id}>
                  <button type="button" onClick={() => { setPick(v.site_id); toDetail('ghost-site') }} aria-current={active?.site_id === v.site_id ? 'true' : undefined}
                    className={cn('flex w-full items-baseline justify-between rounded-md px-2 py-1.5 text-left text-xs transition-colors hover:bg-accent/60', active?.site_id === v.site_id && 'bg-accent')}>
                    <span><span className="num text-foreground">{v.site_id}</span> <span className="text-muted-foreground">{title(v.region)}</span></span>
                    <span className="num text-muted-foreground">{v.audit_cost}u</span>
                  </button>
                </li>
              ))}
            </ol>
            <div id="ghost-site" className="min-w-0 scroll-mt-20">{active && <><p className="mb-1 text-sm font-medium text-foreground">{active.site_id}</p><SiteDetail v={active} /></>}</div>
          </div>
          <p className="mt-3 text-[11px] text-muted-foreground">
            Per region: {Object.entries(s.verification.by_region).map(([r, n]) => `${title(r)} ${n}`).join(', ')}. A simpler best-value-per-unit pick reaches
            {' '}{fmt.num(s.verification.greedy_value / s.verification.value * 100, 0)}% of this plan's value.
          </p>
        </Panel>
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <Panel title="How we checked" subtitle={`5-fold cross-validation on the ${s.sites.cal} CAL sites; whole sites held out.`}>
          <table className="w-full text-xs">
            <thead className="text-muted-foreground"><tr><th className="py-1 text-left font-normal">Wave</th><th className="py-1 text-right font-normal">Corrected right</th><th className="py-1 text-right font-normal">Raw detections right</th></tr></thead>
            <tbody className="divide-y">
              {WAVES.map(w => <tr key={w}><td className="num py-1.5">{w}</td><td className="num py-1.5 text-right text-foreground">{fmt.pct(val.by_wave[w].model_correct)}</td><td className="num py-1.5 text-right text-muted-foreground">{fmt.pct(val.by_wave[w].naive_correct)}</td></tr>)}
            </tbody>
          </table>
          <ul className="mt-3 space-y-1.5 text-xs text-muted-foreground">
            <li>Raw detections miss <span className="num text-foreground">{fmt.pct(val.presence.naive_missed_present)}</span> of species that were really there, and wrongly show <span className="num text-foreground">{fmt.pct(val.presence.naive_false_present)}</span> of absent ones as present.</li>
            <li>Of <span className="num text-foreground">{val.loss.true_losses}</span> true site losses, the <span className="num text-foreground">{val.loss.true_losses}</span> highest loss chances include <span className="num text-foreground">{val.loss.found_in_top}</span>. Raw "seen at W0, not at W3" flags {val.loss.naive_losses}, of which {fmt.pct(val.loss.naive_loss_correct)} are real.</li>
            <li>Species-region trends: every decline the model called was real ({tc.model_declines_right} of {tc.model_declines}); raw counts were right on {tc.raw_declines_right} of {tc.raw_declines} declines and {tc.raw_increases_right} of {tc.raw_increases} increases. It stays cautious: {tc.true_declines - tc.model_declines_right} of {tc.true_declines} true declines were not called (most show as "maybe").</li>
            <li>Average error in a trend: corrected <span className="num text-foreground">{fmt.num(tc.change_error_model * 100, 0)}</span> points, raw <span className="num text-foreground">{fmt.num(tc.change_error_raw * 100, 0)}</span>. The 90% range held the true change {fmt.pct(tc.inside_90_range)} of the time, so it is slightly too narrow.</li>
          </ul>
          <div className="mt-3 flex flex-wrap gap-2">
            {val.presence.calibration.map(c => <span key={c.bin} className="rounded border px-2 py-1 text-[11px] text-muted-foreground">said {c.bin.replace('-', '–')}: <span className="num text-foreground">{fmt.pct(c.share_present)}</span> present</span>)}
          </div>
        </Panel>

        <Panel title="Data problems fixed" subtitle="Six source tables, cleaned before anything was learned. Every fix is counted.">
          <ul className="grid gap-x-4 gap-y-1 text-xs sm:grid-cols-2">
            {Object.entries(data.cleaning).filter(([, n]) => n > 0).map(([k, n]) => (
              <li key={k} className="flex justify-between gap-2 border-b border-dashed py-1"><span className="text-muted-foreground">{k.replace(/_/g, ' ')}</span><span className="num text-foreground">{fmt.int(n)}</span></li>
            ))}
          </ul>
          <div className="mt-3"><Note>A dead survey (recorder not running) or a missing output counts as no evidence. Not detecting a species is never read as the species being gone.</Note></div>
        </Panel>
      </div>
    </div>
  )
}
