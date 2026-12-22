import { useMemo } from 'react'
import { EChart, axis } from '@/components/app/EChart'
import { ErrorBox, Loading, Note, PageHeader, Panel } from '@/components/app/ui'
import { fmt, useApi } from '@/lib/api'
import { HEX, INK } from '@/lib/decisions'

type Eco = {
  species: string[]; names: Record<string, string>
  detected_by_hour: Record<string, number[]>; annotated_by_hour: Record<string, number[]>
  recordings: { file: string; hour: number; windows: number; noise_share: number; unfamiliar: number; pred: number; true: number; rain_mm: number | null }[]
  gbif: [string, number][]; gbif_total: number
  habitat?: { site: Record<string, number>; note: string; species: { code: string; name: string; reason: string; overlap: number | null }[] } | null
}

const share = (xs: number[]) => { const s = xs.reduce((a, b) => a + b, 0) || 1; return xs.map(x => x / s) }

function HourMultiple({ code, name, det, ann }: { code: string; name: string; det: number[]; ann: number[] }) {
  const option = useMemo(() => ({
    tooltip: { trigger: 'axis', formatter: (ps: { dataIndex: number }[]) => { const h = ps[0].dataIndex; return `<b>${String(h).padStart(2, '0')}:00</b><br/>model heard: ${det[h].toLocaleString('en-IN')}<br/>expert marked: ${ann[h].toLocaleString('en-IN')}` } },
    legend: { show: false }, grid: { left: 4, right: 6, top: 6, bottom: 4, containLabel: true },
    xAxis: { type: 'category', data: Array.from({ length: 24 }, (_, h) => h), ...axis({ axisLabel: { color: INK.secondary, fontSize: 10, interval: 5, formatter: (v: string) => `${v}h` }, splitLine: { show: false } }) },
    yAxis: { type: 'value', ...axis({ axisLabel: { show: false } }) },
    series: [
      { name: 'Model detections', type: 'bar', barWidth: '60%', itemStyle: { color: HEX.known, borderRadius: [2, 2, 0, 0] }, data: share(det) },
      { name: 'Expert marked', type: 'line', smooth: false, symbol: 'none', lineStyle: { color: INK.lichen, width: 2, type: 'dashed' }, data: share(ann) },
    ],
  }), [det, ann])
  return (
    <div className="rounded-lg border bg-surface-2 p-3" data-reveal>
      <p className="text-xs"><span className="text-foreground">{name}</span> <span className="num text-muted-foreground">{code}</span>
        {!det.some(Boolean) && <span className="ml-1 text-muted-foreground">· not a model class, annotations only</span>}</p>
      <EChart option={option} height={120} label={`Hourly activity of ${name}: model detections versus expert annotations`} />
    </div>
  )
}

export default function Ecology() {
  const { data, error, loading } = useApi<Eco>('/ecology')
  const scatter = useMemo(() => !data ? null : ({
    tooltip: { trigger: 'item', formatter: (p: { data: [number, number, string] }) => `${p.data[2]}<br/>rain ${p.data[0]} mm · noise ${(p.data[1] * 100).toFixed(0)}%` },
    grid: { left: 8, right: 16, top: 24, bottom: 30, containLabel: true },
    xAxis: { type: 'value', name: 'daily rain (mm)', nameLocation: 'middle', nameGap: 24, ...axis({ splitLine: { show: false } }) },
    yAxis: { type: 'value', name: 'share of noise', max: 1, ...axis({ axisLabel: { color: INK.secondary, fontSize: 11, formatter: (v: number) => `${v * 100}%` } }) },
    series: [{ type: 'scatter', symbolSize: 8, itemStyle: { color: HEX.ambiguous, opacity: 0.7, borderColor: INK.surface, borderWidth: 2 },
      data: data.recordings.filter(r => r.rain_mm != null).map(r => [r.rain_mm, r.noise_share, r.file]) }],
  }), [data])
  if (error) return <ErrorBox error={error} />
  if (loading || !data) return <Loading rows={6} />
  const gmax = Math.max(...data.gbif.map(g => g[1]), 1)
  return (
    <div>
      <PageHeader eyebrow="Ecology" title="Does this make sense here, at this time, in this weather?">
        Time of day, weather and habitat never overrule what the models hear or see. They change the explanation and the
        review order: a species heard at an hour when it is rarely active moves up the list for an expert.
      </PageHeader>

      {data.habitat && (
        <Panel title="Habitat" subtitle={`ESA WorldCover 2021 land-cover map (10 m). ${data.habitat.note}`} className="mb-4">
          <div className="grid gap-5 lg:grid-cols-[260px_1fr]">
            <div>
              <h3 className="mb-2 font-sans text-xs font-semibold text-muted-foreground">Land within 5 km of the recording area</h3>
              <ul className="space-y-1.5">
                {Object.entries(data.habitat.site).slice(0, 5).map(([k, v]) => (
                  <li key={k} className="grid grid-cols-[1fr_auto] items-center gap-3 text-xs">
                    <div className="min-w-0"><p className="truncate">{k}</p><div className="mt-0.5 h-1 rounded-full bg-muted"><div className="h-full rounded-full bg-known/70" style={{ width: `${v * 100}%` }} /></div></div>
                    <span className="num text-muted-foreground">{fmt.pct(v)}</span>
                  </li>
                ))}
              </ul>
            </div>
            <div className="min-w-0">
              <h3 className="mb-2 font-sans text-xs font-semibold text-muted-foreground">Does the habitat suit each species the sound model knows?</h3>
              <ul className="space-y-2 text-sm">
                {data.habitat.species.map(h => (
                  <li key={h.code} className="grid gap-x-3 sm:grid-cols-[11rem_1fr]">
                    <span className="font-medium">{h.name}</span>
                    <span className="text-muted-foreground">{h.reason}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </Panel>
      )}

      <Panel title="Activity by hour of day" subtitle="Bars: when the model heard each species. Dashed line: when experts marked it. Both are scaled so the shapes can be compared."
        actions={<div className="flex gap-4 text-xs text-muted-foreground">
          <span className="inline-flex items-center gap-1.5"><span className="inline-block h-2.5 w-3 rounded-sm" style={{ background: HEX.known }} />Model heard</span>
          <span className="inline-flex items-center gap-1.5"><span className="inline-block w-4 border-t-2 border-dashed border-lichen" />Expert marked</span>
        </div>}>
        <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
          {data.species.map(s => <HourMultiple key={s} code={s} name={data.names[s] ?? s} det={data.detected_by_hour[s]} ann={data.annotated_by_hour[s]} />)}
        </div>
        <div className="mt-3"><Note>Most recordings were made at dawn and in the morning, so these shapes partly show when recorders were running. The system corrects for this before judging whether an hour is unusual.</Note></div>
      </Panel>

      <div className="mt-4 grid gap-4 lg:grid-cols-2">
        <Panel title="Does rain mean more noise?" subtitle={`${data.recordings.length} recordings · estimated regional rain (Open-Meteo), not a rain gauge at the recorder`}>
          {scatter && <EChart option={scatter} height={300} label="Scatter of each recording's noise share against daily rainfall" />}
        </Panel>
        <Panel title="Birds recorded in the region" subtitle={`GBIF, ${data.gbif_total} bird sightings in the Nilgiris · people record more in some places, so this is not a full count`}>
          <ul className="space-y-1.5">
            {data.gbif.slice(0, 14).map(([sp, n]) => (
              <li key={sp} className="grid grid-cols-[1fr_auto] items-center gap-3 text-xs">
                <div className="min-w-0"><p className="truncate italic text-foreground/85">{sp}</p>
                  <div className="mt-0.5 h-1 rounded-full bg-muted"><div className="h-full rounded-full bg-lichen/70" style={{ width: `${(n / gmax) * 100}%` }} /></div></div>
                <span className="num text-muted-foreground">{fmt.int(n)}</span>
              </li>
            ))}
          </ul>
        </Panel>
      </div>
    </div>
  )
}
