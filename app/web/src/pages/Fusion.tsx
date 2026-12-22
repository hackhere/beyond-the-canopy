import { AudioLines, Camera, GitMerge, TriangleAlert } from 'lucide-react'
import { Badge } from '@/components/ui/badge'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { DecisionBadge, ErrorBox, Loading, Meter, Note, PageHeader, Panel } from '@/components/app/ui'
import { api, fmt, useApi, type Decision } from '@/lib/api'

type Fused = { label: string; score: number; decision: Decision; conflict: boolean; reasons: string[]; fused: Record<string, number> }
type Evidence = { modality: string; probs: Record<string, number>; weight: number; decision: Decision }
type FusionData = {
  event: { event: string; source_label: string; both: Fused; audio_only: Fused; image_only: Fused; audio_evidence: Evidence; image_evidence: Evidence; audio_windows: number[] } | Record<string, never>
  mammalps: { test: Record<string, number | Record<string, number>>; warning?: string; counts?: Record<string, number> } | null
  clips: { clip: string; truth: string; activity: string; audio_top: string; audio_p: number; video_top: string; video_p: number; fused: string; fused_score: number; decision: Decision; conflict: string | boolean }[]
}

function Scores({ ev, icon: Icon, title }: { ev: Evidence; icon: typeof AudioLines; title: string }) {
  const top = Object.entries(ev.probs).sort((a, b) => b[1] - a[1]).slice(0, 5)
  return (
    <div>
      <div className="mb-2 flex items-center justify-between gap-2">
        <h3 className="inline-flex items-center gap-1.5 font-sans text-sm font-semibold"><Icon className="size-4 text-lichen" aria-hidden />{title}</h3>
        <DecisionBadge d={ev.decision} compact />
      </div>
      <div className="space-y-1.5 text-xs">
        {top.map(([k, v]) => <div key={k} className="grid grid-cols-[5.5rem_1fr] items-center gap-2"><span className="truncate">{k}</span><Meter value={v} label={`${title} ${k}`} /></div>)}
      </div>
      <p className="num mt-2 text-[11px] text-muted-foreground">trusted {fmt.num(ev.weight)} (from this model&rsquo;s test score)</p>
    </div>
  )
}

function Scenario({ title, f, missing }: { title: string; f: Fused; missing?: string }) {
  return (
    <div className="rounded-xl border bg-surface-2 p-4" data-reveal>
      <p className="text-xs text-muted-foreground">{title}{missing && <span> · no {missing === 'image' ? 'photo' : 'sound'}</span>}</p>
      <div className="mt-2 flex flex-wrap items-center gap-2">
        <DecisionBadge d={f.decision} />
        <span className="text-sm">{f.label} <span className="num text-muted-foreground">{fmt.pct(f.score)}</span></span>
        {f.conflict && <Badge variant="outline" className="gap-1 border-unfamiliar/50"><TriangleAlert className="size-3 text-unfamiliar" aria-hidden />sound and photo disagree</Badge>}
      </div>
      <ul className="mt-2 space-y-1 text-xs text-muted-foreground">{f.reasons.map(r => <li key={r}>{r}</li>)}</ul>
    </div>
  )
}

export default function Fusion() {
  const { data, error, loading } = useApi<FusionData>('/fusion')
  if (error) return <ErrorBox error={error} />
  if (loading || !data) return <Loading rows={6} />
  const e = data.event as Exclude<FusionData['event'], Record<string, never>>
  const t = data.mammalps?.test as Record<string, number> | undefined
  const rows: [string, string][] = [['audio_only', 'Audio only'], ['video_only', 'Video only'], ['fused', 'Fused'], ['fused_audio_missing', 'Fused, audio missing'], ['fused_video_missing', 'Fused, video missing'], ['chance_majority', 'Majority-class baseline']]
  return (
    <div>
      <PageHeader eyebrow="Sound + photo" title="When sound and sight agree, and when they don't">
        Sound and picture are only combined when the source confirms they are the same moment (the same video file).
        Recordings and photos from different places are never paired. An animal in view is not assumed to be the one
        calling: the sound may come from something off-screen. To combine your own files, use Analyse.
      </PageHeader>

      {e?.both ? (
        <Panel title={<span className="inline-flex items-center gap-2"><GitMerge className="size-4 text-lichen" aria-hidden />{e.event}</span>}
          subtitle={`Source label: ${e.source_label}. Audio windows ${e.audio_windows.map(w => `${w}s`).join(', ')}.`}>
          <div className="grid gap-5 lg:grid-cols-[minmax(0,420px)_1fr]">
            <img src={api('/fusion/frame')} alt="Video frame at 4 s from the paired field clip" className="max-h-[440px] w-full rounded-lg border object-contain" />
            <div className="grid gap-5 md:grid-cols-2">
              <Scores ev={e.audio_evidence} icon={AudioLines} title="Sound" />
              <Scores ev={e.image_evidence} icon={Camera} title="Photo" />
            </div>
          </div>
          <div className="mt-5 grid gap-3 md:grid-cols-3">
            <Scenario title="Sound + photo" f={e.both} />
            <Scenario title="Sound only" f={e.audio_only} missing="image" />
            <Scenario title="Photo only" f={e.image_only} missing="audio" />
          </div>
          <div className="mt-4"><Note>The sound says <b className="text-foreground">{e.audio_evidence && Object.entries(e.audio_evidence.probs).sort((a, b) => b[1] - a[1])[0][0]}</b>, the photo says <b className="text-foreground">{e.image_evidence && Object.entries(e.image_evidence.probs).sort((a, b) => b[1] - a[1])[0][0]}</b>. Instead of just trusting one, the combined answer stays &ldquo;not sure&rdquo; until one is clearly ahead.</Note></div>
        </Panel>
      ) : <Note>No paired event in the outputs yet.</Note>}

      {t && (
        <Panel title="Measured on matching sound + video clips" subtitle={`MammAlps test clips · ${t.test_clips} clips · ${t.conflicts} where sound and video disagreed`} className="mt-4">
          <div className="grid gap-5 lg:grid-cols-[360px_1fr]">
            <div className="space-y-2 text-xs">
              {rows.map(([k, l]) => (
                <div key={k} className="grid grid-cols-[9.5rem_1fr] items-center gap-2"><span className={k === 'chance_majority' ? 'text-muted-foreground' : ''}>{l}</span>
                  <Meter value={t[k]} color={k === 'chance_majority' ? 'var(--noise)' : k.startsWith('fused') ? 'var(--lichen)' : 'var(--known)'} label={`${l} accuracy`} /></div>
              ))}
              <p className="pt-2 text-muted-foreground">{data.mammalps?.warning}</p>
            </div>
            <div className="max-h-96 overflow-auto rounded-lg border">
              <Table>
                <TableHeader><TableRow><TableHead>Truth</TableHead><TableHead>Audio</TableHead><TableHead>Video</TableHead><TableHead>Fused</TableHead><TableHead>Decision</TableHead></TableRow></TableHeader>
                <TableBody>{data.clips.map(c => (
                  <TableRow key={c.clip}>
                    <TableCell className="text-xs">{c.truth}</TableCell>
                    <TableCell className="text-xs">{c.audio_top} <span className="num text-muted-foreground">{fmt.num(c.audio_p)}</span></TableCell>
                    <TableCell className="text-xs">{c.video_top} <span className="num text-muted-foreground">{fmt.num(c.video_p)}</span></TableCell>
                    <TableCell className="text-xs">{c.fused}{String(c.conflict) === 'True' || c.conflict === true ? <TriangleAlert className="ml-1 inline size-3 text-unfamiliar" aria-label="conflict" /> : null}</TableCell>
                    <TableCell><DecisionBadge d={c.decision} compact /></TableCell>
                  </TableRow>))}
                </TableBody>
              </Table>
            </div>
          </div>
        </Panel>
      )}
    </div>
  )
}
