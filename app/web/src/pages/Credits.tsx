import { ErrorBox, Loading, Note, PageHeader, Panel } from '@/components/app/ui'
import { STATIC, useApi } from '@/lib/api'

type Credits = { sources: { name: string; credit: string; licence: string; url: string }[]; photos: { file: string; credit: string; licence: string; url: string }[] }

export default function Credits() {
  const { data, error, loading } = useApi<Credits>('/credits')
  if (error) return <ErrorBox error={error} />
  if (loading || !data) return <Loading rows={6} />
  return (
    <div>
      <PageHeader eyebrow="Credits" title="Data sources, licences and photo credits">
        Every model on this site was trained from random weights on the data below; no pretrained model or outside
        prediction service was used. The recordings, photos and video belong to their authors and are shown under their licences.
        Exact recorder and camera locations are withheld.
      </PageHeader>
      {STATIC && <div className="mb-4"><Note>This demo runs analysis in your browser. Reviews can be saved in the offline app. Non-commercial use only, because some sources (ESC-50, MammAlps) are CC BY-NC.</Note></div>}
      <Panel title="Sources" className="mb-4" bodyClass="p-0">
        <ul className="divide-y">
          {data.sources.map(s => (
            <li key={s.name} className="grid gap-1 px-4 py-3 text-xs sm:grid-cols-[1.4fr_1fr_1fr]">
              <span className="text-foreground">{s.url ? <a className="underline decoration-lichen/50 underline-offset-2 hover:text-lichen" href={s.url} target="_blank" rel="noreferrer">{s.name}</a> : s.name}</span>
              <span className="text-muted-foreground">{s.credit}</span>
              <span className="text-muted-foreground">{s.licence}</span>
            </li>
          ))}
        </ul>
      </Panel>
      <Panel title={`iNaturalist photos (${data.photos.length})`} subtitle="Each photo with its photographer, licence and original observation." bodyClass="p-0">
        <ul className="max-h-[70vh] divide-y overflow-y-auto">
          {data.photos.map(p => (
            <li key={p.file} className="grid gap-1 px-4 py-2 text-xs sm:grid-cols-[9rem_1fr_auto]">
              <span className="num text-muted-foreground">{p.file}</span>
              <span className="text-foreground/90">{p.credit}</span>
              <a className="text-lichen underline underline-offset-2" href={p.url} target="_blank" rel="noreferrer">observation</a>
            </li>
          ))}
        </ul>
      </Panel>
    </div>
  )
}
