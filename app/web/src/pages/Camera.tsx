import { useEffect, useState } from 'react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { ContinuousTabs } from '@/components/continuous-tabs'
import { BoxedImage } from '@/components/app/BoxedImage'
import { DecisionBadge, ErrorBox, Loading, Meter, Note, PageHeader, Panel } from '@/components/app/ui'
import { fmt, getJSON, type Decision, type ImageRow } from '@/lib/api'
import { DECISIONS, DECISION_ORDER } from '@/lib/decisions'
import { cn } from '@/lib/utils'

const COLLECTIONS = [
  { id: 'swg', label: 'SWG camera traps', note: 'Camera traps from the Annamite forests (Vietnam and Laos), standing in for Western Ghats traps. Silver pheasant was hidden from training to test the unfamiliar check.' },
  { id: 'caltech', label: 'Caltech camera traps', note: 'US camera traps. Deer was hidden from training to test the unfamiliar check. Many photos are infrared night shots.' },
  { id: 'inaturalist', label: 'iNaturalist birds', note: 'Bird photos from India. Test photos come from different photographers than training photos.' },
]
const PAGE = 36

function legend() {
  return (
    <div className="flex flex-wrap gap-4 text-xs text-muted-foreground">
      <span className="inline-flex items-center gap-1.5"><span className="inline-block size-3 rounded-[2px] border border-dashed border-lichen" />Expert annotation</span>
      <span className="inline-flex items-center gap-1.5"><span className="inline-block size-3 rounded-[2px] border-2 border-known" />Detector box, coloured by that animal&rsquo;s decision</span>
    </div>
  )
}

export default function Camera() {
  const [collection, setCollection] = useState('swg'), [decision, setDecision] = useState<'all' | Decision>('all'), [split, setSplit] = useState('test')
  const [rows, setRows] = useState<ImageRow[]>([]), [total, setTotal] = useState(0), [error, setError] = useState<string | null>(null), [loading, setLoading] = useState(true)
  const [open, setOpen] = useState<ImageRow | null>(null)
  const query = (offset: number) => `/images?collection=${collection}&decision=${decision === 'all' ? '' : encodeURIComponent(decision)}&split=${split === 'all' ? '' : split}&limit=${PAGE}&offset=${offset}`
  useEffect(() => {
    let live = true
    setLoading(true); setError(null); setRows([]); setTotal(0)
    getJSON<{ rows: ImageRow[]; total: number }>(query(0)).then(d => { if (live) { setRows(d.rows); setTotal(d.total) } })
      .catch(e => live && setError(e.message)).finally(() => live && setLoading(false))
    return () => { live = false }
  }, [collection, decision, split]) // eslint-disable-line react-hooks/exhaustive-deps
  const more = () => getJSON<{ rows: ImageRow[] }>(query(rows.length)).then(d => setRows(r => [...r, ...d.rows]))
  const info = COLLECTIONS.find(c => c.id === collection)!

  return (
    <div>
      <PageHeader eyebrow="Camera traps and photos" title="Every animal in the photo, judged on its own">
        An animal finder draws a box round each animal, and each box is judged separately, so a photo with a sambar and a
        civet gets two answers. Empty, blurred or dark photos are called noise or &ldquo;not sure&rdquo; instead of a guess.
      </PageHeader>

      <div className="mb-4 flex flex-wrap items-center gap-3">
        <ContinuousTabs groupId="collection" tabs={COLLECTIONS.map(c => ({ id: c.id, label: c.label }))} defaultActiveId="swg" onChange={setCollection} />
        <Select value={decision} onValueChange={v => setDecision(v as Decision | 'all')}>
          <SelectTrigger aria-label="Decision filter" className="w-52"><SelectValue /></SelectTrigger>
          <SelectContent><SelectItem value="all">All decisions</SelectItem>{DECISION_ORDER.map(d => <SelectItem key={d} value={d}>{DECISIONS[d].label}</SelectItem>)}</SelectContent>
        </Select>
        <Select value={split} onValueChange={setSplit}>
          <SelectTrigger aria-label="Split filter" className="w-36"><SelectValue /></SelectTrigger>
          <SelectContent>{['test', 'val', 'train', 'all'].map(s => <SelectItem key={s} value={s}>{s === 'all' ? 'All splits' : `${s} split`}</SelectItem>)}</SelectContent>
        </Select>
        <span className="num ml-auto text-xs text-muted-foreground">{fmt.int(total)} frames</span>
      </div>
      <div className="mb-4 space-y-2">
        <Note>{info.note} Labels from the source are shown only to check the models; the models never see them.</Note>
        {legend()}
      </div>

      {error ? <ErrorBox error={error} /> : loading ? <Loading rows={6} /> : rows.length === 0 ? (
        <Panel><p className="py-10 text-center text-sm text-muted-foreground">No frames match these filters.</p></Panel>
      ) : (
        <>
          <ul className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-4">
            {rows.map(r => (
              <li key={r.file}>
                <button type="button" onClick={() => setOpen(r)} className="group w-full overflow-hidden surface rounded-xl border text-left transition-[transform,border-color] hover:-translate-y-0.5 hover:border-ring focus-visible:outline-2 focus-visible:outline-lichen">
                  <BoxedImage collection={r.collection} file={r.file} width={r.width} height={r.height} boxes={r.boxes} detections={r.detections}
                    alt={`${r.collection} frame, model says ${r.top}, truth ${r.truth}`} className="rounded-none" w={480} labels={false} />
                  <div className="space-y-1.5 p-2.5">
                    <div className="flex items-center justify-between gap-2">
                      <DecisionBadge d={r.decision} compact />
                      <span className="num text-[11px] text-muted-foreground">{fmt.num(r.confidence)}</span>
                    </div>
                    <p className="truncate text-xs text-foreground">{r.top} <span className="text-muted-foreground">· truth {r.truth}</span></p>
                    {r.detections != null && (
                      <p className="text-[11px] text-muted-foreground">{r.detections.length} animal{r.detections.length === 1 ? '' : 's'} found · {r.boxes.length} annotated</p>
                    )}
                  </div>
                </button>
              </li>
            ))}
          </ul>
          {rows.length < total && <div className="mt-4 flex justify-center"><Button variant="secondary" onClick={more}>Load {Math.min(PAGE, total - rows.length)} more</Button></div>}
        </>
      )}

      <Dialog open={!!open} onOpenChange={o => !o && setOpen(null)}>
        <DialogContent className="max-h-[92vh] overflow-y-auto sm:max-w-5xl">
          {open && (
            <>
              <DialogHeader>
                <DialogTitle className="num text-sm">{open.file}</DialogTitle>
                <DialogDescription>{open.collection} · {open.split} split · truth <b className="text-lichen">{open.truth}</b></DialogDescription>
              </DialogHeader>
              <div className="grid gap-5 md:grid-cols-[3fr_2fr]">
                <div className="space-y-2">
                  <BoxedImage collection={open.collection} file={open.file} width={open.width} height={open.height} boxes={open.boxes} detections={open.detections} alt={`Frame ${open.file}`} w={1280} />
                  {legend()}
                </div>
                <div className="space-y-4">
                  <div className="space-y-2">
                    <div className="flex flex-wrap items-center gap-2"><DecisionBadge d={open.decision} /><Badge variant="secondary">{open.top} {fmt.pct(open.confidence)}</Badge></div>
                    <p className="text-sm leading-relaxed">{open.reason}</p>
                    <div className="grid grid-cols-[5.5rem_1fr] items-center gap-2 text-xs"><span>Unfamiliar</span><Meter value={Math.min(1, open.novelty)} color="var(--unfamiliar)" label="unfamiliarity" /></div>
                    <p className="num text-xs text-muted-foreground">sharpness {fmt.num(open.sharpness, 0)} · brightness {fmt.num(open.brightness, 0)}{open.quality_flags ? ` · ${open.quality_flags}` : ''}</p>
                  </div>
                  {open.detections && (
                    <div>
                      <h3 className="mb-1.5 font-sans text-xs font-semibold text-muted-foreground">Animals found</h3>
                      {open.detections.length === 0 ? <p className="text-xs text-muted-foreground">None found.</p> : (
                        <Table>
                          <TableHeader><TableRow><TableHead>#</TableHead><TableHead>Decision</TableHead><TableHead>Best guess</TableHead><TableHead className="text-right">Sure it is an animal</TableHead></TableRow></TableHeader>
                          <TableBody>{open.detections.map((d, i) => (
                            <TableRow key={i}><TableCell className="num">{i + 1}</TableCell><TableCell>{d.decision && <DecisionBadge d={d.decision} compact />}</TableCell>
                              <TableCell className="text-xs">{d.top} <span className="num text-muted-foreground">{fmt.num(d.confidence)}</span></TableCell>
                              <TableCell className="num text-right">{fmt.num(d.score)}</TableCell></TableRow>))}
                          </TableBody>
                        </Table>
                      )}
                    </div>
                  )}
                  {open.nearest && (
                    <div>
                      <h3 className="mb-1 font-sans text-xs font-semibold text-muted-foreground">Nearest training references</h3>
                      <ul className="space-y-0.5 text-xs">{open.nearest.split(' | ').map(n => <li key={n} className="num truncate text-foreground/80">{n}</li>)}</ul>
                    </div>
                  )}
                  <p className={cn('text-[11px] text-muted-foreground')}>The animal finder misses about three in four animals in tests, so no box does not mean an empty photo.</p>
                </div>
              </div>
            </>
          )}
        </DialogContent>
      </Dialog>
    </div>
  )
}
