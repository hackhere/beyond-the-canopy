import { useEffect, useState } from 'react'
import { CircleCheck, CircleX, Download, Microscope } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { STATIC, api, getJSON, type Review, type ReviewStatus } from '@/lib/api'
import { Note } from './ui'
import { cn } from '@/lib/utils'

const ACTIONS: { status: ReviewStatus; label: string; icon: typeof CircleCheck; tone: string }[] = [
  { status: 'confirmed', label: 'Confirm', icon: CircleCheck, tone: 'data-[on=true]:border-known data-[on=true]:bg-known/15' },
  { status: 'rejected', label: 'Reject', icon: CircleX, tone: 'data-[on=true]:border-noise data-[on=true]:bg-noise/15' },
  { status: 'investigate', label: 'Investigate', icon: Microscope, tone: 'data-[on=true]:border-unfamiliar data-[on=true]:bg-unfamiliar/15' },
]
const WORD: Record<ReviewStatus, string> = { confirmed: 'Confirmed', rejected: 'Rejected as a false detection', investigate: 'Marked for investigation' }

/** A scientist's decision on one item: confirm, reject or investigate, with a note. Saved on this machine with full history. */
export function ReviewBox(props: { kind: string; item: string; onSaved?: (r: Review) => void }) {
  if (STATIC) return <Note>In the offline app a scientist confirms, rejects or marks this for investigation, adds notes and downloads an evidence report. This online copy is read-only.</Note>
  return <LiveReviewBox {...props} />
}

function LiveReviewBox({ kind, item, onSaved }: { kind: string; item: string; onSaved?: (r: Review) => void }) {
  const [history, setHistory] = useState<Review[]>([])
  const [status, setStatus] = useState<ReviewStatus | null>(null)
  const [note, setNote] = useState('')
  const [label, setLabel] = useState('')
  const [reviewer, setReviewer] = useState(() => { try { return localStorage.getItem('reviewer') ?? '' } catch { return '' } })
  const [msg, setMsg] = useState('')
  const [busy, setBusy] = useState(false)
  const qs = `kind=${encodeURIComponent(kind)}&item=${encodeURIComponent(item)}`

  useEffect(() => {
    let live = true
    getJSON<Review[]>(`/reviews?${qs}`).then(h => live && setHistory(h)).catch(() => live && setHistory([]))
    return () => { live = false }
  }, [qs])

  async function save() {
    if (!status) return
    setBusy(true); setMsg('')
    try {
      const r = await getJSON<Review>('/reviews', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ kind, item, status, note, label, reviewer }) })
      try { localStorage.setItem('reviewer', reviewer) } catch { /* private mode */ }
      setHistory(h => [r, ...h]); setNote(''); setLabel(''); setStatus(null)
      setMsg(`Saved: ${WORD[r.status].toLowerCase()}.`)
      onSaved?.(r)
    } catch (e) { setMsg(`Not saved: ${(e as Error).message}`) } finally { setBusy(false) }
  }

  const last = history[0]
  return (
    <section aria-label="Your review" className="rounded-lg border bg-surface-2 p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h3 className="font-sans text-xs font-semibold">Your review</h3>
        {last && <span className="text-[11px] text-muted-foreground">Last: <span className="text-foreground">{WORD[last.status]}</span> · {last.created}</span>}
      </div>
      <div className="mt-2 flex flex-wrap gap-1.5" role="group" aria-label="Decision">
        {ACTIONS.map(a => (
          <Button key={a.status} type="button" size="sm" variant="outline" data-on={status === a.status} aria-pressed={status === a.status}
            className={cn('gap-1.5', a.tone)} onClick={() => setStatus(s => (s === a.status ? null : a.status))}>
            <a.icon aria-hidden />{a.label}
          </Button>
        ))}
      </div>
      <label className="mt-3 block text-[11px] text-muted-foreground" htmlFor={`note-${item}`}>Note (what you heard or saw, why)</label>
      <textarea id={`note-${item}`} value={note} onChange={e => setNote(e.target.value)} rows={2} maxLength={4000}
        className="mt-1 w-full resize-y rounded-md border bg-background px-2.5 py-1.5 text-sm outline-none focus-visible:ring-2 focus-visible:ring-ring/50" />
      <div className="mt-2 grid gap-2 sm:grid-cols-2">
        <label className="text-[11px] text-muted-foreground">Correct species, if you know it
          <Input value={label} onChange={e => setLabel(e.target.value)} maxLength={80} className="mt-1 h-8" placeholder="optional" />
        </label>
        <label className="text-[11px] text-muted-foreground">Your name
          <Input value={reviewer} onChange={e => setReviewer(e.target.value)} maxLength={80} className="mt-1 h-8" placeholder="optional" />
        </label>
      </div>
      <div className="mt-3 flex flex-wrap items-center gap-2">
        <Button type="button" size="sm" onClick={save} disabled={!status || busy}>{busy ? 'Saving…' : 'Save review'}</Button>
        <Button asChild size="sm" variant="ghost"><a href={api(`/report?${qs}`)} download><Download aria-hidden />Evidence report</a></Button>
        <span role="status" aria-live="polite" className="text-[11px] text-muted-foreground">{msg}</span>
      </div>
      {history.length > 0 && (
        <details className="mt-2 text-[11px] text-muted-foreground">
          <summary className="cursor-pointer">History ({history.length})</summary>
          <ul className="mt-1 space-y-1">
            {history.map(h => <li key={h.id}><span className="text-foreground">{WORD[h.status]}</span> · {h.created}{h.reviewer && ` · ${h.reviewer}`}{h.label && ` · species: ${h.label}`}{h.note && ` · “${h.note}”`}</li>)}
          </ul>
        </details>
      )}
    </section>
  )
}
