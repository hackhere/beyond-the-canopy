import { useEffect, useMemo, useRef, useState } from 'react'
import { Pause, Play } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { STATIC, api, fmt, type Annotation, type AudioWindow } from '@/lib/api'
import { DECISIONS } from '@/lib/decisions'
import { DecisionBadge } from './ui'

const FMIN = 150, FMAX = 8000
const mel = (f: number) => 2595 * Math.log10(1 + f / 700)
/** Hz -> fraction from the top of the image (the PNG puts low frequencies at the bottom). */
const yOf = (f: number) => 1 - (mel(Math.min(FMAX, Math.max(FMIN, f))) - mel(FMIN)) / (mel(FMAX) - mel(FMIN))
const FREQ_TICKS = [500, 1000, 2000, 4000, 8000]

export function AudioPlay({ file, t0, dur, onTime }: { file: string; t0: number; dur: number; onTime?: (t: number | null) => void }) {
  const ref = useRef<HTMLAudioElement>(null)
  const [playing, setPlaying] = useState(false), [missing, setMissing] = useState(false)
  useEffect(() => { ref.current?.pause(); setPlaying(false); setMissing(false); onTime?.(null) }, [file, t0, dur]) // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <>
      <audio ref={ref} preload="none" src={api(`/audio/${encodeURIComponent(file)}?t0=${t0}&dur=${dur}`)}
        onTimeUpdate={e => onTime?.(t0 + e.currentTarget.currentTime)}
        onEnded={() => { setPlaying(false); onTime?.(null) }} onPause={() => setPlaying(false)} onPlay={() => setPlaying(true)} onError={() => setMissing(true)} />
      <Button size="sm" variant="secondary" disabled={missing} title={missing ? 'This sound is not in the online demo' : undefined} onClick={() => (playing ? ref.current?.pause() : ref.current?.play())}
        aria-label={playing ? 'Pause audio' : `Play ${dur} s from ${fmt.time(t0)}`}>
        {playing ? <Pause /> : <Play />} {playing ? 'Pause' : `Play ${dur}s`}
      </Button>
    </>
  )
}

export function Spectrogram({ file, t0, span, windows = [], annotations = [], selected, onSelect, playhead, height = 220, showStrip = true }: {
  file: string; t0: number; span: number; windows?: AudioWindow[]; annotations?: Annotation[]
  selected?: number | null; onSelect?: (w: AudioWindow) => void; playhead?: number | null; height?: number; showStrip?: boolean
}) {
  const [hover, setHover] = useState<AudioWindow | null>(null)
  const [loaded, setLoaded] = useState(false), [failed, setFailed] = useState(false)
  const src = api(`/spectrogram/${encodeURIComponent(file)}?t0=${t0}&t1=${t0 + span}&width=1400`)
  useEffect(() => { setLoaded(false); setFailed(false) }, [src])
  const x = (t: number) => `${((t - t0) / span) * 100}%`
  const visible = useMemo(() => windows.filter(w => w.time >= t0 - 1 && w.time < t0 + span), [windows, t0, span])
  const boxes = annotations.filter(a => a.end >= t0 && a.start <= t0 + span)
  const ticks = useMemo(() => {
    const step = span <= 10 ? 1 : span <= 30 ? 5 : 10
    const out: number[] = []
    for (let t = Math.ceil(t0 / step) * step; t <= t0 + span; t += step) out.push(t)
    return out
  }, [t0, span])

  return (
    <div className="select-none">
      <div className="flex">
        <div className="relative w-10 shrink-0 text-[10px] text-muted-foreground" style={{ height }} aria-hidden>
          {FREQ_TICKS.map(f => (
            <span key={f} className="num absolute right-1.5 -translate-y-1/2" style={{ top: `${yOf(f) * 100}%` }}>{f >= 1000 ? `${f / 1000}k` : f}</span>
          ))}
        </div>
        <div className="relative flex-1 overflow-hidden rounded-md border bg-[#0d1310]" style={{ height }}>
          <img src={src} alt={`Spectrogram of ${file}, ${fmt.time(t0)} to ${fmt.time(t0 + span)}`} draggable={false}
            onLoad={() => setLoaded(true)} onError={() => setFailed(true)}
            className="absolute inset-0 h-full w-full transition-opacity duration-300" style={{ opacity: loaded ? 1 : 0.15, imageRendering: 'auto' }} />
          {failed && <p className="absolute inset-0 flex items-center justify-center p-3 text-center text-xs text-white/70">{STATIC ? 'This moment is not in the online demo. The offline app shows every second of every recording.' : 'Could not draw this spectrogram.'}</p>}
          {!loaded && <div className="absolute inset-0 animate-pulse bg-muted/40" />}
          {boxes.map((a, i) => (
            <div key={i} className="absolute rounded-[3px] border border-dashed border-[#d6e6c3]/80"
              style={{ left: x(Math.max(a.start, t0)), width: `${((Math.min(a.end, t0 + span) - Math.max(a.start, t0)) / span) * 100}%`,
                top: `${yOf(a.high) * 100}%`, height: `${(yOf(a.low) - yOf(a.high)) * 100}%`, minWidth: 3 }}>
              <span className="absolute -top-4 left-0 rounded bg-black/70 px-1 text-[10px] leading-4 text-[#d6e6c3]">{a.species}</span>
            </div>
          ))}
          {selected != null && selected >= t0 && selected < t0 + span && (
            <div className="pointer-events-none absolute inset-y-0 border-x border-[#d6e6c3]/70 bg-[#d6e6c3]/[0.07]" style={{ left: x(selected), width: `${(2 / span) * 100}%` }} />
          )}
          {playhead != null && <div className="pointer-events-none absolute inset-y-0 w-px bg-white" style={{ left: x(playhead) }} />}
        </div>
      </div>

      {showStrip && (
        <div className="ml-10">
          <div className="relative mt-1.5 h-5 overflow-hidden" onMouseLeave={() => setHover(null)} role="list" aria-label="Model decision per 1 s step">
            {visible.map(w => {
              const m = DECISIONS[w.decision]
              return (
                <button key={w.time} role="listitem" type="button"
                  aria-label={`${fmt.time(w.time)} ${m.label}${w.labels ? `: ${w.labels}` : ''}`}
                  onMouseEnter={() => setHover(w)} onFocus={() => setHover(w)} onClick={() => onSelect?.(w)}
                  className="absolute bottom-0 flex h-full items-end px-px focus-visible:outline-2 focus-visible:outline-lichen"
                  style={{ left: x(w.time), width: `${(1 / span) * 100}%` }}>
                  <span className="block w-full rounded-t-[3px]"
                    style={{ height: `${m.strip * 100}%`, background: m.color, opacity: selected === w.time || hover?.time === w.time ? 1 : 0.85,
                      outline: selected === w.time ? '1.5px solid var(--lichen)' : undefined }} />
                </button>
              )
            })}
          </div>
          <div className="relative mt-1 h-4 text-[10px] text-muted-foreground" aria-hidden>
            {ticks.map(t => <span key={t} className="num absolute -translate-x-1/2" style={{ left: x(t) }}>{fmt.time(t)}</span>)}
          </div>
          <div className="mt-1 flex min-h-6 flex-wrap items-center gap-2 text-xs text-muted-foreground" aria-live="polite">
            {hover ? (
              <>
                <span className="num text-foreground">{fmt.time(hover.time)}</span>
                <DecisionBadge d={hover.decision} compact />
                {hover.labels && <span className="text-foreground">{hover.labels}</span>}
                <span className="num">animal {fmt.num(hover.p_bio)} · noise {fmt.num(hover.p_noise)} · unfamiliar {fmt.num(hover.novelty)}</span>
                {hover.truth && <span>· expert label: <span className="text-lichen">{hover.truth}</span></span>}
              </>
            ) : <span>Hover a step to read its decision; click to inspect it.</span>}
          </div>
        </div>
      )}
    </div>
  )
}
