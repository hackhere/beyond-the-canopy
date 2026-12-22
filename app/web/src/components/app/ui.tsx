import { useEffect, useRef, type ReactNode } from 'react'
import { animate, stagger } from 'animejs'
import { Info, TriangleAlert } from 'lucide-react'
import CountUp from '@/components/CountUp'
import { Skeleton } from '@/components/ui/skeleton'
import { Tooltip, TooltipContent, TooltipTrigger } from '@/components/ui/tooltip'
import { DECISIONS, DECISION_ORDER } from '@/lib/decisions'
import { STATIC, type Decision } from '@/lib/api'
import { cn } from '@/lib/utils'

export function DecisionBadge({ d, className, compact }: { d: Decision; className?: string; compact?: boolean }) {
  const m = DECISIONS[d] ?? DECISIONS.ambiguous
  const Icon = m.icon
  return (
    <span className={cn('inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-xs font-medium whitespace-nowrap', className)}
      style={{ borderColor: `color-mix(in oklab, ${m.color} 45%, transparent)`, background: `color-mix(in oklab, ${m.color} 14%, transparent)` }}>
      <Icon className="size-3.5" style={{ color: m.color }} aria-hidden />
      <span className="text-foreground">{compact ? m.short : m.label}</span>
    </span>
  )
}

export function DecisionLegend({ counts }: { counts?: Partial<Record<Decision, number>> }) {
  return (
    <ul className="flex flex-wrap gap-x-4 gap-y-1.5 text-xs text-muted-foreground" aria-label="Decision legend">
      {DECISION_ORDER.map(d => {
        const m = DECISIONS[d]; const Icon = m.icon
        return (
          <li key={d}>
            <Tooltip>
              <TooltipTrigger className="inline-flex items-center gap-1.5 cursor-help">
                <span className="inline-block w-3 rounded-sm" style={{ background: m.color, height: 4 + 8 * m.strip }} />
                <Icon className="size-3.5" style={{ color: m.color }} aria-hidden />
                <span className="text-foreground/85">{m.short}</span>
                {counts?.[d] != null && <span className="num">{counts[d]!.toLocaleString('en-IN')}</span>}
              </TooltipTrigger>
              <TooltipContent className="max-w-64">{m.help}</TooltipContent>
            </Tooltip>
          </li>
        )
      })}
    </ul>
  )
}

export function PageHeader({ eyebrow, title, children, actions }: { eyebrow: string; title: string; children?: ReactNode; actions?: ReactNode }) {
  return (
    <header className="mb-6 flex flex-wrap items-end justify-between gap-4" data-reveal>
      <div className="max-w-3xl">
        <p className="mb-1.5 text-xs font-medium text-muted-foreground">{eyebrow}</p>
        <h1 className="text-2xl font-semibold text-balance text-foreground md:text-3xl">{title}</h1>
        {children && <div className="mt-2 text-sm leading-relaxed text-muted-foreground">{children}</div>}
      </div>
      {actions}
    </header>
  )
}

export function Panel({ title, subtitle, children, className, actions, bodyClass, id }: {
  title?: ReactNode; subtitle?: ReactNode; children: ReactNode; className?: string; actions?: ReactNode; bodyClass?: string; id?: string
}) {
  return (
    <section id={id} className={cn('surface min-w-0 rounded-xl border', className)} data-reveal>
      {(title || actions) && (
        <div className="flex flex-wrap items-start justify-between gap-3 px-4 pt-4 pb-1">
          <div>
            {title && <h2 className="font-sans text-sm font-semibold text-foreground">{title}</h2>}
            {subtitle && <p className="mt-0.5 text-xs text-muted-foreground">{subtitle}</p>}
          </div>
          {actions}
        </div>
      )}
      <div className={cn('p-4', bodyClass)}>{children}</div>
    </section>
  )
}

/** Hero-number tile. `value` animates once on first view. */
export function Stat({ label, value, hint, decimals = 0, suffix, tone }: {
  label: string; value: number | null | undefined; hint?: ReactNode; decimals?: number; suffix?: string; tone?: string
}) {
  return (
    <div className="surface min-w-0 rounded-xl border px-4 py-3.5" data-reveal>
      <p className="text-xs text-muted-foreground">{label}</p>
      <p className="num mt-1 text-2xl font-medium" style={tone ? { color: tone } : undefined}>
        {value == null ? '–' : <CountUp to={value} decimals={decimals} separator="," duration={1.1} suffix={suffix} trigger="view" />}
      </p>
      {hint && <p className="mt-1 text-xs leading-snug text-muted-foreground">{hint}</p>}
    </div>
  )
}

export function Note({ children, tone = 'info' }: { children: ReactNode; tone?: 'info' | 'warn' }) {
  const Icon = tone === 'warn' ? TriangleAlert : Info
  return (
    <div className={cn('flex gap-2.5 rounded-lg border px-3 py-2.5 text-xs leading-relaxed',
      tone === 'warn' ? 'border-unfamiliar/30 bg-unfamiliar/[0.06] text-foreground/90' : 'bg-surface-2 text-muted-foreground')}>
      <Icon className={cn('mt-0.5 size-3.5 shrink-0', tone === 'warn' ? 'text-unfamiliar' : 'text-lichen/70')} aria-hidden />
      <div>{children}</div>
    </div>
  )
}

export function Loading({ rows = 3, className }: { rows?: number; className?: string }) {
  return <div className={cn('space-y-2', className)} aria-busy>{Array.from({ length: rows }, (_, i) => <Skeleton key={i} className="h-10 w-full" />)}</div>
}

export function ErrorBox({ error }: { error: string }) {
  if (STATIC) return <Note tone="warn">{error}</Note>
  return <Note tone="warn">Could not load data: {error}. Is <code>python -m app.api</code> running and has <code>canopy.analysis.run</code> produced outputs?</Note>
}

/** Staggered entrance for every [data-reveal] child, once per mount. Skipped for reduced-motion users. */
export function useReveal(deps: unknown[] = []) {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const el = ref.current
    if (!el || window.matchMedia('(prefers-reduced-motion: reduce)').matches) return
    const items = el.querySelectorAll('[data-reveal]:not([data-revealed])')
    if (!items.length) return
    items.forEach(i => i.setAttribute('data-revealed', ''))
    const a = animate(items, { opacity: [0, 1], translateY: [10, 0], duration: 520, delay: stagger(45), ease: 'outQuart' })
    return () => { a.revert() }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps)
  return ref
}

/** On phones the detail sits below its list: bring it into view after a pick. */
export function toDetail(id: string) {
  if (window.matchMedia('(min-width: 1024px)').matches) return
  requestAnimationFrame(() => document.getElementById(id)?.scrollIntoView({ behavior: 'smooth', block: 'start' }))
}

export function Meter({ value, color = 'var(--lichen)', label }: { value: number | null | undefined; color?: string; label: string }) {
  const v = Math.max(0, Math.min(1, value ?? 0))
  return (
    <div className="flex items-center gap-2" role="meter" aria-label={label} aria-valuemin={0} aria-valuemax={1} aria-valuenow={value ?? undefined}>
      <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-muted">
        <div className="h-full rounded-full" style={{ width: `${v * 100}%`, background: color }} />
      </div>
      <span className="num w-11 text-right text-xs text-foreground/85">{value == null ? '–' : value.toFixed(2)}</span>
    </div>
  )
}
