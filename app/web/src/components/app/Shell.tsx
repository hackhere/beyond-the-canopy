import { Suspense, useMemo, type ReactNode } from 'react'
import { NavLink, useNavigate } from 'react-router-dom'
import { AudioLines, Binoculars, Camera, FlaskConical, GitMerge, Leaf, ListChecks, Moon, Sun, Telescope, Upload, TrendingDown, BookOpen } from 'lucide-react'
import ActionSearchBar, { type CommandItem } from '@/components/kokonutui/action-search-bar'
import { useDark } from '@/lib/theme'
import { Backdrop, Sky } from './Backdrop'
import { TooltipProvider } from '@/components/ui/tooltip'
import { STATIC, useApi, type RecordingRow } from '@/lib/api'
import { cn } from '@/lib/utils'
import { Loading } from './ui'

export const NAV = [
  { to: '/', label: 'Field station', icon: Telescope, hint: 'Summary of everything checked' },
  { to: '/recordings', label: 'Sounds', icon: AudioLines, hint: 'Listen to recordings and see each decision' },
  { to: '/camera', label: 'Camera traps', icon: Camera, hint: 'Photos and the animals found in them' },
  { to: '/discovery', label: 'Discovery', icon: Binoculars, hint: 'Unfamiliar sounds and photos that repeat' },
  { to: '/queue', label: 'Review queue', icon: ListChecks, hint: 'What to check first; confirm or reject' },
  { to: '/fusion', label: 'Sound + photo', icon: GitMerge, hint: 'When sound and picture agree or disagree' },
  { to: '/ecology', label: 'Ecology', icon: Leaf, hint: 'Time of day, weather, habitat' },
  { to: '/trends', label: 'Real trends', icon: TrendingDown, hint: 'The Ghost Population: real losses versus fewer detections' },
  { to: '/models', label: 'Results', icon: FlaskConical, hint: 'How well it works, and its limits' },
  { to: '/analyse', label: 'Analyse', icon: Upload, hint: 'Check your own sound or photo' },
  { to: '/credits', label: 'Credits', icon: BookOpen, hint: 'Data sources, licences and photo credits' },
]

function Palette() {
  const navigate = useNavigate()
  const { data } = useApi<{ rows: RecordingRow[] }>('/recordings?sort=priority&limit=60')
  const items = useMemo<CommandItem[]>(() => [
    ...NAV.map(n => ({ id: `nav${n.to}`, label: n.label, group: 'Go to', icon: <n.icon className="size-4" />, keywords: [n.hint], href: n.to })),
    ...(data?.rows ?? []).map(r => ({
      id: `rec:${r.file}`, label: r.file, group: 'Recordings needing review', icon: <AudioLines className="size-4" />,
      keywords: [r.source, r.split], href: `/recordings/${encodeURIComponent(r.file)}`,
    })),
  ], [data])
  return (
    <ActionSearchBar items={items} label="Jump to" placeholder="Search…" shortcut
      onSelect={item => item.href && navigate(item.href)} className="max-w-sm" />
  )
}

export function Shell({ children }: { children: ReactNode }) {
  return (
    <TooltipProvider delayDuration={250}>
      <div className="min-h-screen">
        <Backdrop />
        <a href="#main" className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:rounded focus:bg-primary focus:px-3 focus:py-1.5 focus:text-primary-foreground">Skip to content</a>
        <aside className="fixed inset-y-0 left-0 z-20 hidden w-60 flex-col border-r bg-sidebar/70 backdrop-blur-xl lg:flex">
          <Brand />
          <nav className="flex-1 space-y-0.5 overflow-y-auto px-3 py-2" aria-label="Sections">
            {NAV.map(n => (
              <NavLink key={n.to} to={n.to} end={n.to === '/'}
                className={({ isActive }) => cn('group flex items-center gap-2.5 rounded-lg px-2.5 py-2 text-sm transition-colors',
                  isActive ? 'bg-sidebar-accent text-foreground' : 'text-muted-foreground hover:bg-sidebar-accent/60 hover:text-foreground')}>
                {({ isActive }) => (<>
                  <n.icon className={cn('size-4', isActive ? 'text-lichen' : 'text-muted-foreground group-hover:text-foreground')} aria-hidden />
                  <span>{n.label}</span>
                </>)}
              </NavLink>
            ))}
          </nav>
          <p className="px-5 py-4 text-[11px] leading-relaxed text-muted-foreground">
            {STATIC ? 'Models trained from scratch. Analyse files in your browser. Save reviews in the offline app.' : 'Every model was trained here from random weights. Runs fully offline; locations stay on this machine.'}
          </p>
        </aside>
        <div className="relative z-10 lg:pl-60">
          <Sky />
          <header className="sticky top-0 z-30 flex items-center gap-2 border-b bg-background/60 px-4 py-2.5 backdrop-blur-xl md:px-8">
            <div className="shrink-0 lg:hidden"><Brand compact /></div>
            <div className="ml-auto min-w-0 flex-1 sm:max-w-sm"><Palette /></div>
            <ThemeToggle />
          </header>
          <nav className="relative flex gap-1 overflow-x-auto border-b px-3 py-2 [scrollbar-width:none] lg:hidden" aria-label="Sections">
            {NAV.map(n => (
              <NavLink key={n.to} to={n.to} end={n.to === '/'}
                className={({ isActive }) => cn('flex shrink-0 items-center gap-1.5 rounded-md px-2.5 py-1.5 text-xs',
                  isActive ? 'bg-accent text-foreground' : 'text-muted-foreground')}>
                <n.icon className="size-3.5" aria-hidden />{n.label}
              </NavLink>
            ))}
          </nav>
          <main id="main" className="relative mx-auto max-w-[1400px] px-4 py-6 md:px-8 md:py-8">
            <Suspense fallback={<Loading rows={6} />}>{children}</Suspense>
          </main>
        </div>
      </div>
    </TooltipProvider>
  )
}

function ThemeToggle() {
  const dark = useDark()
  const flip = () => {
    document.documentElement.classList.toggle('dark', !dark)
    try { localStorage.setItem('theme', dark ? 'light' : 'dark') } catch { /* private mode: theme lasts this visit */ }
  }
  return (
    <button type="button" onClick={flip} aria-label={dark ? 'Switch to light mode' : 'Switch to dark mode'} title={dark ? 'Light mode' : 'Dark mode'}
      className="grid size-9 shrink-0 place-items-center rounded-lg text-muted-foreground transition-colors hover:bg-accent hover:text-foreground focus-visible:outline-2 focus-visible:outline-ring">
      {dark ? <Sun className="size-4" aria-hidden /> : <Moon className="size-4" aria-hidden />}
    </button>
  )
}

function Brand({ compact }: { compact?: boolean }) {
  return (
    <NavLink to="/" className={cn('flex items-center gap-2.5', compact ? '' : 'px-5 pt-5 pb-4')}>
      <svg viewBox="0 0 32 32" className="size-7 shrink-0" aria-hidden>
        <circle cx="16" cy="16" r="15" fill="var(--surface-2)" stroke="var(--border)" />
        <path d="M6 22c3-6 6-9 10-9s7 3 10 9" fill="none" stroke="var(--lichen)" strokeWidth="1.6" strokeLinecap="round" />
        <path d="M9 22c2-3.5 4.5-5.5 7-5.5S21 18.5 23 22" fill="none" stroke="var(--known)" strokeWidth="1.6" strokeLinecap="round" />
        <circle cx="22" cy="9.5" r="2" fill="var(--unfamiliar)" />
      </svg>
      <span className="leading-tight">
        <span className="block font-heading text-[15px] whitespace-nowrap text-foreground">Beyond the Canopy</span>
        {!compact && <span className="block text-[11px] text-muted-foreground">Western Ghats biodiversity review</span>}
      </span>
    </NavLink>
  )
}
