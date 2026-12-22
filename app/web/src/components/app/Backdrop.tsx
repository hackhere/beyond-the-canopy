import { useMemo } from 'react'
import Aurora from '@/components/Aurora'
import { useDark } from '@/lib/theme'

/** Topographic rings around two summits: closed curves whose radius wobbles with angle, like contour lines. */
function contourPaths() {
  const peaks = [{ cx: 1180, cy: 980, rings: 16, gap: 46, seed: 1.3 }, { cx: 120, cy: 1180, rings: 9, gap: 52, seed: 4.1 }]
  return peaks.flatMap(({ cx, cy, rings, gap, seed }) => Array.from({ length: rings }, (_, k) => {
    const R = 70 + k * gap
    const pts = Array.from({ length: 97 }, (_, i) => {
      const a = (i / 96) * Math.PI * 2
      const r = R * (1 + 0.09 * Math.sin(3 * a + seed + k * 0.21) + 0.05 * Math.sin(5 * a - seed * 2 + k * 0.13) + 0.025 * Math.sin(9 * a + k))
      return `${(cx + r * Math.cos(a)).toFixed(1)},${(cy + r * Math.sin(a) * 0.72).toFixed(1)}`
    })
    return `M${pts.join('L')}Z`
  }))
}

/**
 * The app's background layers, back to front: tinted gradient field (CSS, on body), contour lines,
 * and an aurora across the top of the content column. All decorative and pointer-transparent.
 */
export function Backdrop() {
  const paths = useMemo(contourPaths, [])
  return (
    <svg aria-hidden className="pointer-events-none fixed inset-0 z-0 h-full w-full" viewBox="0 0 1400 1200" preserveAspectRatio="xMidYMid slice">
      <g fill="none" stroke="var(--contour)" strokeWidth="1" vectorEffect="non-scaling-stroke">
        {paths.map((d, i) => <path key={i} d={d} vectorEffect="non-scaling-stroke" />)}
      </g>
    </svg>
  )
}

export function Sky() {
  const dark = useDark()
  return (
    <div aria-hidden className="pointer-events-none absolute inset-x-0 top-0 z-0 h-[420px] [mask-image:linear-gradient(to_bottom,black_30%,transparent)]">
      <Aurora key={dark ? 'd' : 'l'} lightMode={!dark} dpr={1} layers={2} speed={0.35} amplitude={0.8} blend={0.7} height={0.42}
        opacity={dark ? 0.45 : 0.4} mouseInteraction={false}
        colorStops={dark ? ['#0d5c4c', '#00a888', '#8fb98a'] : ['#b9e3d4', '#7fcfb6', '#e8dcb5']} />
    </div>
  )
}
