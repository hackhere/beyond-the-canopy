import { useEffect, useRef } from 'react'
import { useDark } from '@/lib/theme'
import * as echarts from 'echarts/core'
import { BarChart, LineChart, ScatterChart } from 'echarts/charts'
import { DatasetComponent, GridComponent, LegendComponent, MarkLineComponent, TooltipComponent } from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'
import type { EChartsCoreOption } from 'echarts/core'
import { INK } from '@/lib/decisions'

echarts.use([BarChart, LineChart, ScatterChart, GridComponent, TooltipComponent, LegendComponent, DatasetComponent, MarkLineComponent, CanvasRenderer])

/** Recessive chrome: hairline grid, secondary-ink axes, text in text inks (never series colours). */
export const base = {
  backgroundColor: 'transparent',
  textStyle: { fontFamily: 'Inter Variable, system-ui, sans-serif', color: INK.secondary },
  grid: { left: 8, right: 16, top: 28, bottom: 8, containLabel: true },
  tooltip: {
    backgroundColor: 'var(--popover)', borderColor: 'var(--border)', textStyle: { color: INK.primary, fontSize: 12 },
    extraCssText: 'border-radius:8px;box-shadow:0 8px 24px rgba(0,0,0,.12);',
  },
  legend: { top: 0, left: 0, icon: 'roundRect', itemWidth: 10, itemHeight: 10, textStyle: { color: INK.secondary, fontSize: 12 } },
}

export const axis = (extra: object = {}) => ({
  axisLine: { lineStyle: { color: INK.grid } }, axisTick: { show: false },
  axisLabel: { color: INK.secondary, fontSize: 11, hideOverlap: true }, splitLine: { lineStyle: { color: INK.grid } },
  nameTextStyle: { color: INK.secondary, fontSize: 11 }, ...extra,
})

/** Canvas cannot read CSS variables: swap every 'var(--x)' string for its current computed value. */
function resolve(o: unknown, css: CSSStyleDeclaration): unknown {
  if (typeof o === 'string') return o.startsWith('var(--') ? css.getPropertyValue(o.slice(4, -1)).trim() || o : o
  if (Array.isArray(o)) return o.map(v => resolve(v, css))
  if (o && typeof o === 'object' && Object.getPrototypeOf(o) === Object.prototype)
    return Object.fromEntries(Object.entries(o).map(([k, v]) => [k, resolve(v, css)]))
  return o
}

export function EChart({ option, height = 280, className, label }: { option: EChartsCoreOption; height?: number; className?: string; label: string }) {
  const el = useRef<HTMLDivElement>(null)
  const chart = useRef<echarts.ECharts | null>(null)
  useEffect(() => {
    if (!el.current) return
    chart.current = echarts.init(el.current, undefined, { renderer: 'canvas' })
    const ro = new ResizeObserver(() => chart.current?.resize())
    ro.observe(el.current)
    return () => { ro.disconnect(); chart.current?.dispose(); chart.current = null }
  }, [])
  const dark = useDark()
  useEffect(() => {
    const css = getComputedStyle(document.documentElement)
    chart.current?.setOption(resolve({ ...base, ...option, animationDuration: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 0 : 600 }, css) as EChartsCoreOption, true)
  }, [option, dark])
  return <div ref={el} role="img" aria-label={label} className={className} style={{ height, width: '100%' }} />
}
