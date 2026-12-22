import { useState } from 'react'
import { api, type Detection } from '@/lib/api'
import { DECISIONS } from '@/lib/decisions'
import { cn } from '@/lib/utils'

/**
 * A frame with two box layers in source-pixel coordinates: expert annotations (dashed lichen) and the
 * from-scratch detector's boxes (solid, coloured by that animal's own decision, with a text chip).
 */
export function BoxedImage({ collection, file, src, width, height, boxes = [], detections, alt, className, w = 640, labels = true }: {
  collection?: string; file?: string; src?: string; width: number; height: number; boxes?: [number, number, number, number][]
  detections?: Detection[] | null; alt: string; className?: string; w?: number; labels?: boolean
}) {
  const [loaded, setLoaded] = useState(false)
  const url = src ?? api(`/image/${collection}/${encodeURIComponent(file!)}?w=${w}`)
  const pct = (v: number, of: number) => `${(v / of) * 100}%`
  return (
    <div className={cn('relative overflow-hidden rounded-lg bg-muted', className)} style={{ aspectRatio: `${width} / ${height}` }}>
      <img src={url} alt={alt} loading="lazy" onLoad={() => setLoaded(true)}
        className="absolute inset-0 h-full w-full object-cover transition-opacity duration-500" style={{ opacity: loaded ? 1 : 0 }} />
      {boxes.map(([x, y, bw, bh], i) => (
        <div key={`a${i}`} className="pointer-events-none absolute rounded-[3px] border border-dashed border-lichen"
          style={{ left: pct(x, width), top: pct(y, height), width: pct(bw, width), height: pct(bh, height) }} />
      ))}
      {detections?.map((d, i) => {
        const m = DECISIONS[d.decision ?? 'ambiguous']
        const [x, y, bw, bh] = d.box
        return (
          <div key={`d${i}`} className="pointer-events-none absolute rounded-[3px] border-2"
            style={{ left: pct(x, width), top: pct(y, height), width: pct(bw, width), height: pct(bh, height), borderColor: m.color }}>
            {labels && (
              <span className="absolute top-0 left-0 max-w-[14rem] -translate-y-full truncate rounded-t px-1 text-[10px] leading-4 text-white"
                style={{ background: `color-mix(in oklab, ${m.color} 80%, black)` }}>
                {d.top ?? 'animal'} {d.score.toFixed(2)}
              </span>
            )}
          </div>
        )
      })}
    </div>
  )
}
