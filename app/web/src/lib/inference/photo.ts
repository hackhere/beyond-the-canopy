import type { Decision, Detection } from '@/lib/api'
import type { ImageResult } from '@/pages/Analyse'
import { canvas, NOISE, UNKNOWN, pause, pct, predict, scores, type ImageNet, type Manifest, type Progress } from './runtime'

function resize(image: ImageBitmap, size: number, box?: Detection['box']) {
  const ctx = canvas(size, size)
  ctx.imageSmoothingQuality = 'high'
  if (box) {
    const [x, y, w, h] = box, pad = .1 * Math.max(w, h)
    const left = Math.max(0, Math.round(x - pad)), top = Math.max(0, Math.round(y - pad))
    ctx.drawImage(image, left, top, Math.round(x + w + pad) - left, Math.round(y + h + pad) - top, 0, 0, size, size)
  } else ctx.drawImage(image, 0, 0, size, size)
  const pixels = ctx.getImageData(0, 0, size, size).data
  const n = size * size, rgb = new Float32Array(n * 3)
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) rgb[i + c * n] = pixels[i * 4 + c] / 255
  }
  return rgb
}

function quality(rgb: Float32Array) {
  const n = 256 * 256, gray = new Float32Array(n)
  let sum = 0, squared = 0, lap = 0, lapSquared = 0
  for (let i = 0; i < n; i++) {
    const v = Math.round(255 * (.299 * rgb[i] + .587 * rgb[n + i] + .114 * rgb[2 * n + i]))
    gray[i] = v
    sum += v
    squared += v * v
  }
  for (let y = 1; y < 255; y++) {
    for (let x = 1; x < 255; x++) {
      const i = y * 256 + x
      const v = 4 * gray[i] - gray[i - 1] - gray[i + 1] - gray[i - 256] - gray[i + 256]
      lap += v
      lapSquared += v * v
    }
  }
  const flags = [], m = 254 * 254
  if (lapSquared / m - (lap / m) ** 2 < 40) flags.push('blurred')
  if (sum / n < 35) flags.push('dark')
  if (sum / n > 225) flags.push('overexposed')
  if (squared / n - (sum / n) ** 2 < 18 ** 2) flags.push('low contrast')
  return flags
}

// Same validation cutoffs and decision order as decide_image in openset.py.
function classify(net: ImageNet, p: Float32Array, novelty: number, flags: string[]) {
  const confidence = Math.max(...p), top = net.classes[p.indexOf(confidence)]
  const confident = confidence >= net.thresholds.confidence
  const unusual = novelty > net.thresholds.novelty
  const severe = flags.includes('blurred') && flags.includes('dark')
  const detail = ' Unfamiliarity ' + novelty.toFixed(2) + ' (limit ' + net.thresholds.novelty.toFixed(2) + ').'
  function result(decision: Decision, reason: string) { return { decision, top, confidence, novelty, reason } }
  if (top === 'empty' && confident) return result(NOISE, 'Empty frame or false trigger.')
  if (severe) return result('ambiguous', 'The photo is dark and blurred.' + detail)
  if (confident && !unusual) return result('known', 'Close to known photos.' + detail)
  if (unusual && (p[net.classes.indexOf('empty')] ?? 0) < .5)
    return result(UNKNOWN, 'The animal looks unlike the known photos.' + detail)
  return result('ambiguous', 'No confident match. Best guess ' + pct(confidence) + '.' + detail)
}

function iou(a: number[], b: number[]) {
  const intersection = [0, 1].map(i => Math.max(0, Math.min(a[i + 2], b[i + 2]) - Math.max(a[i], b[i])))
  const area = (v: number[]) => (v[2] - v[0]) * (v[3] - v[1])
  const shared = intersection[0] * intersection[1]
  return shared / (area(a) + area(b) - shared)
}

function boxes(peaks: Float32Array, threshold: number, width: number, height: number) {
  const kept: number[][] = [], found: Detection[] = []
  for (let i = 0; i < peaks.length; i += 5) {
    const [score, cx, cy, w, h] = peaks.subarray(i, i + 5)
    if (score < threshold) break
    const rect = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
    if (kept.some(b => iou(b, rect) >= .5)) continue
    kept.push(rect)
    const x = Math.max(0, rect[0] * width), y = Math.max(0, rect[1] * height)
    const dw = Math.min(width, rect[2] * width) - x, dh = Math.min(height, rect[3] * height) - y
    if (dw >= 2 && dh >= 2) found.push({ score, box: [x, y, dw, dh] })
  }
  return found
}

export type Collection = 'swg' | 'caltech' | 'inaturalist'

export async function photo(file: File, key: Collection, config: Manifest, progress: Progress, signal?: AbortSignal) {
  progress(10, 'Reading the photo…')
  const image = await createImageBitmap(file).catch(() => { throw new Error('Could not read the photo. Try a JPG or PNG file.') })
  try {
    const { width, height } = image
    const scale = Math.min(1, 960 / Math.max(width, height))
    const ctx = canvas(Math.max(1, Math.round(width * scale)), Math.max(1, Math.round(height * scale)))
    ctx.drawImage(image, 0, 0, ctx.canvas.width, ctx.canvas.height)
    const net = config.models[key], detector = config.models.detector
    const frame = resize(image, detector.shape[1]), flags = quality(frame)
    progress(20, 'Loading the photo model…')
    const out = await predict(net, resize(image, net.shape[1]))
    const result: ImageResult['result'] = {
      ...classify(net, out('probs'), out('novelty')[0], flags),
      width, height, quality_flags: flags.join(', '), nearest: '',
    }
    if (key !== 'inaturalist') {
      signal?.throwIfAborted()
      progress(55, 'Looking for individual animals…')
      const peaks = await predict(detector, frame)
      const animals = boxes(peaks('boxes'), detector.thresholds, width, height)
      for (const animal of animals) {
        await pause()
        signal?.throwIfAborted()
        const crop = await predict(net, resize(image, net.shape[1], animal.box))
        Object.assign(animal, classify(net, crop('probs'), crop('novelty')[0], flags))
      }
      result.animals = animals
    }
    const report: ImageResult = { kind: 'image', model: net.version, result, preview: ctx.canvas.toDataURL('image/jpeg', .85) }
    return { result: report, probabilities: scores(net, out('probs')) }
  } finally { image.close() }
}
