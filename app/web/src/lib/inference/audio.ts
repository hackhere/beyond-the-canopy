import FFT from 'fft.js'
import type { AudioResult } from '@/pages/Analyse'
import type { Decision } from '@/lib/api'
import { canvas, NOISE, UNKNOWN, pause, predict, scores, type AudioNet, type Manifest, type Progress, type Scores } from './runtime'

const fft = new FFT(512)
const hann = Float32Array.from({ length: 512 }, (_, i) => .5 - .5 * Math.cos(2 * Math.PI * i / 511))
const floor = Math.log(1e-8)

// Same 16 kHz waveform, Hann window, mel filters and padding as canopy/common.py.
async function spectrogram(file: File, { mel, decimate }: Manifest, signal?: AbortSignal) {
  // Native resamplers use different anti-alias filters. For 32 kHz Western Ghats FLAC
  // use the project's own FFmpeg impulse response to preserve borderline decisions.
  const buffer = await file.arrayBuffer()
  const header = new Uint8Array(buffer, 0, Math.min(21, buffer.byteLength))
  const wghRate = header.length === 21 && String.fromCharCode(...header.subarray(0, 4)) === 'fLaC'
    && (header[4] & 127) === 0 && (header[18] << 12 | header[19] << 4 | header[20] >> 4) === 32000
  const decoder = new OfflineAudioContext(1, 1, wghRate ? 32000 : 16000)
  const audio = await decoder.decodeAudioData(buffer).catch(() => {
    throw new Error('This browser could not read the sound. Try a WAV or MP3 recording.')
  })
  if (audio.duration > 1800) throw new Error('Please choose a recording of 30 minutes or less for browser analysis.')
  const mono = audio.getChannelData(0)
  for (let c = 1; c < audio.numberOfChannels; c++) {
    const channel = audio.getChannelData(c)
    for (let i = 0; i < mono.length; i++) mono[i] += channel[i]
  }
  if (audio.numberOfChannels > 1) for (let i = 0; i < mono.length; i++) mono[i] /= audio.numberOfChannels
  const wave = wghRate ? new Float32Array(Math.ceil(mono.length / 2)) : mono
  if (wghRate) {
    for (let t = 0; t < wave.length; t++) {
      if (t % 500000 === 0) { await pause(); signal?.throwIfAborted() }
      let total = 0
      for (let i = 0; i < decimate.length; i++) {
        const j = Math.abs(2 * t + i - 32)
        total += (mono[j < mono.length ? j : 2 * mono.length - j - 1] ?? 0) * decimate[i]
      }
      wave[t] = total
    }
  }
  const frames = Math.max(1, 1 + Math.floor((wave.length - 512) / 160))
  const spec = new Float32Array(64 * frames)
  const samples = new Float32Array(512), bins = new Float64Array(1024), power = new Float32Array(257)
  for (let t = 0; t < frames; t++) {
    if (t % 1000 === 0) { await pause(); signal?.throwIfAborted() }
    for (let i = 0; i < 512; i++) {
      samples[i] = hann[i] * (wave[t * 160 + i] ?? 0)
    }
    fft.realTransform(bins, samples)
    for (let i = 0; i <= 256; i++) power[i] = bins[i * 2] ** 2 + bins[i * 2 + 1] ** 2
    for (let b = 0; b < 64; b++) {
      let value = 0
      for (const [i, w] of mel[b]) value += power[i] * w
      spec[b * frames + t] = Math.log(value + 1e-8)
    }
  }
  return { spec, frames }
}

function preview(spec: Float32Array, frames: number) {
  const width = Math.min(1200, frames)
  const ctx = canvas(width, 64)
  const pixels = ctx.createImageData(width, 64)
  for (let y = 0; y < 64; y++) {
    for (let x = 0; x < width; x++) {
      const v = Math.max(0, Math.min(1, (spec[(63 - y) * frames + Math.floor(x * frames / width)] + 15) / 21))
      pixels.data.set([12 + 232 * v ** 2, 14 + 211 * v, 36 + 114 * v, 255], (y * width + x) * 4)
    }
  }
  ctx.putImageData(pixels, 0, 0)
  return ctx.canvas.toDataURL()
}

function decide(net: AudioNet, p: Float32Array, novelty: number, silent: boolean) {
  const th = net.thresholds, k = net.classes.length
  const labels = net.classes.filter((_, i) => p[i] >= th.class[i]).join('+')
  const detail = ' Unfamiliarity ' + novelty.toFixed(2) + ' (limit ' + th.novelty.toFixed(2) + ').'
  const result = (decision: Decision, reason: string, label = '') =>
    ({ decision, reason, labels: label, novelty, p_noise: p[k], p_bio: p[k + 1], nearest: '' })
  if (silent) return result(NOISE, 'Almost silent.')
  if (labels) return novelty <= th.novelty
    ? result('known', 'The sound is close to known examples.' + detail, labels)
    : result('ambiguous', 'The suggested species sounds different from known examples.' + detail, labels)
  if (p[k + 1] >= th.bio) return novelty > th.novelty
    ? result(UNKNOWN, 'Animal sound unlike the known species.' + detail)
    : result('ambiguous', 'Animal sound with no clear species match.' + detail)
  if (p[k] >= th.noise) return result(NOISE, 'Background noise. Noise score ' + p[k].toFixed(2) + '.')
  if (p[k + 1] < th.bio_low) return result(NOISE, 'No animal sound detected.')
  return result('ambiguous', 'Weak evidence of an animal sound.')
}

export async function sound(file: File, config: Manifest, progress: Progress, signal?: AbortSignal) {
  progress(10, 'Reading the sound…')
  const { spec, frames } = await spectrogram(file, config, signal)
  const net = config.models.audio
  const count = Math.max(1, Math.floor((frames - 200) / 100) + 1)
  const windows: AudioResult['windows'] = []
  const probabilities: Scores[] = []
  const length = 64 * 200
  progress(20, 'Loading the sound model…')
  for (let start = 0; start < count; start += 8) {
    await pause()
    signal?.throwIfAborted()
    const batch = Math.min(8, count - start)
    const input = new Float32Array(batch * length).fill(floor)
    for (let j = 0; j < batch; j++) {
      for (let b = 0; b < 64; b++) {
        const offset = b * frames + (start + j) * 100
        input.set(spec.subarray(offset, offset + Math.min(200, frames)), j * length + b * 200)
      }
    }
    const out = await predict(net, input, batch)
    const stride = net.classes.length + 2
    for (let j = 0; j < batch; j++) {
      const p = out('probs').subarray(j * stride, (j + 1) * stride)
      let energy = 0
      for (const v of input.subarray(j * length, (j + 1) * length)) energy += Math.exp(v)
      const silent = Math.log10(energy / length + 1e-12) < -7.5
      windows.push({ time: start + j, ...decide(net, p, out('novelty')[j], silent) })
      probabilities.push(scores(net, p))
    }
    progress(20 + Math.round(77 * windows.length / count), 'Checked ' + windows.length + ' of ' + count + ' sound clips…')
  }
  const result: AudioResult = { kind: 'audio', model: net.version, classes: net.classes, duration: frames / 100,
    spectrogram: preview(spec, frames), windows }
  return { result, probabilities }
}
