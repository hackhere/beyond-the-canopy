import { CircleCheck, CircleHelp, Sparkles, VolumeX, type LucideIcon } from 'lucide-react'
import type { Decision } from './api'

/**
 * The four-way open-set decision. Colour is never the only cue: each decision also has an icon, a label and,
 * on the spectrogram strip, a distinct mark height. Hues validated all-pairs on both the #0d1310 and #ffffff surfaces.
 */
export const DECISIONS: Record<Decision, { label: string; short: string; color: string; icon: LucideIcon; strip: number; help: string }> = {
  known: { label: 'Known species', short: 'Known', color: 'var(--known)', icon: CircleCheck, strip: 1, help: 'Matches a species the models have learned, and is close to its known examples.' },
  'potentially unfamiliar': { label: 'Potentially unfamiliar', short: 'Unfamiliar', color: 'var(--unfamiliar)', icon: Sparkles, strip: 1, help: 'Clearly an animal, but unlike every species the models know. A lead for an expert, not a new-species claim.' },
  ambiguous: { label: 'Ambiguous', short: 'Ambiguous', color: 'var(--ambiguous)', icon: CircleHelp, strip: 0.7, help: 'The evidence is too weak or disagrees. The system says "not sure" instead of guessing.' },
  'noise / false detection': { label: 'Noise / false trigger', short: 'Noise', color: 'var(--noise)', icon: VolumeX, strip: 0.35, help: 'Rain, wind, traffic, silence, or a camera that fired with no animal in view.' },
}

export const DECISION_ORDER: Decision[] = ['known', 'potentially unfamiliar', 'ambiguous', 'noise / false detection']

/** Theme-following colours for ECharts; EChart resolves these var() strings to the current theme's values. */
export const HEX: Record<Decision, string> = {
  known: 'var(--known)', 'potentially unfamiliar': 'var(--unfamiliar)', ambiguous: 'var(--ambiguous)', 'noise / false detection': 'var(--noise)',
}

export const INK = { primary: 'var(--foreground)', secondary: 'var(--muted-foreground)', grid: 'var(--border)', surface: 'var(--card)', lichen: 'var(--lichen)' }
