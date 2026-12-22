import { useSyncExternalStore } from 'react'

/** The current theme, re-read whenever <html>'s class changes. */
export function useDark() {
  return useSyncExternalStore(cb => {
    const mo = new MutationObserver(cb)
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] })
    return () => mo.disconnect()
  }, () => document.documentElement.classList.contains('dark'))
}
