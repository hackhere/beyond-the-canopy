import * as ort from 'onnxruntime-web/wasm'
import wasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url'
import type { Model } from './runtime'

// A single WASM thread needs no cross-origin isolation headers on the static host.
ort.env.wasm.numThreads = 1
ort.env.wasm.wasmPaths = { wasm: new URL(wasmUrl, location.href).href }
const sessions = new Map<string, ort.InferenceSession>()
type Request = { model: Model; url: string; data: Float32Array; batch: number }

self.onmessage = async (event: MessageEvent<Request>) => {
  const { model, data, url, batch } = event.data
  try {
    let session = sessions.get(model.file)
    if (!session) {
      const response = await fetch(url)
      if (!response.ok || response.headers.get('Content-Type')?.includes('text/html')) {
        self.postMessage({ error: 'Could not download the model. Check your connection and try again.' })
        return
      }
      session = await ort.InferenceSession.create(await response.arrayBuffer(), { executionProviders: ['wasm'] })
      sessions.set(model.file, session)
    }
    const input = new ort.Tensor('float32', data, [batch, ...model.shape])
    const out = await session.run({ input })
    const output = Object.fromEntries(Object.entries(out).map(([key, tensor]) => [key, tensor.data]))
    self.postMessage({ output })
  } catch (error) {
    console.error('Browser inference failed', error)
    self.postMessage({ error: 'The model could not run. Check your connection and reload in a browser with WebAssembly support.' })
  }
}
