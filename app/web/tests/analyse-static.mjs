// Run after build:static and app.export_static, using an isolated Chrome profile.
import assert from 'node:assert/strict'
import { createServer } from 'node:http'
import { readFile } from 'node:fs/promises'
import { existsSync } from 'node:fs'
import { resolve, extname } from 'node:path'
import { chromium } from 'playwright-core'

const dist = resolve('dist-static')
const mime = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.wasm': 'application/wasm',
  '.json': 'application/json', '.png': 'image/png', '.svg': 'image/svg+xml', '.woff2': 'font/woff2' }
const server = createServer(async (req, res) => {
  const path = new URL(req.url, 'http://localhost').pathname
  const file = path === '/analyse' ? '/index.html' : path
  if (!/^\/(assets\/|data\/|index\.html$|favicon\.svg$|icons\.svg$)/.test(file)) return res.writeHead(404).end()
  try {
    const bytes = await readFile(dist + file)
    res.writeHead(200, { 'content-type': mime[extname(file)] || 'application/octet-stream' }).end(bytes)
  } catch { res.writeHead(404).end() }
})
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve))
const origin = 'http://127.0.0.1:' + server.address().port
const browser = await chromium.launch({ channel: 'chrome', headless: true })
const page = await browser.newPage()
const violations = [], errors = []
page.on('pageerror', e => { errors.push(e.message); console.error(e.message) })
page.on('console', m => { if (m.type() === 'error') console.error(m.text().slice(0, 200)) })
const fetched = new Set()
let failOnce = true
await page.context().route('**/*', route => {
  const req = route.request(), url = new URL(req.url())
  if (url.origin !== origin || req.method() !== 'GET' || req.postData() || url.search ||
      /11\.41|76\.70|\/api\/|\/data\/_analyse|001_20181128|21189-A-10|104799141/.test(url.pathname)) {
    violations.push(req.method() + ' ' + url.pathname)
    return route.abort()
  }
  if (failOnce && url.pathname.endsWith('.onnx')) {
    failOnce = false
    return route.fulfill({ status: 503 })
  }
  fetched.add(url.pathname)
  return route.continue()
})
const data = name => resolve('../../datasets', name)
const audio = (dir, file) => existsSync(data(dir + file)) ? data(dir + file) : data('starter/audio/' + file)
const rain = audio('esc50/audio/', '1-21189-A-10.wav')
const calls = audio('wgh/media/', 'WGH_0001_001_20181128_065000.flac')
const camera = data('swg/images/d0102c56-8c29-11eb-9154-000d3a74c7de.jpg')
const bird = data('inaturalist/images/104799141.jpg')
const caltech = data('caltech/images/5858c0b7-23d2-11e8-a6a3-ec086b02610b.jpg')
const text = () => page.locator('body').innerText()
const wait = (msg, timeout = 15000) => page.getByText(msg, { exact: false }).first().waitFor({ timeout })
const field = key => page.locator('[name="' + key + '"]')
const submit = () => page.getByRole('button', { name: 'Make the report' }).click()
async function start() {
  await page.goto(origin + '/analyse')
  await wait('Analysis runs in your browser')
  assert.doesNotMatch(await text(), /switched off/)
}
try {
  await start()
  await submit()
  await wait('Add a sound, a photo, or both.')
  await field('audio').setInputFiles(rain)
  await field('image').setInputFiles(bird)
  await field('lat').fill('11.41')
  await submit()
  await wait('Enter both latitude')
  await field('lon').fill('76.70')
  await field('when').fill('2024-03-05T06:30')
  await field('weather').selectOption('heavy rain')
  await submit()
  await wait('Could not download the model', 30000)
  await submit()
  await wait('Evidence report', 30000)
  // The species name dictionary loads independently after the result is mounted.
  await wait(/Gray-headed Canary-Flycatcher 8[0-6]%/)
  const separate = (await text()).split('Evidence report').pop()
  console.log('Unpaired', separate.slice(0, 850))
  assert.match(separate, /Separate events/)
  assert.match(separate, /WorldCover/)
  assert.match(separate, /3 two-second clips/)
  assert.match(separate, /image_inaturalist@/)
  assert.match(separate, /Known species\s+Gray-headed Canary-Flycatcher 8[0-6]%/)
  assert.match(separate, /Noise\s+3/)
  assert.doesNotMatch(separate, /combined score/)
  await field('audio').setInputFiles(calls)
  await field('same_event').check()
  await field('at').fill('12')
  await submit()
  await wait('combined score', 150000)
  const paired = (await text()).split('Evidence report').pop()
  console.log('Paired', paired.slice(0, 815))
  assert.match(paired, /Known species\s+Gray-headed Canary-Flycatcher/)
  assert.match(paired, /298 two-second clips/)
  assert.match(paired, /Known\s+294\s+Unfamiliar\s+Ambiguous\s+4\s+Noise/)
  assert.match(paired, /Sound suggests/)
  assert.match(paired, /Photo suggests/)
  await page.getByText('Quick check, one file at a time').click()
  const quick = page.locator('input[type=file]')
  await quick.setInputFiles([camera, rain])
  await wait('image_swg@', 30000)
  await wait('audio_cnn@', 30000)
  const result = (await text()).split('Results are suggestions.').pop()
  console.log('Quick check', result.slice(0, 780))
  assert.match(result, /3 two-second clips/)
  assert.match(result, /Ambiguous\s+sambar/)
  assert.match(result, /1 animal found/)
  await page.getByRole('combobox', { name: 'Photo model' }).click()
  await page.getByRole('option', { name: /Caltech/ }).click()
  await quick.setInputFiles(caltech)
  await wait('image_caltech@')
  const caltechResult = (await text()).split('image_caltech@').pop().slice(0, 220)
  console.log('Caltech', caltechResult)
  assert.match(caltechResult, /Potentially unfamiliar\s+coyote/)
  assert.match(caltechResult, /1 animal found/)
  await quick.setInputFiles({ name: 'bad.jpg', mimeType: 'image/jpeg', buffer: Buffer.from('bad') })
  await wait('Could not read the photo')
  assert.deepEqual(violations, [])
  assert.equal([...fetched].filter(path => path.endsWith('.onnx')).length, 5)
  assert.deepEqual(errors, [])
  console.log('Passed browser analysis and network checks.')
} catch (e) {
  console.error('Network violations', violations, 'Page errors', errors, (await text()).slice(-850))
  throw e
} finally {
  await browser.close()
  server.close()
}
