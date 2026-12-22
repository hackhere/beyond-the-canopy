import { useEffect, useRef } from 'react'
import { useDark } from '@/lib/theme'

/**
 * Decorative 3D scene: a point-cloud ridge landscape flown over slowly, with an occasional
 * expanding ring (a "call" being picked up). Plain WebGL2, no dependencies. Pauses when
 * off-screen or hidden; draws one still frame for reduced-motion users.
 */
const VERT = `#version 300 es
in vec2 aGrid;               // x: -1..1 across, y: 0..1 near->far
uniform float uTime, uAspect, uYaw, uDpr;
uniform vec3 uPulse;         // x, z (world), age seconds
out float vAlpha, vHeight, vRing;
float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}
float ridge(vec2 p) {
  float h = 0.0, a = 0.55;
  for (int k = 0; k < 4; k++) { h += a * (1.0 - abs(noise(p) * 2.0 - 1.0)); p = p * 2.03 + 7.1; a *= 0.48; }
  return h;
}
void main() {
  float x = aGrid.x * 16.0;
  float z = -1.0 - aGrid.y * 42.0;
  float travel = uTime * 0.9;
  float h = pow(ridge(vec2(x * 0.11, (z - travel) * 0.11)), 1.7) * 4.2;
  h *= smoothstep(0.0, 0.5, abs(aGrid.x) + 0.25);          // a valley down the middle
  vec3 p = vec3(x, h, z) - vec3(0.0, 3.6, 0.0);
  float cy = cos(uYaw), sy = sin(uYaw);
  p = vec3(cy * p.x + sy * p.z, p.y, -sy * p.x + cy * p.z);
  float a = 0.2, ca = cos(a), sa = sin(a);                 // camera pitched down
  p = vec3(p.x, p.y * ca - p.z * sa, p.y * sa + p.z * ca);
  float f = 1.0 / tan(radians(30.0)), near = 0.1, far = 80.0;
  float fx = f / max(uAspect, 1.0), fy = f * min(uAspect, 1.0);   // portrait keeps the horizontal view
  gl_Position = vec4(p.x * fx, p.y * fy, (p.z * (far + near) + 2.0 * far * near) / (near - far), -p.z);
  float depth = -p.z;
  gl_PointSize = clamp(16.0 / depth, 1.3, 3.6) * uDpr;
  float d = distance(vec2(x, z - travel), uPulse.xy);
  vRing = exp(-pow((d - uPulse.z * 5.0) / 0.55, 2.0)) * smoothstep(3.2, 0.4, uPulse.z);
  vHeight = clamp(h / 3.0, 0.0, 1.0);
  vAlpha = smoothstep(46.0, 6.0, depth) * smoothstep(1.0, 3.0, depth) * smoothstep(1.0, 0.72, abs(aGrid.x));
}`

const FRAG = `#version 300 es
precision mediump float;
in float vAlpha, vHeight, vRing;
uniform vec3 uLow, uHigh;
uniform float uGain;
out vec4 o;
void main() {
  float r = length(gl_PointCoord - 0.5);
  float a = smoothstep(0.5, 0.1, r) * vAlpha * (0.45 + 0.75 * vHeight + vRing * 2.0) * uGain;
  vec3 c = mix(uLow, uHigh, clamp(vHeight * 0.9 + vRing, 0.0, 1.0));
  o = vec4(c * a, a);
}`

const css = (name: string) => {
  const probe = document.createElement('canvas').getContext('2d')!
  probe.fillStyle = getComputedStyle(document.documentElement).getPropertyValue(name).trim() || '#888'
  probe.fillRect(0, 0, 1, 1)
  const [r, g, b] = probe.getImageData(0, 0, 1, 1).data
  return [r / 255, g / 255, b / 255]
}

export default function Ridgeline({ className }: { className?: string }) {
  const ref = useRef<HTMLCanvasElement>(null)
  const dark = useDark()
  const theme = useRef({ dark, redraw: () => {} })
  theme.current.dark = dark

  useEffect(() => {
    const canvas = ref.current
    const gl = canvas?.getContext('webgl2', { alpha: true, premultipliedAlpha: true, antialias: false, depth: false })
    if (!canvas || !gl) return
    const sh = (type: number, src: string) => { const s = gl.createShader(type)!; gl.shaderSource(s, src); gl.compileShader(s); return s }
    const prog = gl.createProgram()!
    gl.attachShader(prog, sh(gl.VERTEX_SHADER, VERT)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FRAG))
    gl.bindAttribLocation(prog, 0, 'aGrid'); gl.linkProgram(prog)
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) return   // no WebGL2 shader support: the hero stays a plain gradient
    const U = (n: string) => gl.getUniformLocation(prog, n)
    const u = { time: U('uTime'), aspect: U('uAspect'), yaw: U('uYaw'), dpr: U('uDpr'), pulse: U('uPulse'), low: U('uLow'), high: U('uHigh'), gain: U('uGain') }

    const vao = gl.createVertexArray(); const buf = gl.createBuffer()
    let count = 0
    const build = (cols: number) => {
      const rows = Math.round(cols * 0.42), pts = new Float32Array(cols * rows * 2)
      let i = 0
      for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) { pts[i++] = (c / (cols - 1)) * 2 - 1; pts[i++] = Math.pow(r / (rows - 1), 1.35) }
      gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.bufferData(gl.ARRAY_BUFFER, pts, gl.STATIC_DRAW)
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0)
      count = cols * rows
    }

    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    let colours = { low: css('--known'), high: css('--lichen') }
    let t = 18, last = 0, raf = 0, visible = true, yaw = 0, targetYaw = 0
    const pulse = { x: 0, z: -20, age: 9 }

    const draw = () => {
      gl.viewport(0, 0, canvas.width, canvas.height)
      gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT)
      gl.enable(gl.BLEND)
      if (theme.current.dark) gl.blendFunc(gl.ONE, gl.ONE)            // light adds up in the dark
      else gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA)              // ink layers on paper
      gl.useProgram(prog); gl.bindVertexArray(vao)
      gl.uniform1f(u.time, t); gl.uniform1f(u.aspect, canvas.width / canvas.height); gl.uniform1f(u.yaw, yaw); gl.uniform1f(u.dpr, dpr)
      gl.uniform3f(u.pulse, pulse.x, pulse.z, pulse.age)
      gl.uniform3fv(u.low, colours.low); gl.uniform3fv(u.high, colours.high)
      gl.uniform1f(u.gain, theme.current.dark ? 1.1 : 0.9)
      gl.drawArrays(gl.POINTS, 0, count)
    }
    const frame = (now: number) => {
      raf = 0
      if (!visible || document.hidden) return
      const dt = last ? Math.min(0.05, (now - last) / 1000) : 1 / 60
      last = now; t += dt
      pulse.age += dt
      if (pulse.age > 5.5) Object.assign(pulse, { x: (Math.random() - 0.5) * 14, z: -10 - Math.random() * 16, age: 0 })
      yaw += (targetYaw - yaw) * (1 - Math.exp(-dt / 0.8))
      draw()
      raf = requestAnimationFrame(frame)
    }
    const wake = () => { if (!reduce && !raf && visible && !document.hidden) { last = 0; raf = requestAnimationFrame(frame) } }
    const resize = () => {
      const w = canvas.clientWidth, h = canvas.clientHeight
      canvas.width = Math.max(1, Math.round(w * dpr)); canvas.height = Math.max(1, Math.round(h * dpr))
      build(w < 640 ? 120 : 210)
      draw()
    }
    theme.current.redraw = () => { colours = { low: css('--known'), high: css('--lichen') }; draw() }

    const onMove = (e: PointerEvent) => { targetYaw = ((e.clientX / window.innerWidth) - 0.5) * -0.12; wake() }
    const ro = new ResizeObserver(resize); ro.observe(canvas)
    const io = new IntersectionObserver(es => { visible = es.some(x => x.isIntersecting); wake() }); io.observe(canvas)
    const onVis = () => wake()
    window.addEventListener('pointermove', onMove, { passive: true })
    document.addEventListener('visibilitychange', onVis)
    resize(); wake()
    return () => {
      cancelAnimationFrame(raf); ro.disconnect(); io.disconnect()
      window.removeEventListener('pointermove', onMove); document.removeEventListener('visibilitychange', onVis)
      gl.deleteProgram(prog); gl.deleteBuffer(buf); gl.deleteVertexArray(vao)
    }
  }, [])

  useEffect(() => { theme.current.redraw() }, [dark])

  return <canvas ref={ref} aria-hidden className={className} style={{ width: '100%', height: '100%', display: 'block' }} />
}
