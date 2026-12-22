import { lazy } from 'react'
import { BrowserRouter, Link, Route, Routes } from 'react-router-dom'
import { Shell } from '@/components/app/Shell'
import { PageHeader } from '@/components/app/ui'

const Overview = lazy(() => import('@/pages/Overview'))
const Recordings = lazy(() => import('@/pages/Recordings'))
const Camera = lazy(() => import('@/pages/Camera'))
const Discovery = lazy(() => import('@/pages/Discovery'))
const Queue = lazy(() => import('@/pages/Queue'))
const Fusion = lazy(() => import('@/pages/Fusion'))
const Ecology = lazy(() => import('@/pages/Ecology'))
const Ghost = lazy(() => import('@/pages/Ghost'))
const Credits = lazy(() => import('@/pages/Credits'))
const Models = lazy(() => import('@/pages/Models'))
const Analyse = lazy(() => import('@/pages/Analyse'))

function NotFound() {
  return <PageHeader eyebrow="404" title="Nothing recorded here">Try the <Link className="text-lichen underline" to="/">field station</Link>.</PageHeader>
}

export default function App() {
  return (
    <BrowserRouter>
      <Shell>
        <Routes>
          <Route path="/" element={<Overview />} />
          <Route path="/recordings" element={<Recordings />} />
          <Route path="/recordings/:file" element={<Recordings />} />
          <Route path="/camera" element={<Camera />} />
          <Route path="/discovery" element={<Discovery />} />
          <Route path="/queue" element={<Queue />} />
          <Route path="/fusion" element={<Fusion />} />
          <Route path="/ecology" element={<Ecology />} />
          <Route path="/trends" element={<Ghost />} />
          <Route path="/models" element={<Models />} />
          <Route path="/analyse" element={<Analyse />} />
          <Route path="/credits" element={<Credits />} />
          <Route path="*" element={<NotFound />} />
        </Routes>
      </Shell>
    </BrowserRouter>
  )
}
