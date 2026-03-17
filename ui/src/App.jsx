import { useState, useCallback } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Play, Layers, AlertCircle, Film } from 'lucide-react'
import Header          from './components/Header'
import UploadZone      from './components/UploadZone'
import PipelineAnimation from './components/PipelineAnimation'
import DiagnosticsPanel  from './components/DiagnosticsPanel'
import ThresholdTuner    from './components/ThresholdTuner'
import ResultViewer      from './components/ResultViewer'
import DetectionTable    from './components/DetectionTable'
import DetectionCharts   from './components/DetectionCharts'
import BatchView         from './components/BatchView'
import VideoView         from './components/VideoView'
import StreamView        from './components/StreamView'
import ModelSelector     from './components/ModelSelector'
import ThreatPanel       from './components/ThreatPanel'

const DEFAULT_THRESHOLDS = { confAerial: 0.25, confGround: 0.25, confCoco: 0.20, runCoco: true }

export default function App() {
  const [tab, setTab]               = useState('single')
  const [file, setFile]             = useState(null)
  const [batchFiles, setBatchFiles] = useState([])
  const [status, setStatus]         = useState('idle')
  const [result, setResult]         = useState(null)
  const [batchResults, setBatch]    = useState([])
  const [error, setError]           = useState(null)
  const [thresholds, setThresholds] = useState(DEFAULT_THRESHOLDS)
  const [modelOverride, setModelOverride] = useState('auto')

  /* ── single predict ─────────────────────────── */
  const runSingle = useCallback(async () => {
    if (!file) return
    setError(null); setResult(null)
    const fd = new FormData()
    fd.append('file', file)
    fd.append('conf_aerial',    thresholds.confAerial)
    fd.append('conf_ground',    thresholds.confGround)
    fd.append('conf_coco',      thresholds.confCoco)
    fd.append('run_coco',       thresholds.runCoco)
    fd.append('model_override', modelOverride)

    try {
      setStatus('classifying')
      const res = await fetch('/api/predict', { method: 'POST', body: fd })
      setStatus('detecting')
      await new Promise(r => setTimeout(r, 300))
      const text = await res.text()
      if (!res.ok) {
        let msg = text
        try { msg = JSON.parse(text).detail ?? text } catch {}
        throw new Error(msg)
      }
      const data = JSON.parse(text)
      setStatus('annotating')
      await new Promise(r => setTimeout(r, 250))
      setResult(data)
      setStatus('done')
    } catch (e) {
      setError(e.message)
      setStatus('error')
    }
  }, [file, thresholds])

  /* ── batch predict ──────────────────────────── */
  const runBatch = useCallback(async () => {
    if (!batchFiles.length) return
    setError(null); setBatch([])
    const fd = new FormData()
    batchFiles.forEach(f => fd.append('files', f))
    fd.append('conf_aerial',    thresholds.confAerial)
    fd.append('conf_ground',    thresholds.confGround)
    fd.append('conf_coco',      thresholds.confCoco)
    fd.append('run_coco',       thresholds.runCoco)
    fd.append('model_override', modelOverride)

    try {
      setStatus('classifying')
      const res = await fetch('/api/predict/batch', { method: 'POST', body: fd })
      setStatus('detecting')
      const text = await res.text()
      if (!res.ok) {
        let msg = text
        try { msg = JSON.parse(text).detail ?? text } catch {}
        throw new Error(msg)
      }
      const data = JSON.parse(text)
      setStatus('annotating')
      await new Promise(r => setTimeout(r, 200))
      setBatch(data.results ?? [])
      setStatus('done')
    } catch (e) {
      setError(e.message)
      setStatus('error')
    }
  }, [batchFiles, thresholds])

  const view = result?.classifier?.view ?? batchResults[0]?.classifier?.view ?? null

  return (
    <div className="min-h-screen flex flex-col">
      <Header activeTab={tab} setActiveTab={t => { setTab(t); setStatus('idle'); setResult(null); setBatch([]) }} />

      <main className="flex-1 p-5 md:p-8 max-w-[1600px] mx-auto w-full">
        {/* layout: sidebar right — hidden on stream tab */}
        <div className={tab === 'stream'
          ? 'flex flex-col gap-6'
          : 'grid grid-cols-1 xl:grid-cols-[1fr_280px] gap-6'
        }>

          {/* ── MAIN COLUMN ── */}
          <div className="space-y-5 min-w-0">

            {/* Pipeline status */}
            <PipelineAnimation status={status} view={view} />

            {/* error banner */}
            <AnimatePresence>
              {error && (
                <motion.div className="card-danger flex items-center gap-3 p-4"
                  initial={{ opacity: 0, y: -8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}>
                  <AlertCircle size={14} style={{ color: '#ff2244', flexShrink: 0 }} />
                  <span className="text-[10px] font-mono text-danger">{error}</span>
                </motion.div>
              )}
            </AnimatePresence>

            {/* ── SINGLE TAB ── */}
            {tab === 'single' && (
              <div className="space-y-5">
                <UploadZone onFile={f => { setFile(f); setStatus('idle'); setResult(null) }}
                  file={file} disabled={['classifying','detecting','annotating'].includes(status)} />

                <button className="btn-primary w-full py-3 flex items-center justify-center gap-2"
                  onClick={runSingle}
                  disabled={!file || ['classifying','detecting','annotating'].includes(status)}
                  style={{ opacity: !file ? 0.4 : 1 }}>
                  <Play size={12} />
                  EXECUTE PIPELINE
                </button>

                <AnimatePresence>
                  {result && (
                    <motion.div initial={{ opacity: 0, scale: 0.95 }} animate={{ opacity: 1, scale: 1 }}
                                className="space-y-5 col-span-1 lg:col-span-2">
                      <ResultViewer
                        originalImage={result.original_image}
                        annotatedImage={result.annotated_image}
                        filename={result.filename} />
                      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
                        <DiagnosticsPanel classifier={result.classifier} />
                        <DetectionTable detections={result.detections ?? []} />
                        <ThreatPanel threat={result.threat_analysis} />
                      </div>
                      <DetectionCharts detections={result.detections ?? []} counts={result.counts ?? {}} />
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>
            )}

            {/* ── VIDEO TAB ── */}
            {tab === 'video' && (
              <VideoView
                thresholds={thresholds}
                modelOverride={modelOverride}
              />
            )}

            {/* ── STREAM TAB ── */}
            {tab === 'stream' && (
              <StreamView
                modelOverride={modelOverride}
                onModelChange={setModelOverride}
              />
            )}

            {/* ── BATCH TAB ── */}
            {tab === 'batch' && (
              <div className="space-y-5">
                <div className="card">
                  <p className="section-title">SELECT BATCH</p>
                  <input type="file" accept="image/*" multiple
                    onChange={e => { setBatchFiles([...e.target.files]); setStatus('idle'); setBatch([]) }}
                    className="hud-input mb-4" />
                  {batchFiles.length > 0 && (
                    <p className="text-[10px] font-mono text-textSec mb-4">
                      {batchFiles.length} FILE{batchFiles.length > 1 ? 'S' : ''} SELECTED
                    </p>
                  )}
                  <button className="btn-primary flex items-center gap-2"
                    onClick={runBatch}
                    disabled={!batchFiles.length || ['classifying','detecting','annotating'].includes(status)}
                    style={{ opacity: !batchFiles.length ? 0.4 : 1 }}>
                    <Layers size={12} />
                    EXECUTE BATCH
                  </button>
                </div>

                <BatchView results={batchResults} />
              </div>
            )}
          </div>

          {/* ── SIDEBAR — hidden on stream tab ── */}
          {tab !== 'stream' && (
          <div className="space-y-5">
            <ModelSelector value={modelOverride} onChange={setModelOverride}
              disabled={['classifying','detecting','annotating'].includes(status)} />
            <ThresholdTuner thresholds={thresholds} onChange={setThresholds} />

            {/* detection summary card */}
            {(result || batchResults.length > 0) && (
              <motion.div className="card" initial={{ opacity: 0 }} animate={{ opacity: 1 }}>
                <p className="section-title">SUMMARY</p>
                <div className="space-y-2">
                  {result && (
                    <>
                      <div className="flex justify-between">
                        <span className="hud-label">TARGETS</span>
                        <span className="text-[11px] font-mono font-bold glow-cyan">
                          {result.detections?.length ?? 0}
                        </span>
                      </div>
                      {Object.entries(result.counts ?? {}).slice(0, 6).map(([k, v]) => (
                        <div key={k} className="flex justify-between">
                          <span className="hud-label">{k}</span>
                          <span className="text-[10px] font-mono text-textPri">{v}</span>
                        </div>
                      ))}
                    </>
                  )}
                  {batchResults.length > 0 && (
                    <div className="flex justify-between">
                      <span className="hud-label">IMAGES</span>
                      <span className="text-[11px] font-mono font-bold glow-green">{batchResults.length}</span>
                    </div>
                  )}
                </div>
              </motion.div>
            )}
          </div>
          )}
        </div>
      </main>

      {/* footer */}
      <footer className="border-t border-border px-6 py-2 flex items-center justify-between">
        <span className="text-[8px] font-mono tracking-[0.3em] text-textDim">
          UNCLASSIFIED // FOR AUTHORIZED USE ONLY
        </span>
        <span className="text-[8px] font-mono tracking-widest text-textDim">
          DOTA-INTEL v2.0 // FASTAPI + YOLOV8
        </span>
      </footer>
    </div>
  )
}
