import { useState, useRef, useCallback } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Film, Play, Upload, Activity, Crosshair, BarChart2, Clock, Hash } from 'lucide-react'
import ThreatPanel from './ThreatPanel'

function VideoUploadZone({ onFile, file, disabled }) {
  const inputRef = useRef(null)
  const [dragging, setDragging] = useState(false)

  const handle = useCallback(f => {
    if (f && (f.type.startsWith('video/') || /\.(mp4|mov|avi|mkv|webm)$/i.test(f.name))) onFile(f)
  }, [onFile])

  const onDrop = e => { e.preventDefault(); setDragging(false); handle(e.dataTransfer.files[0]) }
  const c = file ? '#00ff84' : dragging ? '#00c8ff' : null

  return (
    <div onClick={() => !disabled && inputRef.current?.click()}
      onDragOver={e => { e.preventDefault(); setDragging(true) }}
      onDragLeave={() => setDragging(false)}
      onDrop={onDrop}
      className="relative cursor-pointer select-none"
      style={{
        border: `1px solid ${c ?? '#0c1e35'}`,
        background: '#050d18',
        padding: '28px 20px',
        transition: 'border-color 0.2s, box-shadow 0.2s',
        boxShadow: c ? `0 0 18px ${c}44` : 'none',
        clipPath: 'polygon(0 0, calc(100% - 12px) 0, 100% 12px, 100% 100%, 12px 100%, 0 calc(100% - 12px))',
      }}>
      <input ref={inputRef} type="file" accept="video/*,.mp4,.mov,.avi,.mkv,.webm"
        className="hidden" onChange={e => handle(e.target.files[0])} />

      {/* corner brackets */}
      {['top-0 left-0 border-t border-l', 'top-0 right-0 border-t border-r',
        'bottom-0 left-0 border-b border-l', 'bottom-0 right-0 border-b border-r'].map((cls, i) => (
        <div key={i} className={`absolute w-4 h-4 ${cls}`}
             style={{ borderColor: c ?? 'rgba(0,200,255,0.3)' }} />
      ))}

      <div className="flex flex-col items-center gap-3 text-center">
        {file ? (
          <motion.div key="loaded" initial={{ scale: 0 }} animate={{ scale: 1 }}
            className="flex flex-col items-center gap-2">
            <Film size={26} style={{ color: '#00ff84', filter: 'drop-shadow(0 0 8px #00ff84)' }} />
            <p className="text-[10px] font-mono tracking-widest glow-green">{file.name}</p>
            <p className="text-[9px] font-mono text-textSec">
              {(file.size / 1024 / 1024).toFixed(1)} MB — CLICK TO CHANGE
            </p>
          </motion.div>
        ) : (
          <motion.div key="empty" initial={{ opacity: 0 }} animate={{ opacity: 1 }}
            className="flex flex-col items-center gap-3">
            <div className="relative">
              <Crosshair size={30} style={{ color: 'rgba(0,200,255,0.3)' }} className="animate-spin_slow" />
              <Film size={14} style={{ color: '#00c8ff' }} className="absolute inset-0 m-auto" />
            </div>
            <div>
              <p className="text-[11px] font-mono tracking-[0.15em] text-textSec mb-1">
                DROP VIDEO OR CLICK TO SELECT
              </p>
              <p className="text-[9px] font-mono text-textDim tracking-widest">
                MP4 · MOV · AVI · MKV · WEBM
              </p>
            </div>
          </motion.div>
        )}
      </div>
    </div>
  )
}

function StatCard({ icon: Icon, label, value, color = '#00c8ff' }) {
  return (
    <div className="card flex items-center gap-3 py-3 px-4">
      <Icon size={14} style={{ color, filter: `drop-shadow(0 0 4px ${color})`, flexShrink: 0 }} />
      <div>
        <p className="hud-label">{label}</p>
        <p className="text-sm font-mono font-bold tabular-nums mt-0.5"
           style={{ color, textShadow: `0 0 8px ${color}88` }}>{value}</p>
      </div>
    </div>
  )
}

export default function VideoView({ thresholds, modelOverride, onModelAvailable }) {
  const [file, setFile]             = useState(null)
  const [tracker, setTracker]       = useState('bytetrack')
  const [maxFrames, setMaxFrames]   = useState(0)
  const [reidEnabled, setReidEnabled]     = useState(false)
  const [reidSimThresh, setReidSimThresh] = useState(0.70)
  const [status, setStatus]         = useState('idle')  // idle | processing | done | error
  const [result, setResult]         = useState(null)
  const [error, setError]           = useState(null)
  const [progress, setProgress]     = useState(0)
  const videoRef                    = useRef(null)

  const isProcessing = status === 'processing'

  const run = async () => {
    if (!file) return
    setError(null); setResult(null); setStatus('processing'); setProgress(0)

    const fd = new FormData()
    fd.append('file', file)
    fd.append('conf_aerial',    thresholds.confAerial)
    fd.append('conf_ground',    thresholds.confGround)
    fd.append('conf_coco',      thresholds.confCoco)
    fd.append('run_coco',       thresholds.runCoco)
    fd.append('model_override', modelOverride ?? 'auto')
    fd.append('tracker',         tracker)
    fd.append('max_frames',      maxFrames)
    fd.append('reid_enabled',    reidEnabled)
    fd.append('reid_sim_thresh', reidSimThresh)

    // fake progress animation
    const iv = setInterval(() => setProgress(p => Math.min(p + 1.2, 92)), 300)

    try {
      const res = await fetch('/api/predict/video', { method: 'POST', body: fd })
      clearInterval(iv); setProgress(100)
      const text = await res.text()
      if (!res.ok) {
        let msg = text
        try { msg = JSON.parse(text).detail ?? text } catch {}
        throw new Error(msg)
      }
      let data
      try { data = JSON.parse(text) } catch { throw new Error('Invalid response from server') }
      setResult(data)
      setStatus('done')
    } catch (e) {
      clearInterval(iv)
      setError(e.message)
      setStatus('error')
    }
  }

  const vColor = result?.view === 'aerial' ? '#00ff84' : result?.view === 'ground' ? '#ffb300' : '#00c8ff'

  return (
    <div className="space-y-5">

      {/* upload + config */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        {/* upload zone — takes 2 cols */}
        <div className="lg:col-span-2">
          <VideoUploadZone onFile={f => { setFile(f); setStatus('idle'); setResult(null) }}
            file={file} disabled={isProcessing} />
        </div>

        {/* tracking config */}
        <div className="card space-y-5">
          <p className="section-title mb-0">TRACKER CONFIG</p>

          <div>
            <p className="hud-label mb-2">ALGORITHM</p>
            <div className="grid grid-cols-3 gap-2">
              {['bytetrack', 'botsort', 'botsort_reid'].map(t => (
                <button key={t} onClick={() => setTracker(t)}
                  className="py-2 text-[9px] font-mono tracking-widest uppercase border transition-all"
                  style={{
                    borderColor: tracker === t ? 'rgba(0,200,255,0.5)' : '#0c1e35',
                    background:  tracker === t ? 'rgba(0,200,255,0.08)' : '#050d18',
                    color:       tracker === t ? '#00c8ff' : '#2e5f80',
                    boxShadow:   tracker === t ? '0 0 10px rgba(0,200,255,0.3)' : 'none',
                    clipPath: 'polygon(0 0, calc(100% - 6px) 0, 100% 6px, 100% 100%, 6px 100%, 0 calc(100% - 6px))',
                  }}>
                  {t}
                </button>
              ))}
            </div>
          </div>

          <div>
            <div className="flex items-center justify-between mb-2">
              <p className="hud-label">MAX FRAMES</p>
              <span className="text-[10px] font-mono"
                    style={{ color: maxFrames === 0 ? '#2e5f80' : '#00c8ff' }}>
                {maxFrames === 0 ? 'ALL' : maxFrames}
              </span>
            </div>
            <input type="range" min={0} max={500} step={10} value={maxFrames}
              onChange={e => setMaxFrames(+e.target.value)}
              style={{ '--pct': `${(maxFrames / 500) * 100}%` }}
              className="w-full" />
            <p className="text-[8px] font-mono text-textDim mt-1">
              0 = auto cap (300 frames) · set higher to process more
            </p>
          </div>

          {/* ReID toggle */}
          <div>
            <label className="flex items-center gap-2 cursor-pointer select-none">
              <div
                onClick={() => setReidEnabled(v => !v)}
                className="relative w-8 h-4 rounded-full transition-all"
                style={{
                  background: reidEnabled ? 'rgba(157,77,255,0.6)' : '#0c1e35',
                  border: `1px solid ${reidEnabled ? '#9d4dff' : '#1a3a5c'}`,
                  boxShadow: reidEnabled ? '0 0 8px #9d4dff66' : 'none',
                }}>
                <div className="absolute top-0.5 w-3 h-3 rounded-full transition-all"
                  style={{
                    left: reidEnabled ? '17px' : '2px',
                    background: reidEnabled ? '#9d4dff' : '#1a3a5c',
                  }} />
              </div>
              <span className="text-[9px] font-mono tracking-widest"
                style={{ color: reidEnabled ? '#9d4dff' : '#2e5f80' }}>
                POST-HOC RE-ID (OSNet)
              </span>
            </label>
          </div>

          {/* ReID sim threshold — shown only when enabled */}
          {reidEnabled && (
            <div>
              <div className="flex items-center justify-between mb-2">
                <p className="hud-label">SIMILARITY THRESH</p>
                <span className="text-[10px] font-mono" style={{ color: '#9d4dff' }}>
                  {reidSimThresh.toFixed(2)}
                </span>
              </div>
              <input type="range" min={0.50} max={0.95} step={0.05}
                value={reidSimThresh}
                onChange={e => setReidSimThresh(parseFloat(e.target.value))}
                style={{ '--pct': `${((reidSimThresh - 0.5) / 0.45) * 100}%`,
                         accentColor: '#9d4dff' }}
                className="w-full" />
              <p className="text-[8px] font-mono text-textDim mt-1">
                Higher = stricter merge (fewer false collapses)
              </p>
            </div>
          )}
        </div>
      </div>

      {/* run button */}
      <button className="btn-primary w-full py-3 flex items-center justify-center gap-2"
        onClick={run} disabled={!file || isProcessing}
        style={{ opacity: !file ? 0.4 : 1 }}>
        {isProcessing ? (
          <>
            <span className="w-2 h-2 rounded-full bg-accent animate-blink" />
            PROCESSING VIDEO...
          </>
        ) : (
          <>
            <Play size={12} />
            EXECUTE TRACKING
          </>
        )}
      </button>

      {/* processing progress */}
      <AnimatePresence>
        {isProcessing && (
          <motion.div className="card-accent space-y-3"
            initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
            <div className="flex items-center justify-between">
              <p className="text-[10px] font-mono tracking-widest glow-cyan flex items-center gap-2">
                <span className="w-1.5 h-1.5 rounded-full bg-accent animate-blink" />
                TRACKING IN PROGRESS
              </p>
              <span className="text-[10px] font-mono glow-cyan">{progress.toFixed(0)}%</span>
            </div>
            <div className="score-bar-track">
              <motion.div className="score-bar-fill"
                style={{ background: 'linear-gradient(90deg, #00c8ff88, #00c8ff)', boxShadow: '0 0 8px #00c8ff' }}
                animate={{ width: `${progress}%` }}
                transition={{ duration: 0.3 }}
              />
            </div>
            <p className="text-[9px] font-mono text-textSec">
              This may take a while depending on video length and GPU availability...
            </p>
          </motion.div>
        )}
      </AnimatePresence>

      {/* error */}
      <AnimatePresence>
        {error && (
          <motion.div className="card-danger p-4"
            initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
            <p className="text-[10px] font-mono text-danger mb-2 tracking-widest">PIPELINE ERROR</p>
            <pre className="text-[9px] font-mono text-danger/80 whitespace-pre-wrap break-all
                            max-h-48 overflow-y-auto leading-relaxed">{error}</pre>
          </motion.div>
        )}
      </AnimatePresence>

      {/* results */}
      <AnimatePresence>
        {result && (
          <motion.div className="space-y-5"
            initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}>

            {/* stats row */}
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
              <StatCard icon={Activity}  label="VIEW"           value={result.view?.toUpperCase()}   color={vColor} />
              <StatCard icon={Film}       label="FRAMES"         value={result.total_frames}           color="#00c8ff" />
              <StatCard icon={Hash}       label="UNIQUE TRACKS"  value={result.unique_tracks}          color="#9d4dff" />
              <StatCard icon={BarChart2}  label="TOTAL DETECTIONS" value={result.total_detections}    color="#ffb300" />
              {result.reid_merges > 0 && (
                <StatCard icon={Hash} label="RE-ID MERGES" value={result.reid_merges} color="#9d4dff" />
              )}
            </div>

            {/* model info */}
            <div className="card flex items-center gap-4 py-3">
              <div className="flex items-center gap-2">
                <span className="hud-label">MODEL</span>
                <span className="text-[10px] font-mono" style={{ color: vColor }}>{result.model_path}</span>
              </div>
              <div className="w-px h-4 bg-border" />
              <div className="flex items-center gap-2">
                <span className="hud-label">TRACKER</span>
                <span className="text-[10px] font-mono text-textPri">{tracker.toUpperCase()}</span>
              </div>
              <div className="w-px h-4 bg-border" />
              <div className="flex items-center gap-2">
                <span className="hud-label">FPS</span>
                <span className="text-[10px] font-mono text-textPri">{result.fps?.toFixed(1)}</span>
              </div>
            </div>

            {/* track counts per class */}
            {result.track_counts && Object.keys(result.track_counts).length > 0 && (
              <div className="card">
                <p className="section-title">CLASS DETECTION COUNTS</p>
                <div className="space-y-2">
                  {Object.entries(result.track_counts)
                    .sort((a, b) => b[1] - a[1])
                    .map(([cls, count]) => {
                      const max = Math.max(...Object.values(result.track_counts))
                      const pct = (count / max) * 100
                      return (
                        <div key={cls}>
                          <div className="flex justify-between mb-1">
                            <span className="hud-label">{cls}</span>
                            <span className="text-[10px] font-mono" style={{ color: vColor }}>{count}</span>
                          </div>
                          <div className="score-bar-track">
                            <motion.div className="score-bar-fill"
                              style={{ background: `linear-gradient(90deg, ${vColor}66, ${vColor})`,
                                       boxShadow: `0 0 4px ${vColor}` }}
                              initial={{ width: 0 }}
                              animate={{ width: `${pct}%` }}
                              transition={{ duration: 0.6, ease: [0.16, 1, 0.3, 1] }}
                            />
                          </div>
                        </div>
                      )
                    })}
                </div>
              </div>
            )}

            {/* threat panel */}
            <ThreatPanel threat={result.threat_analysis} />

            {/* video player */}
            <div className="card">
              <div className="flex items-center justify-between mb-4">
                <p className="section-title mb-0">ANNOTATED OUTPUT</p>
                <a href={`/api${result.video_url}`} download
                  className="btn-primary flex items-center gap-1.5 text-[9px]">
                  ↓ DOWNLOAD MP4
                </a>
              </div>
              <video ref={videoRef} controls className="w-full"
                style={{ border: `1px solid ${vColor}33`, background: '#020810', maxHeight: 480 }}>
                <source src={`/api${result.video_url}`} type="video/mp4" />
                Your browser does not support video playback.
              </video>
            </div>

          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
