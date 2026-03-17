import { useState, useRef, useEffect, useCallback } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Radio, Square, Upload, Zap, Activity } from 'lucide-react'

const ACCENT   = '#00c8ff'
const GREEN    = '#00ff84'
const AMBER    = '#ffb300'
const DANGER   = '#ff2244'

export default function StreamView({ modelOverride, onModelChange }) {
  const [file,        setFile]        = useState(null)
  const [confAerial,  setConfAerial]  = useState(0.25)
  const [confGround,  setConfGround]  = useState(0.25)
  const [tracker,     setTracker]     = useState('bytetrack')
  const [maxFrames,   setMaxFrames]   = useState(0)
  const [reidEnabled,    setReidEnabled]    = useState(false)
  const [reidSimThresh,  setReidSimThresh]  = useState(0.70)
  const [phase,       setPhase]       = useState('idle')   // idle | uploading | streaming | done | error
  const [error,       setError]       = useState(null)
  const [frameIdx,    setFrameIdx]    = useState(0)
  const [total,       setTotal]       = useState(0)
  const [streamFps,   setStreamFps]   = useState(0)
  const [counts,      setCounts]      = useState({})
  const [doneStats,   setDoneStats]   = useState(null)

  const canvasRef  = useRef(null)
  const wsRef      = useRef(null)
  const imgRef     = useRef(new Image())
  const droppedRef = useRef(false)

  // render base64 frame onto canvas
  const drawFrame = useCallback((b64) => {
    const canvas = canvasRef.current
    if (!canvas) return
    imgRef.current.onload = () => {
      const ctx = canvas.getContext('2d')
      canvas.width  = imgRef.current.naturalWidth
      canvas.height = imgRef.current.naturalHeight
      ctx.drawImage(imgRef.current, 0, 0)
    }
    imgRef.current.src = `data:image/jpeg;base64,${b64}`
  }, [])

  const stop = useCallback(() => {
    droppedRef.current = true
    if (wsRef.current) {
      wsRef.current.close()
      wsRef.current = null
    }
    setPhase(p => p === 'streaming' ? 'idle' : p)
  }, [])

  const start = useCallback(async () => {
    if (!file) return
    setError(null); setDoneStats(null)
    setCounts({}); setFrameIdx(0); setTotal(0)
    droppedRef.current = false

    // 1 — upload video
    setPhase('uploading')
    try {
      const fd = new FormData()
      fd.append('file', file)
      const res  = await fetch('/api/stream/upload', { method: 'POST', body: fd })
      const text = await res.text()
      if (!res.ok) {
        let msg = text
        try { msg = JSON.parse(text).detail ?? text } catch {}
        throw new Error(msg)
      }
      const { stream_id } = JSON.parse(text)

      // 2 — open WebSocket
      setPhase('streaming')
      const wsUrl = `ws://localhost:8000/ws/stream/${stream_id}`
      const ws    = new WebSocket(wsUrl)
      wsRef.current = ws

      ws.onopen = () => {
        ws.send(JSON.stringify({
          model_override:  modelOverride,
          conf_aerial:     confAerial,
          conf_ground:     confGround,
          conf_coco:       confGround,
          tracker,
          max_frames:      maxFrames,
          reid_enabled:    reidEnabled,
          reid_sim_thresh: reidSimThresh,
        }))
      }

      ws.onmessage = (ev) => {
        if (droppedRef.current) return
        const msg = JSON.parse(ev.data)

        if (msg.type === 'frame') {
          setFrameIdx(msg.idx + 1)
          setTotal(msg.total)
          setStreamFps(msg.fps)
          setCounts(msg.counts ?? {})
          drawFrame(msg.image)
        } else if (msg.type === 'done') {
          setDoneStats(msg.stats)
          setPhase('done')
          wsRef.current = null
        } else if (msg.type === 'error') {
          setError(msg.detail)
          setPhase('error')
          wsRef.current = null
        }
      }

      ws.onerror = () => {
        if (!droppedRef.current) {
          setError('WebSocket connection error')
          setPhase('error')
        }
      }

      ws.onclose = () => {
        if (!droppedRef.current && phase === 'streaming') {
          setPhase('idle')
        }
      }
    } catch (e) {
      setError(e.message)
      setPhase('error')
    }
  }, [file, modelOverride, confAerial, confGround, tracker, maxFrames, drawFrame])

  // clean up on unmount
  useEffect(() => () => stop(), [stop])

  const progress = total > 0 ? Math.round((frameIdx / total) * 100) : 0
  const isActive = phase === 'streaming'

  return (
    <div className="flex gap-4 h-full">
      {/* ── LEFT PANEL ── */}
      <div className="w-72 flex-shrink-0 space-y-3">

        {/* file drop */}
        <div
          className="border rounded p-4 text-center cursor-pointer transition-colors"
          style={{
            borderColor: file ? GREEN : 'var(--color-border)',
            background:  file ? 'rgba(0,255,132,0.04)' : 'var(--color-panel)',
          }}
          onClick={() => document.getElementById('stream-file-input').click()}
          onDragOver={e => e.preventDefault()}
          onDrop={e => {
            e.preventDefault()
            const f = e.dataTransfer.files[0]
            if (f) setFile(f)
          }}
        >
          <input
            id="stream-file-input" type="file"
            accept="video/*" className="hidden"
            onChange={e => e.target.files[0] && setFile(e.target.files[0])}
          />
          <Upload size={20} className="mx-auto mb-2" style={{ color: file ? GREEN : ACCENT }} />
          {file
            ? <p className="text-xs font-mono" style={{ color: GREEN }}>{file.name}</p>
            : <p className="text-xs text-textSec font-mono">DROP VIDEO / CLICK</p>
          }
        </div>

        {/* model */}
        <div className="space-y-1">
          <label className="text-[10px] font-mono tracking-widest text-textSec">MODEL</label>
          <select
            className="w-full bg-surface border border-border rounded px-2 py-1.5 text-xs font-mono"
            style={{ color: ACCENT }}
            value={modelOverride}
            onChange={e => onModelChange(e.target.value)}
            disabled={isActive}
          >
            <option value="auto">AUTO</option>
            <option value="aerial">AERIAL — DOTA OBB</option>
            <option value="orion">GROUND — ORION</option>
            <option value="coco">COCO — GENERAL</option>
          </select>
        </div>

        {/* tracker */}
        <div className="space-y-1">
          <label className="text-[10px] font-mono tracking-widest text-textSec">TRACKER</label>
          <select
            className="w-full bg-surface border border-border rounded px-2 py-1.5 text-xs font-mono"
            style={{ color: AMBER }}
            value={tracker}
            onChange={e => setTracker(e.target.value)}
            disabled={isActive}
          >
            <option value="bytetrack">ByteTrack</option>
            <option value="botsort">BotSort</option>
            <option value="botsort_reid">BoTSORT + ReID</option>
          </select>
        </div>

        {/* ReID toggle */}
        <div className="space-y-1">
          <label className="text-[10px] font-mono tracking-widest text-textSec">POST-HOC RE-ID</label>
          <label className="flex items-center gap-2 cursor-pointer select-none">
            <div
              onClick={() => !isActive && setReidEnabled(v => !v)}
              className="relative w-8 h-4 rounded-full transition-all"
              style={{
                background: reidEnabled ? 'rgba(157,77,255,0.5)' : '#0c1e35',
                border: `1px solid ${reidEnabled ? '#9d4dff' : '#1a3a5c'}`,
                opacity: isActive ? 0.5 : 1,
                cursor: isActive ? 'not-allowed' : 'pointer',
              }}>
              <div className="absolute top-0.5 w-3 h-3 rounded-full transition-all"
                style={{
                  left: reidEnabled ? '17px' : '2px',
                  background: reidEnabled ? '#9d4dff' : '#1a3a5c',
                }} />
            </div>
            <span className="text-[9px] font-mono" style={{ color: reidEnabled ? '#9d4dff' : '#2e5f80' }}>
              {reidEnabled ? 'ON — OSNet' : 'OFF'}
            </span>
          </label>
        </div>

        {/* ReID sim threshold */}
        {reidEnabled && (
          <div className="space-y-1">
            <label className="text-[10px] font-mono tracking-widest text-textSec">
              SIM THRESH — {reidSimThresh.toFixed(2)}
            </label>
            <input type="range" min="0.50" max="0.95" step="0.05"
              value={reidSimThresh}
              onChange={e => setReidSimThresh(parseFloat(e.target.value))}
              disabled={isActive}
              className="w-full"
              style={{ accentColor: '#9d4dff' }}
            />
          </div>
        )}

        {/* conf aerial */}
        <div className="space-y-1">
          <label className="text-[10px] font-mono tracking-widest text-textSec">
            CONF AERIAL — {confAerial.toFixed(2)}
          </label>
          <input type="range" min="0.05" max="0.95" step="0.05"
            value={confAerial} onChange={e => setConfAerial(parseFloat(e.target.value))}
            disabled={isActive} className="w-full accent-cyan-400" />
        </div>

        {/* conf ground */}
        <div className="space-y-1">
          <label className="text-[10px] font-mono tracking-widest text-textSec">
            CONF GROUND — {confGround.toFixed(2)}
          </label>
          <input type="range" min="0.05" max="0.95" step="0.05"
            value={confGround} onChange={e => setConfGround(parseFloat(e.target.value))}
            disabled={isActive} className="w-full accent-cyan-400" />
        </div>

        {/* max frames */}
        <div className="space-y-1">
          <label className="text-[10px] font-mono tracking-widest text-textSec">
            MAX FRAMES — {maxFrames === 0 ? 'ALL' : maxFrames}
          </label>
          <input type="range" min="0" max="1000" step="50"
            value={maxFrames} onChange={e => setMaxFrames(parseInt(e.target.value))}
            disabled={isActive} className="w-full accent-cyan-400" />
        </div>

        {/* start / stop */}
        {!isActive ? (
          <button
            onClick={start}
            disabled={!file || phase === 'uploading'}
            className="w-full flex items-center justify-center gap-2 py-2.5 rounded font-mono text-xs tracking-widest transition-all disabled:opacity-40"
            style={{ background: 'rgba(0,200,255,0.12)', border: `1px solid ${ACCENT}`, color: ACCENT }}
          >
            <Radio size={14} />
            {phase === 'uploading' ? 'UPLOADING…' : 'START STREAM'}
          </button>
        ) : (
          <button
            onClick={stop}
            className="w-full flex items-center justify-center gap-2 py-2.5 rounded font-mono text-xs tracking-widest"
            style={{ background: 'rgba(255,34,68,0.12)', border: `1px solid ${DANGER}`, color: DANGER }}
          >
            <Square size={14} />
            STOP
          </button>
        )}

        {/* live counts */}
        {Object.keys(counts).length > 0 && (
          <div className="border border-border rounded p-3 space-y-1">
            <p className="text-[9px] font-mono tracking-[0.3em] text-textSec mb-2">LIVE DETECTIONS</p>
            {Object.entries(counts).map(([label, n]) => (
              <div key={label} className="flex justify-between items-center">
                <span className="text-[10px] font-mono" style={{ color: ACCENT }}>{label}</span>
                <span className="text-[10px] font-mono font-bold" style={{ color: GREEN }}>{n}</span>
              </div>
            ))}
          </div>
        )}

        {/* done stats */}
        {doneStats && (
          <div className="border rounded p-3 space-y-1" style={{ borderColor: GREEN }}>
            <p className="text-[9px] font-mono tracking-widest mb-1" style={{ color: GREEN }}>SESSION COMPLETE</p>
            {[
              ['FRAMES',    doneStats.total_frames],
              ['TRACKS',    doneStats.unique_tracks],
              ['TOTAL DET', doneStats.total_detections],
              ['MODEL',     doneStats.model_path],
              ['VIEW',      (doneStats.view || '').toUpperCase()],
              ...(doneStats.reid_merges > 0 ? [['RE-ID MERGES', doneStats.reid_merges]] : []),
            ].map(([k, v]) => (
              <div key={k} className="flex justify-between">
                <span className="text-[9px] font-mono text-textSec">{k}</span>
                <span className="text-[10px] font-mono" style={{ color: ACCENT }}>{v}</span>
              </div>
            ))}
          </div>
        )}

        {/* error */}
        {error && (
          <div className="border border-danger rounded p-3 bg-danger/5">
            <pre className="text-[9px] font-mono text-danger whitespace-pre-wrap max-h-28 overflow-auto">{error}</pre>
          </div>
        )}
      </div>

      {/* ── RIGHT — CANVAS ── */}
      <div className="flex-1 flex flex-col gap-3 min-w-0">

        {/* status bar */}
        <div className="flex items-center gap-4 px-3 py-1.5 border border-border rounded bg-panel text-[10px] font-mono">
          <div className="flex items-center gap-1.5">
            <div className="w-1.5 h-1.5 rounded-full" style={{
              background: isActive ? GREEN : phase === 'done' ? ACCENT : '#444',
              boxShadow:  isActive ? `0 0 6px ${GREEN}` : 'none',
            }} />
            <span style={{ color: isActive ? GREEN : '#666' }}>
              {phase === 'idle'      ? 'STANDBY'
               : phase === 'uploading' ? 'UPLOADING'
               : phase === 'streaming' ? 'LIVE'
               : phase === 'done'      ? 'COMPLETE'
               : 'ERROR'}
            </span>
          </div>
          {isActive && (
            <>
              <span style={{ color: ACCENT }}>FRAME {frameIdx}/{total}</span>
              <span style={{ color: AMBER }}>{progress}%</span>
              <span style={{ color: GREEN }}>{streamFps} fps</span>
            </>
          )}
          {isActive && (
            <div className="flex-1 h-1 rounded-full bg-surface overflow-hidden">
              <div className="h-full rounded-full transition-all duration-300"
                style={{ width: `${progress}%`, background: `linear-gradient(90deg, ${ACCENT}, ${GREEN})` }} />
            </div>
          )}
        </div>

        {/* canvas */}
        <div className="flex-1 relative border border-border rounded overflow-hidden bg-surface flex items-center justify-center">
          {phase === 'idle' && !file && (
            <div className="text-center space-y-2">
              <Activity size={40} style={{ color: '#333', margin: '0 auto' }} />
              <p className="text-xs font-mono text-textSec">AWAITING VIDEO INPUT</p>
            </div>
          )}
          {phase === 'idle' && file && (
            <div className="text-center space-y-2">
              <Radio size={40} style={{ color: ACCENT, margin: '0 auto', opacity: 0.5 }} />
              <p className="text-xs font-mono" style={{ color: ACCENT }}>READY — PRESS START STREAM</p>
            </div>
          )}
          {phase === 'uploading' && (
            <div className="text-center space-y-3">
              <div className="w-8 h-8 border-2 border-t-transparent rounded-full animate-spin mx-auto"
                style={{ borderColor: `${ACCENT} transparent ${ACCENT} ${ACCENT}` }} />
              <p className="text-xs font-mono" style={{ color: ACCENT }}>UPLOADING VIDEO…</p>
            </div>
          )}
          <canvas
            ref={canvasRef}
            className="max-w-full max-h-full object-contain"
            style={{ display: phase === 'streaming' || phase === 'done' ? 'block' : 'none' }}
          />
        </div>
      </div>
    </div>
  )
}
