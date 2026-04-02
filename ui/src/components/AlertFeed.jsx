import { useState, useEffect, useCallback, useRef } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Bell, BellOff, Trash2, Loader } from 'lucide-react'

const SEV_COLOR = {
  CRITICAL: '#ff2a2a',
  HIGH:     '#ff8400',
  MEDIUM:   '#ffcc00',
  LOW:      '#00ff84',
}

const TYPE_ICON = { loiter: '⏱', breach: '🚨' }

function fmtTime(ts) {
  const d = new Date(ts * 1000)
  return d.toLocaleTimeString('en-IN', { hour: '2-digit', minute: '2-digit', second: '2-digit', hour12: false })
}

export default function AlertFeed({ pollInterval = 3000 }) {
  const [alerts, setAlerts]     = useState([])
  const [loading, setLoading]   = useState(false)
  const [clearing, setClearing] = useState(false)
  const [newHigh, setNewHigh]   = useState(false)
  const prevCount               = useRef(0)

  const load = useCallback(async () => {
    setLoading(true)
    try {
      const r = await fetch('/api/alerts?limit=30')
      const d = await r.json()
      const incoming = d.alerts ?? []
      // Flash red border if new HIGH/CRITICAL arrived
      const newCritical = incoming.filter(a =>
        ['HIGH', 'CRITICAL'].includes(a.severity)
      ).length
      const oldCritical = alerts.filter(a =>
        ['HIGH', 'CRITICAL'].includes(a.severity)
      ).length
      if (newCritical > oldCritical) {
        setNewHigh(true)
        setTimeout(() => setNewHigh(false), 1500)
      }
      prevCount.current = incoming.length
      setAlerts(incoming.reverse()) // newest first
    } catch {}
    finally { setLoading(false) }
  }, [alerts])

  useEffect(() => {
    load()
    const id = setInterval(load, pollInterval)
    return () => clearInterval(id)
  }, [pollInterval]) // eslint-disable-line

  const handleClear = async () => {
    setClearing(true)
    try {
      await fetch('/api/alerts', { method: 'DELETE' })
      setAlerts([])
    } finally { setClearing(false) }
  }

  return (
    <motion.div className="card"
      style={newHigh ? { borderColor: '#ff2a2a', boxShadow: '0 0 20px rgba(255,42,42,0.3)' } : {}}
      animate={newHigh ? { borderColor: ['#1a3a5c', '#ff2a2a', '#1a3a5c'] } : {}}
      transition={{ duration: 0.4, repeat: 2 }}
      initial={{ opacity: 0, y: 10 }}
    >
      {/* Header */}
      <div className="flex items-center justify-between mb-4">
        <div className="flex items-center gap-3">
          <Bell size={14} style={{ color: alerts.length ? '#ff8400' : '#2e5f80' }}
                className={newHigh ? 'animate-bounce' : ''} />
          <p className="section-title mb-0">ALERT FEED</p>
          {alerts.length > 0 && (
            <span className="text-[9px] font-mono px-1.5 py-0.5 rounded border"
                  style={{ color: '#ff8400', borderColor: '#ff840044', background: '#ff840011' }}>
              {alerts.length}
            </span>
          )}
        </div>
        <div className="flex items-center gap-2">
          {loading && <Loader size={10} className="animate-spin" style={{ color: '#2e5f80' }} />}
          {alerts.length > 0 && (
            <button onClick={handleClear} disabled={clearing}
                    className="btn-ghost py-1 px-2 flex items-center gap-1.5 text-[9px]">
              <Trash2 size={9} /> CLEAR
            </button>
          )}
        </div>
      </div>

      {/* Feed */}
      {alerts.length === 0 ? (
        <div className="text-center py-6">
          <BellOff size={24} style={{ color: '#0c1e35', margin: '0 auto 8px' }} />
          <p className="text-[10px] font-mono text-textDim">NO ACTIVE ALERTS</p>
          <p className="text-[9px] font-mono text-textDim opacity-50 mt-1">POLLING EVERY {pollInterval / 1000}s</p>
        </div>
      ) : (
        <div className="space-y-1 max-h-72 overflow-auto pr-1 custom-scrollbar">
          <AnimatePresence initial={false}>
            {alerts.map((a, i) => {
              const c = SEV_COLOR[a.severity] ?? '#2e5f80'
              return (
                <motion.div key={`${a.zone_id}-${a.track_id}-${a.timestamp}-${i}`}
                  initial={{ opacity: 0, x: -10 }} animate={{ opacity: 1, x: 0 }}
                  exit={{ opacity: 0, x: 10 }} transition={{ delay: i * 0.02 }}
                  className="flex items-start gap-3 p-2 border-b border-[#0c1e35] text-[10px] font-mono"
                  style={{ borderLeftWidth: 2, borderLeftColor: c, paddingLeft: 8 }}
                >
                  <span style={{ fontSize: 12 }}>{TYPE_ICON[a.zone_type] ?? '⚡'}</span>
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center gap-2 flex-wrap">
                      <span style={{ color: c }} className="font-bold tracking-widest">
                        [{a.severity}]
                      </span>
                      <span style={{ color: '#c8e8ff' }}>{a.zone_name}</span>
                      <span className="label-pill"
                            style={{ color: c, borderColor: `${c}44`, background: `${c}11` }}>
                        {a.zone_type.toUpperCase()}
                      </span>
                    </div>
                    <div className="flex items-center gap-3 mt-0.5 flex-wrap text-textDim">
                      <span>TID={a.track_id}</span>
                      <span>{a.label}</span>
                      {a.dwell_seconds != null && <span>DWELL {a.dwell_seconds}s</span>}
                      {a.lat != null && (
                        <span style={{ color: '#00c8ff' }}>
                          {a.lat.toFixed(4)}°, {a.lon.toFixed(4)}°
                        </span>
                      )}
                    </div>
                  </div>
                  <span className="text-textDim flex-shrink-0">{fmtTime(a.timestamp)}</span>
                </motion.div>
              )
            })}
          </AnimatePresence>
        </div>
      )}
    </motion.div>
  )
}
