import { useState, useEffect, useCallback } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { MapPin, Trash2, Plus, RefreshCw } from 'lucide-react'

const SEV_COLOR = {
  CRITICAL: '#ff2a2a',
  HIGH:     '#ff8400',
  MEDIUM:   '#ffcc00',
  LOW:      '#00ff84',
}

const EMPTY_FORM = {
  id: '', name: '', type: 'loiter', dwell_seconds: '10',
  severity: 'MEDIUM', polygon: '',
}

export default function ZoneManager() {
  const [zones, setZones]       = useState([])
  const [form, setForm]         = useState(EMPTY_FORM)
  const [showForm, setShowForm] = useState(false)
  const [loading, setLoading]   = useState(false)
  const [err, setErr]           = useState(null)

  const load = useCallback(async () => {
    setLoading(true)
    try {
      const r = await fetch('/api/zones')
      const d = await r.json()
      setZones(d.zones ?? [])
    } catch {
      setErr('Failed to load zones')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { load() }, [load])

  const set = key => e => setForm(f => ({ ...f, [key]: e.target.value }))

  const parsePolygon = str => {
    // Accept "x1,y1;x2,y2;x3,y3" or "x1,y1 x2,y2 x3,y3"
    return str.trim().split(/[;\s]+/).map(pair => {
      const [x, y] = pair.split(',').map(Number)
      return [x, y]
    }).filter(p => !isNaN(p[0]) && !isNaN(p[1]))
  }

  const handleCreate = async () => {
    setErr(null)
    const polygon = parsePolygon(form.polygon)
    if (polygon.length < 3) { setErr('Need ≥3 points: "x,y;x,y;x,y"'); return }
    if (!form.id.trim()) { setErr('Zone ID is required'); return }

    try {
      const res = await fetch('/api/zones', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          id:            form.id.trim(),
          name:          form.name.trim() || form.id.trim(),
          type:          form.type,
          dwell_seconds: parseFloat(form.dwell_seconds) || 10,
          severity:      form.severity,
          polygon,
        }),
      })
      if (!res.ok) { const d = await res.json(); throw new Error(d.detail) }
      setForm(EMPTY_FORM)
      setShowForm(false)
      load()
    } catch (e) { setErr(e.message) }
  }

  const handleDelete = async id => {
    try {
      await fetch(`/api/zones/${id}`, { method: 'DELETE' })
      load()
    } catch { setErr('Delete failed') }
  }

  return (
    <motion.div className="card" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}>
      <div className="flex items-center justify-between mb-4">
        <div className="flex items-center gap-3">
          <MapPin size={14} style={{ color: '#ffcc00' }} />
          <p className="section-title mb-0">SURVEILLANCE ZONES</p>
        </div>
        <div className="flex items-center gap-2">
          <button onClick={load} className="btn-ghost py-1 px-2" title="Refresh">
            <RefreshCw size={10} className={loading ? 'animate-spin' : ''} />
          </button>
          <button onClick={() => { setShowForm(s => !s); setErr(null) }}
                  className="btn-primary py-1 px-3 flex items-center gap-1.5">
            <Plus size={10} /> ADD ZONE
          </button>
        </div>
      </div>

      {/* Add zone form */}
      <AnimatePresence>
        {showForm && (
          <motion.div
            initial={{ height: 0, opacity: 0 }} animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }} transition={{ duration: 0.25 }}
            className="overflow-hidden mb-4"
          >
            <div className="border border-[#0c1e35] p-3 space-y-2"
                 style={{ background: 'rgba(0,0,0,0.3)' }}>
              <p className="section-title mb-2">NEW ZONE</p>

              <div className="grid grid-cols-2 gap-2">
                {/* ID */}
                <div className="flex flex-col gap-0.5">
                  <span className="hud-label">ZONE ID</span>
                  <input value={form.id} onChange={set('id')} placeholder="gate_north"
                         className="hud-input" />
                </div>
                {/* Name */}
                <div className="flex flex-col gap-0.5">
                  <span className="hud-label">NAME</span>
                  <input value={form.name} onChange={set('name')} placeholder="North Gate"
                         className="hud-input" />
                </div>
                {/* Type */}
                <div className="flex flex-col gap-0.5">
                  <span className="hud-label">TYPE</span>
                  <select value={form.type} onChange={set('type')}
                          className="hud-input" style={{ cursor: 'pointer' }}>
                    <option value="loiter">LOITER</option>
                    <option value="breach">BREACH</option>
                  </select>
                </div>
                {/* Dwell */}
                <div className="flex flex-col gap-0.5">
                  <span className="hud-label">DWELL (s)</span>
                  <input type="number" value={form.dwell_seconds} onChange={set('dwell_seconds')}
                         min="1" className="hud-input"
                         disabled={form.type === 'breach'} />
                </div>
                {/* Severity */}
                <div className="flex flex-col gap-0.5">
                  <span className="hud-label">SEVERITY</span>
                  <select value={form.severity} onChange={set('severity')}
                          className="hud-input" style={{ cursor: 'pointer' }}>
                    <option>CRITICAL</option>
                    <option>HIGH</option>
                    <option>MEDIUM</option>
                    <option>LOW</option>
                  </select>
                </div>
              </div>

              {/* Polygon */}
              <div className="flex flex-col gap-0.5">
                <span className="hud-label">POLYGON COORDS (x,y separated by ;)</span>
                <input value={form.polygon} onChange={set('polygon')}
                       placeholder="100,50;400,50;400,300;100,300"
                       className="hud-input" />
              </div>

              {err && <p className="text-[9px] font-mono text-danger">⚠ {err}</p>}

              <div className="flex gap-2 pt-1">
                <button onClick={handleCreate} className="btn-primary py-1.5 px-4">DEPLOY ZONE</button>
                <button onClick={() => { setShowForm(false); setErr(null) }} className="btn-ghost py-1.5 px-3">CANCEL</button>
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Zone list */}
      {zones.length === 0 ? (
        <div className="text-center py-6">
          <MapPin size={24} style={{ color: '#0c1e35', margin: '0 auto 8px' }} />
          <p className="text-[10px] font-mono text-textDim">NO ZONES CONFIGURED</p>
        </div>
      ) : (
        <div className="overflow-auto max-h-64">
          <table className="hud-table">
            <thead>
              <tr>
                <th>ID</th><th>NAME</th><th>TYPE</th><th>SEVER</th><th>PTS</th><th></th>
              </tr>
            </thead>
            <tbody>
              {zones.map((z, i) => {
                const c = SEV_COLOR[z.severity] ?? '#2e5f80'
                return (
                  <motion.tr key={z.id}
                    initial={{ opacity: 0, x: -6 }} animate={{ opacity: 1, x: 0 }}
                    transition={{ delay: i * 0.04 }}>
                    <td className="font-bold" style={{ color: '#00c8ff' }}>{z.id}</td>
                    <td style={{ color: '#c8e8ff' }}>{z.name}</td>
                    <td>
                      <span className="label-pill"
                            style={{ color: z.type === 'breach' ? '#ff4444' : '#ffcc00',
                                     borderColor: z.type === 'breach' ? '#ff444444' : '#ffcc0044',
                                     background:  z.type === 'breach' ? '#ff444411' : '#ffcc0011' }}>
                        {z.type.toUpperCase()}
                      </span>
                    </td>
                    <td>
                      <span className="label-pill"
                            style={{ color: c, borderColor: `${c}44`, background: `${c}11` }}>
                        {z.severity}
                      </span>
                    </td>
                    <td className="text-textDim">{z.polygon?.length ?? 0}</td>
                    <td>
                      <button onClick={() => handleDelete(z.id)}
                              className="p-1 transition-colors duration-150 hover:text-danger"
                              style={{ color: '#2e5f80' }} title="Delete zone">
                        <Trash2 size={10} />
                      </button>
                    </td>
                  </motion.tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
    </motion.div>
  )
}
