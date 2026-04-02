import { useState, useEffect } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Satellite, ChevronDown, ChevronUp, CheckCircle, XCircle } from 'lucide-react'

const FIELD = ({ label, value, onChange, type = 'number', step = 'any', placeholder = '' }) => (
  <div className="flex flex-col gap-0.5">
    <span className="hud-label">{label}</span>
    <input
      type={type}
      step={step}
      value={value}
      placeholder={placeholder}
      onChange={e => onChange(e.target.value)}
      className="hud-input"
    />
  </div>
)

const DEFAULT = {
  lat: '', lon: '', alt_m: '300', hfov_deg: '60',
  pitch_deg: '-90', yaw_deg: '0', roll_deg: '0',
}

export default function TelemetryPanel() {
  const [form, setForm]         = useState(DEFAULT)
  const [active, setActive]     = useState(null)   // confirmed telemetry dict
  const [collapsed, setCollapsed] = useState(false)
  const [status, setStatus]     = useState('idle') // idle | saving | error
  const [err, setErr]           = useState(null)

  // Load current telemetry on mount
  useEffect(() => {
    fetch('/api/telemetry')
      .then(r => r.json())
      .then(d => {
        if (d.telemetry) {
          setActive(d.telemetry)
          setForm({
            lat:       String(d.telemetry.lat       ?? ''),
            lon:       String(d.telemetry.lon       ?? ''),
            alt_m:     String(d.telemetry.alt_m     ?? '300'),
            hfov_deg:  String(d.telemetry.hfov_deg  ?? '60'),
            pitch_deg: String(d.telemetry.pitch_deg ?? '-90'),
            yaw_deg:   String(d.telemetry.yaw_deg   ?? '0'),
            roll_deg:  String(d.telemetry.roll_deg  ?? '0'),
          })
          setCollapsed(true)
        }
      })
      .catch(() => {})
  }, [])

  const set = key => val => setForm(f => ({ ...f, [key]: val }))

  const handleSubmit = async () => {
    setStatus('saving'); setErr(null)
    try {
      const body = {
        lat:       parseFloat(form.lat),
        lon:       parseFloat(form.lon),
        alt_m:     parseFloat(form.alt_m),
        hfov_deg:  parseFloat(form.hfov_deg),
        pitch_deg: parseFloat(form.pitch_deg),
        yaw_deg:   parseFloat(form.yaw_deg),
        roll_deg:  parseFloat(form.roll_deg),
      }
      const res = await fetch('/api/telemetry', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      })
      if (!res.ok) throw new Error((await res.json()).detail)
      const data = await res.json()
      setActive(data.telemetry)
      setStatus('idle')
      setCollapsed(true)
    } catch (e) {
      setErr(e.message)
      setStatus('error')
    }
  }

  const clear = async () => {
    await fetch('/api/telemetry', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ lat: 0, lon: 0, alt_m: 0, hfov_deg: 60 }),
    })
    setActive(null)
    setCollapsed(false)
    setForm(DEFAULT)
  }

  return (
    <motion.div className="card" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}>
      {/* Header row */}
      <div className="flex items-center justify-between mb-4">
        <div className="flex items-center gap-3">
          <Satellite size={14} style={{ color: active ? '#00ff84' : '#2e5f80' }} />
          <p className="section-title mb-0">PLATFORM TELEMETRY</p>
        </div>
        <div className="flex items-center gap-3">
          {/* Status pill */}
          {active ? (
            <span className="flex items-center gap-1 text-[9px] font-mono tracking-widest px-2 py-0.5 border rounded"
                  style={{ color: '#00ff84', borderColor: '#00ff8444', background: '#00ff8411' }}>
              <CheckCircle size={8} /> ACTIVE
            </span>
          ) : (
            <span className="flex items-center gap-1 text-[9px] font-mono tracking-widest px-2 py-0.5 border rounded"
                  style={{ color: '#ff4444', borderColor: '#ff444444', background: '#ff444411' }}>
              <XCircle size={8} /> NO FIX
            </span>
          )}
          <button onClick={() => setCollapsed(c => !c)} className="btn-ghost py-1 px-2">
            {collapsed ? <ChevronDown size={10} /> : <ChevronUp size={10} />}
          </button>
        </div>
      </div>

      {/* Compact summary when collapsed + active */}
      {collapsed && active && (
        <div className="grid grid-cols-2 gap-x-6 gap-y-1 text-[10px] font-mono">
          {[
            ['LAT',   active.lat?.toFixed(5)],
            ['LON',   active.lon?.toFixed(5)],
            ['ALT',   `${active.alt_m} m`],
            ['PITCH', `${active.pitch_deg}°`],
            ['YAW',   `${active.yaw_deg}°`],
            ['H-FOV', `${active.hfov_deg}°`],
          ].map(([k, v]) => (
            <div key={k} className="flex justify-between border-b border-[#0c1e35] py-0.5">
              <span className="text-textDim">{k}</span>
              <span style={{ color: '#00c8ff' }}>{v}</span>
            </div>
          ))}
          <button onClick={() => setCollapsed(false)}
                  className="col-span-2 mt-2 btn-ghost text-[9px] py-1">EDIT</button>
        </div>
      )}

      {/* Full form */}
      <AnimatePresence>
        {!collapsed && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.25 }}
            className="overflow-hidden"
          >
            <div className="grid grid-cols-2 gap-3 mb-4">
              <FIELD label="LATITUDE °"     value={form.lat}       onChange={set('lat')}       placeholder="28.6139" />
              <FIELD label="LONGITUDE °"    value={form.lon}       onChange={set('lon')}       placeholder="77.2090" />
              <FIELD label="ALTITUDE (m)"   value={form.alt_m}     onChange={set('alt_m')}     />
              <FIELD label="H-FOV °"        value={form.hfov_deg}  onChange={set('hfov_deg')}  />
              <FIELD label="PITCH °"        value={form.pitch_deg} onChange={set('pitch_deg')} />
              <FIELD label="YAW °"          value={form.yaw_deg}   onChange={set('yaw_deg')}   />
              <FIELD label="ROLL °"         value={form.roll_deg}  onChange={set('roll_deg')}  />
            </div>

            {err && (
              <p className="text-[9px] font-mono text-danger mb-3">⚠ {err}</p>
            )}

            <div className="flex gap-2">
              <button className="btn-primary flex-1 py-2" onClick={handleSubmit}
                      disabled={status === 'saving'}>
                {status === 'saving' ? 'TRANSMITTING...' : 'SET TELEMETRY'}
              </button>
              {active && (
                <button className="btn-ghost py-2 px-3" onClick={clear}>CLEAR</button>
              )}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </motion.div>
  )
}
