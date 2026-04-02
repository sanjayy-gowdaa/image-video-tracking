import { useState, useEffect } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Crosshair, Activity, Layers, Cpu, Radio, Film, MapPin } from 'lucide-react'

const TABS = [
  { id: 'single', label: 'SINGLE TARGET', icon: Crosshair },
  { id: 'batch',  label: 'BATCH OPS',    icon: Layers },
  { id: 'video',  label: 'VIDEO TRACK',  icon: Film },
  { id: 'stream', label: 'LIVE STREAM',  icon: Radio },
  { id: 'isr',    label: 'ISR INTEL',    icon: MapPin },
]

export default function Header({ activeTab, setActiveTab, systemStatus = 'ONLINE' }) {
  const [time, setTime] = useState(new Date())
  const [frame, setFrame] = useState(0)

  useEffect(() => {
    const t = setInterval(() => setTime(new Date()), 1000)
    const f = setInterval(() => setFrame(x => (x + 1) % 60), 16)
    return () => { clearInterval(t); clearInterval(f) }
  }, [])

  const date = time.toUTCString().slice(5, 16).toUpperCase()

  // IST = UTC + 5:30
  const ist = new Date(time.getTime() + 5.5 * 60 * 60 * 1000)
  const istStr = ist.toUTCString().slice(17, 25)

  return (
    <header className="relative border-b border-border bg-panel overflow-hidden">
      {/* scan line animation */}
      <div className="absolute inset-0 pointer-events-none overflow-hidden">
        <div
          className="absolute left-0 right-0 h-px"
          style={{
            background: 'linear-gradient(90deg, transparent 0%, rgba(0,200,255,0.6) 50%, transparent 100%)',
            top: `${(frame / 60) * 100}%`,
            filter: 'blur(1px)',
          }}
        />
      </div>

      {/* TOP BAR — classified */}
      <div className="flex items-center justify-between px-6 py-1.5 border-b border-border"
           style={{ background: 'rgba(255,34,68,0.06)' }}>
        <div className="flex items-center gap-3">
          <div className="w-1.5 h-1.5 rounded-full bg-danger animate-blink" />
          <span className="text-[9px] font-mono tracking-[0.3em] text-danger">CLASSIFIED — RESTRICTED ACCESS — AUTHORIZED PERSONNEL ONLY</span>
        </div>
        <span className="text-[9px] font-mono tracking-widest text-textSec">DOTA-INTEL v2.0</span>
      </div>

      {/* MAIN HEADER */}
      <div className="flex items-center gap-6 px-6 py-4">
        {/* Logo */}
        <div className="relative w-12 h-12 flex items-center justify-center flex-shrink-0">
          {/* spinning outer ring */}
          <div className="absolute inset-0 rounded-full border border-dashed animate-spin_slow"
               style={{ borderColor: 'rgba(0,200,255,0.2)' }} />
          {/* inner square */}
          <div className="absolute inset-2 rotate-45 border"
               style={{ borderColor: 'rgba(0,200,255,0.3)' }} />
          <Crosshair size={18} style={{ color: '#00c8ff', filter: 'drop-shadow(0 0 6px #00c8ff)' }} />
        </div>

        {/* Title */}
        <div>
          <h1 className="text-lg font-mono font-bold tracking-[0.15em] animate-flicker"
              style={{ color: '#00c8ff', textShadow: '0 0 20px rgba(0,200,255,0.6), 0 0 60px rgba(0,200,255,0.2)' }}>
            DOTA-INTEL
          </h1>
          <p className="text-[9px] font-mono tracking-[0.2em] text-textSec">
            OBJECT DETECTION + INTELLIGENCE PIPELINE
          </p>
        </div>

        {/* Spacer */}
        <div className="flex-1" />

        {/* Status widgets */}
        <div className="hidden md:flex items-center gap-6">
          {/* Radar icon */}
          <div className="flex flex-col items-center gap-1">
            <Radio size={12} style={{ color: '#00ff84', filter: 'drop-shadow(0 0 4px #00ff84)' }}
                   className="animate-pulse" />
            <span className="hud-label">UPLINK</span>
          </div>

          {/* System status */}
          <div className="flex flex-col items-center gap-1">
            <div className="flex items-center gap-1.5">
              <div className="w-1.5 h-1.5 rounded-full bg-green animate-glowpulse"
                   style={{ color: '#00ff84' }} />
              <span className="text-[10px] font-mono font-bold glow-green">{systemStatus}</span>
            </div>
            <span className="hud-label">SYSTEM</span>
          </div>

          {/* Clock */}
          <div className="text-right">
            <div className="text-base font-mono font-bold tabular-nums"
                 style={{ color: '#ffb300', textShadow: '0 0 10px rgba(255,179,0,0.5)' }}>
              {istStr}
            </div>
            <div className="hud-label">{date} IST +5:30</div>
          </div>
        </div>
      </div>

      {/* NAV TABS */}
      <div className="relative flex px-6">
        {TABS.map(tab => {
          const Icon = tab.icon
          const active = activeTab === tab.id
          return (
            <button key={tab.id} onClick={() => setActiveTab(tab.id)}
              className="relative flex items-center gap-2 px-5 py-3 font-mono text-[10px] tracking-widest transition-colors duration-150"
              style={{ color: active ? '#00c8ff' : '#2e5f80' }}>
              <Icon size={11} />
              {tab.label}
              {active && (
                <motion.div
                  layoutId="tab-underline"
                  className="absolute bottom-0 left-0 right-0 h-0.5"
                  style={{ background: 'linear-gradient(90deg, transparent, #00c8ff, transparent)', boxShadow: '0 0 8px #00c8ff' }}
                />
              )}
            </button>
          )
        })}
      </div>
    </header>
  )
}
