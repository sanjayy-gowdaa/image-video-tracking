import { useState, useEffect } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Cpu, ChevronDown, CheckCircle2 } from 'lucide-react'

export default function ModelSelector({ value, onChange, disabled }) {
  const [models, setModels] = useState([])
  const [open, setOpen] = useState(false)

  useEffect(() => {
    fetch('/api/models')
      .then(r => r.json())
      .then(d => setModels(d.models ?? []))
      .catch(() => {})
  }, [])

  const selected = models.find(m => m.id === value) ?? models[0]

  const vColor = selected?.view === 'aerial' ? '#00ff84'
               : selected?.view === 'ground' ? '#ffb300'
               : '#00c8ff'

  return (
    <div className="relative">
      <p className="hud-label mb-2">MODEL OVERRIDE</p>

      {/* trigger */}
      <button
        onClick={() => !disabled && setOpen(o => !o)}
        className="w-full flex items-center gap-2 px-3 py-2 border transition-all duration-150"
        style={{
          background:  '#050d18',
          borderColor: open ? 'rgba(0,200,255,0.5)' : '#0c1e35',
          boxShadow:   open ? '0 0 10px rgba(0,200,255,0.2)' : 'none',
          opacity:     disabled ? 0.5 : 1,
          clipPath: 'polygon(0 0, calc(100% - 8px) 0, 100% 8px, 100% 100%, 8px 100%, 0 calc(100% - 8px))',
        }}
      >
        <Cpu size={11} style={{ color: vColor, flexShrink: 0, filter: `drop-shadow(0 0 3px ${vColor})` }} />
        <span className="flex-1 text-left text-[10px] font-mono tracking-wide truncate"
              style={{ color: value === 'auto' ? '#2e5f80' : vColor }}>
          {selected?.label ?? '...'}
        </span>
        <ChevronDown size={10} style={{ color: '#2e5f80', transform: open ? 'rotate(180deg)' : 'none',
                                        transition: 'transform 0.2s' }} />
      </button>

      {/* dropdown */}
      <AnimatePresence>
        {open && (
          <motion.div
            initial={{ opacity: 0, y: -4, scaleY: 0.9 }}
            animate={{ opacity: 1, y: 0, scaleY: 1 }}
            exit={{ opacity: 0, y: -4, scaleY: 0.9 }}
            className="absolute left-0 right-0 mt-1 border overflow-hidden"
            style={{
              transformOrigin: 'top',
              background: '#050d18',
              border: '1px solid rgba(0,200,255,0.2)',
              boxShadow: '0 8px 32px rgba(0,0,0,0.6), 0 0 20px rgba(0,200,255,0.1)',
              zIndex: 50,
            }}
          >
            {models.map(m => {
              const mc = m.view === 'aerial' ? '#00ff84' : m.view === 'ground' ? '#ffb300' : '#00c8ff'
              const isSelected = m.id === value
              return (
                <button key={m.id}
                  onClick={() => { onChange(m.id); setOpen(false) }}
                  className="w-full text-left px-3 py-2.5 flex items-start gap-2 transition-colors duration-100 border-b"
                  style={{
                    borderColor: '#0c1e35',
                    background: isSelected ? `${mc}08` : 'transparent',
                  }}
                  onMouseEnter={e => e.currentTarget.style.background = `${mc}0d`}
                  onMouseLeave={e => e.currentTarget.style.background = isSelected ? `${mc}08` : 'transparent'}
                >
                  <div className="w-1.5 h-1.5 rounded-full mt-1.5 flex-shrink-0"
                       style={{ background: mc, boxShadow: `0 0 6px ${mc}` }} />
                  <div className="flex-1 min-w-0">
                    <p className="text-[10px] font-mono tracking-wide" style={{ color: isSelected ? mc : '#c8e8ff' }}>
                      {m.label}
                    </p>
                    {m.classes.length > 0 && (
                      <p className="text-[8px] font-mono text-textDim mt-0.5 truncate">
                        {m.classes.slice(0, 6).join(' · ')}{m.classes.length > 6 ? ' …' : ''}
                      </p>
                    )}
                  </div>
                  {isSelected && <CheckCircle2 size={10} style={{ color: mc, flexShrink: 0 }} />}
                </button>
              )
            })}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
