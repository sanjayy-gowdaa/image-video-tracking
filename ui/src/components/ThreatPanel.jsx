import { motion } from 'framer-motion'
import { ShieldAlert, Shield, ShieldCheck, AlertTriangle } from 'lucide-react'

const LEVEL_CONFIG = {
  CRITICAL: { color: '#ff2a2a', icon: ShieldAlert,   bg: 'rgba(255,42,42,0.1)' },
  HIGH:     { color: '#ff8400', icon: AlertTriangle, bg: 'rgba(255,132,0,0.1)' },
  MEDIUM:   { color: '#ffcc00', icon: Shield,        bg: 'rgba(255,204,0,0.1)' },
  LOW:      { color: '#00ff84', icon: ShieldCheck,   bg: 'rgba(0,255,132,0.1)' }
}

const WEIGHT_COLOR = {
  HIGH:   '#ff4444',
  MEDIUM: '#ffaa00',
  LOW:    '#00ccff'
}

export default function ThreatPanel({ threat }) {
  if (!threat) return null

  const config = LEVEL_CONFIG[threat.threat_level] || LEVEL_CONFIG.LOW
  const Icon   = config.icon

  return (
    <motion.div className="card border-l-4"
      style={{ borderLeftColor: config.color, background: 'linear-gradient(135deg, rgba(5,13,24,0.9), rgba(2,8,16,0.95))' }}
      initial={{ opacity: 0, y: 15 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4 }}>
      
      <div className="flex items-start justify-between mb-4">
        <div className="flex items-center gap-3">
          <div className="p-2 rounded-lg" style={{ background: config.bg }}>
            <Icon size={24} style={{ color: config.color, filter: `drop-shadow(0 0 8px ${config.color})` }} />
          </div>
          <div>
            <p className="text-[10px] font-mono tracking-[0.2em] text-textSec mb-0.5">THREAT ASSESSMENT</p>
            <h3 className="text-xl font-mono font-bold tracking-widest m-0"
                style={{ color: config.color, textShadow: `0 0 12px ${config.color}66` }}>
              {threat.threat_level}
            </h3>
          </div>
        </div>
        
        <div className="text-right">
          <p className="text-[10px] font-mono text-textSec mb-1">THREAT INDEX</p>
          <div className="flex items-end gap-2">
            <span className="text-2xl font-mono font-bold leading-none" style={{ color: config.color }}>
              {(threat.threat_score * 100).toFixed(0)}
            </span>
            <span className="text-xs font-mono text-textDim mb-0.5">/100</span>
          </div>
        </div>
      </div>

      {/* Score gauge */}
      <div className="h-1.5 w-full bg-[#0c1e35] rounded-full overflow-hidden mb-5">
        <motion.div className="h-full rounded-full"
          style={{ background: config.color, boxShadow: `0 0 10px ${config.color}` }}
          initial={{ width: 0 }}
          animate={{ width: `${threat.threat_score * 100}%` }}
          transition={{ duration: 0.8, ease: "easeOut" }}
        />
      </div>

      <div className="mb-5 p-3 rounded" style={{ background: 'rgba(0,0,0,0.3)', border: '1px solid #1a3a5c' }}>
        <p className="text-sm font-medium mb-1" style={{ color: '#c8e8ff' }}>{threat.summary}</p>
        <p className="text-[11px] font-mono" style={{ color: config.color }}>▶ {threat.recommendation}</p>
      </div>

      {threat.breakdown && threat.breakdown.length > 0 && (
        <div>
          <p className="text-[10px] font-mono text-textSec mb-2 tracking-widest border-b border-[#1a3a5c] pb-1">TACTICAL BREAKDOWN</p>
          <div className="space-y-1.5 max-h-40 overflow-auto pr-2 custom-scrollbar">
            {threat.breakdown.map((item, i) => (
              <motion.div key={i} className="flex items-center justify-between text-xs font-mono py-1 border-b border-[#0c1e35]"
                initial={{ opacity: 0, x: -10 }} animate={{ opacity: 1, x: 0 }} transition={{ delay: i * 0.05 + 0.2 }}>
                <div className="flex items-center gap-3">
                  <span className="w-4 h-4 rounded bg-[#1a3a5c] flex items-center justify-center text-[10px] text-[#c8e8ff]">
                    {item.count}
                  </span>
                  <span style={{ color: '#88b8d8' }}>{item.label}</span>
                </div>
                <div className="flex items-center gap-4">
                  <span className="text-[9px] px-1.5 py-0.5 rounded border" 
                        style={{ color: WEIGHT_COLOR[item.weight], borderColor: `${WEIGHT_COLOR[item.weight]}44`, background: `${WEIGHT_COLOR[item.weight]}11` }}>
                    {item.weight}
                  </span>
                  <span className="text-[#4e8cb8] w-8 text-right">{item.avg_conf.toFixed(2)}</span>
                </div>
              </motion.div>
            ))}
          </div>
        </div>
      )}
    </motion.div>
  )
}
