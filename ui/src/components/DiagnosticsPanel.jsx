import { motion } from 'framer-motion'

function Bar({ label, value, color, delay = 0 }) {
  return (
    <div>
      <div className="flex justify-between items-center mb-1">
        <span className="hud-label">{label}</span>
        <span className="text-[10px] font-mono tabular-nums" style={{ color }}>
          {(value * 100).toFixed(1)}%
        </span>
      </div>
      <div className="score-bar-track">
        <motion.div className="score-bar-fill"
          style={{ background: `linear-gradient(90deg, ${color}88, ${color})`, boxShadow: `0 0 6px ${color}` }}
          initial={{ width: 0 }}
          animate={{ width: `${value * 100}%` }}
          transition={{ duration: 0.7, delay, ease: [0.16, 1, 0.3, 1] }}
        />
      </div>
    </div>
  )
}

export default function DiagnosticsPanel({ classifier }) {
  if (!classifier) return null
  const { view, groundedness_score: gs, sky_score: sky, horizon_score: horiz,
          texture_score: tex, diagnostics: diag = {} } = classifier

  const vColor = view === 'aerial' ? '#00ff84' : '#ffb300'
  const backend = diag.backend ?? 'heuristic'
  const isCnn = backend === 'cnn'

  return (
    <motion.div className="card" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}>
      <p className="section-title">VIEW DIAGNOSTICS</p>

      {/* view + backend */}
      <div className="flex items-center gap-3 mb-5">
        <motion.span
          initial={{ scale: 0.8, opacity: 0 }} animate={{ scale: 1, opacity: 1 }}
          className="label-pill text-sm font-bold tracking-[0.2em] px-3 py-1"
          style={{ borderColor: vColor, color: vColor, background: `${vColor}10`,
                   boxShadow: `0 0 14px ${vColor}44` }}>
          {view?.toUpperCase()}
        </motion.span>
        <span className="label-pill" style={{ borderColor: '#2e5f80', color: '#2e5f80', background: 'transparent' }}>
          {backend.toUpperCase()}
        </span>
      </div>

      {/* heuristic bars */}
      {!isCnn && (
        <div className="space-y-3 mb-5">
          <Bar label="GROUNDEDNESS" value={gs ?? 0}  color={vColor} delay={0}    />
          <Bar label="SKY SCORE"    value={sky ?? 0}  color="#00c8ff"  delay={0.1}  />
          <Bar label="HORIZON"      value={horiz ?? 0} color="#9d4dff"  delay={0.15} />
          <Bar label="TEXTURE"      value={tex ?? 0}  color="#ffb300"  delay={0.2}  />
        </div>
      )}

      {/* CNN probabilities */}
      {isCnn && (
        <div className="space-y-3 mb-5">
          {[
            { label: 'GROUND PROB', value: diag.ground_prob ?? 0, color: '#ffb300' },
            { label: 'AERIAL PROB', value: diag.aerial_prob  ?? 0, color: '#00ff84' },
          ].map(({ label, value, color }) => (
            <Bar key={label} label={label} value={value} color={color} />
          ))}
          <div>
            <span className="hud-label">CONFIDENCE</span>
            <p className="text-xs font-mono mt-1" style={{ color: vColor }}>
              {((Math.max(diag.ground_prob ?? 0, diag.aerial_prob ?? 0)) * 100).toFixed(1)}%
            </p>
          </div>
        </div>
      )}

      {/* overall score readout */}
      <div className="flex items-center justify-between border-t border-border pt-3 mt-3">
        <span className="hud-label">GROUNDEDNESS SCORE</span>
        <span className="text-xs font-mono font-bold tabular-nums"
              style={{ color: vColor, textShadow: `0 0 8px ${vColor}` }}>
          {(gs ?? 0).toFixed(4)}
        </span>
      </div>
    </motion.div>
  )
}
