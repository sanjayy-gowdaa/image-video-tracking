import { motion, AnimatePresence } from 'framer-motion'
import { Eye, Cpu, Paintbrush, CheckCircle2, AlertCircle, Loader2 } from 'lucide-react'

const STEPS = [
  { id: 'classifying',  label: 'VIEW CLASSIFY',  sub: 'CNN + Heuristics', icon: Eye },
  { id: 'detecting',    label: 'DETECTION',       sub: 'YOLOv8 / ORION',  icon: Cpu },
  { id: 'annotating',   label: 'ANNOTATE',         sub: 'Overlay + Labels', icon: Paintbrush },
  { id: 'done',         label: 'COMPLETE',         sub: 'Results Ready',    icon: CheckCircle2 },
]

const ORDER = ['idle', 'classifying', 'detecting', 'annotating', 'done', 'error']

function stepState(stepId, status) {
  if (status === 'error') return stepId === 'classifying' ? 'error' : 'idle'
  const si = ORDER.indexOf(stepId)
  const ci = ORDER.indexOf(status)
  if (ci < 0) return 'idle'
  if (si < ci) return 'done'
  if (si === ci) return 'active'
  return 'idle'
}

const COLOR = {
  idle:   { border: '#0c1e35', bg: '#050d18', text: '#2e5f80', glow: 'none' },
  active: { border: '#00c8ff', bg: 'rgba(0,200,255,0.08)', text: '#00c8ff', glow: '0 0 16px rgba(0,200,255,0.5), 0 0 40px rgba(0,200,255,0.15)' },
  done:   { border: '#00ff84', bg: 'rgba(0,255,132,0.05)', text: '#00ff84', glow: '0 0 10px rgba(0,255,132,0.3)' },
  error:  { border: '#ff2244', bg: 'rgba(255,34,68,0.06)',  text: '#ff2244', glow: '0 0 12px rgba(255,34,68,0.5)' },
}

export default function PipelineAnimation({ status = 'idle', view = null }) {
  const activeIdx = STEPS.findIndex(s => stepState(s.id, status) === 'active')

  return (
    <div className="card-accent space-y-4">
      <div className="flex items-center justify-between">
        <p className="section-title mb-0">PIPELINE STATUS</p>
        {view && (
          <motion.span
            key={view}
            initial={{ opacity: 0, x: 10 }}
            animate={{ opacity: 1, x: 0 }}
            className="label-pill"
            style={{
              borderColor: view === 'aerial' ? '#00ff84' : '#ffb300',
              color:        view === 'aerial' ? '#00ff84' : '#ffb300',
              background:   view === 'aerial' ? 'rgba(0,255,132,0.06)' : 'rgba(255,179,0,0.06)',
            }}>
            {view.toUpperCase()} VIEW
          </motion.span>
        )}
      </div>

      {/* Steps row */}
      <div className="grid grid-cols-4 gap-2">
        {STEPS.map((step, i) => {
          const state = stepState(step.id, status)
          const c = COLOR[state]
          const Icon = step.icon
          const isActive = state === 'active'

          return (
            <div key={step.id} className="flex flex-col items-center gap-2">
              {/* connector line before */}
              {i > 0 && (
                <div className="hidden" /> /* handled below in flex row */
              )}

              {/* node */}
              <motion.div
                className="relative w-10 h-10 flex items-center justify-center"
                style={{
                  border: `1px solid ${c.border}`,
                  background: c.bg,
                  boxShadow: c.glow,
                  clipPath: 'polygon(0 0, calc(100% - 8px) 0, 100% 8px, 100% 100%, 8px 100%, 0 calc(100% - 8px))',
                }}
                animate={isActive ? { boxShadow: [
                  '0 0 8px rgba(0,200,255,0.3)',
                  '0 0 24px rgba(0,200,255,0.7), 0 0 50px rgba(0,200,255,0.2)',
                  '0 0 8px rgba(0,200,255,0.3)',
                ] } : {}}
                transition={{ duration: 1.2, repeat: Infinity }}
              >
                {isActive ? (
                  <Loader2 size={14} style={{ color: c.text }}
                    className="animate-spin" />
                ) : (
                  <Icon size={14} style={{ color: c.text }} />
                )}

                {/* corner nubs */}
                {['top-0 left-0 border-t border-l', 'top-0 right-0 border-t border-r',
                  'bottom-0 left-0 border-b border-l', 'bottom-0 right-0 border-b border-r'].map((cls, j) => (
                  <div key={j} className={`absolute w-2 h-2 ${cls}`}
                       style={{ borderColor: c.border }} />
                ))}
              </motion.div>

              {/* label */}
              <div className="text-center">
                <p className="text-[9px] font-mono tracking-widest"
                   style={{ color: c.text }}>{step.label}</p>
                <p className="text-[8px] font-mono text-textDim mt-0.5">{step.sub}</p>
              </div>
            </div>
          )
        })}
      </div>

      {/* connector bar with traveling glow */}
      <div className="relative h-px mx-4" style={{ background: '#0c1e35' }}>
        {/* filled portion */}
        {status !== 'idle' && status !== 'error' && (
          <motion.div className="absolute left-0 top-0 h-full"
            style={{ background: 'linear-gradient(90deg, #00ff84, #00c8ff)', boxShadow: '0 0 6px #00c8ff' }}
            initial={{ width: '0%' }}
            animate={{ width: status === 'done' ? '100%' :
              status === 'annotating' ? '75%' :
              status === 'detecting'  ? '50%' :
              status === 'classifying'? '25%' : '0%' }}
            transition={{ duration: 0.5, ease: 'easeInOut' }}
          />
        )}
        {/* traveling glow dot */}
        {['classifying','detecting','annotating'].includes(status) && (
          <motion.div className="absolute top-1/2 -translate-y-1/2 w-3 h-3 rounded-full"
            style={{ background: '#00c8ff', boxShadow: '0 0 12px #00c8ff, 0 0 24px rgba(0,200,255,0.6)', marginLeft: '-6px' }}
            animate={{ left: ['0%', '100%'] }}
            transition={{ duration: 1.5, ease: 'linear', repeat: Infinity }}
          />
        )}
      </div>

      {/* status text */}
      <div className="flex items-center gap-2">
        <AnimatePresence mode="wait">
          {status === 'idle' && (
            <motion.p key="idle" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
              className="text-[10px] font-mono tracking-widest text-textSec">
              AWAITING TARGET...
            </motion.p>
          )}
          {status === 'done' && (
            <motion.p key="done" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
              className="text-[10px] font-mono tracking-widest glow-green">
              ANALYSIS COMPLETE — {view?.toUpperCase()} CONFIRMED
            </motion.p>
          )}
          {status === 'error' && (
            <motion.p key="error" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
              className="text-[10px] font-mono tracking-widest glow-red flex items-center gap-2">
              <AlertCircle size={11} /> PIPELINE ERROR
            </motion.p>
          )}
          {['classifying','detecting','annotating'].includes(status) && (
            <motion.p key={status} initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
              className="text-[10px] font-mono tracking-widest glow-cyan flex items-center gap-2">
              <span className="w-1 h-1 rounded-full bg-accent animate-blink" />
              RUNNING — {STEPS.find(s => s.id === status)?.label}
            </motion.p>
          )}
        </AnimatePresence>
      </div>
    </div>
  )
}
