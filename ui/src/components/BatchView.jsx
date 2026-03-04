import { useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { AlertTriangle, CheckCircle2, XCircle } from 'lucide-react'
import DetectionTable from './DetectionTable'
import DetectionCharts from './DetectionCharts'
import DiagnosticsPanel from './DiagnosticsPanel'

export default function BatchView({ results = [] }) {
  const [selected, setSelected] = useState(null)

  if (!results.length) return null

  const ok  = results.filter(r => !r.error)
  const sel = selected != null ? results[selected] : null

  return (
    <div className="space-y-5">
      {/* status row */}
      <div className="flex items-center gap-5 text-[9px] font-mono tracking-widest">
        <span style={{ color: '#00ff84', textShadow: '0 0 8px #00ff8477' }}>
          <CheckCircle2 size={10} className="inline mr-1" />{ok.length} PROCESSED
        </span>
        {results.filter(r => r.error).length > 0 && (
          <span style={{ color: '#ff2244', textShadow: '0 0 8px #ff224477' }}>
            <XCircle size={10} className="inline mr-1" />{results.filter(r => r.error).length} FAILED
          </span>
        )}
        <span className="text-textDim">──</span>
        <span className="text-textSec">{results.length} TOTAL</span>
      </div>

      {/* thumbnail grid */}
      <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 gap-3">
        {results.map((r, i) => {
          const isSel = selected === i
          const view  = r.classifier?.view
          const c = view === 'aerial' ? '#00ff84' : view === 'ground' ? '#ffb300' : '#2e5f80'
          return (
            <motion.button key={i} onClick={() => setSelected(isSel ? null : i)}
              className="relative text-left overflow-hidden cursor-pointer"
              style={{
                border: `1px solid ${isSel ? c : '#0c1e35'}`,
                boxShadow: isSel ? `0 0 16px ${c}44` : 'none',
                background: '#050d18',
                clipPath: 'polygon(0 0, calc(100% - 8px) 0, 100% 8px, 100% 100%, 8px 100%, 0 calc(100% - 8px))',
              }}
              initial={{ opacity: 0, scale: 0.9 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ delay: i * 0.04 }}
              whileHover={{ borderColor: `${c}77` }}>
              {r.annotated_image ? (
                <img src={`data:image/jpeg;base64,${r.annotated_image}`} alt={r.filename}
                  className="w-full aspect-video object-cover"
                  style={{ filter: isSel ? 'brightness(1)' : 'brightness(0.75)' }} />
              ) : (
                <div className="w-full aspect-video flex items-center justify-center bg-card">
                  <AlertTriangle size={18} style={{ color: '#ff2244' }} />
                </div>
              )}
              <div className="p-2">
                <p className="text-[8px] font-mono text-textSec truncate">
                  {r.filename?.split(/[\\/]/).pop()}
                </p>
                {r.error ? (
                  <p className="text-[8px] font-mono truncate" style={{ color: '#ff2244' }}>ERR</p>
                ) : (
                  <div className="flex items-center justify-between mt-0.5">
                    <span className="label-pill text-[8px]"
                      style={{ borderColor: `${c}44`, color: c, background: `${c}0d` }}>
                      {view?.toUpperCase() ?? '?'}
                    </span>
                    <span className="text-[8px] font-mono" style={{ color: '#00c8ff' }}>
                      {r.detections?.length ?? 0}
                    </span>
                  </div>
                )}
              </div>
              {isSel && (
                <div className="absolute top-1.5 right-1.5 w-2 h-2"
                     style={{ background: c, boxShadow: `0 0 8px ${c}` }} />
              )}
            </motion.button>
          )
        })}
      </div>

      {/* expanded detail */}
      <AnimatePresence>
        {sel && !sel.error && (
          <motion.div className="space-y-4"
            initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -4 }}>
            <div className="flex items-center gap-3">
              <p className="section-title mb-0">
                DETAIL — {sel.filename?.split(/[\\/]/).pop()}
              </p>
              <button onClick={() => setSelected(null)}
                className="text-[9px] font-mono text-textSec hover:text-accent tracking-widest ml-auto">
                [ CLOSE ]
              </button>
            </div>

            {sel.annotated_image && (
              <div className="card grid grid-cols-2 gap-4">
                {[
                  { src: sel.original_image ?? sel.annotated_image, label: '▶ ORIGINAL',  color: '#2e5f80' },
                  { src: sel.annotated_image,                       label: '▶ ANNOTATED', color: '#00ff84' },
                ].map(({ src, label, color }) => (
                  <div key={label}>
                    <p className="text-[9px] font-mono tracking-widest mb-2"
                       style={{ color, textShadow: `0 0 6px ${color}55` }}>{label}</p>
                    <img src={`data:image/jpeg;base64,${src}`} alt={label}
                      className="w-full border" style={{ borderColor: `${color}22`, maxHeight: 280, objectFit: 'contain' }} />
                  </div>
                ))}
              </div>
            )}

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <DiagnosticsPanel classifier={sel.classifier} />
              <DetectionTable detections={sel.detections ?? []} />
            </div>
            <DetectionCharts detections={sel.detections ?? []} counts={sel.counts ?? {}} />
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
