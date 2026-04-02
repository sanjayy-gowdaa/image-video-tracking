import { useState } from 'react'
import { motion } from 'framer-motion'
import { ChevronDown, ChevronUp } from 'lucide-react'

const SOURCE_COLOR = { aerial: '#00ff84', orion: '#00c8ff', coco: '#9d4dff' }

export default function DetectionTable({ detections = [] }) {
  const [sort, setSort] = useState({ col: 'conf', dir: 'desc' })

  if (!detections.length) return null

  const toggle = col =>
    setSort(s => ({ col, dir: s.col === col && s.dir === 'desc' ? 'asc' : 'desc' }))

  const sorted = [...detections].sort((a, b) => {
    const v = sort.col === 'conf' ? (a.conf - b.conf) :
              sort.col === 'label' ? a.label.localeCompare(b.label) : 0
    return sort.dir === 'desc' ? -v : v
  })

  const Th = ({ col, label }) => {
    const active = sort.col === col
    const Icon = sort.dir === 'desc' ? ChevronDown : ChevronUp
    return (
      <th onClick={() => toggle(col)} className="cursor-pointer select-none" style={{ color: active ? '#00c8ff' : undefined }}>
        <span className="flex items-center gap-1">
          {label} {active && <Icon size={9} />}
        </span>
      </th>
    )
  }

  // Show GPS columns only when at least one detection has geo data
  const hasGeo = detections.some(d => d.lat != null)

  return (
    <motion.div className="card" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}>
      <div className="flex items-center justify-between mb-4">
        <p className="section-title mb-0">DETECTIONS</p>
        <div className="flex items-center gap-3">
          {hasGeo && (
            <span className="text-[9px] font-mono px-1.5 py-0.5 border rounded"
                  style={{ color: '#00ff84', borderColor: '#00ff8444', background: '#00ff8411' }}>
              GPS ACTIVE
            </span>
          )}
          <span className="text-[10px] font-mono text-textSec">{detections.length} TARGETS</span>
        </div>
      </div>

      <div className="overflow-auto max-h-64">
        <table className="hud-table">
          <thead>
            <tr>
              <th>#</th>
              <Th col="label" label="LABEL" />
              {hasGeo && <th style={{ color: '#00c8ff' }}>LAT</th>}
              {hasGeo && <th style={{ color: '#00c8ff' }}>LON</th>}
              <th>THREAT</th>
              <th>SOURCE</th>
              <Th col="conf" label="CONF" />
            </tr>
          </thead>
          <tbody>
            {sorted.map((d, i) => {
              const c = SOURCE_COLOR[d.source] ?? '#2e5f80'
              const conf = typeof d.conf === 'number' ? d.conf : 0
              return (
                <motion.tr key={i}
                  initial={{ opacity: 0, x: -6 }}
                  animate={{ opacity: 1, x: 0 }}
                  transition={{ delay: i * 0.02 }}>
                  <td className="text-textDim w-6">{i + 1}</td>
                  <td className="font-medium" style={{ color: '#c8e8ff' }}>{d.label}</td>
                  {hasGeo && (
                    <td className="tabular-nums" style={{ color: '#00c8ff', fontSize: '9px' }}>
                      {d.lat != null ? `${d.lat.toFixed(5)}°` : <span className="text-textDim">--</span>}
                    </td>
                  )}
                  {hasGeo && (
                    <td className="tabular-nums" style={{ color: '#00c8ff', fontSize: '9px' }}>
                      {d.lon != null ? `${d.lon.toFixed(5)}°` : <span className="text-textDim">--</span>}
                    </td>
                  )}
                  <td>
                    {(() => {
                        // Quick heuristic for table row just based on our weight logic
                        const w = {
                            "bridge": "MED", "harbor": "MED", "ship": "MED", "large-vehicle": "MED",
                            "helicopter": "HIGH", "plane": "HIGH",
                            "tank": "HIGH", "armored-vehicle": "HIGH", "military-truck": "HIGH", 
                            "artillery": "HIGH", "infantry": "HIGH", "drone": "HIGH",
                            "car": "LOW", "truck": "LOW", "bus": "LOW", "train": "LOW", "boat": "LOW"
                        }[d.label] || "LOW";
                        const wc = { "HIGH": "#ff4444", "MED": "#ffaa00", "LOW": "#00ccff" }[w];
                        return (
                            <span className="text-[9px] px-1.5 py-0.5 rounded border font-mono tracking-widest"
                                  style={{ color: wc, borderColor: `${wc}44`, background: `${wc}11` }}>
                                {w}
                            </span>
                        );
                    })()}
                  </td>
                  <td>
                    <span className="label-pill"
                      style={{ borderColor: `${c}44`, color: c, background: `${c}0d`,
                               boxShadow: `0 0 4px ${c}22` }}>
                      {d.source}
                    </span>
                  </td>
                  <td>
                    <div className="flex items-center gap-2">
                      <div className="w-16 h-0.5 rounded-full overflow-hidden" style={{ background: '#0c1e35' }}>
                        <div className="h-full rounded-full"
                             style={{ width: `${conf * 100}%`, background: `linear-gradient(90deg, ${c}88, ${c})`,
                                      boxShadow: `0 0 4px ${c}` }} />
                      </div>
                      <span className="tabular-nums" style={{ color: '#c8e8ff' }}>
                        {conf.toFixed(3)}
                      </span>
                    </div>
                  </td>
                </motion.tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </motion.div>
  )
}
