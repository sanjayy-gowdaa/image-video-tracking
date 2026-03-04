import {
  BarChart, Bar, PieChart, Pie, Cell, XAxis, YAxis,
  CartesianGrid, Tooltip, ResponsiveContainer,
} from 'recharts'
import { motion } from 'framer-motion'

const PALETTE = [
  '#00c8ff','#00ff84','#ffb300','#ff2244','#9d4dff',
  '#38bdf8','#fb923c','#34d399','#f472b6','#a78bfa',
]
const SOURCE_COLOR = { aerial: '#00ff84', orion: '#00c8ff', coco: '#9d4dff' }

const TT = {
  contentStyle: {
    background: '#08101e', border: '1px solid #0c1e35', borderRadius: 0,
    fontFamily: 'JetBrains Mono, monospace', fontSize: 10, color: '#c8e8ff',
    boxShadow: '0 0 20px rgba(0,200,255,0.15)',
  },
  labelStyle: { color: '#2e5f80', letterSpacing: '0.1em' },
  cursor: { fill: 'rgba(0,200,255,0.04)' },
}
const AXIS = { tick: { fill: '#0c1e35', fontSize: 8, fontFamily: 'JetBrains Mono,monospace' } }

function ConfChart({ detections }) {
  const data = [...detections].sort((a, b) => b.conf - a.conf).slice(0, 20)
    .map((d, i) => ({ name: d.label, conf: +d.conf.toFixed(3), fill: PALETTE[i % PALETTE.length] }))
  return (
    <div>
      <p className="hud-label mb-3">// CONFIDENCE</p>
      <ResponsiveContainer width="100%" height={200}>
        <BarChart data={data} margin={{ top: 4, right: 4, left: -24, bottom: 40 }}>
          <CartesianGrid strokeDasharray="2 4" stroke="#0c1e35" vertical={false} />
          <XAxis dataKey="name" {...AXIS} angle={-40} textAnchor="end" interval={0} />
          <YAxis {...AXIS} domain={[0, 1]} />
          <Tooltip {...TT} />
          <Bar dataKey="conf" radius={[1, 1, 0, 0]}>
            {data.map((e, i) => <Cell key={i} fill={e.fill}
              style={{ filter: `drop-shadow(0 0 4px ${e.fill}88)` }} />)}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

function ClassPie({ counts }) {
  const data = Object.entries(counts).sort((a, b) => b[1] - a[1])
    .map(([name, value], i) => ({ name, value, fill: PALETTE[i % PALETTE.length] }))
  if (!data.length) return null
  return (
    <div>
      <p className="hud-label mb-3">// CLASS DIST</p>
      <ResponsiveContainer width="100%" height={200}>
        <PieChart>
          <Pie data={data} cx="50%" cy="50%" outerRadius={72} innerRadius={36}
            dataKey="value" nameKey="name"
            label={({ name, percent }) => `${name} ${(percent * 100).toFixed(0)}%`}
            labelLine={{ stroke: '#0c1e35' }}>
            {data.map((e, i) => <Cell key={i} fill={e.fill}
              style={{ filter: `drop-shadow(0 0 6px ${e.fill}99)` }} />)}
          </Pie>
          <Tooltip {...TT} />
        </PieChart>
      </ResponsiveContainer>
    </div>
  )
}

function SourceBar({ detections }) {
  const tally = detections.reduce((a, d) => { a[d.source] = (a[d.source] ?? 0) + 1; return a }, {})
  const data = Object.entries(tally).map(([source, count]) => ({ source, count }))
  return (
    <div>
      <p className="hud-label mb-3">// BY SOURCE</p>
      <ResponsiveContainer width="100%" height={120}>
        <BarChart data={data} layout="vertical" margin={{ top: 0, right: 8, left: 10, bottom: 0 }}>
          <CartesianGrid strokeDasharray="2 4" stroke="#0c1e35" horizontal={false} />
          <XAxis type="number" {...AXIS} />
          <YAxis type="category" dataKey="source"
            tick={{ fill: '#2e5f80', fontSize: 9, fontFamily: 'JetBrains Mono' }} width={48} />
          <Tooltip {...TT} />
          <Bar dataKey="count" radius={[0, 1, 1, 0]}>
            {data.map((e, i) => {
              const c = SOURCE_COLOR[e.source] ?? PALETTE[i]
              return <Cell key={i} fill={c} style={{ filter: `drop-shadow(0 0 4px ${c}88)` }} />
            })}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

export default function DetectionCharts({ detections = [], counts = {} }) {
  if (!detections.length) return null
  return (
    <motion.div className="card" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}
      transition={{ delay: 0.1 }}>
      <p className="section-title">ANALYTICS</p>
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6 md:divide-x divide-border">
        <ConfChart detections={detections} />
        <div className="md:pl-6"><ClassPie counts={counts} /></div>
        <div className="md:pl-6"><SourceBar detections={detections} /></div>
      </div>
    </motion.div>
  )
}
