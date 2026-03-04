import { useState } from 'react'
import { motion } from 'framer-motion'
import { ZoomIn, ZoomOut, Download } from 'lucide-react'

export default function ResultViewer({ originalImage, annotatedImage, filename }) {
  const [zoom, setZoom] = useState(1)
  const [active, setActive] = useState('annotated')

  if (!annotatedImage) return null

  const src = img => `data:image/jpeg;base64,${img}`

  const exportImg = () => {
    const a = document.createElement('a')
    a.href = src(annotatedImage)
    a.download = `annotated_${filename ?? 'result'}`
    a.click()
  }

  return (
    <motion.div className="card" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }}>
      {/* top bar */}
      <div className="flex items-center justify-between mb-4">
        <p className="section-title mb-0">TARGET IMAGERY</p>
        <div className="flex items-center gap-2">
          <button className="btn-ghost p-1.5" onClick={() => setZoom(z => Math.min(z + 0.25, 3))}>
            <ZoomIn size={12} />
          </button>
          <span className="text-[9px] font-mono text-textSec w-8 text-center">{(zoom * 100).toFixed(0)}%</span>
          <button className="btn-ghost p-1.5" onClick={() => setZoom(z => Math.max(z - 0.25, 0.5))}>
            <ZoomOut size={12} />
          </button>
          <div className="w-px h-4 bg-border mx-1" />
          <button className="btn-primary flex items-center gap-1.5" onClick={exportImg}>
            <Download size={10} /> EXPORT
          </button>
        </div>
      </div>

      {/* toggle tabs */}
      <div className="flex gap-0 mb-4">
        {[
          { id: 'original',  label: '▶ ORIGINAL',  color: '#2e5f80' },
          { id: 'annotated', label: '▶ ANNOTATED',  color: '#00ff84' },
        ].filter(t => t.id === 'annotated' || originalImage).map(t => (
          <button key={t.id} onClick={() => setActive(t.id)}
            className="flex-1 py-2 text-[9px] font-mono tracking-widest uppercase transition-all duration-150 border-b-2"
            style={{
              color: active === t.id ? t.color : '#2e5f80',
              borderColor: active === t.id ? t.color : '#0c1e35',
              background: active === t.id ? `${t.color}08` : 'transparent',
              textShadow: active === t.id ? `0 0 8px ${t.color}` : 'none',
            }}>
            {t.label}
          </button>
        ))}
      </div>

      {/* image */}
      <div className="overflow-auto rounded" style={{ maxHeight: 480, background: '#020810' }}>
        <div style={{ transform: `scale(${zoom})`, transformOrigin: 'top left', transition: 'transform 0.2s' }}>
          <motion.img
            key={active}
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            transition={{ duration: 0.3 }}
            src={active === 'annotated' ? src(annotatedImage) : src(originalImage)}
            alt={active}
            className="w-full block"
            style={{ border: '1px solid #0c1e35' }}
          />
        </div>
      </div>
    </motion.div>
  )
}
