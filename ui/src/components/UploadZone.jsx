import { useRef, useState, useCallback } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { Upload, CheckCircle2, XCircle, Crosshair } from 'lucide-react'

export default function UploadZone({ onFile, file, disabled }) {
  const inputRef = useRef(null)
  const [dragging, setDragging] = useState(false)

  const handle = useCallback(f => {
    if (f && f.type.startsWith('image/')) onFile(f)
  }, [onFile])

  const onDrop = e => {
    e.preventDefault(); setDragging(false)
    handle(e.dataTransfer.files[0])
  }

  const accent = file ? '#00ff84' : dragging ? '#00c8ff' : null
  const borderColor = accent ? accent : '#0c1e35'
  const shadow = accent ? `0 0 20px ${accent}44, inset 0 0 30px ${accent}08` : 'none'

  return (
    <div
      onClick={() => !disabled && inputRef.current?.click()}
      onDragOver={e => { e.preventDefault(); setDragging(true) }}
      onDragLeave={() => setDragging(false)}
      onDrop={onDrop}
      className="relative cursor-pointer select-none overflow-hidden"
      style={{
        border: `1px solid ${borderColor}`,
        background: '#050d18',
        padding: '32px 24px',
        transition: 'border-color 0.2s, box-shadow 0.2s',
        boxShadow: shadow,
        clipPath: 'polygon(0 0, calc(100% - 14px) 0, 100% 14px, 100% 100%, 14px 100%, 0 calc(100% - 14px))',
      }}
    >
      <input ref={inputRef} type="file" accept="image/*" className="hidden"
        onChange={e => handle(e.target.files[0])} />

      {/* targeting corner brackets */}
      {['top-0 left-0 border-t border-l', 'top-0 right-0 border-t border-r',
        'bottom-0 left-0 border-b border-l', 'bottom-0 right-0 border-b border-r'].map((cls, i) => (
        <div key={i} className={`absolute w-4 h-4 ${cls}`}
             style={{ borderColor: accent ?? 'rgba(0,200,255,0.3)' }} />
      ))}

      {/* scan animation when dragging */}
      <AnimatePresence>
        {dragging && (
          <motion.div className="absolute left-0 right-0 h-0.5 pointer-events-none"
            style={{ background: 'linear-gradient(90deg, transparent, #00c8ff, transparent)',
                     filter: 'blur(1px)', boxShadow: '0 0 8px #00c8ff' }}
            initial={{ top: '0%' }}
            animate={{ top: '100%' }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.8, ease: 'linear', repeat: Infinity }}
          />
        )}
      </AnimatePresence>

      {/* content */}
      <div className="flex flex-col items-center gap-3 text-center">
        <AnimatePresence mode="wait">
          {file ? (
            <motion.div key="loaded" initial={{ scale: 0 }} animate={{ scale: 1 }}
              className="flex flex-col items-center gap-2">
              <CheckCircle2 size={28} style={{ color: '#00ff84', filter: 'drop-shadow(0 0 8px #00ff84)' }} />
              <p className="text-[10px] font-mono tracking-widest glow-green">{file.name}</p>
              <p className="text-[9px] font-mono text-textSec">
                {(file.size / 1024).toFixed(0)} KB — CLICK TO CHANGE
              </p>
            </motion.div>
          ) : (
            <motion.div key="empty" initial={{ opacity: 0 }} animate={{ opacity: 1 }}
              className="flex flex-col items-center gap-3">
              <div className="relative">
                <Crosshair size={32} style={{ color: 'rgba(0,200,255,0.4)' }} className="animate-spin_slow" />
                <Upload size={14} style={{ color: '#00c8ff' }}
                  className="absolute inset-0 m-auto" />
              </div>
              <div>
                <p className="text-[11px] font-mono tracking-[0.15em] text-textSec mb-1">
                  DROP IMAGE OR CLICK TO SELECT
                </p>
                <p className="text-[9px] font-mono text-textDim tracking-widest">
                  JPG · PNG · WEBP · BMP
                </p>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </div>
  )
}
