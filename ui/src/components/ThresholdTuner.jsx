import { SlidersHorizontal } from 'lucide-react'

function Slider({ label, sub, value, onChange, min = 0.05, max = 0.95, step = 0.05 }) {
  const pct = ((value - min) / (max - min)) * 100
  return (
    <div>
      <div className="flex items-center justify-between mb-2">
        <div>
          <span className="hud-label">{label}</span>
          <span className="text-[9px] font-mono text-textDim ml-2">{sub}</span>
        </div>
        <span className="text-[11px] font-mono font-bold tabular-nums"
              style={{ color: '#00c8ff', textShadow: '0 0 8px rgba(0,200,255,0.8)' }}>
          {value.toFixed(2)}
        </span>
      </div>
      <input type="range" min={min} max={max} step={step} value={value}
             onChange={e => onChange(+e.target.value)}
             style={{ '--pct': `${pct}%` }} className="w-full" />
      <div className="flex justify-between mt-1">
        <span className="text-[8px] font-mono text-textDim">{min}</span>
        <span className="text-[8px] font-mono text-textDim">{max}</span>
      </div>
    </div>
  )
}

export default function ThresholdTuner({ thresholds, onChange }) {
  const { confAerial, confGround, confCoco, runCoco } = thresholds

  return (
    <div className="card">
      <div className="flex items-center gap-2 mb-5">
        <SlidersHorizontal size={13}
          style={{ color: '#00c8ff', filter: 'drop-shadow(0 0 4px #00c8ff)' }} />
        <p className="section-title mb-0">THRESHOLDS</p>
      </div>

      <div className="space-y-5">
        <Slider label="AERIAL" sub="YOLOv8-OBB"
          value={confAerial} onChange={v => onChange({ ...thresholds, confAerial: v })} />
        <Slider label="GROUND" sub="ORION"
          value={confGround} onChange={v => onChange({ ...thresholds, confGround: v })} />
        <Slider label="COCO"   sub="SUPPLEMENT"
          value={confCoco}   onChange={v => onChange({ ...thresholds, confCoco: v })} />

        <hr className="hud-divider" />

        <div className="flex items-center justify-between">
          <div>
            <p className="hud-label">RUN COCO MODEL</p>
            <p className="text-[9px] font-mono text-textDim mt-0.5">General-object supplement</p>
          </div>
          <button
            onClick={() => onChange({ ...thresholds, runCoco: !runCoco })}
            className="relative h-5 w-10 transition-all duration-200"
            style={{
              border: `1px solid ${runCoco ? 'rgba(0,200,255,0.5)' : '#0c1e35'}`,
              background: runCoco ? 'rgba(0,200,255,0.08)' : '#050d18',
              boxShadow: runCoco ? '0 0 12px rgba(0,200,255,0.4)' : 'none',
              clipPath: 'polygon(0 0, calc(100% - 6px) 0, 100% 6px, 100% 100%, 6px 100%, 0 calc(100% - 6px))',
            }}
          >
            <span className="absolute top-0.5 bottom-0.5 w-4 transition-all duration-200"
              style={{
                left: runCoco ? 'calc(100% - 20px)' : '2px',
                background: runCoco ? '#00c8ff' : '#0c1e35',
                boxShadow: runCoco ? '0 0 8px #00c8ff' : 'none',
              }} />
          </button>
        </div>
      </div>
    </div>
  )
}
