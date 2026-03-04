/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      colors: {
        surface: '#020810',
        panel:   '#050d18',
        card:    '#081020',
        border:  '#0c1e35',
        accent:  '#00c8ff',
        green:   '#00ff84',
        amber:   '#ffb300',
        danger:  '#ff2244',
        violet:  '#9d4dff',
        textPri: '#c8e8ff',
        textSec: '#2e5f80',
        textDim: '#102030',
      },
      fontFamily: {
        mono: ['"JetBrains Mono"', '"Share Tech Mono"', 'ui-monospace', 'monospace'],
      },
      backgroundImage: {
        'grid-hud': `linear-gradient(rgba(0,200,255,0.04) 1px, transparent 1px),
                     linear-gradient(90deg, rgba(0,200,255,0.04) 1px, transparent 1px)`,
      },
      backgroundSize: {
        'grid-hud': '40px 40px',
      },
      keyframes: {
        flicker: {
          '0%,100%': { opacity: 1 },
          '92%':     { opacity: 1 },
          '93%':     { opacity: 0.4 },
          '94%':     { opacity: 1 },
          '96%':     { opacity: 0.7 },
          '97%':     { opacity: 1 },
        },
        scan: {
          '0%':   { transform: 'translateY(-4px)', opacity: 0 },
          '10%':  { opacity: 1 },
          '90%':  { opacity: 1 },
          '100%': { transform: 'translateY(100vh)', opacity: 0 },
        },
        glowpulse: {
          '0%,100%': { boxShadow: '0 0 4px currentColor' },
          '50%':     { boxShadow: '0 0 18px currentColor, 0 0 40px currentColor' },
        },
        fadein: {
          from: { opacity: 0, transform: 'translateY(8px)' },
          to:   { opacity: 1, transform: 'translateY(0)' },
        },
        slideright: {
          from: { transform: 'scaleX(0)', transformOrigin: 'left' },
          to:   { transform: 'scaleX(1)', transformOrigin: 'left' },
        },
        spin_slow: {
          to: { transform: 'rotate(360deg)' },
        },
        blink: {
          '0%,100%': { opacity: 1 },
          '50%':     { opacity: 0 },
        },
        travelglow: {
          '0%':   { left: '0%',   opacity: 0 },
          '10%':  { opacity: 1 },
          '90%':  { opacity: 1 },
          '100%': { left: '100%', opacity: 0 },
        },
      },
      animation: {
        flicker:    'flicker 4s linear infinite',
        scan:       'scan 8s linear infinite',
        glowpulse:  'glowpulse 2s ease-in-out infinite',
        fadein:     'fadein 0.4s ease both',
        slideright: 'slideright 0.6s cubic-bezier(0.16,1,0.3,1) both',
        spin_slow:  'spin_slow 8s linear infinite',
        blink:      'blink 1s step-end infinite',
        travelglow: 'travelglow 2s ease-in-out infinite',
      },
    },
  },
  plugins: [],
}
