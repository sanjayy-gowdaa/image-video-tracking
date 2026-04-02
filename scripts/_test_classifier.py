import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from view_classifier import classify

WORKSPACE = ROOT
aerial_samples = sorted((WORKSPACE / 'runs/yolov8m_predict').glob('*.jpg'))
ground_samples = sorted((WORKSPACE / 'lowlvltrain').glob('*.jpg'))[:4]

header = f"{'Image':<50} {'View':<8} {'Score':<8} Backend"
print(header)
print('-' * 80)
for p in aerial_samples:
    r = classify(str(p))
    status = 'OK' if r.view == 'aerial' else '!! WRONG'
    print(f"{p.name:<50} {r.view:<8} {r.groundedness_score:<8.3f} {r.diagnostics['backend']}  {status}")
for p in ground_samples:
    r = classify(str(p))
    status = 'OK' if r.view == 'ground' else '!! WRONG'
    print(f"{p.name:<50} {r.view:<8} {r.groundedness_score:<8.3f} {r.diagnostics['backend']}  {status}")
