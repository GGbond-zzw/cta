import runpy
from pathlib import Path

def test_release():
    runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/80_diagnosis.py'))['verify']()
