from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nikon_automation.FlakeDetector import show_detections
ROOT = Path(__file__)

show_detections(plot_title="Detections with False Positive filtering")