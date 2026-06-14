from pathlib import Path
import subprocess
import sys

from temporal_agent import TemporalConsistencyAgent


def test_generated_manipulated_scores_higher_than_smooth(tmp_path):
    subprocess.check_call([sys.executable, "scripts/generate_test_videos.py"])
    agent = TemporalConsistencyAgent()
    smooth = agent.analyze("samples/smooth_real_like.mp4")
    flicker = agent.analyze("samples/flicker_manipulated_like.mp4")
    assert smooth["error"] is None
    assert flicker["error"] is None
    assert flicker["score"] > smooth["score"]
