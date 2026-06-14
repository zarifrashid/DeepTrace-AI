from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agent1 import analyze_file


def test_agent1_smoke(tmp_path):
    sample = ROOT / "samples" / "sample_face_like.jpg"
    result = analyze_file(sample, tmp_path / "out", max_frames=3)
    assert result["agent_name"] == "facial_geometry"
    assert result["version"] == "2.4.0"
    assert 0.0 <= result["score"] <= 1.0
    assert "evidence" in result
    assert "frame_results" in result
    assert (tmp_path / "out" / "result.json").exists()
