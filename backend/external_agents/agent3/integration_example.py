"""
Example: how to plug Agent 3 into the full DeepTrace backend.
Copy this pattern into your backend's agent orchestration file.
"""

from temporal_agent import TemporalConsistencyAgent


def run_temporal_agent_from_file(file_path: str):
    agent = TemporalConsistencyAgent()
    return agent.analyze(file_path)


def run_temporal_agent_from_preprocessed_frames(preprocessed_data: dict):
    """
    Expected preprocessed_data example:
    {
        "frames": [frame1_np_array, frame2_np_array, ...],
        "fps": 25.0,
        "duration": 8.2,
        "scan_id": "..."
    }
    """
    agent = TemporalConsistencyAgent()
    return agent.analyze_frames(
        frames=preprocessed_data["frames"],
        fps=preprocessed_data.get("fps", 25.0),
        duration=preprocessed_data.get("duration"),
        source_name=preprocessed_data.get("scan_id", "deeptrace_scan"),
    )


if __name__ == "__main__":
    # Example:
    # print(run_temporal_agent_from_file("samples/my_video.mp4"))
    pass
