import json
from agent5_adapter import analyze_image_file, analyze_video_file


print("\n=== IMAGE TEST ===")

image_result = analyze_image_file(
    image_path="real_test.jpg",
    caption="A football player holding a number 10 Barcelona jersey in a stadium.",
    ocr_text=""
)

print(json.dumps(image_result, indent=2, ensure_ascii=False))


print("\n=== VIDEO TEST ===")

video_result = analyze_video_file(
    video_path="test_video.mp4",
    caption="Old video shared as recent political violence in Bangladesh.",
    ocr_text=""
)

print(json.dumps(video_result, indent=2, ensure_ascii=False))