import argparse
import subprocess
from pathlib import Path


def main() -> None:
	parser = argparse.ArgumentParser(description="YOLOv5 inference wrapper")
	parser.add_argument("--weights", required=True)
	parser.add_argument("--source", required=True, help="file/dir/URL/glob, 0 for webcam")
	parser.add_argument("--imgsz", type=int, default=640)
	parser.add_argument("--conf", type=float, default=0.25)
	parser.add_argument("--device", default="")
	parser.add_argument("--project", default="runs/detect")
	parser.add_argument("--name", default="exp")
	parser.add_argument("--save-txt", action="store_true")
	parser.add_argument("--save-conf", action="store_true")
	args = parser.parse_args()

	yolov5_dir = Path("third_party/yolov5")
	detect_py = yolov5_dir / "detect.py"
	if not detect_py.exists():
		raise FileNotFoundError(f"YOLOv5 not found at {detect_py}. Run scripts/clone_yolov5.py first.")

	cmd = [
		"python",
		str(detect_py),
		"--weights", args.weights,
		"--source", args.source,
		"--imgsz", str(args.imgsz),
		"--conf", str(args.conf),
		"--project", args.project,
		"--name", args.name,
	]
	if args.device:
		cmd += ["--device", args.device]
	if args.save_txt:
		cmd += ["--save-txt"]
	if args.save_conf:
		cmd += ["--save-conf"]

	print("Running:", " ".join(cmd))
	subprocess.check_call(cmd)


if __name__ == "__main__":
	main()
