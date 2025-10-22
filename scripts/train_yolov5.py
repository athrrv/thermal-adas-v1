import argparse
import subprocess
from pathlib import Path


def main() -> None:
	parser = argparse.ArgumentParser(description="Train YOLOv5 wrapper")
	parser.add_argument("--data", required=True, help="path to data.yaml")
	parser.add_argument("--weights", default="yolov5s.pt", help="initial weights")
	parser.add_argument("--epochs", type=int, default=100)
	parser.add_argument("--imgsz", type=int, default=640)
	parser.add_argument("--batch", type=int, default=16)
	parser.add_argument("--device", default="", help="cuda device or cpu")
	parser.add_argument("--project", default="runs/train")
	parser.add_argument("--name", default="exp")
	parser.add_argument("--cache", action="store_true")
	args = parser.parse_args()

	yolov5_dir = Path("third_party/yolov5")
	train_py = yolov5_dir / "train.py"
	if not train_py.exists():
		raise FileNotFoundError(f"YOLOv5 not found at {train_py}. Run scripts/clone_yolov5.py first.")

	cmd = [
		"python",
		str(train_py),
		"--data", args.data,
		"--weights", args.weights,
		"--epochs", str(args.epochs),
		"--imgsz", str(args.imgsz),
		"--batch", str(args.batch),
		"--project", args.project,
		"--name", args.name,
	]
	if args.device:
		cmd += ["--device", args.device]
	if args.cache:
		cmd += ["--cache"]

	print("Running:", " ".join(cmd))
	subprocess.check_call(cmd)


if __name__ == "__main__":
	main()
