import argparse
from pathlib import Path

try:
	from git import Repo  # type: ignore
except Exception:
	Repo = None  # fallback to shell
import subprocess


def main() -> None:
	parser = argparse.ArgumentParser(description="Clone YOLOv5 into third_party/yolov5")
	parser.add_argument("--repo", type=str, default="https://github.com/ultralytics/yolov5")
	parser.add_argument("--branch", type=str, default="v7.0")
	parser.add_argument("--dest", type=str, default="third_party/yolov5")
	args = parser.parse_args()

	dest = Path(args.dest)
	dest.parent.mkdir(parents=True, exist_ok=True)

	if dest.exists() and any(dest.iterdir()):
		print(f"Already exists: {dest}")
		return

	if Repo is not None:
		print(f"Cloning {args.repo}@{args.branch} to {dest} using GitPython...")
		Repo.clone_from(args.repo, dest, branch=args.branch, depth=1)
	else:
		print("GitPython not available, using git CLI...")
		subprocess.check_call(["git", "clone", "--depth", "1", "--branch", args.branch, args.repo, str(dest)])

	# Install yolov5 requirements
	req = dest / "requirements.txt"
	if req.exists():
		print("Installing YOLOv5 requirements...")
		subprocess.check_call(["python", "-m", "pip", "install", "-r", str(req)])


if __name__ == "__main__":
	main()
