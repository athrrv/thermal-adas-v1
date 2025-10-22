import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
from PIL import Image


def load_categories(coco: Dict) -> Tuple[Dict[int, int], List[str]]:
	category_id_to_idx: Dict[int, int] = {}
	names: List[str] = []
	for idx, cat in enumerate(sorted(coco.get("categories", []), key=lambda c: c["id"])):
		category_id_to_idx[cat["id"]] = idx
		names.append(cat["name"])
	return category_id_to_idx, names


def load_category_names_from_file(path: Path) -> List[str]:
	with path.open("r", encoding="utf-8") as f:
		return [line.strip() for line in f if line.strip()]


def coco_to_yolo_bbox(bbox: List[float], img_w: int, img_h: int) -> Tuple[float, float, float, float]:
	x, y, w, h = bbox
	cx = x + w / 2.0
	cy = y + h / 2.0
	return cx / img_w, cy / img_h, w / img_w, h / img_h


def ensure_dir(path: Path) -> None:
	path.mkdir(parents=True, exist_ok=True)


def convert_split(
	coco: Dict,
	images_dir: Path,
	out_dir: Path,
	split: str,
	classes_file: Optional[Path],
) -> None:
	image_id_to_ann: Dict[int, List[Dict]] = {}
	for ann in coco.get("annotations", []):
		image_id_to_ann.setdefault(ann["image_id"], []).append(ann)

	if classes_file and classes_file.exists():
		names = load_category_names_from_file(classes_file)
		category_id_to_idx = {cat["id"]: i for i, cat in enumerate(coco.get("categories", [])[: len(names)])}
	else:
		category_id_to_idx, names = load_categories(coco)

	# Save classes to out_dir/classes.txt for reference
	ensure_dir(out_dir)
	with (out_dir / "classes.txt").open("w", encoding="utf-8") as f:
		for n in names:
			f.write(f"{n}\n")

	images_out = out_dir / "images" / split
	labels_out = out_dir / "labels" / split
	ensure_dir(images_out)
	ensure_dir(labels_out)

	id_to_image: Dict[int, Dict] = {img["id"]: img for img in coco.get("images", [])}

	for image_id, image_info in id_to_image.items():
		file_name = image_info["file_name"]
		src_img = images_dir / file_name
		if not src_img.exists():
			# try nested structure
			candidate = list(images_dir.rglob(file_name))
			if not candidate:
				continue
			src_img = candidate[0]

		dst_img = images_out / src_img.name
		if not dst_img.exists():
			ensure_dir(dst_img.parent)
			shutil.copy2(src_img, dst_img)

		# image size for normalization
		try:
			with Image.open(src_img) as im:
				w, h = im.size
		except Exception:
			# fallback using metadata if available
			w = int(image_info.get("width", 0) or 0)
			h = int(image_info.get("height", 0) or 0)
			if w == 0 or h == 0:
				continue

		anns = image_id_to_ann.get(image_id, [])
		yolo_lines: List[str] = []
		for ann in anns:
			if ann.get("iscrowd", 0) == 1:
				continue
			cat_id = ann["category_id"]
			if cat_id not in category_id_to_idx:
				continue
			cls_idx = category_id_to_idx[cat_id]
			bbox = ann["bbox"]  # xywh
			cx, cy, bw, bh = coco_to_yolo_bbox(bbox, w, h)
			# clip to [0,1]
			cx = float(np.clip(cx, 0.0, 1.0))
			cy = float(np.clip(cy, 0.0, 1.0))
			bw = float(np.clip(bw, 0.0, 1.0))
			bh = float(np.clip(bh, 0.0, 1.0))
			if bw <= 0.0 or bh <= 0.0:
				continue
			yolo_lines.append(f"{cls_idx} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

		label_path = labels_out / (dst_img.stem + ".txt")
		with label_path.open("w", encoding="utf-8") as f:
			if yolo_lines:
				f.write("\n".join(yolo_lines))
			else:
				# YOLOv5 expects empty file for no-obj images
				f.write("")


def main() -> None:
	parser = argparse.ArgumentParser(description="Convert COCO/FLIR annotations to YOLO format")
	parser.add_argument("--coco-json", type=str, required=True, help="Path to COCO annotations JSON for the split")
	parser.add_argument("--images-dir", type=str, required=True, help="Directory containing images referenced in JSON")
	parser.add_argument("--split", type=str, choices=["train", "val", "test"], required=True, help="Dataset split name")
	parser.add_argument("--out-dir", type=str, default="dataset", help="Root output directory for YOLO dataset")
	parser.add_argument("--classes", type=str, default="", help="Optional path to classes.txt to enforce class order")

	args = parser.parse_args()

	coco_path = Path(args.coco_json)
	images_dir = Path(args.images_dir)
	out_dir = Path(args.out_dir)
	classes_file = Path(args.classes) if args.classes else None

	with coco_path.open("r", encoding="utf-8") as f:
		coco = json.load(f)

	convert_split(coco, images_dir, out_dir, args.split, classes_file)


if __name__ == "__main__":
	main()
