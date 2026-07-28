import os
import json
import glob
from pathlib import Path

def check_dataset(dataset_dir):
    print(f"Checking dataset in: {dataset_dir}")
    
    jpg_files = set(glob.glob(os.path.join(dataset_dir, "*.jpg")))
    json_files = set(glob.glob(os.path.join(dataset_dir, "*.json")))
    
    jpg_stems = {Path(p).stem for p in jpg_files}
    json_stems = {Path(p).stem for p in json_files}
    
    missing_json = jpg_stems - json_stems
    if missing_json:
        print(f"[Warning] Found {len(missing_json)} images without JSON annotations:")
        for stem in list(missing_json)[:5]:
            print(f"  - {stem}.jpg")
        if len(missing_json) > 5:
            print("  ...")
            
    missing_jpg = json_stems - jpg_stems
    if missing_jpg:
        print(f"[Warning] Found {len(missing_jpg)} JSON annotations without images:")
        for stem in list(missing_jpg)[:5]:
            print(f"  - {stem}.json")
        if len(missing_jpg) > 5:
            print("  ...")
            
    empty_annotations = []
    invalid_json = []
    out_of_bounds = []
    missing_label = []
    
    labels_count = {}
    
    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            shapes = data.get('shapes', [])
            if not shapes:
                empty_annotations.append(Path(json_file).name)
                
            img_width = data.get('imageWidth', 0)
            img_height = data.get('imageHeight', 0)
            
            for shape in shapes:
                label = shape.get('label')
                if not label:
                    missing_label.append(Path(json_file).name)
                else:
                    labels_count[label] = labels_count.get(label, 0) + 1
                    
                points = shape.get('points', [])
                for pt in points:
                    if pt[0] < 0 or pt[0] > img_width or pt[1] < 0 or pt[1] > img_height:
                        out_of_bounds.append((Path(json_file).name, label, pt))
                        break # Only report once per shape
                        
        except Exception as e:
            invalid_json.append((Path(json_file).name, str(e)))
            
    if invalid_json:
        print(f"\n[Error] Found {len(invalid_json)} invalid JSON files:")
        for fname, err in invalid_json:
            print(f"  - {fname}: {err}")
            
    if empty_annotations:
        print(f"\n[Warning] Found {len(empty_annotations)} JSON files with empty shapes (no annotations):")
        for fname in empty_annotations[:10]:
            print(f"  - {fname}")
        if len(empty_annotations) > 10:
            print(f"  ... and {len(empty_annotations) - 10} more.")
            
    if missing_label:
        print(f"\n[Error] Found {len(set(missing_label))} JSON files with missing labels for some shapes.")
        
    if out_of_bounds:
        print(f"\n[Warning] Found {len(out_of_bounds)} shapes with points out of image bounds:")
        for fname, label, pt in out_of_bounds[:5]:
            print(f"  - {fname} (label: {label}, point: {pt})")
        if len(out_of_bounds) > 5:
            print(f"  ... and {len(out_of_bounds) - 5} more.")
            
    print("\n--- Summary ---")
    print(f"Total images: {len(jpg_files)}")
    print(f"Total annotations: {len(json_files)}")
    print(f"Labels distribution:")
    for label, count in sorted(labels_count.items(), key=lambda x: x[1], reverse=True):
        print(f"  - {label}: {count}")

if __name__ == "__main__":
    check_dataset(r"c:\Users\VaporTang\Documents\GitHub\yolo-vision-pipeline-rknn\datasets\unlabeled\batch_20260726_01")
