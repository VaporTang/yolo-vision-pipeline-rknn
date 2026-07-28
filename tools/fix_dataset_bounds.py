import os
import json
import glob
from pathlib import Path

def fix_bounds(dataset_dir):
    json_files = glob.glob(os.path.join(dataset_dir, "*.json"))
    fixed_count = 0
    
    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            img_width = data.get('imageWidth', 0)
            img_height = data.get('imageHeight', 0)
            
            needs_fix = False
            for shape in data.get('shapes', []):
                for i, pt in enumerate(shape.get('points', [])):
                    x, y = pt[0], pt[1]
                    
                    if x < 0:
                        pt[0] = 0.0
                        needs_fix = True
                    elif x > img_width:
                        pt[0] = float(img_width)
                        needs_fix = True
                        
                    if y < 0:
                        pt[1] = 0.0
                        needs_fix = True
                    elif y > img_height:
                        pt[1] = float(img_height)
                        needs_fix = True
                        
            if needs_fix:
                with open(json_file, 'w', encoding='utf-8') as f:
                    # Maintain LabelMe style JSON formatting
                    json.dump(data, f, indent=2, ensure_ascii=False)
                print(f"Fixed bounds for: {Path(json_file).name}")
                fixed_count += 1
                
        except Exception as e:
            print(f"Error processing {Path(json_file).name}: {e}")
            
    print(f"\nSuccessfully fixed {fixed_count} files with out-of-bounds coordinates.")

if __name__ == "__main__":
    fix_bounds(r"c:\Users\VaporTang\Documents\GitHub\yolo-vision-pipeline-rknn\datasets\unlabeled\batch_20260726_01")
