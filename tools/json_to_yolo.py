import os
import glob
import json

def convert_json_to_yolo(images_dir, labels_dir):
    os.makedirs(labels_dir, exist_ok=True)
    json_files = glob.glob(os.path.join(images_dir, '*.json'))
    
    count = 0
    valid_shapes = 0
    for j_file in json_files:
        with open(j_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        img_w = data.get('imageWidth')
        img_h = data.get('imageHeight')
        if not img_w or not img_h:
            continue
            
        basename = os.path.splitext(os.path.basename(j_file))[0]
        txt_path = os.path.join(labels_dir, basename + '.txt')
        
        shapes = data.get('shapes', [])
        yolo_lines = []
        for shape in shapes:
            if shape.get('label') != 'steel ball':
                continue
            
            points = shape.get('points', [])
            if len(points) >= 2:
                xs = [p[0] for p in points]
                ys = [p[1] for p in points]
                xmin = min(xs)
                ymin = min(ys)
                xmax = max(xs)
                ymax = max(ys)
                
                # Normalize
                x_center = (xmin + xmax) / 2.0 / img_w
                y_center = (ymin + ymax) / 2.0 / img_h
                w = (xmax - xmin) / img_w
                h = (ymax - ymin) / img_h
                
                # Clamp between 0 and 1
                x_center = max(0.0, min(1.0, x_center))
                y_center = max(0.0, min(1.0, y_center))
                w = max(0.0, min(1.0, w))
                h = max(0.0, min(1.0, h))
                
                yolo_lines.append(f"0 {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}")
                valid_shapes += 1
                
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(yolo_lines) + ('\n' if yolo_lines else ''))
        count += 1
        
    print(f"Converted {count} JSON files to YOLO txt files in {labels_dir}")
    print(f"Total valid 'steel ball' shapes converted: {valid_shapes}")

if __name__ == "__main__":
    images_dir = r"datasets/raw/images"
    labels_dir = r"datasets/raw/labels"
    convert_json_to_yolo(images_dir, labels_dir)
