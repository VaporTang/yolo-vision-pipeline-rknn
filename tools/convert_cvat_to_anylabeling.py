import os
import glob
import xml.etree.ElementTree as ET
import json
import shutil

def convert_voc_to_xanylabeling(xml_dir, images_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    # Move images to output_dir
    images = glob.glob(os.path.join(images_dir, '*.*'))
    for img_path in images:
        shutil.move(img_path, os.path.join(output_dir, os.path.basename(img_path)))
        
    # Convert XMLs to JSONs
    xml_files = glob.glob(os.path.join(xml_dir, '*.xml'))
    for xml_file in xml_files:
        tree = ET.parse(xml_file)
        root = tree.getroot()
        
        filename = root.find('filename').text
        size_node = root.find('size')
        width = int(size_node.find('width').text) if size_node is not None else 0
        height = int(size_node.find('height').text) if size_node is not None else 0
        
        shapes = []
        for obj in root.findall('object'):
            label = obj.find('name').text
            bndbox = obj.find('bndbox')
            xmin = float(bndbox.find('xmin').text)
            ymin = float(bndbox.find('ymin').text)
            xmax = float(bndbox.find('xmax').text)
            ymax = float(bndbox.find('ymax').text)
            
            shapes.append({
                "label": label,
                "text": "",
                "points": [[xmin, ymin], [xmax, ymax]],
                "group_id": None,
                "shape_type": "rectangle",
                "flags": {}
            })
            
        json_data = {
            "version": "0.3.3",
            "flags": {},
            "shapes": shapes,
            "imagePath": filename,
            "imageData": None,
            "imageHeight": height,
            "imageWidth": width
        }
        
        json_filename = os.path.splitext(filename)[0] + '.json'
        with open(os.path.join(output_dir, json_filename), 'w', encoding='utf-8') as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)

if __name__ == '__main__':
    xml_dir = r'datasets/cvat_extracted/xml'
    images_dir = r'datasets/cvat_extracted/images'
    output_dir = r'datasets/unlabeled/cvat_dataset'
    convert_voc_to_xanylabeling(xml_dir, images_dir, output_dir)
    print(f"Converted {len(glob.glob(os.path.join(xml_dir, '*.xml')))} files.")
