"""Read the existing YOLO ground truth for a selected local validation image."""
import math

def read_ground_truth(path,width,height):
    if not path.is_file():
        return dict(available=False,reason='Ảnh không có file nhãn chuẩn.')
    rows=set()
    try:
        for line in path.read_text(encoding='utf-8').splitlines():
            if not line.strip():continue
            row=tuple(float(v) for v in line.split())
            if len(row)!=5 or not all(math.isfinite(v) for v in row):raise ValueError()
            cls,x,y,w,h=row
            if not (cls.is_integer() and 0<=cls<10 and 0<=x<=1 and 0<=y<=1 and 0<w<=1 and 0<h<=1):raise ValueError()
            rows.add(row)
        boxes=[]
        for cls,x,y,w,h in sorted(rows):
            boxes.append([(x-w/2)*width,(y-h/2)*height,(x+w/2)*width,(y+h/2)*height,int(cls)])
        return dict(available=True,boxes=boxes,n_objects=len(boxes),label_file=path.name)
    except (ValueError,OSError):
        return dict(available=False,reason='Không đánh giá: file nhãn không đọc được hoặc sai định dạng.')
