"""Shared class palette and readable video annotations; detection coordinates stay unchanged."""
import math

NAMES=['pedestrian','people','bicycle','car','van','truck','tricycle','awning-tricycle','bus','motor']
PALETTE=['#FFE600','#FF7A00','#00E676','#00E5FF','#B44DFF','#FF3030','#FF3DB8','#B8FF00','#2979FF','#FFFFFF']

def style_options(font=20, line=3, limit=30, legend=True):
    font=int(font);line=int(line);limit=int(limit)
    if font not in (13,18,20,24,28) or line not in (2,3,4,5) or limit not in (0,15,30,60):
        raise ValueError('Tùy chọn hiển thị không hợp lệ.')
    return dict(font=13,line=2,limit=0,legend=bool(legend))

def footer_layout(width,style):
    font=max(16,round(style['font']*max(1,width/960)))
    columns=max(1,min(5,width//260))
    row=font+12
    height=(math.ceil(10/columns)+1)*row+16 if style['legend'] else 0
    return font,columns,row,height

def bgr(index):
    h=PALETTE[index].lstrip('#');return tuple(int(h[i:i+2],16) for i in (4,2,0))

def render(frame,detections,labels=True,style=None,track_ids=None):
    import cv2
    style=style or style_options()
    height,width=frame.shape[:2]
    font_px,columns,row,footer=footer_layout(width,style)
    image=cv2.copyMakeBorder(frame,0,footer,0,0,cv2.BORDER_CONSTANT,value=(32,26,20))
    face=cv2.FONT_HERSHEY_SIMPLEX
    ordered=list(detections)
    shown=len(ordered) if labels else 0
    box_thickness=max(2,round(width/960*2.5))
    label_scale=max(.5,width/960*.62)
    label_thickness=max(1,round(width/960))
    padding=max(3,round(width/960*4))
    for index,(x1,y1,x2,y2,score,cls) in enumerate(ordered):
        x,y=max(0,int(x1)),max(0,int(y1));color=bgr(int(cls))
        cv2.rectangle(image,(x,y),(int(x2),int(y2)),(10,10,10),box_thickness+2,cv2.LINE_AA)
        cv2.rectangle(image,(x,y),(int(x2),int(y2)),color,box_thickness,cv2.LINE_AA)
        track_id=track_ids[index] if track_ids is not None else None
        if labels or track_id is not None:
            parts=([f'ID {track_id}'] if track_id is not None else [])+([f'{NAMES[int(cls)]} {score:.2f}'] if labels else [])
            text=' | '.join(parts)
            (w,h),baseline=cv2.getTextSize(text,face,label_scale,label_thickness)
            bw=min(width,w+padding*3);bh=h+baseline+padding*2
            left=max(0,min(x,width-bw))
            top=y-bh-2 if y>=bh+2 else min(height-bh,int(y2)+2)
            top=max(0,top)
            cv2.rectangle(image,(left,top),(left+bw,top+bh),(18,18,18),-1)
            cv2.rectangle(image,(left,top),(left+padding,top+bh),color,-1)
            cv2.putText(image,text,(left+padding*2,top+padding+h),face,label_scale,(255,255,255),label_thickness,cv2.LINE_AA)
    scale=font_px/22
    text_thickness=max(1,round(font_px/16))
    if footer:
        title=f'CLASS COLORS | Labels: {shown}/{len(ordered)} | All boxes shown'
        cv2.putText(image,title,(12,height+font_px+6),face,scale*.8,(235,235,235),text_thickness,cv2.LINE_AA)
        cell=width/columns
        for i,name in enumerate(NAMES):
            x=int((i%columns)*cell)+12;y=height+row+12+(i//columns)*row
            cv2.rectangle(image,(x,y),(x+16,y+16),bgr(i),-1)
            cv2.putText(image,name,(x+24,y+font_px-2),face,scale*.85,(245,245,245),text_thickness,cv2.LINE_AA)
    return image
