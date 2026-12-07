import cv2
import numpy as np

def detect_seed(model, frame, tracker, conf, device, half, imgsz=640, adaptive=True):
    # Same-frame predictions; lower confidence only when reacquiring.
    recovering=tracker.state!='TRACKING'
    threshold=min(conf,.15) if adaptive and recovering else conf
    size=max(imgsz,960) if adaptive and recovering else imgsz
    result=model.predict(frame,classes=[32],conf=threshold,imgsz=size,device=device,half=half,verbose=False)[0]
    boxes=result.boxes.xyxy.cpu().numpy(); scores=result.boxes.conf.cpu().numpy()
    if not len(boxes): return None,0.,threshold,size
    rank=scores.copy()
    if tracker.box is not None:
        b=tracker.box; c=(b[:2]+b[2:])/2; r=max(10,np.mean(b[2:]-b[:2])/2)
        rank-=.2*np.minimum(3,np.linalg.norm((boxes[:,:2]+boxes[:,2:])/2-c,axis=1)/r)
    i=int(np.argmax(rank)); return boxes[i],float(scores[i]),threshold,size

def color_seed(frame, previous):
    # Only assist a recently AI-confirmed track; never initialize from color alone.
    if previous is None:return None
    h,w=frame.shape[:2]; c=(previous[:2]+previous[2:])/2; r=np.mean(previous[2:]-previous[:2])/2
    x,y=np.maximum(0,c-2.5*r).astype(int); X,Y=np.minimum([w,h],c+2.5*r).astype(int)
    if X<=x or Y<=y:return None
    hsv=cv2.cvtColor(frame[y:Y,x:X],cv2.COLOR_BGR2HSV)
    mask=cv2.inRange(hsv,(0,55,35),(32,255,255)); mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    candidates=[]
    for q in contours:
        (u,v),rr=cv2.minEnclosingCircle(q); center=np.array([u+x,v+y]); area=cv2.contourArea(q)
        if .7*r<rr<1.35*r and area/(np.pi*rr*rr)>.65 and np.linalg.norm(center-c)<r:
            candidates.append((np.linalg.norm(center-c),np.r_[center-rr,center+rr]))
    return min(candidates,key=lambda a:a[0])[1] if candidates else None
