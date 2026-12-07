"""Sequential, timestamp-aware regression runner. Run with existing ShotLab venv."""
import argparse,csv,time
from pathlib import Path
import cv2
from tracking import Tracker
from adaptive import detect_seed,color_seed

def main():
    p=argparse.ArgumentParser();p.add_argument('video');p.add_argument('--timestamps',required=True);p.add_argument('--confidence',type=float,default=.25);p.add_argument('--imgsz',type=int,default=640);p.add_argument('--baseline',action='store_true');p.add_argument('--output',default='offline_results.csv');p.add_argument('--fp32',action='store_true');a=p.parse_args()
    import torch
    from ultralytics import YOLO
    device=0 if torch.cuda.is_available() else 'cpu';half=device==0 and not a.fp32
    model=YOLO(str(Path(__file__).with_name('yolo11n.pt')))
    with open(a.timestamps) as f: ts=[float(r['host_monotonic_seconds']) for r in csv.DictReader(f)]
    cap=cv2.VideoCapture(a.video);tracker=Tracker();last=-1e9;n=accepted=0;start=time.perf_counter()
    try:
        with open(a.output,'w',newline='') as f:
            log=csv.writer(f);log.writerow(['frame','elapsed_seconds','accepted','state','reason','ai_attempted','ai_found','confidence','threshold','input_size','cx_px','cy_px','diameter_px','rms_px','coverage'])
            for i,t in enumerate(ts):
                ok,frame=cap.read()
                if not ok:raise RuntimeError(f'Video ended at frame {i}; timestamp count {len(ts)}')
                attempted=tracker.state!='TRACKING' or t-last>=.15;seed=None;score=threshold=size=''
                if attempted:
                    seed,score,threshold,size=detect_seed(model,frame,tracker,a.confidence,device,half,a.imgsz,not a.baseline);last=t
                fit=tracker.update(frame,t,seed,color_seed(frame,tracker.box) if not a.baseline and seed is None and tracker.state=='LOST' else None)
                values=['']*5
                if fit is not None:
                    c,r,rms,pts,cov=fit;values=[*c,2*r,rms,cov];accepted+=1
                log.writerow([i+1,t-ts[0],int(fit is not None),tracker.state,tracker.reason,int(attempted),int(seed is not None),score,threshold,size,*values]);n+=1
                if n%100==0:print(f'{n}/{len(ts)} frames',flush=True)
            if cap.read()[0]:raise RuntimeError('Video has more frames than timestamp CSV')
    finally:cap.release()
    print(f'{accepted}/{n} accepted; processing {n/max(.001,time.perf_counter()-start):.1f} FPS; {a.output}')
if __name__=='__main__':main()
