"""Silhouette candidates, temporal gating and measured-only output."""
import cv2
import numpy as np
import math

def fit(frame,box):
    x,y,X,Y=map(float,box); c=np.array([(x+X)/2,(y+Y)/2]); r=(X-x+Y-y)/4
    if r<10: return None,'too_small'
    h,w=frame.shape[:2]; a,b=np.maximum(0,np.floor(c-1.6*r)).astype(int); d,e=np.minimum([w,h],np.ceil(c+1.6*r)).astype(int)
    if d-a<10 or e-b<10: return None,'outside_frame'
    roi=frame[b:e,a:d]; lab=cv2.cvtColor(roi,cv2.COLOR_BGR2LAB).astype(np.float32)
    lab=cv2.GaussianBlur(lab,(5,5),0); ang=np.arange(96)*2*np.pi/96; dirs=np.c_[np.cos(ang),np.sin(ang)]
    radii=np.linspace(.55*r,1.45*r,max(32,min(180,int(r))))
    grid=c-[a,b]+dirs[:,None,:]*radii[None,:,None]; mx,my=grid[:,:,0].astype('float32'),grid[:,:,1].astype('float32')
    samples=cv2.remap(lab,mx,my,cv2.INTER_LINEAR); delta=np.linalg.norm(samples[:,2:]-samples[:,:-2],axis=2); delta=delta*np.exp(-.5*((radii[1:-1]/r-1)/.25)**2)
    # Keep multiple local maxima, allowing a weak outer edge to beat a strong seam by consensus.
    peaks=(delta[:,1:-1]>=delta[:,:-2])&(delta[:,1:-1]>=delta[:,2:]); scores=np.where(peaks,delta[:,1:-1],0); ix=np.argsort(scores,axis=1)[:,-3:]; rows=np.repeat(np.arange(96),3); cols=ix.ravel(); valid=scores[rows,cols]>3
    pts=grid[rows[valid],cols[valid]+2]+[a,b]; ray=rows[valid]; inside=(pts[:,0]>2)&(pts[:,0]<w-3)&(pts[:,1]>2)&(pts[:,1]<h-3); pts,ray=pts[inside],ray[inside]
    if len(pts)<36:return None,'weak_edges'
    rng=np.random.default_rng(12); best=None; bestscore=-1; tol=max(1.8,.018*r)
    for _ in range(180):
        q=pts[rng.choice(len(pts),3,replace=False)]
        try: center=np.linalg.solve(2*(q[1:]-q[0]),np.sum(q[1:]**2,axis=1)-np.sum(q[0]**2))
        except np.linalg.LinAlgError:continue
        rad=np.linalg.norm(q[0]-center)
        if not .70*r<rad<1.32*r or np.linalg.norm(center-c)>.32*r:continue
        err=np.abs(np.linalg.norm(pts-center,axis=1)-rad); order=np.argsort(err); chosen=order[err[order]<tol]; _,idx=np.unique(ray[chosen],return_index=True); chosen=chosen[idx]
        score=len(chosen)-15*abs(rad/r-1)-12*np.linalg.norm(center-c)/r
        if score>bestscore:bestscore=score;best=chosen
    if best is None or len(best)<40:return None,'no_consensus'
    q=pts[best]; sol=np.linalg.lstsq(np.c_[2*q,np.ones(len(q))],np.sum(q*q,axis=1),rcond=None)[0]; center=sol[:2]; rad=math.sqrt(max(0,sol[2]+center@center)); rms=float(np.sqrt(np.mean((np.linalg.norm(q-center,axis=1)-rad)**2)))
    bins=np.unique(((np.arctan2(q[:,1]-center[1],q[:,0]-center[0])+np.pi)*24/(2*np.pi)).astype(int)%24); coverage=len(bins)/24
    if coverage<.75:return None,'coverage'
    if rms>tol or np.linalg.norm(center-c)>.32*r or not .70*r<rad<1.32*r:return None,'geometry'
    if center[0]-rad<1 or center[1]-rad<1 or center[0]+rad>w-2 or center[1]+rad>h-2:return None,'clipped_ball'
    return (center,rad,rms,q,coverage),'accepted'

class Tracker:
    def __init__(self):self.reset()
    def reset(self):
        self.box=None;self.trail=[];self.state='SEARCHING';self.reason='no_ball';self.last=None;self.seed_time=None;self.hits=0;self.kf=None;self.misses=0
    def update(self,frame,t,seed=None,assist=None):
        dt=t-self.last if self.last is not None else 0;self.last=t
        if dt<0 or dt>.5:self.reset();self.last=t;dt=0
        pred=None
        if self.kf is not None:
            self.kf.transitionMatrix=np.eye(6,dtype=np.float32);self.kf.transitionMatrix[:3,3:]=np.eye(3,dtype=np.float32)*dt
            pred=self.kf.predict().ravel()[:3];pred[2]=max(10,pred[2])
        if seed is not None:self.seed_time=t;box=np.asarray(seed,float)
        elif pred is not None and self.seed_time is not None and t-self.seed_time<1.2:
            c=pred[:2];r=pred[2];box=np.r_[c-r,c+r]
        else:self.reset();self.last=t;return None
        self.box=box;result,reason=fit(frame,box)
        if result is None and seed is None and assist is not None and self.seed_time is not None and t-self.seed_time<1.2:
            result,reason=fit(frame,assist)
        if result is not None:
            c,r,*_=result
            if pred is not None and (abs(r-pred[2])>max(8,pred[2]*(.18+2*dt)) or np.linalg.norm(c-pred[:2])>max(20,pred[2]*(.45+8*dt))):result=None;reason='temporal_gate'
        if result is None:
            self.misses+=1;self.reason=reason;self.state='LOST' if self.kf is not None else 'ACQUIRING';self.hits=0
            if self.misses>=3:self.kf=None;self.box=None;self.trail=[]
            return None
        c,r,*_=result;z=np.array([*c,r],np.float32).reshape(3,1)
        if self.kf is None:
            self.kf=cv2.KalmanFilter(6,3);self.kf.measurementMatrix=np.c_[np.eye(3),np.zeros((3,3))].astype(np.float32);self.kf.processNoiseCov=np.diag([4,4,2,400,400,100]).astype(np.float32);self.kf.measurementNoiseCov=np.eye(3,dtype=np.float32)*4;self.kf.errorCovPost=np.diag([10,10,10,10000,10000,1000]).astype(np.float32);self.kf.statePost=np.r_[z.ravel(),[0,0,0]].astype(np.float32).reshape(6,1)
        else:self.kf.correct(z)
        self.misses=0;self.hits+=1;self.box=np.r_[c-r,c+r];self.state='TRACKING' if self.hits>=2 else 'ACQUIRING';self.reason='accepted' if self.hits>=2 else 'confirming'
        if self.hits<2:return None
        self.trail=(self.trail+[tuple(np.round(c).astype(int))])[-20:];return result
