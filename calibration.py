"""Calibration tools; all world coordinates in millimetres."""
import cv2, numpy as np, json, math
from pathlib import Path

def lens_calibrate(images, square=30., pattern=(9,6)):
    obj=np.zeros((pattern[0]*pattern[1],3),np.float32)
    obj[:,:2]=np.mgrid[0:pattern[0],0:pattern[1]].T.reshape(-1,2)*square
    objects=[]; corners=[]; size=None
    for im in images:
        gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); s=gray.shape[::-1]
        if size is not None and s!=size: raise ValueError('Mixed image sizes')
        ok,c=cv2.findChessboardCornersSB(gray,pattern)
        if ok: size=s; objects.append(obj.copy()); corners.append(c)
    if len(corners)<15: raise ValueError('Need at least 15 successful checkerboard views')
    rms,K,D,rv,tv=cv2.calibrateCamera(objects,corners,size,None,None)
    return dict(K=K.tolist(),D=D.tolist(),size=list(size),rms=float(rms),views=len(corners),square_mm=square)

def pose_calibrate(lens, world, pixels):
    w=np.asarray(world,np.float64); p=np.asarray(pixels,np.float64)
    if len(w)<8 or w.shape!=(len(p),3) or np.linalg.matrix_rank(w-w.mean(0))<3: raise ValueError('Need 8 or more noncoplanar measured points')
    K=np.array(lens['K']); D=np.array(lens['D']); ok,r,t=cv2.solvePnP(w,p,K,D,flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok: raise ValueError('Pose failed')
    R=cv2.Rodrigues(r)[0]; projected=cv2.projectPoints(w,r,t,K,D)[0].reshape(-1,2)
    if np.any((w@R.T+t.ravel())[:,2]<=0): raise ValueError('Points behind camera')
    return dict(rvec=r.tolist(),tvec=t.tolist(),rms=float(np.sqrt(np.mean(np.sum((projected-p)**2,axis=1)))))

def ball_position(lens, contour, diameter, pose=None):
    # Sphere silhouette rays form a cone. Fit its axis and angular radius.
    pts=np.asarray(contour,np.float64).reshape(-1,1,2)
    xy=cv2.undistortPoints(pts,np.array(lens['K']),np.array(lens['D'])).reshape(-1,2)
    rays=np.column_stack((xy,np.ones(len(xy)))); rays/=np.linalg.norm(rays,axis=1)[:,None]
    _,_,v=np.linalg.svd(rays-rays.mean(0),full_matrices=False); axis=v[-1]; axis*=np.sign(axis@rays.mean(0)); cos=float(np.mean(rays@axis)); sin=math.sqrt(max(0,1-cos*cos))
    if sin<1e-6: raise ValueError('Degenerate silhouette')
    cam=axis*(diameter/2/sin); result={'camera_mm':cam.tolist(),'range_mm':float(np.linalg.norm(cam))}
    if pose:
        R=cv2.Rodrigues(np.array(pose['rvec']))[0]; result['world_mm']=(R.T@(cam-np.array(pose['tvec']).ravel())).tolist()
    return result

def fit_ball(frame, box):
    x,y,x2,y2=map(float,box); cx=(x+x2)/2; cy=(y+y2)/2; r=(x2-x+y2-y)/4
    if r<10: return None
    h,w=frame.shape[:2]; a=max(0,int(cx-1.35*r)); b=max(0,int(cy-1.35*r)); c=min(w,int(cx+1.35*r)); d=min(h,int(cy+1.35*r))
    if a==0 or b==0 or c==w or d==h: return None
    gray=cv2.cvtColor(frame[b:d,a:c],cv2.COLOR_BGR2GRAY); edges=cv2.Canny(cv2.GaussianBlur(gray,(5,5),0),50,120)
    yy,xx=np.nonzero(edges); pts=np.column_stack((xx+a,yy+b)).astype(float); dist=np.linalg.norm(pts-[cx,cy],axis=1); pts=pts[(dist>.75*r)&(dist<1.2*r)]
    if len(pts)<30: return None
    # Robust radial fit with deterministic random samples.
    rng=np.random.default_rng(7); best=None
    for _ in range(100):
        q=pts[rng.choice(len(pts),3,replace=False)]; A=2*(q[1:]-q[0]); B=np.sum(q[1:]**2,axis=1)-np.sum(q[0]**2)
        try: center=np.linalg.solve(A,B)
        except np.linalg.LinAlgError: continue
        rad=np.linalg.norm(q[0]-center)
        if not .75*r<rad<1.2*r or np.linalg.norm(center-[cx,cy])>.25*r: continue
        err=np.abs(np.linalg.norm(pts-center,axis=1)-rad); inliers=pts[err<max(1.5,.025*r)]
        if len(inliers)<30: continue
        angles=np.arctan2(inliers[:,1]-center[1],inliers[:,0]-center[0]); coverage=len(np.unique(np.floor((angles+np.pi)/(2*np.pi)*24).astype(int)%24))
        score=(coverage,len(inliers))
        if best is None or score>best[0]: best=(score,inliers)
    if best is None or best[0][0]<18: return None
    q=best[1]; A=np.column_stack((2*q,np.ones(len(q)))); sol=np.linalg.lstsq(A,np.sum(q*q,axis=1),rcond=None)[0]; center=sol[:2]; rad=math.sqrt(max(0,sol[2]+center@center)); rms=float(np.sqrt(np.mean((np.linalg.norm(q-center,axis=1)-rad)**2)))
    if rms>max(1.5,.025*rad): return None
    return center,rad,rms,q
