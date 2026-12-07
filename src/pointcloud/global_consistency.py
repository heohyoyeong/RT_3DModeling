"""Object-independent, direction-balanced silhouette validation before voxel fusion."""
import numpy as np
import cv2


def direction_groups(ids, poses, center, angle):
    groups=[]; seeds=[]
    for i in sorted(ids):
        p=poses[i]; v=-p[:,:3].T@p[:,3]-center
        n=np.linalg.norm(v)
        if n<1e-10: continue
        v=v/n
        sims=np.array(seeds)@v if seeds else np.empty(0)
        if len(sims) and sims.max()>=np.cos(np.deg2rad(angle)):
            groups[int(sims.argmax())].append(i)
        else:
            seeds.append(v); groups.append([i])
    return groups


def global_filter(points, poses, K, load, ids, opts):
    """Reject only repeated, strong background evidence. Unknown is not background."""
    center=np.median(points,axis=0)
    groups=direction_groups(ids,poses,center,opts['direction_deg'])
    n=len(points); outside=np.zeros(n,np.uint16); seen=np.zeros(n,np.uint16)
    details=[]
    for group in groups:
        # Uniformly sample the available times, not just consecutive frames.
        count=min(len(group),opts['views_per_direction'])
        chosen=[group[k] for k in np.linspace(0,len(group)-1,count,dtype=int)]
        bg=np.zeros(n,np.uint8); fg=np.zeros(n,np.uint8)
        for i in chosen:
            _,mask=load(i); h,w=mask.shape
            if not mask.any(): continue
            dist=cv2.distanceTransform((~mask).astype(np.uint8),cv2.DIST_L2,5)
            P=poses[i]
            for start in range(0,n,65536):
                end=min(n,start+65536); cam=points[start:end]@P[:,:3].T+P[:,3]
                ids0=np.flatnonzero(cam[:,2]>1e-8)
                if not len(ids0): continue
                pix=cam[ids0]@K.T; uv=np.rint(pix[:,:2]/pix[:,2:]).astype(np.int64)
                x,y=uv.T; valid=(x>=0)&(x<w)&(y>=0)&(y<h)
                x,y=x[valid],y[valid]; ix=start+ids0[valid]
                bg[ix]+=dist[y,x]>opts['mask_margin_px']; fg[ix]+=mask[y,x]
        # Require at least two independent frames in a direction; abstain on disagreement.
        needed=max(2,int(np.ceil(count*opts['direction_consensus'])))
        negative=(bg>=needed)&(fg==0); positive=(fg>=needed)
        outside+=negative; seen+=negative|positive
        details.append(dict(frames=chosen,negative=int(negative.sum()),positive=int(positive.sum())))
    fraction=outside/np.maximum(seen,1)
    reject=(outside>=opts['min_negative_directions'])&(fraction>=opts['min_negative_fraction'])
    return ~reject,dict(groups=len(groups),samples=n,rejected=int(reject.sum()),directions=details),outside,seen
