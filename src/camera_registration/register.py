"""Sparse keyframe reconstruction and two-sided video tracking in one coordinate system."""
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pycolmap as pc


def register(frames, masks, opts):
    side=int(opts['max_side'])
    @lru_cache(maxsize=5)
    def image(i):
        bgr=cv2.imread(str(frames[i]))
        if bgr is None: raise OSError(frames[i])
        h,w=bgr.shape[:2]; scale=min(1.,side/max(h,w))
        return cv2.resize(bgr,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)

    step=int(opts['anchor_step'])
    anchors=sorted(set(range(0,len(frames),step))|{len(frames)-1})
    with TemporaryDirectory(prefix='table_sfm_') as tmp:
        root=Path(tmp); images=root/'images'; images.mkdir(); sparse=root/'sparse'; sparse.mkdir()
        db=str(root/'sfm.db')
        for i in anchors:
            if not cv2.imwrite(str(images/f'{i:06d}.png'),image(i)): raise OSError(images)
        pc.extract_features(database_path=db,image_path=str(images),camera_mode=pc.CameraMode.SINGLE,
                            camera_model='SIMPLE_RADIAL',device=pc.Device.cpu)
        # Zero-padded image names sort in capture order. Do not introduce a
        # shortcut across the orbit through similar-looking legs or panels.
        pairs = pc.SequentialPairingOptions()
        pairs.overlap = int(opts["neighbor_anchors"])
        pairs.quadratic_overlap = False
        pairs.loop_detection = False
        pc.match_sequential(database_path=db, pairing_options=pairs, device=pc.Device.cpu)
        models=pc.incremental_mapping(db,str(images),str(sparse))
        if not models: raise RuntimeError('키프레임 정합 실패')
        model=max(models.values(),key=lambda m:m.num_reg_images())
    poses={}; tracks={}; ids3={}; scores={}; observations={}
    for im in model.images.values():
        if not im.has_pose: continue
        i=int(Path(im.name).stem); poses[i]=im.cam_from_world().matrix().copy()
        obs=[p for p in im.points2D if p.has_point3D()]
        # COLMAP pixel centres start at 0.5, OpenCV centres at 0.
        uv=np.asarray([p.xy for p in obs],np.float32).reshape(-1,2)-.5
        ids3[i]=np.asarray([p.point3D_id for p in obs],np.int64)
        xyz=np.asarray([model.points3D[k].xyz for k in ids3[i]],np.float64).reshape(-1,3)
        tracks[i]=(uv,xyz)
        observations[i]=(uv,xyz)
    if len(poses)<3: raise RuntimeError('동일 좌표계에 등록된 키프레임 부족')
    cam=next(iter(model.cameras.values())); K=cam.calibration_matrix().copy(); K[:2,2]-=.5
    dist=np.array([cam.params[3],0.,0.,0.])
    fixed=sorted(poses)
    def extend(anchor,targets, direct=False):
        uv,xyz=tracks[anchor]; prev=cv2.cvtColor(image(anchor),cv2.COLOR_BGR2GRAY)
        for i in targets:
            curr=cv2.cvtColor(image(i),cv2.COLOR_BGR2GRAY)
            if len(uv)<12: break
            nxt,ok,_=cv2.calcOpticalFlowPyrLK(prev,curr,uv,None)
            if nxt is None: break
            back,ok2,_=cv2.calcOpticalFlowPyrLK(curr,prev,nxt,None)
            if back is None: break
            keep=(ok.ravel()>0)&(ok2.ravel()>0)&(np.linalg.norm(back-uv,axis=1)<1.2)
            uv,xyz,prev=nxt[keep],xyz[keep],curr
            if len(uv)<12: break
            good,r,t,inliers=cv2.solvePnPRansac(xyz,uv,K,dist,iterationsCount=150,reprojectionError=2.5)
            if not good or inliers is None or len(inliers)<max(12,.45*len(uv)): continue
            ix=inliers.ravel()
            # An isolated long-baseline flow match cannot bridge missing anchors.
            if direct and abs(i-anchor)>step:
                continue
            if len(ix)>scores.get(i,0):
                poses[i]=np.column_stack([cv2.Rodrigues(r)[0],t]); scores[i]=len(ix)
                observations[i]=(uv,xyz)
    for j,i in enumerate(fixed):
        extend(i,range(i+1,fixed[j+1] if j+1<len(fixed) else len(frames)))
        extend(i,range(i-1,fixed[j-1] if j else -1,-1))
    # A broken chain still gets a direct attempt from the closest registered anchor.
    for i in sorted(set(range(len(frames)))-poses.keys()):
        extend(min(fixed,key=lambda k:abs(i-k)),[i],direct=True)
    objects={}
    for i in fixed:
        uv,xyz=tracks[i]; h,w=image(i).shape[:2]
        if not masks:
            objects[i] = dict(zip(map(int, ids3[i]), xyz))
            continue
        mask=cv2.imread(str(masks[i]),0)
        if mask is None: raise OSError(masks[i])
        mask=cv2.resize(mask,(w,h),interpolation=cv2.INTER_NEAREST)
        x,y=np.rint(uv).astype(int).T
        good=(x>=0)&(x<w)&(y>=0)&(y<h)&(mask[y.clip(0,h-1),x.clip(0,w-1)]>127)
        objects[i]={int(k):p for k,p in zip(ids3[i][good],xyz[good])}
    return poses,K,dist,objects,image,observations,model


def main():
    import sys
    import time
    from tempfile import NamedTemporaryFile
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common.data_io import settings, segmented_frames
    from camera_registration.cross_view import validate

    cfg, output = settings()
    frames, masks, key = segmented_frames(output)
    opts = cfg["registration"]
    if opts["backend"]!="video_sfm" or not 2<=opts["anchor_step"]<=30 or not 320<=opts["max_side"]<=960:
        raise ValueError("Invalid registration settings")
    start = time.perf_counter()
    poses, K, dist, objects, image, tracks, model = register(frames,masks,opts)
    ids = sorted(poses)
    data = dict(ids=ids,w2c=np.stack([poses[i] for i in ids]),K=K,distortion=dist,
                anchors=sorted(objects),image_hw=image(ids[0]).shape[:2],video_key=key,
                seconds=time.perf_counter()-start)
    for i, points in objects.items():
        data[f"ids_{i}"] = np.asarray(list(points),np.int64)
        data[f"points_{i}"] = np.asarray(list(points.values()),np.float64).reshape(-1,3)
    for i,(uv,xyz) in tracks.items():
        data[f"uv_{i}"], data[f"xyz_{i}"] = uv,xyz
    folder = output / "camera_registration"
    folder.mkdir(exist_ok=True)
    if masks:
        validate(folder, frames, masks, image, model, objects, poses, K, dist, opts, key)
    else:
        sparse = list(model.points3D.values())
        data["scene_xyz"] = np.array([p.xyz for p in sparse])
        data["scene_rgb"] = np.array([p.color for p in sparse], dtype=np.uint8)
    # Keep the native sparse model and the viewer poses in one atomic artifact.
    with TemporaryDirectory(prefix="colmap_export_") as tmp:
        model.write(tmp)
        for path in Path(tmp).glob("*.bin"):
            data["colmap_" + path.stem] = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    with NamedTemporaryFile(dir=folder,suffix=".npz",delete=False) as temp:
        pending = Path(temp.name)
    try:
        np.savez_compressed(pending,**data)
        pending.replace(folder / "registration.npz")
    finally:
        pending.unlink(missing_ok=True)
    print(f"[정합] {len(ids)}/{len(frames)} / {folder / 'registration.npz'}",flush=True)


if __name__ == "__main__":
    main()
