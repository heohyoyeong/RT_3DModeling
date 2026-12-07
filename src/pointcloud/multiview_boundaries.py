"""Confirm local SAM2 boundaries using the same observed SfM tracks across views."""
from collections import defaultdict
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from scipy.spatial import cKDTree
import torch


def proposal_cache(images, folder, model_id, device):
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2_hf

    folder.mkdir(parents=True, exist_ok=True)
    generator = None
    paths = {}
    for frame, rgb in images.items():
        digest = hashlib.sha256(f"nested_crops_v1|{model_id}|{rgb.shape}".encode())
        digest.update(np.ascontiguousarray(rgb))
        path = folder / f"{frame:06d}_{digest.hexdigest()}.npz"
        paths[frame] = path
        if path.is_file():
            continue
        if generator is None:
            model = build_sam2_hf(model_id, device=str(device)).eval()
            generator = SAM2AutomaticMaskGenerator(model, points_per_batch=8, crop_n_layers=1,
                                                    crop_n_points_downscale_factor=2)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            proposals = generator.generate(rgb)
        h,w = rgb.shape[:2]
        packed = np.empty((len(proposals),h,(w+7)//8), np.uint8)
        for index, proposal in enumerate(proposals):
            packed[index] = np.packbits(proposal.pop("segmentation"),axis=1)
        with NamedTemporaryFile(dir=folder,suffix=".npz",delete=False) as tmp:
            pending = Path(tmp.name)
        try:
            np.savez_compressed(pending,masks=packed,shape=[h,w],
                                crop_xywh=np.asarray([p["crop_box"] for p in proposals],np.int32).reshape(-1,4),
                                stability=np.asarray([p["stability_score"] for p in proposals],np.float32))
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
    return paths


def track_cuts(frame, objects, pose, camera, depth, reliable, packed):
    """Locate a single mask crossing between two nearby, observed track interiors."""
    ids = np.array(sorted(objects), np.int64)
    xyz = np.asarray([objects[k] for k in ids]).reshape(-1,3)
    cam = xyz @ pose[:,:3].T + pose[:,3]
    proj = cam @ camera.T
    uv = proj[:,:2]/np.maximum(proj[:,2:],1e-8)
    h,w = depth.shape
    on = (cam[:,2]>0) & (uv>=1).all(1) & (uv<=[w-2,h-2]).all(1)
    rows = np.flatnonzero(on)
    x,y = np.rint(uv[rows]).astype(int).T
    # Track IDs here are actual observations. Veto a hidden track whenever
    # there is reliable nearer depth at its current projected position.
    rows = rows[~(reliable[y,x] & (depth[y,x]<.97*cam[rows,2]))]
    uv, z, ids = uv[rows], cam[rows,2], ids[rows]
    pairs = cKDTree(uv).query_pairs(max(10.,min(h,w)*.08),output_type="ndarray")
    if not len(pairs):
        return
    a,b = pairs.T
    x,y = np.rint(uv).astype(int).T
    line = np.linspace(0,1,33)
    kernel = np.ones((3,3),np.uint8)
    for mask_id, bits in enumerate(packed):
        mask = np.unpackbits(bits,axis=1,count=w)
        inside = cv2.erode(mask,kernel)[y,x] != 0
        outside = cv2.dilate(mask,kernel)[y,x] == 0
        use = (inside[a]&outside[b]) | (outside[a]&inside[b])
        left,right = a[use],b[use]
        pixels = uv[left,None,:] + line[None,:,None]*(uv[right]-uv[left])[:,None,:]
        xx,yy = np.rint(pixels).astype(int).transpose(2,0,1)
        transitions = np.diff(mask[yy,xx].astype(np.int8),axis=1) != 0
        for row in np.flatnonzero(transitions.sum(1)==1):
            step = transitions[row].argmax()
            fraction = (step+.5)/32
            l,r = left[row],right[row]
            # Convert screen fraction to a common parameter along the 3D segment.
            t = fraction*z[l]/((1-fraction)*z[r]+fraction*z[l])
            pos = np.rint(pixels[row,step:step+2].mean(0)).astype(int)
            yield (int(ids[l]),int(ids[r])), (frame,mask_id,t,tuple(pos.tolist()))


def confirmed_boundaries(images, depths, reliable, objects, poses, cameras, opts, cache):
    tracked = opts.get("tracking_run") is not None
    if tracked:
        from tracked_regions import registered_regions
        paths = registered_regions(opts["tracking_run"], opts["tracking_registration"], cameras,
                                   depths, cache/"tracked_regions")
    else:
        paths = proposal_cache(images,cache.parent.parent/"sam2_regions"/"overlapping",
                               opts["region_model"],torch.device("cuda",opts["gpu_index"]))
    cuts = defaultdict(list)
    track_ids = {}
    centers = {i:-poses[i][:,:3].T@poses[i][:,3] for i in images}
    for i,path in paths.items():
        with np.load(path) as data:
            if tracked:
                track_ids[i] = data["ids"]
            for key, observation in track_cuts(i,objects[i],poses[i],cameras[i],depths[i],reliable[i],data["masks"]):
                cuts[key].append(observation)
    confirmed = defaultdict(lambda: defaultdict(set))
    for (left,right), observations in cuts.items():
        i = observations[0][0]
        p,q = objects[i][left],objects[i][right]
        for frame,mask_id,t,pixel in observations:
            world = (1-t)*p+t*q
            ray = centers[frame]-world
            for other,other_mask,s,_ in observations:
                if other == frame or abs(t-s)>.15:
                    continue
                if tracked and track_ids[frame][mask_id] != track_ids[other][other_mask]:
                    continue
                other_ray = centers[other]-world
                if abs(ray@other_ray) < np.cos(np.deg2rad(15))*np.linalg.norm(ray)*np.linalg.norm(other_ray):
                    confirmed[frame][mask_id].add(pixel)
                    break

    # Each edge marks a transition between adjacent pixels (right or down).
    edges = {}
    folder = cache/"region_boundaries"
    folder.mkdir(exist_ok=True)
    for i,path in paths.items():
        h,w = depths[i].shape
        horizontal,vertical = np.zeros((2,h,w),bool)
        preview = images[i].copy()
        with np.load(path) as data:
            for k,bits in enumerate(data["masks"]):
                mask = np.unpackbits(bits,axis=1,count=w)
                dx = mask[:,:-1] != mask[:,1:]
                dy = mask[:-1] != mask[1:]
                preview[:,:-1][dx] = (255,173,0)
                preview[:-1][dy] = (255,173,0)
                if k not in confirmed[i]:
                    continue
                local = np.zeros((h,w),np.uint8)
                for pixel in confirmed[i][k]:
                    cv2.circle(local,pixel,5,1,-1)
                horizontal[:,:-1] |= dx & local[:,:-1].astype(bool)
                vertical[:-1] |= dy & local[:-1].astype(bool)
        edges[i] = horizontal,vertical
        preview[horizontal|vertical] = (0,255,80)
        if not cv2.imwrite(str(folder/f"{i:06d}.png"),cv2.cvtColor(preview,cv2.COLOR_RGB2BGR)):
            raise OSError(folder)
    return edges, paths


def crosses_boundary(edges, x, y, uv):
    """Trace the short round-trip reprojection between the two pixel cells."""
    horizontal,vertical = edges
    h,w = horizontal.shape
    dx,dy = uv[:,0]-x,uv[:,1]-y
    crossed = np.zeros(len(x),bool)
    prev_x,prev_y = x,y
    # Caller has already required a round-trip error below two pixels.
    for step in (.25,.5,.75,1.):
        xx = np.clip(np.rint(x+step*dx).astype(int),0,w-1)
        yy = np.clip(np.rint(y+step*dy).astype(int),0,h-1)
        col,row = np.minimum(prev_x,xx),np.minimum(prev_y,yy)
        crossed |= (prev_x!=xx) & (horizontal[prev_y,col] | horizontal[yy,col])
        crossed |= (prev_y!=yy) & (vertical[row,prev_x] | vertical[row,xx])
        prev_x,prev_y = xx,yy
    return crossed
