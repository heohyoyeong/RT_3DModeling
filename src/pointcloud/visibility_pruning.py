"""Remove baseline points only on positive evidence of visible background."""
import json
from dataclasses import dataclass

import cv2
import numpy as np


def project(xyz, pose, camera):
    cam = xyz @ pose[:, :3].T + pose[:, 3]
    pix = cam @ camera.T
    return (pix[:, :2] / np.maximum(pix[:, 2:], 1e-8)).astype(np.float32), cam[:, 2]


def on_image(uv, z, shape, margin=3):
    h, w = shape
    return ((z > 0) & (uv[:, 0] >= margin) & (uv[:, 0] < w-1-margin)
            & (uv[:, 1] >= margin) & (uv[:, 1] < h-1-margin))


def patch_score(a, xy, b, uv, check_center=False):
    offsets = np.arange(-2, 3, dtype=np.float32)
    dx, dy = np.meshgrid(offsets, offsets)
    def samples(image, points):
        pixels = cv2.remap(image, points[:, 0:1]+dx.ravel(), points[:, 1:2]+dy.ravel(),
                           cv2.INTER_LINEAR).astype(np.float32)
        return pixels - pixels.mean(axis=1, keepdims=True)
    x, y = samples(a, xy), samples(b, uv)
    sx, sy = x.std(axis=1), y.std(axis=1)
    usable = (sx > 4) & (sy > 4)
    if check_center:
        middle = [6,7,8,11,12,13,16,17,18]
        # A small foreground feature must not disappear in a high patch-average score.
        usable &= np.max(np.abs(x[:,middle]-y[:,middle]),axis=1) < 10
    return np.where(usable, (x*y).mean(axis=1)/np.maximum(sx*sy, 1e-6), np.nan)


def observed_surfaces(depths, primary, fused, images, poses, cameras, graph, edges=None, track_labels=None):
    gray = {i: cv2.cvtColor(images[i], cv2.COLOR_RGB2GRAY) for i in depths}
    centers = {i: -poses[i][:, :3].T @ poses[i][:, 3] for i in depths}
    kernel = np.ones((5, 5), np.uint8)
    lower, interior = {}, {}
    for i, z in depths.items():
        lower[i] = cv2.erode(np.where(primary[i], z, 0), kernel, borderType=cv2.BORDER_CONSTANT,
                             borderValue=0)
        interior[i] = (lower[i] > 0) & (cv2.dilate(z, kernel) < 1.05*lower[i])
        if edges is not None:
            horizontal,vertical = edges[i]
            rim = horizontal|vertical
            rim[:,1:] |= horizontal[:,:-1]
            rim[1:] |= vertical[:-1]
            mixed = cv2.dilate(rim.astype(np.uint8),kernel)>0
            interior[i] &= ~mixed
            # The alternate close projection must not use a mixed depth either.
            lower[i][mixed] = 0

    evidence = {}
    flow = dict(winSize=(9,9), maxLevel=1, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    for i, depth in depths.items():
        partner = np.full(depth.shape, -1, np.int32)
        tracked = np.zeros((*depth.shape,2), np.float32)
        correlation = np.zeros_like(depth)
        protected = np.zeros_like(depth)
        # At an observed intensity contour coinciding with a depth discontinuity,
        # the rounded pixel can mix a thin foreground feature and background.
        edge = cv2.Canny(gray[i],40,100)>0
        contour = fused[i] & ~interior[i] & (cv2.dilate(edge.astype(np.uint8),kernel)>0)
        protected[contour] = depth[contour]
        # Corners localize a correspondence in both image dimensions.
        textured = cv2.cornerMinEigenVal(gray[i], blockSize=5) > (2/255)**2
        y,x = np.nonzero(fused[i] & textured)
        xy = np.column_stack((x,y)).astype(np.float32)
        rays = np.column_stack((xy,np.ones(len(x)))) @ np.linalg.inv(cameras[i]).T
        world = (rays*depth[y,x,None]-poses[i][:,3]) @ poses[i][:,:3]
        ref = world-centers[i]
        # Also look across the trajectory when the network's neighbors are too close.
        keys = list(depths)
        extra = [keys[t] for t in np.linspace(0,len(keys)-1,min(12,len(keys)),dtype=int)]
        for j in dict.fromkeys([*graph[i], *extra]):
            if j == i or j not in fused:
                continue
            uv, z = project(world, poses[j], cameras[j])
            ray = world-centers[j]
            angle_ok = np.abs((ref*ray).sum(1)) < np.cos(np.deg2rad(8))*np.linalg.norm(ref,axis=1)*np.linalg.norm(ray,axis=1)
            rows = np.flatnonzero(angle_ok & on_image(uv,z,depth.shape,6)
                                  & on_image(xy,depth[y,x],depth.shape,6) & (partner[y,x]<0))
            u,v = np.rint(uv[rows]).astype(int).T
            rows = rows[fused[j][v,u] & (np.abs(depths[j][v,u]-z[rows]) < .01*z[rows])]
            for start in range(0,len(rows),8192):
                r = rows[start:start+8192]
                a = xy[r].reshape(-1,1,2)
                b, good, _ = cv2.calcOpticalFlowPyrLK(gray[i],gray[j],a,uv[r,None,:].copy(),**flow)
                usable = good.ravel().astype(bool) & on_image(b[:,0],z[r],depth.shape,6)
                usable &= np.linalg.norm(b[:,0]-uv[r],axis=1) < .8
                if not usable.any():
                    continue
                r,a,b = r[usable],a[usable],b[usable]
                back, good, _ = cv2.calcOpticalFlowPyrLK(gray[j],gray[i],b,a.copy(),**flow)
                score = patch_score(gray[i],a[:,0],gray[j],b[:,0],check_center=True)
                u,v = np.rint(b[:,0]).astype(int).T
                match = good.ravel().astype(bool) & (np.linalg.norm(back[:,0]-a[:,0],axis=1)<.5)
                match &= fused[j][v,u] & (np.abs(depths[j][v,u]-z[r]) < .01*z[r]) & (score>.85)
                # Even at a depth edge, a matched foreground feature vetoes deletion.
                protected[y[r[match]],x[r[match]]] = depth[y[r[match]],x[r[match]]]
                proof = match & interior[i][y[r],x[r]] & interior[j][v,u] & (score>.90)
                if track_labels is not None:
                    label = track_labels[i][y[r],x[r]]
                    proof &= (label >= 0) & (label == track_labels[j][v,u])
                yy,xx = y[r[proof]],x[r[proof]]
                partner[yy,xx], tracked[yy,xx], correlation[yy,xx] = j,b[proof,0],score[proof]
        evidence[i] = partner, tracked, correlation, protected
    return evidence, lower, gray, centers


@dataclass
class RegionEvidence:
    background_bound: dict
    mask_ids: dict
    minimum: dict
    maximum: dict
    summary: dict


def region_backgrounds(paths, objects, depths, fused, baseline_points, primary, evidence, lower, gray, centers,
                       poses, cameras, graph, edges, track_labels=None):
    from region_measurements import footprints, matched_interiors

    protected = {i:entry[3] for i,entry in evidence.items()}
    targets,sources = footprints(paths,objects,depths,lower,protected,poses,cameras,track_labels)
    minimum, maximum, background, masks, scores = {}, {}, {}, {}, {}
    donor_id, donor_xy, clear_depth, clear_rim = {}, {}, {}, {}
    kernel = np.ones((5,5),np.uint8)
    for i,z in depths.items():
        minimum[i] = np.full_like(z,np.inf)
        maximum[i], scores[i] = np.zeros_like(z), np.zeros_like(z)
        donor_id[i] = np.full(z.shape,-1,np.int32)
        donor_xy[i] = np.zeros((*z.shape,2),np.float32)
        masks[i] = np.full((*z.shape,2),-1,np.int32)
        # A weak or missing local network depth is not evidence of occlusion.
        clear_depth[i] = cv2.erode(np.where(protected[i]>0,protected[i],np.inf),kernel)
        clear_rim[i] = np.ones(z.shape,bool)
        if edges is not None:
            dx,dy = edges[i]
            clear_rim[i] = cv2.dilate((dx|dy).astype(np.uint8),kernel)==0
    flow = dict(winSize=(9,9),maxLevel=1,flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    keys = list(depths)
    extra = [keys[t] for t in np.linspace(0,len(keys)-1,min(16,len(keys)),dtype=int)]
    for k,z in depths.items():
        if not sources[k]:
            continue
        textured = cv2.cornerMinEigenVal(gray[k],blockSize=5) > (2/255)**2
        y,x = np.nonzero(fused[k])
        keep = primary[k][y,x] & (lower[k][y,x]>0) & textured[y,x]
        y,x = y[keep],x[keep]
        xy = np.column_stack((x,y)).astype(np.float32)
        xyz = baseline_points[k][keep]
        measured_uv, measured_z = project(xyz,poses[k],cameras[k])
        localized = (np.linalg.norm(measured_uv-xy,axis=1)<.8) & (np.abs(measured_z-z[y,x])<.01*z[y,x])
        x,y,xy,xyz = x[localized],y[localized],xy[localized],xyz[localized]
        ray = xyz-centers[k]
        # Include all target views that use k, as well as wide-baseline pairs.
        for i in keys:
            if i==k or not targets[i] or not (k in graph[i] or i in graph[k] or k in extra or i in extra):
                continue
            uv, tz = project(xyz,poses[i],cameras[i])
            other = xyz-centers[i]
            separated = np.abs((ray*other).sum(1)) < np.cos(np.deg2rad(8))*np.linalg.norm(ray,axis=1)*np.linalg.norm(other,axis=1)
            rows = np.flatnonzero(separated & on_image(uv,tz,z.shape,6) & on_image(xy,z[y,x],z.shape,6))
            u,v = np.rint(uv[rows]).astype(int).T
            ok = clear_rim[i][v,u] & (clear_depth[i][v,u]>=.98*tz[rows])
            rows,u,v = rows[ok],u[ok],v[ok]
            if not len(rows):
                continue
            regions = matched_interiors(sources[k],targets[i],z.shape,x[rows],y[rows],u,v,
                                        same_track=track_labels is not None)
            indices = np.flatnonzero(regions[:,0]>=0)
            for start in range(0,len(indices),8192):
                idx = indices[start:start+8192]
                r = rows[idx]
                a = xy[r,None,:]
                b,good,_ = cv2.calcOpticalFlowPyrLK(gray[k],gray[i],a,uv[r,None,:].copy(),**flow)
                # The observation must localize to the very pixel used as a ray.
                hit = good.ravel().astype(bool) & on_image(b[:,0],tz[r],z.shape,6)
                hit &= np.linalg.norm(b[:,0]-uv[r],axis=1)<.8
                hit &= (np.rint(b[:,0])==np.column_stack((u[idx],v[idx]))).all(1)
                if not hit.any():
                    continue
                r,idx,a,b = r[hit],idx[hit],a[hit],b[hit]
                back,good,_ = cv2.calcOpticalFlowPyrLK(gray[i],gray[k],b,a.copy(),**flow)
                observed = np.column_stack((u[idx],v[idx])).astype(np.float32)
                score = patch_score(gray[i],observed,gray[k],a[:,0],check_center=True)
                hit = good.ravel().astype(bool) & (np.linalg.norm(back[:,0]-a[:,0],axis=1)<.5) & (score>.90)
                rr,idx,score = r[hit],idx[hit],score[hit]
                xx,yy = u[idx],v[idx]
                np.minimum.at(minimum[i],(yy,xx),tz[rr])
                np.maximum.at(maximum[i],(yy,xx),tz[rr])
                # Keep one traceable pair per ray. Distinct observed layers are
                # retained in min/max and lead to abstention below.
                pixel = yy*z.shape[1]+xx
                order = np.lexsort((-score,pixel))
                _,first = np.unique(pixel[order],return_index=True)
                take = order[first]
                take = take[score[take]>scores[i][yy[take],xx[take]]]
                xx,yy = xx[take],yy[take]
                donor_id[i][yy,xx] = k
                donor_xy[i][yy,xx] = xy[rr[take]]
                masks[i][yy,xx] = regions[idx[take],::-1]
                scores[i][yy,xx] = score[take]

    reports = {}
    for i,(partner,tracked,correlation,_) in evidence.items():
        seen = donor_id[i]>=0
        # A contradictory directly tracked surface also makes the ray ambiguous.
        direct = seen & (partner>=0)
        if track_labels is not None:
            # A continuous, confident local layer can contradict an imported depth
            # even when the local photograph has too little texture for optical flow.
            smooth = (lower[i]>0) & (cv2.dilate(depths[i],kernel)<1.05*lower[i])
            direct |= seen & smooth
        minimum[i][direct] = np.minimum(minimum[i][direct],depths[i][direct])
        maximum[i][direct] = np.maximum(maximum[i][direct],depths[i][direct])
        ambiguous = seen & (maximum[i] > 1.03*minimum[i])
        use = seen & ~ambiguous & (partner<0)
        partner[use],tracked[use],correlation[use] = donor_id[i][use],donor_xy[i][use],scores[i][use]
        partner[ambiguous] = -1
        masks[i][~use] = -1
        background[i] = np.where(use,.98*minimum[i],lower[i])
        reports[i] = dict(verified_pixels=int(seen.sum()),added_rays=int(use.sum()),
                          ambiguous_pixels=int(ambiguous.sum()))
    return RegionEvidence(background,masks,minimum,maximum,reports)


def classify(origin, points, evidence, lower, gray, centers, poses, cameras, regions=None, track_labels=None):
    """Three separated observer rays, with distinct corroborating image pairs."""
    n = len(points)
    observers = np.full((n,3),-1,np.int32)
    partners = observers.copy()
    xy = np.zeros((n,3,2),np.int32)
    background_uv = np.zeros((n,3,2),np.float32)
    proof_z = np.zeros((n,3,2),np.float32)
    scores = np.zeros_like(proof_z)
    mask_ids = np.full((n,3,2),-1,np.int32)
    transferred = np.zeros((n,3),bool)
    count = np.zeros(n,np.int8)
    veto = np.zeros(n,bool)
    directions = np.zeros((n,3,3),np.float32)
    for j,(partner,tracked,correlation,foreground) in evidence.items():
        uv, z = project(points,poses[j],cameras[j])
        rows = np.flatnonzero(on_image(uv,z,foreground.shape) & ~veto)
        u,v = np.rint(uv[rows]).astype(int).T
        if track_labels is not None:
            nearest_observed = np.full(len(rows),np.inf,np.float32)
        # Include subpixel projection uncertainty when looking for an actual surface.
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                visible_depth = foreground[v+dy,u+dx]
                veto[rows] |= np.abs(visible_depth-z[rows]) < .02*z[rows]
                if track_labels is not None:
                    nearest_observed = np.minimum(nearest_observed,np.where(visible_depth>0,visible_depth,np.inf))
        if regions is None and j == origin:
            continue
        bg_map = lower[j] if regions is None else regions.background_bound[j]
        if regions is not None:
            low = regions.minimum[j][v,u]
            high = regions.maximum[j][v,u]
            # Positive evidence for the candidate surface overrides negative votes.
            veto[rows] |= (low <= 1.02*z[rows]) & (high >= .98*z[rows])
        bg = bg_map[v,u]
        far = ~veto[rows] & (count[rows]<3) & (partner[v,u]>=0) & (bg>1.05*z[rows])
        if track_labels is not None:
            far &= (track_labels[j][v,u]>=0) & (nearest_observed >= .98*bg)
        if j==origin:
            far &= regions.mask_ids[j][v,u,0]>=0
        rows,u,v = rows[far],u[far],v[far]
        ray = centers[j]-points[rows]
        ray /= np.maximum(np.linalg.norm(ray,axis=1,keepdims=True),1e-12)
        independent = (np.abs((directions[rows]*ray[:,None]).sum(2)) < np.cos(np.deg2rad(15))).all(axis=1)
        rows,u,v,ray = rows[independent],u[independent],v[independent],ray[independent]
        confirmations = partner[v,u]
        for k in np.unique(confirmations):
            if k == origin:
                continue
            use = (confirmations==k) & ~(np.isin(observers[rows],[j,k]) | np.isin(partners[rows],[j,k])).any(axis=1)
            r,xx,yy = rows[use],u[use],v[use]
            if not len(r):
                continue
            near_uv, near_z = project(points[r],poses[k],cameras[k])
            far_uv = tracked[yy,xx]
            visible = on_image(near_uv,near_z,foreground.shape)
            visible &= np.linalg.norm(near_uv-far_uv,axis=1)>5
            if track_labels is not None:
                bx,by = np.rint(far_uv).astype(int).T
                visible &= track_labels[j][yy,xx] == track_labels[k][by,bx]
            # If the competing close projection is hidden, this pair is ambiguous.
            a,b = np.rint(near_uv[visible]).astype(int).T
            close_bound = lower[k][b,a]
            clear_ray = (close_bound>0) & (close_bound >= .98*near_z[visible])
            if track_labels is not None:
                # A strong local surface at the alternative near projection is ambiguous.
                clear_ray &= close_bound > 1.02*near_z[visible]
            visible[np.flatnonzero(visible)] = clear_ray
            idx = np.flatnonzero(visible)
            if not len(idx):
                continue
            close_score = patch_score(gray[j],np.column_stack((xx[idx],yy[idx])).astype(np.float32),
                                      gray[k],near_uv[idx])
            far_score = correlation[yy[idx],xx[idx]]
            clear = far_score > close_score+.15
            ix = idx[clear]
            rr = r[ix]
            slot = count[rr]
            observers[rr,slot],partners[rr,slot] = j,k
            xy[rr,slot] = np.column_stack((xx[ix],yy[ix]))
            background_uv[rr,slot] = far_uv[ix]
            proof_z[rr,slot] = np.column_stack((z[rr],bg_map[yy[ix],xx[ix]]))
            scores[rr,slot] = np.column_stack((close_score[clear],far_score[clear]))
            if regions is not None:
                mask_ids[rr,slot] = regions.mask_ids[j][yy[ix],xx[ix]]
                transferred[rr,slot] = mask_ids[rr,slot,0]>=0
            if track_labels is not None:
                bx,by = np.rint(far_uv[ix]).astype(int).T
                mask_ids[rr,slot] = np.column_stack((track_labels[j][yy[ix],xx[ix]],track_labels[k][by,bx]))
            directions[rr,slot] = ray[use][ix]
            count[rr] += 1
    remove = (count==3) & ~veto
    return remove, dict(observer=observers[remove],partner=partners[remove],observer_xy=xy[remove],
                        partner_background_xy=background_uv[remove],candidate_and_background_min_z=proof_z[remove],
                        candidate_and_background_ncc=scores[remove],observer_and_donor_mask_ids=mask_ids[remove],
                        region_depth_transferred=transferred[remove])


def prune(xyz, colors, normals, depths, primary, images, poses, cameras, frame_ids, graph, cache,
          edges=None, region_paths=None, objects=None, tracked=False):
    # Fusion appends in raster order. Freeze all baseline masks before pruning any frame.
    audit = cache / "free_space_deletions"
    audit.mkdir(exist_ok=True)
    fused = {}
    for i in frame_ids:
        image = cv2.imread(str(cache/f"{i:06d}_fused.png"),cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise OSError(cache/f"{i:06d}_fused.png")
        fused[i] = image != 0
    track_labels = None
    if tracked:
        track_labels = {}
        for i in frame_ids:
            with np.load(region_paths[i]) as archive:
                track_labels[i] = archive["core_ids"]
    evidence, lower, gray, centers = observed_surfaces(
        {i:depths[i] for i in frame_ids}, primary,fused,images,poses,cameras,graph,edges,track_labels)
    regions = None
    if region_paths is not None:
        baseline_points = dict(zip(frame_ids,xyz))
        fused_pixels = {i:np.flatnonzero(fused[i]) for i in frame_ids}
        regions = region_backgrounds(region_paths,objects,{i:depths[i] for i in frame_ids},
                                     fused,baseline_points,primary,evidence,lower,gray,centers,poses,cameras,graph,
                                     edges,track_labels)
    summary = {}
    for index,i in enumerate(frame_ids):
        y,x = np.nonzero(fused[i])
        points = xyz[index]
        if len(x) != len(points):
            raise ValueError(f"Baseline raster and points disagree in frame {i}")
        remove = np.zeros(len(points),bool)
        records = []
        for start in range(0,len(points),8192):
            sl = slice(start,start+8192)
            remove[sl], record = classify(i,points[sl],evidence,lower,gray,centers,poses,cameras,regions,track_labels)
            if remove[sl].any():
                records.append(record)
        summary[i] = {"baseline":len(points),"removed":int(remove.sum())}
        if not records:
            continue
        record = {key:np.concatenate([r[key] for r in records]) for key in records[0]}
        if regions is not None:
            transferred = record["region_depth_transferred"]
            used_regions = record["observer_and_donor_mask_ids"][:,:,0]>=0
            summary[i]["removed_with_region_evidence"] = int(used_regions.any(axis=1).sum())
            summary[i]["removed_with_transferred_depth"] = int(transferred.any(axis=1).sum())
            donor_xyz = np.full((*transferred.shape,3),np.nan,np.float64)
            for donor in np.unique(record["partner"][transferred]):
                used = transferred & (record["partner"]==donor)
                px,py = record["partner_background_xy"][used].astype(int).T
                donor_rows = np.searchsorted(fused_pixels[donor],py*fused[donor].shape[1]+px)
                donor_xyz[used] = baseline_points[donor][donor_rows]
            record["region_donor_xyz"] = donor_xyz
        np.savez_compressed(audit/f"{i:06d}.npz", origin=i, xyz=points[remove],
                            origin_xy=np.column_stack((x[remove],y[remove])),**record)
        keep = ~remove
        xyz[index],colors[index],normals[index] = points[keep],colors[index][keep],normals[index][keep]
        accepted = fused[i].copy()
        accepted[y[remove],x[remove]] = False
        for name in ("fused","recovered"):
            path = cache/f"{i:06d}_{name}.png"
            mask = accepted
            if name == "recovered":
                recovered = cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
                if recovered is None:
                    raise OSError(path)
                mask = accepted & (recovered>0)
            if not cv2.imwrite(str(path),mask.astype(np.uint8)*255):
                raise OSError(path)
    baseline = sum(row["baseline"] for row in summary.values())
    removed = sum(row["removed"] for row in summary.values())
    report = dict(baseline=baseline, removed=removed, retained=baseline-removed, frames=summary,
                  image_size_hw=list(next(iter(depths.values())).shape),
                  coordinates="registered depth raster (x,y); camera Z in registration units")
    if regions is not None:
        report["region_evidence"] = regions.summary
        report["region_mask_cache"] = {i:str(region_paths[i].name) for i in frame_ids}
    if tracked:
        report["mask_ids"] = "SAM2 video track IDs in observer and partner"
        report["registered_masks"] = "../tracked_regions"
    (audit/"summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(f"[실측 배경 검증] {baseline:,}점 중 {removed:,}점 제외 / {audit}",flush=True)
