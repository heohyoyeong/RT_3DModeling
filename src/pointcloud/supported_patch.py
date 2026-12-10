"""Local planar support from frozen multiview-fused samples on one camera raster."""
import numpy as np
from scipy.spatial import Delaunay, QhullError


def local_surface(points, xy, labels, camera, mask):
    """Return camera-Z and camera-facing unit normals inside supported triangles."""
    height, width = labels.shape
    output = np.zeros((height, width), np.float32)
    normals = np.zeros((height, width, 3), np.float32)
    points = np.asarray(points, dtype=np.float64)
    xy = np.asarray(xy, dtype=np.int32)
    if not len(xy):
        return output, normals
    x, y = xy.T
    inside = ((x >= 0) & (x < width) & (y >= 0) & (y < height)
              & np.isfinite(points).all(axis=1) & (points[:, 2] > 0))
    points, xy = points[inside], xy[inside]
    x, y = xy.T
    ids = labels[y, x]
    eligible = (ids >= 0) & mask[y, x]
    if np.count_nonzero(eligible) < 4:
        return output, normals
    points, xy, ids = points[eligible], xy[eligible], ids[eligible]

    # Select one actual sample nearest the center of each locally smooth 3x3
    # cell. At depth jumps keep all samples so neither layer is silently lost.
    cell = (xy[:, 1]//3) * ((width + 2)//3) + xy[:, 0]//3
    centered = np.square(xy % 3 - 1).sum(axis=1)
    order = np.lexsort((centered, cell, ids))
    xy, points, ids, cell = xy[order], points[order], ids[order], cell[order]
    starts = np.r_[0, np.flatnonzero((np.diff(cell) != 0) | (np.diff(ids) != 0)) + 1]
    z = points[:, 2]
    discontinuous = np.maximum.reduceat(z, starts) > 1.01 * np.minimum.reduceat(z, starts)
    keep = np.repeat(discontinuous, np.diff(np.r_[starts, len(z)]))
    keep[starts] = True
    xy, points, ids = xy[keep], points[keep], ids[keep]
    inv_k = np.linalg.inv(camera)
    regions, starts, counts = np.unique(ids, return_index=True, return_counts=True)
    for label, start, count in zip(regions, starts, counts):
        if count < 4:
            continue
        uv = xy[start:start+count]
        xyz = points[start:start+count]
        try:
            triangulation = Delaunay(uv)
        except QhullError:
            continue
        face = triangulation.simplices
        pixels, vertices = uv[face], xyz[face]
        edge = pixels[:,[1,2,0]] - pixels
        pixel_lengths = np.linalg.norm(edge, axis=2)
        edge2 = np.square(pixel_lengths.max(axis=1))
        twice_area = abs(edge[:,0,0]*edge[:,1,1] - edge[:,0,1]*edge[:,1,0])
        usable = (edge2 <= 32**2) & (twice_area >= np.maximum(4., .06*edge2))

        # A fourth point alone can validate a fictitious ramp across a step.
        # Permit slanted sheets, but reject abrupt jumps across short edges.
        vz = vertices[:,:,2]
        relative_step = abs(vz - vz[:,[1,2,0]]) / np.minimum(vz, vz[:,[1,2,0]])
        focal = min(camera[0,0], camera[1,1])
        usable &= (relative_step <= np.minimum(.07, .006 + 2.5*pixel_lengths/focal)).all(axis=1)
        normal = np.cross(vertices[:,1]-vertices[:,0], vertices[:,2]-vertices[:,0])
        length = np.linalg.norm(normal, axis=1)
        normal /= np.maximum(length, 1e-12)[:, None]
        offset = (normal*vertices[:,0]).sum(axis=1)
        usable &= (length > 1e-12) & (abs(offset) > 1e-10)
        # Do not bridge a silhouette or an interior hole of the tracked region.
        # A 2D simplex containing a foreign/unknown raster cell cannot supply depth.
        low, high = uv.min(axis=0), uv.max(axis=0)
        yy, xx = np.mgrid[low[1]:high[1]+1, low[0]:high[0]+1]
        yy, xx = yy.ravel(), xx.ravel()
        simplex = triangulation.find_simplex(np.column_stack((xx, yy)))
        exists = simplex >= 0
        foreign = exists & (labels[yy, xx] != label)
        usable[np.unique(simplex[foreign])] = False

        # The triangle interpolates three points exactly. Require another
        # triangle across a shared edge to predict its unshared sample, in both
        # directions, and to agree on the surface orientation.
        verified = np.zeros(len(face), bool)
        for side in range(3):
            left = np.flatnonzero(usable & (triangulation.neighbors[:,side] >= 0))
            right = triangulation.neighbors[left,side]
            pair_ok = usable[right] & (abs((normal[left]*normal[right]).sum(axis=1)) >= .9063)
            for a, b in ((left, right), (right, left)):
                dot = np.einsum("ni,nki->nk", normal[a], vertices[b])
                # Relative predicted camera-Z error at the three measured rays.
                pair_ok &= (abs(dot-offset[a,None]) <= .01*abs(dot)).all(axis=1)
            verified[left[pair_ok]] = True

        take = exists & mask[yy, xx] & (labels[yy, xx] == label) & verified[simplex.clip(min=0)]
        if not take.any():
            continue
        yq, xq, idx = yy[take], xx[take], simplex[take]
        rays = np.column_stack((xq, yq, np.ones(len(xq)))) @ inv_k.T
        denominator = (rays * normal[idx]).sum(axis=1)
        zq = np.divide(offset[idx], denominator, out=np.zeros_like(denominator),
                       where=abs(denominator) > 1e-10)
        good = (zq > 0) & np.isfinite(zq)
        output[yq[good], xq[good]] = zq[good]
        toward_camera = -np.sign(denominator[good])[:,None]
        normals[yq[good], xq[good]] = normal[idx[good]] * toward_camera
    return output, normals



def _directions(center, points):
    rays = center - points
    return rays / np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-12)


def _verify(frame, xy, points, normals, labels, patches, tracks, depths, poses, cameras, centers, cfg):
    from sam2_fusion import project, independent_add

    minimum = max(2, cfg['region_min_independent_views'])
    cosine = np.cos(np.deg2rad(max(15., cfg['min_angle_deg'])))
    nz = np.cos(np.deg2rad(10))
    slots = np.zeros((len(points),minimum,3), np.float32)
    votes = np.zeros(len(points), np.uint8)
    seen = []
    ref_ray = _directions(centers[frame], points)
    ref_z = points @ poses[frame][2,:3] + poses[frame][2,3]
    for other in sorted(patches, key=lambda j: abs(j-frame)):
        if other == frame:
            continue
        remaining = np.flatnonzero(votes < minimum)
        if not len(remaining):
            break
        p = poses[other]
        k = cameras[other]
        projected, expected = project(points[remaining], p, k)
        h,w = depths[other].shape
        visible = ((expected > 0) & (projected[:,0] >= 0) & (projected[:,0] <= w-1)
                   & (projected[:,1] >= 0) & (projected[:,1] <= h-1))
        rows = remaining[visible]
        x,y = np.rint(projected[visible]).astype(np.int32).T
        src_z, src_normal, measured = patches[other]
        z = src_z[y,x]
        center_z = measured[y,x]
        agree = ((tracks[other].core[y,x] == labels[rows]) & (center_z > 0)
                 & (abs(center_z-expected[visible]) < .01*expected[visible]))
        rows,x,y,z = rows[agree],x[agree],y[agree],z[agree]
        if not len(rows):
            continue
        rays = _directions(centers[other],points[rows])
        dot = (ref_ray[rows]*rays).sum(1)
        normal_cam = normals[rows] @ p[:,:3].T
        anchored = ((z>0) & (abs(z-expected[visible][agree]) < .01*expected[visible][agree])
                    & (abs((src_normal[y,x]*normal_cam).sum(1)) > nz))
        # A witness without enough final vertices can still measure the patch.
        # Test its center and four surrounding camera rays against the plane
        # fixed by the reference's final points. Do not cross a region boundary.
        local = points[rows] @ p[:,:3].T + p[:,3]
        offset = (local*normal_cam).sum(1)
        interior = (x>=2) & (x<w-2) & (y>=2) & (y<h-2)
        inverse = np.linalg.inv(k)
        for dx,dy in ((-2,0),(2,0),(0,-2),(0,2)):
            xx,yy = (x+dx).clip(0,w-1),(y+dy).clip(0,h-1)
            pixel_ray = np.column_stack((xx,yy,np.ones(len(xx)))) @ inverse.T
            residual = abs(measured[yy,xx]*(normal_cam*pixel_ray).sum(1)-offset)
            interior &= ((tracks[other].core[yy,xx]==labels[rows]) & (measured[yy,xx]>0)
                         & (residual < .01*abs(offset)))
        aligned = anchored | ((z == 0) & interior)
        # Return the other camera's measured pixel to the original photograph.
        pixels = np.column_stack((x,y,np.ones(len(rows))))
        observed = measured[y,x]
        back = ((pixels @ np.linalg.inv(k).T)*observed[:,None] - p[:,3]) @ p[:,:3]
        uv, back_z = project(back,poses[frame],cameras[frame])
        # A reference between two cameras has a short baseline to each even
        # when those cameras observe the patch from distinctly different angles.
        # Check transverse parallax in this image, and independence between the
        # two actual witnesses below. A pure rotation cannot supply another vote.
        focal = np.sqrt(k[0,0]*k[1,1])
        parallax_px = focal * np.sqrt(np.maximum(0.,1.-dot**2))
        accepted = ((dot>0) & (parallax_px>=4.) & aligned & (abs(back_z-ref_z[rows]) < .01*ref_z[rows])
                    & (np.linalg.norm(uv-xy[rows],axis=1)<2))
        hit = rows[accepted]
        if not len(hit):
            continue
        if minimum > 2:
            # For a stricter configured quorum, every counted witness is anchored.
            take = accepted & anchored
            independent_add(slots,votes,rows[take],rays[take],cosine)
            continue
        # Keep all earlier witnesses: keeping only the first one can discard
        # a valid left/right baseline when the first view is near its midpoint.
        anchor_hit = np.zeros(len(points),bool)
        anchor_hit[rows[accepted & anchored]] = True
        for prior, valid, prior_anchor in seen:
            common = hit[valid[hit] & (prior_anchor[hit] | anchor_hit[hit]) & (votes[hit]<minimum)]
            a = _directions(centers[prior],points[common])
            b = _directions(centers[other],points[common])
            dot_ab = (a*b).sum(1)
            votes[common[(dot_ab>0) & (dot_ab<cosine)]] = minimum
        valid = np.zeros(len(points),bool)
        valid[hit] = True
        seen.append((other,valid,anchor_hit))
    return votes >= minimum


def recover_supported_patches(xyz, colors, normals, depths, poses, cameras, frame_ids,
                              tracks, source, cache, images, transfers, surfaces, cfg):
    """Only previously retained points can define a patch. New points never become witnesses."""
    import cv2
    import json
    from sam2_fusion import classify, diverse_views

    patches, candidates, original_masks = {}, {}, {}
    centers = {i:-poses[i][:,:3].T @ poses[i][:,3] for i in frame_ids}
    for idx,i in enumerate(frame_ids):
        mask = cv2.imread(str(cache/f'{i:06d}_fused.png'),cv2.IMREAD_GRAYSCALE)
        if mask is None or np.count_nonzero(mask) != len(xyz[idx]):
            raise ValueError(f"Final point raster does not match frame {i}")
        original_masks[i] = mask
        with np.load(source / f'{i:06d}.npz') as data:
            scores = data['stage_confidence']
            thresholds = data['stage_thresholds'][:,None,None]
            early = np.all(scores[:2] > thresholds[:2],axis=0)
            fine = scores[2] > thresholds[2]
            raw = data['depth']
            usable = data['in_range'] & (raw > 0) & np.isfinite(scores).all(0)
        if transfers:
            usable &= ~transfers[i][0]
        usable &= tracks[i].core >= 0
        pos = poses[i]
        y,x = np.nonzero(mask)
        camera_xyz = xyz[idx] @ pos[:,:3].T + pos[:,3]
        patch_z, patch_normal = local_surface(camera_xyz, np.column_stack((x,y)), tracks[i].core,
                                              cameras[i], usable & (early | fine))
        # A plane predicts Z only inside its measured support. The unmodified
        # network depth must agree on the same ray before it can corroborate it.
        patch_z[~(usable & (early | fine) & (abs(raw-patch_z)<.01*patch_z))] = 0
        measured = np.where(usable & (early | fine), raw, 0).astype(np.float32)
        patches[i] = patch_z,patch_normal,measured
        candidates[i] = (mask==0) & early & ~fine & (patch_z>0)

    summary = {}
    for idx,i in enumerate(frame_ids):
        y,x = np.nonzero(candidates[i])
        if cfg['target_track_ids']:
            take = tracks[i].selected(cfg['target_track_ids'],x,y)
            x,y = x[take],y[take]
        xy = np.column_stack((x,y))
        z,normal_map,_ = patches[i]
        p = poses[i]
        cam = np.column_stack((x,y,np.ones(len(x)))) @ np.linalg.inv(cameras[i]).T
        points = (cam*z[y,x,None]-p[:,3]) @ p[:,:3]
        normal = normal_map[y,x] @ p[:,:3]
        normal[(normal*(centers[i]-points)).sum(1)<0] *= -1
        labels = tracks[i].core[y,x]
        keep = _verify(i,xy,points,normal,labels,patches,tracks,depths,poses,cameras,centers,cfg) if len(x) else np.zeros(0,bool)
        rows = np.flatnonzero(keep)
        for label in np.unique(labels[rows]):
            region_rows = rows[labels[rows] == label]
            views = diverse_views(i,points[region_rows],centers,cfg['max_validation_views'])
            for start in range(0,len(region_rows),8192):
                subset = region_rows[start:start+8192]
                _,neg,_,region = classify(points[subset],labels[subset],i,views,poses,cameras,tracks,surfaces,centers,cfg)
                keep[subset] &= (neg < cfg['min_negative_views']) & ~region
        summary[i] = dict(candidates=len(x),multiview=len(rows),added=int(keep.sum()))
        if not keep.any():
            continue
        old = original_masks[i]
        y,x = y[keep],x[keep]
        pixel_ids = y*old.shape[1]+x
        order = np.argsort(np.r_[np.flatnonzero(old),pixel_ids])
        xyz[idx] = np.concatenate((xyz[idx],points[keep]))[order]
        colors[idx] = np.concatenate((colors[idx],images[i][y,x]/255.))[order]
        normals[idx] = np.concatenate((normals[idx],normal[keep]))[order]
        old[y,x] = 255
        recovered_path = cache/f'{i:06d}_recovered.png'
        recovered = cv2.imread(str(recovered_path),cv2.IMREAD_GRAYSCALE)
        if recovered is None:
            raise OSError(recovered_path)
        recovered[y,x] = 255
        if not cv2.imwrite(str(cache/f'{i:06d}_fused.png'),old) or not cv2.imwrite(str(recovered_path),recovered):
            raise OSError(f"Cannot write recovered point raster for frame {i}")
    report_path = cache/'sam2_fusion'/'summary.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    count = sum(row['added'] for row in summary.values())
    report.update(patch_recovery=summary, patch_points_added=count, final_points=sum(map(len,xyz)))
    report_path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f"[다시점 표면 복구] {count:,}점 추가",flush=True)

