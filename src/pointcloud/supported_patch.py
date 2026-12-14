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


def _measured_interior(x, y, labels, core, measured, normal, offset, inverse):
    """Require the four surrounding measured rays to hit the same tracked plane."""
    h, w = measured.shape
    inside = (x >= 2) & (x < w-2) & (y >= 2) & (y < h-2)
    # n . K^-1 [u, v, 1] is linear in pixel coordinates.
    a, b, c = (normal @ inverse).T
    center_dot = a*x + b*y + c
    for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
        xx, yy = (x + dx).clip(0, w-1), (y + dy).clip(0, h-1)
        depth = measured[yy, xx]
        residual = abs(depth * (center_dot + dx*a + dy*b) - offset)
        inside &= (core[yy, xx] == labels) & (depth > 0) & (residual < .01 * abs(offset))
    return inside


def _extend_planes(patch, core, camera, no_local_plane, rejected):
    """Continue a frozen triangle at most eight pixels along measured, same-track rays."""
    from scipy.ndimage import distance_transform_edt

    plane, normals, measured = patch
    anchors = plane > 0
    if not anchors.any():
        return patch
    radius = 8
    distance, nearest = distance_transform_edt(~anchors, return_indices=True)
    y, x = np.nonzero(no_local_plane & ~anchors & (measured > 0) & (distance <= radius))
    if not len(x):
        return patch
    sy, sx = nearest[:, y, x]
    normal = normals[sy, sx]
    inverse = np.linalg.inv(camera)
    a, b, c = (normal @ inverse).T
    offset = plane[sy, sx] * (a*sx + b*sy + c)
    denominator = a*x + b*y + c
    z = np.divide(offset, denominator, out=np.zeros_like(offset), where=abs(denominator) > 1e-8)
    labels = core[y, x]
    keep = (labels >= 0) & (z > 0) & _measured_interior(x, y, labels, core, measured, normal, offset, inverse)
    # A triangle whose depth failed the original measurement is a barrier.
    # Every intervening pixel must have measured the same sheet.
    traversable = anchors | no_local_plane

    def agrees(xx, yy):
        dot = a*xx + b*yy + c
        depth = measured[yy, xx]
        match = (traversable[yy, xx] & (core[yy, xx] == labels) & (depth > 0)
                 & (abs(depth * dot - offset) < .01 * abs(offset)))
        if rejected is not None:
            rejected_dot = rejected[yy, xx] * dot
            match &= abs(rejected_dot - offset) >= .01 * abs(rejected_dot)
        return match

    prev_x, prev_y = x, y
    for step in range(1, radius+1):
        xx = np.rint(x + (step/radius)*(sx-x)).astype(np.int32)
        yy = np.rint(y + (step/radius)*(sy-y)).astype(np.int32)
        # Check both sides of a diagonal pixel crossing. A one-pixel gap or
        # foreign track at a corner must not connect two otherwise valid areas.
        keep &= agrees(xx, yy) & agrees(prev_x, yy) & agrees(xx, prev_y)
        prev_x, prev_y = xx, yy
    keep &= agrees(x, y)
    extended_z, extended_normal = plane.copy(), normals.copy()
    extended_z[y[keep], x[keep]] = z[keep]
    extended_normal[y[keep], x[keep]] = normal[keep]
    return extended_z, extended_normal, measured


def _neighbor_planes(frame, xy, patches, tracks, poses, cameras, neighbors):
    """Intersect frozen donor planes with measured rays that lack local vertices."""
    from sam2_fusion import project

    x, y = xy.T
    _, _, measured = patches[frame]
    core = tracks[frame].core
    labels = core[y, x]
    ref = poses[frame]
    center = -ref[:, :3].T @ ref[:, 3]
    inverse = np.linalg.inv(cameras[frame])
    rays = np.column_stack((x, y, np.ones(len(x)))) @ inverse.T
    raw = measured[y, x]
    world = (rays * raw[:, None] - ref[:, 3]) @ ref[:, :3]
    best_z = np.zeros(len(x), np.float32)
    best_normal = np.zeros((len(x), 3), np.float32)
    best_error = np.full(len(x), np.inf)
    for j in neighbors:
        if j == frame or j not in patches:
            continue
        pose, camera = poses[j], cameras[j]
        plane_z, plane_normal, _ = patches[j]
        uv, expected = project(world, pose, camera)
        hj, wj = plane_z.shape
        rows = np.flatnonzero((expected > 0) & (uv[:, 0] >= 0) & (uv[:, 0] <= wj-1)
                              & (uv[:, 1] >= 0) & (uv[:, 1] <= hj-1))
        u, v = np.rint(uv[rows]).astype(np.int32).T
        z = plane_z[v, u]
        matched = ((tracks[j].core[v, u] == labels[rows]) & (z > 0)
                   & (abs(expected[rows] - z) < .01 * expected[rows]))
        rows, u, v, z = rows[matched], u[matched], v[matched], z[matched]
        if not len(rows):
            continue
        # Intersect the actual donor triangle's plane with the reference ray.
        # Nearest-pixel Z alone is biased on an oblique surface.
        n = plane_normal[v, u]
        donor_rays = np.column_stack((u, v, np.ones(len(u)))) @ np.linalg.inv(camera).T
        offset = ((donor_rays * z[:, None] - (pose[:, :3] @ center + pose[:, 3])) * n).sum(1)
        ref_normal = n @ pose[:, :3] @ ref[:, :3].T
        denom = (rays[rows] * ref_normal).sum(1)
        predicted = np.divide(offset, denom, out=np.zeros_like(offset), where=abs(denom) > 1e-8)
        error = abs(predicted - raw[rows]) / raw[rows]
        valid = (error < .01) & (error < best_error[rows])
        valid &= _measured_interior(x[rows], y[rows], labels[rows], core, measured,
                                    ref_normal, offset, inverse)
        take = rows[valid]
        best_z[take] = predicted[valid]
        best_normal[take] = ref_normal[valid]
        best_error[take] = error[valid]
    return best_z, best_normal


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
        inverse = np.linalg.inv(k)
        interior = _measured_interior(x, y, labels[rows], tracks[other].core, measured,
                                      normal_cam, offset, inverse)
        aligned = anchored | ((z == 0) & interior)
        # Return the other camera's measured pixel to the original photograph.
        pixels = np.column_stack((x,y,np.ones(len(rows))))
        observed = measured[y,x]
        back = ((pixels @ inverse.T)*observed[:,None] - p[:,3]) @ p[:,:3]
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


def append_samples(xyz, colors, normals, idx, i, cache, old, image, xy, points, normal):
    """Keep cloud rows in the same raster order as the source pixel records."""
    import cv2
    x, y = xy.T
    pixel_ids = y*old.shape[1]+x
    order = np.argsort(np.r_[np.flatnonzero(old),pixel_ids])
    xyz[idx] = np.concatenate((xyz[idx],points))[order]
    colors[idx] = np.concatenate((colors[idx],image[y,x]/255.))[order]
    normals[idx] = np.concatenate((normals[idx],normal))[order]
    old[y,x] = 255
    recovered_path = cache/f'{i:06d}_recovered.png'
    recovered = cv2.imread(str(recovered_path),cv2.IMREAD_GRAYSCALE)
    if recovered is None:
        raise OSError(recovered_path)
    recovered[y,x] = 255
    if not cv2.imwrite(str(cache/f'{i:06d}_fused.png'),old) or not cv2.imwrite(str(recovered_path),recovered):
        raise OSError(f"Cannot write recovered point raster for frame {i}")


def recover_supported_patches(xyz, colors, normals, depths, poses, cameras, frame_ids,
                              tracks, source, cache, images, transfers, surfaces, cfg, graph=None,
                              excluded=None):
    """Only previously retained points can define a patch. New points never become witnesses."""
    import cv2
    import json
    from sam2_fusion import classify, diverse_views

    patches, extended, candidates, original_masks = {}, {}, {}, {}
    rejected_depths = {}
    centers = {i:-poses[i][:,:3].T @ poses[i][:,3] for i in frame_ids}
    print(f"[표면 복구] {len(frame_ids)}개 시점의 기존 점으로 평면 계산", flush=True)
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
            usable = data['in_range'] & np.isfinite(raw) & (raw > 0) & np.isfinite(scores).all(0)
        if transfers:
            usable &= ~transfers[i][0]
        if excluded:
            usable &= ~excluded[i]
        usable &= tracks[i].core >= 0
        pos = poses[i]
        y,x = np.nonzero(mask)
        camera_xyz = xyz[idx] @ pos[:,:3].T + pos[:,3]
        patch_z, patch_normal = local_surface(camera_xyz, np.column_stack((x,y)), tracks[i].core,
                                              cameras[i], usable & (early | fine))
        no_local_plane = patch_z == 0
        # A plane predicts Z only inside its measured support. The unmodified
        # network depth must agree on the same ray before it can corroborate it.
        patch_z[~(usable & (early | fine) & (abs(raw-patch_z)<.01*patch_z))] = 0
        removed_path = cache / 'free_space_deletions' / f'{i:06d}.npz'
        if removed_path.is_file():
            with np.load(removed_path, allow_pickle=False) as removed:
                rx, ry = removed['origin_xy'].T
                removed_z = removed['xyz'] @ pos[2, :3] + pos[2, 3]
            # A pruned surface cannot reappear as a candidate or witness.
            # The same source pixel may still measure a different depth layer.
            tolerance = .01 * removed_z
            same_layer = ((abs(raw[ry, rx] - removed_z) < tolerance)
                          | (abs(patch_z[ry, rx] - removed_z) < tolerance))
            usable[ry[same_layer], rx[same_layer]] = False
            patch_z[ry[same_layer], rx[same_layer]] = 0
            rejected_depths[i] = np.zeros_like(patch_z)
            rejected_depths[i][ry, rx] = removed_z
        measured = np.where(usable & (early | fine), raw, 0).astype(np.float32)
        patches[i] = patch_z,patch_normal,measured
        extended[i] = _extend_planes(patches[i], tracks[i].core, cameras[i], no_local_plane,
                                     rejected_depths.get(i))
        can_propose = (extended[i][0] > 0) | (no_local_plane & bool(graph and graph.get(i)))
        candidates[i] = (mask == 0) & early & ~fine & (measured > 0) & can_propose

    summary = {}
    neighbor_pixels = {}
    for idx,i in enumerate(frame_ids):
        y,x = np.nonzero(candidates[i])
        if cfg['target_track_ids']:
            take = tracks[i].selected(cfg['target_track_ids'],x,y)
            x,y = x[take],y[take]
        xy = np.column_stack((x,y))
        local_z, normal_map, _ = patches[i]
        z = local_z[y, x]
        ref_normal = normal_map[y, x]
        borrowed = z == 0
        neighbors = graph.get(i, ()) if graph else ()
        if borrowed.any() and neighbors:
            z[borrowed], ref_normal[borrowed] = _neighbor_planes(
                i, xy[borrowed], patches, tracks, poses, cameras, neighbors)
        original_proposal = z > 0
        missing = ~original_proposal
        ext_z, ext_normal, _ = extended[i]
        z[missing], ref_normal[missing] = ext_z[y[missing], x[missing]], ext_normal[y[missing], x[missing]]
        borrowed[missing] = z[missing] == 0
        missing = z == 0
        if missing.any() and neighbors:
            z[missing], ref_normal[missing] = _neighbor_planes(
                i, xy[missing], extended, tracks, poses, cameras, neighbors)
        valid = z > 0
        if i in rejected_depths:
            rz = rejected_depths[i][y, x]
            valid &= abs(z - rz) >= .01 * rz
        xy, z, ref_normal = xy[valid], z[valid], ref_normal[valid]
        borrowed, original_proposal = borrowed[valid], original_proposal[valid]
        x, y = xy.T
        p = poses[i]
        cam = np.column_stack((x,y,np.ones(len(x)))) @ np.linalg.inv(cameras[i]).T
        points = (cam*z[:,None]-p[:,3]) @ p[:,:3]
        normal = ref_normal @ p[:,:3]
        normal[(normal*(centers[i]-points)).sum(1)<0] *= -1
        labels = tracks[i].core[y,x]
        verified = np.zeros(len(x), bool)
        keep = np.zeros(len(x), bool)
        added_by_extension = 0
        # Preserve the original proposals and their validation cameras. Only
        # unresolved rays may use the extended maps, which are frozen as well.
        for maps in (patches, extended):
            test = np.flatnonzero(original_proposal if maps is patches else ~verified)
            if not len(test):
                continue
            passed = _verify(i, xy[test], points[test], normal[test], labels[test], maps,
                             tracks, depths, poses, cameras, centers, cfg)
            rows = test[passed]
            verified[rows] = True
            for label in np.unique(labels[rows]):
                region_rows = rows[labels[rows] == label]
                views = diverse_views(i,points[region_rows],centers,cfg['max_validation_views'])
                for start in range(0,len(region_rows),8192):
                    subset = region_rows[start:start+8192]
                    _,neg,_,region = classify(points[subset],labels[subset],i,views,poses,cameras,tracks,surfaces,centers,cfg)
                    keep[subset] = (neg < cfg['min_negative_views']) & ~region
            if maps is extended:
                added_by_extension = int(keep[rows].sum())
        summary[i] = dict(candidates=len(x),multiview=int(verified.sum()),added=int(keep.sum()),
                          added_from_neighbors=int((keep & borrowed).sum()), added_by_extension=added_by_extension)
        selected = keep & borrowed
        neighbor_pixels[str(i)] = (y[selected]*local_z.shape[1] + x[selected]).astype(np.int32)
        if (idx + 1) % 10 == 0 or idx + 1 == len(frame_ids):
            count = sum(row['added'] for row in summary.values())
            print(f"[표면 복구] {idx+1}/{len(frame_ids)}개 시점 검증 / 누적 {count:,}점 추가", flush=True)
        if not keep.any():
            continue
        append_samples(xyz, colors, normals, idx, i, cache, original_masks[i], images[i],
                       xy[keep], points[keep], normal[keep])
    report_path = cache/'sam2_fusion'/'summary.json'
    np.savez_compressed(report_path.with_name('neighbor_patch_pixels.npz'), **neighbor_pixels)
    report = json.loads(report_path.read_text(encoding='utf-8'))
    count = sum(row['added'] for row in summary.values())
    report.update(patch_recovery=summary, patch_points_added=count, final_points=sum(map(len,xyz)))
    report_path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f"[다시점 표면 복구] {count:,}점 추가",flush=True)

