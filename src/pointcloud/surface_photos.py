"""Test one fixed sparse-track surface against the original depth in other photos."""
import numpy as np

from visibility_pruning import on_image, project


def _views(frame, anchors, verification):
    neighbors = sorted(anchors)
    step = max(1, int(np.median(np.diff(neighbors)))) if len(neighbors) > 1 else 1
    pool = verification[0] if verification else neighbors
    pool = [k for k in pool if k != frame]
    if not pool:
        return []
    # Include intervening registered photos: a narrow field of view can lose the
    # patch before the next depth anchor. Verify actual parallax per point below.
    offsets = (-.5, .5, -1, 1, -.25, .25, -1.5, 1.5, -2, 2)
    return list(dict.fromkeys(min(pool, key=lambda k: abs(k-frame-d*step)) for d in offsets))


def _patch_votes(ref, near, far, valid):
    count = valid.sum(1)
    weight = valid / np.maximum(count[:,None], 1)
    def similarity(a, b):
        a = a - (weight*a).sum(1)[:,None]
        b = b - (weight*b).sum(1)[:,None]
        energy = (weight*(a*a+b*b)).sum(1)
        return 2*(weight*a*b).sum(1) / np.maximum(energy, 1e-8)

    near_score = similarity(ref, near)
    far_score = similarity(ref, far)
    centered = ref - (weight*ref).sum(1)[:,None]
    textured = (weight*centered**2).sum(1) > 9
    near_mae = (weight*np.abs(ref-near)).sum(1)
    far_mae = (weight*np.abs(ref-far)).sum(1)

    def wins(score, other, mae, other_mae):
        correlation = textured & (score > .85) & (score > other+.15)
        # For a nearly uniform patch only a material brightness difference
        # between the two locations is evidence. Two equally bland fits abstain.
        intensity = ~textured & (mae <= 4) & (other_mae >= mae+10)
        return correlation | intensity

    usable = valid[:, valid.shape[1]//2] & (count >= .8*valid.shape[1])
    return (usable & wins(far_score, near_score, far_mae, near_mae),
            usable & wins(near_score, far_score, near_mae, far_mae),
            np.column_stack((near_score,far_score)))


def verify_surface(i, pixels, z, normals, surface, baseline, near_normals, labels, gray,
                   poses, cameras, centers, donors, verification, track_masks):
    from tracked_depth import independent_projection, warp_patch

    frames = np.full((len(pixels),2), -1, np.int32)
    scores = np.full((len(pixels),2,2), np.nan, np.float32)
    near_veto = np.full(len(pixels), -1, np.int32)
    if not len(pixels):
        return frames, scores, near_veto
    label = surface.label
    reference = track_masks[i]
    if label not in reference.index:
        return frames, scores, near_veto
    y, x = np.unravel_index(pixels, baseline.shape)
    h,w = baseline.shape
    inv = (np.linalg.inv(cameras[i]).T @ poses[i][:,:3]).astype(np.float32)
    rays = np.column_stack((x,y,np.ones(len(x)))) @ inv
    world = centers[i] + rays*z[:,None]
    near_z = baseline[y,x]
    ratio = near_z/z
    near_world = centers[i] + rays*near_z[:,None]
    dx,dy = np.meshgrid(np.arange(-6,7,2),np.arange(-6,7,2))
    dx,dy = dx.ravel(),dy.ravel()
    mid = len(dx)//2
    for k in _views(i, donors, verification):
        if k in donors:
            other, core, camera, observed = gray[k], labels[k], cameras[k], donors[k].depth
        else:
            other, core, camera, observed = verification[1](k)
        far_uv, far_z = project(world, poses[k], camera)
        near_uv, other_z = project(near_world, poses[k], camera)
        ok = ((x >= 6) & (x < w-6) & (y >= 6) & (y < h-6)
              & on_image(far_uv,far_z,other.shape) & on_image(near_uv,other_z,other.shape)
              & (np.linalg.norm(far_uv-near_uv,axis=1)>2))
        rows = np.flatnonzero(ok)
        if not len(rows):
            continue
        raw = None
        if k in track_masks:
            tracked = track_masks[k]
            if label in tracked.index:
                raw = np.unpackbits(tracked.bits[tracked.index[label]], axis=1, count=other.shape[1])
        elif len(verification)>2:
            raw = verification[2](k,label)
        for start in range(0,len(rows),1024):
            b = rows[start:start+1024]
            xx,yy = x[b,None]+dx, y[b,None]+dy
            ref = gray[i][yy,xx].astype(np.float32)
            patch = np.stack((xx,yy,np.ones_like(xx)),axis=-1).astype(np.float32) @ inv
            nn = near_normals[y[b],x[b]].copy()
            missing = ~np.any(nn,axis=1)
            nn[missing] = normals[b][missing]
            def warp(depth, normal):
                return warp_patch(other,core,observed,patch,patch[:,mid],depth,normal,
                                  poses[k],camera,centers[i])
            near, near_on, near_id, near_obs, nz, _ = warp(near_z[b],nn)
            far, far_on, far_id, far_obs, fz, uv = warp(z[b],normals[b])
            ref_id = labels[i][y[b],x[b],None]
            valid = reference.contains(label,xx,yy) & near_on & far_on
            if raw is None:
                valid &= (ref_id >= 0) & (far_id == ref_id)
            else:
                fx = uv[:,:,0].round().clip(0,other.shape[1]-1).astype(int)
                fy = uv[:,:,1].round().clip(0,other.shape[0]-1).astype(int)
                valid &= raw[fy,fx] != 0
            # Inside broad parent masks an occluding child can have its own
            # interior ID and nearer depth. Unknown depth or a noisy isolated Z
            # in the same interior is not by itself evidence of occlusion.
            foreign = (far_id >= 0) & (ref_id >= 0) & (far_id != ref_id)
            blocked = foreign & (far_obs > 0) & (far_obs < .98*fz)
            valid &= ~blocked
            valid &= ~((near_obs > 0) & (near_obs < .98*nz) & (near_id != ref_id))
            far_win, close_win, evidence = _patch_votes(ref,near,far,valid)
            near_veto[b[close_win]] = k
            hits, evidence = b[far_win], evidence[far_win]
            first = frames[hits,0].copy()
            for previous in np.unique(first[first >= 0]):
                mask = (first == previous) & (frames[hits,1] < 0)
                indices = hits[mask]
                independent = independent_projection(world[indices],ratio[indices],centers[previous],
                                                     poses[k],camera,other.shape)
                accepted = indices[independent]
                frames[accepted,1] = k
                scores[accepted,1] = evidence[mask][independent]
            fresh = first < 0
            frames[hits[fresh],0] = k
            scores[hits[fresh],0] = evidence[fresh]
    return frames, scores, near_veto
