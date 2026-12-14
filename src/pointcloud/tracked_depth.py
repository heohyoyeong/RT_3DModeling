"""Compare the baseline depth to observed surfaces from other SAM2 tracking views."""
from dataclasses import dataclass
import json

import cv2
import numpy as np

from visibility_pruning import on_image, patch_score, project


@dataclass
class Observation:
    depth: np.ndarray
    xy: np.ndarray
    xyz: np.ndarray
    normals: np.ndarray
    labels: np.ndarray
    measured_sample: np.ndarray


def depth_normals(depth, camera, pose):
    y, x = np.indices(depth.shape, dtype=np.float32)
    rays = np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(camera).astype(np.float32).T
    position = rays * depth[..., None]
    tangent_y = np.gradient(position, axis=0)
    tangent_x = np.gradient(position, axis=1)
    normal = np.cross(tangent_x, tangent_y)
    length = np.linalg.norm(normal, axis=2)
    kernel = np.ones((3, 3), np.uint8)
    low = cv2.erode(depth, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    valid = (low > 0) & (cv2.dilate(depth, kernel) < 1.08 * low) & (length > 1e-10)
    normal /= np.maximum(length[..., None], 1e-10)
    normal[~valid] = 0
    return normal @ pose[:, :3].astype(np.float32)


def observations(depths, primary, labels, objects, cameras, poses, source, plane_intervals):
    # A sparse track must actually have been observed inside the same region in two images.
    anchors, sightings = {}, {}
    for i, depth in depths.items():
        ids = np.asarray(list(objects[i]), np.int64)
        xyz = np.asarray(list(objects[i].values())).reshape(-1, 3)
        uv, z = project(xyz, poses[i], cameras[i])
        on = on_image(uv, z, depth.shape)
        ids, uv, z = ids[on], uv[on], z[on]
        x, y = np.rint(uv).astype(int).T
        region = labels[i][y, x]
        anchors[i] = ids, uv, z, region
        for track, label in zip(ids, region):
            if label >= 0:
                key = (track, label)
                sightings[key] = sightings.get(key, 0) + 1

    result = {}
    for i, baseline in depths.items():
        core = labels[i]
        measured = np.zeros_like(baseline, dtype=np.float32)
        candidate_file = source / f"{i:06d}_candidates.npz"
        if candidate_file.is_file():
            with np.load(candidate_file) as raw:
                measured = np.where(raw["far_stage3_ok"], raw["far_depth"], 0).astype(np.float32)
        direct = np.isfinite(measured) & (measured > 0)
        ids, uv, z, region = anchors[i]
        shared = np.array([sightings.get((t, k), 0) >= 2 for t, k in zip(ids, region)], dtype=bool)
        for label in np.unique(region[shared]):
            _, parts = cv2.connectedComponents((core == label).astype(np.uint8), connectivity=4)
            rows = np.flatnonzero(shared & (region == label))
            x, y = np.rint(uv[rows]).astype(int).T
            membership = parts[y, x]
            for part in np.unique(membership):
                members = rows[membership == part]
                if len(members) < 4:
                    continue
                yy, xx = np.nonzero(parts == part)
                lo, hi, _ = plane_intervals(uv[members], z[members], np.column_stack((xx, yy)))
                bounded = np.isfinite(lo) & (hi > 0)
                yy, xx = yy[bounded], xx[bounded]
                fitted = np.sqrt(lo[bounded] * hi[bounded])
                observed = measured[yy, xx]
                agrees = abs(observed - fitted) < .02*fitted
                measured[yy, xx] = np.where(agrees, observed, fitted)
                direct[yy, xx] &= agrees
        # A high-confidence nearer return in the donor can occlude a distant layer.
        use = primary[i] & ((measured <= 0) | (baseline <= 1.02*measured))
        measured[use] = baseline[use]
        direct[use] = True
        measured[(core < 0) | ~np.isfinite(measured) | (measured <= 0)] = 0
        normals = depth_normals(measured, cameras[i], poses[i])
        y, x = np.nonzero(np.any(normals != 0, axis=2))
        xy = np.column_stack((x, y)).astype(np.float32)
        rays = np.column_stack((xy, np.ones(len(x)))) @ np.linalg.inv(cameras[i]).T
        xyz = (rays*measured[y,x,None] - poses[i][:,3]) @ poses[i][:,:3]
        result[i] = Observation(measured, xy, xyz.astype(np.float32), normals[y,x], core[y,x], direct[y,x])
    return result


def project_donor(obs, pose, camera, core, near, eligible):
    uv, z = project(obs.xyz, pose, camera)
    rows = np.flatnonzero(on_image(uv, z, near.shape, 7))
    x, y = np.rint(uv[rows]).astype(int).T
    good = eligible[y,x] & (core[y,x] >= 0)
    rows, x, y = rows[good], x[good], y[good]
    pixel = y*near.shape[1] + x
    # For a many-to-one projection the first visible donor surface gets the pixel.
    order = np.lexsort((z[rows], pixel))
    _, first = np.unique(pixel[order], return_index=True)
    take = order[first]
    rows, x, y = rows[take], x[take], y[take]
    pix = np.column_stack((x, y, np.ones(len(x))))
    rays = pix @ np.linalg.inv(camera).T @ pose[:,:3]
    center = -pose[:,:3].T @ pose[:,3]
    normal = obs.normals[rows]
    denom = (rays*normal).sum(1)
    far = np.divide(((obs.xyz[rows]-center)*normal).sum(1), denom,
                    out=np.zeros(len(rows)), where=np.abs(denom)>1e-5)
    good = (obs.labels[rows] == core[y,x]) & (far > 1.05*near[y,x]) & (np.abs(far-z[rows]) < .01*z[rows])
    return pixel[take][good], rows[good], far[good].astype(np.float32)


def warp_patch(gray, core, observed, rays, center_ray, z, normal, pose, camera, center):
    # Intersect the target's patch rays with the local tangent through its central sample.
    numerator = (center_ray*normal).sum(1)*z
    denom = np.einsum("nsc,nc->ns", rays, normal)
    distance = np.divide(numerator[:,None], denom, out=np.zeros_like(denom), where=np.abs(denom)>1e-5)
    camera_xyz = (rays @ pose[:,:3].T)*distance[...,None] + (pose[:,:3]@center+pose[:,3])
    projected = camera_xyz @ camera.T
    uv = (projected[:,:,:2]/np.maximum(projected[:,:,2:],1e-8)).astype(np.float32)
    h, w = gray.shape
    on = ((distance>0) & (camera_xyz[:,:,2]>0) & (uv[:,:,0]>=0) & (uv[:,:,0]<w-1)
          & (uv[:,:,1]>=0) & (uv[:,:,1]<h-1))
    x = np.rint(uv[:,:,0]).clip(0,w-1).astype(int)
    y = np.rint(uv[:,:,1]).clip(0,h-1).astype(int)
    intensity = cv2.remap(gray, uv, None, cv2.INTER_LINEAR).astype(np.float32)
    observed_z = observed[y,x] if observed is not None else np.zeros_like(distance)
    return intensity, on, core[y,x], observed_z, camera_xyz[:,:,2], uv


def photo_pair(i, j, pixel, far, far_n, baseline, near_normals, labels, gray,
               poses, cameras, centers, view, donor_xy=None):
    other_gray, other_labels, camera, observed = view
    offsets = np.arange(-6, 7, 2)
    dx, dy = np.meshgrid(offsets, offsets)
    mid = dx.size//2
    y, x = np.unravel_index(pixel, baseline.shape)
    xx, yy = x[:,None]+dx.ravel(), y[:,None]+dy.ravel()
    ref = gray[i][yy,xx].astype(np.float32)
    rays = np.stack((xx,yy,np.ones_like(xx)),axis=-1).astype(np.float32)
    rays = rays @ (np.linalg.inv(cameras[i]).T @ poses[i][:,:3]).astype(np.float32)
    center_ray = rays[:,mid]
    near_n = near_normals[y,x].copy()
    missing = ~np.any(near_n != 0,axis=1)
    near_n[missing] = far_n[missing]
    def sample(z, normal):
        return warp_patch(other_gray, other_labels, observed, rays, center_ray, z, normal,
                          poses[j], camera, centers[i])
    f, f_on, f_id, f_obs, fz, f_uv = sample(far, far_n)
    a, a_on, a_id, a_obs, az, a_uv = sample(baseline[y,x], near_n)
    valid = (labels[i][yy,xx] == labels[i][y,x,None]) & f_on & a_on
    valid &= (f_id == labels[i][y,x,None]) & (a_id[:,mid:mid+1]>=0) & (a_id==a_id[:,mid:mid+1])
    # A missing depth sample supplies no depth evidence in either direction.
    # Mask out known occluders before scoring the same patch samples for both hypotheses.
    valid &= ((f_obs <= 0) | (f_obs >= .98*fz)) & ((a_obs <= 0) | (a_obs >= .98*az))
    center_ok = valid[:,mid].copy()
    if donor_xy is not None:
        center_ok &= np.linalg.norm(f_uv[:,mid]-donor_xy,axis=1)<1.5
    separated = f_on[:,mid] & a_on[:,mid] & (np.linalg.norm(f_uv[:,mid]-a_uv[:,mid],axis=1)>2)
    count = valid.sum(1)
    weight = valid/np.maximum(count[:,None],1)
    def centered(values):
        return values - (weight*values).sum(1,keepdims=True)
    ref = centered(ref)
    energy = (weight*ref**2).sum(1)
    def similarity(values):
        v = centered(values)
        return 2*(weight*ref*v).sum(1)/np.maximum(energy + (weight*v*v).sum(1),1e-7)
    near_score, far_score = similarity(a), similarity(f)
    visible = separated & center_ok & (count >= .8*dx.size)
    usable = visible & (energy>9)
    near_support = usable & (near_score>.85) & (
        (np.abs(a_obs[:,mid]-az[:,mid])<.01*az[:,mid]) | (near_score>far_score+.15))
    far_depth_ok = (f_obs[:,mid] <= 0) | (np.abs(f_obs[:,mid]-fz[:,mid]) < .02*fz[:,mid])
    far_wins = usable & far_depth_ok & (far_score>.85) & (far_score>near_score+.15)
    # Store the last gate reached even when neither hypothesis wins.
    stage = sum(flag.astype(np.uint8) for flag in (separated, visible, usable, far_wins))
    return stage, near_support, np.column_stack((near_score,far_score)).astype(np.float32)


def supported_original(i, pixels, baseline, far, donors, labels, gray, poses, cameras, centers):
    """Also check cameras that observed the original surface but proposed no rival."""
    y, x = np.unravel_index(pixels, baseline.shape)
    xy = np.column_stack((x, y)).astype(np.float32)
    rays = np.column_stack((xy, np.ones(len(x)))) @ np.linalg.inv(cameras[i]).T
    xyz = centers[i] + (rays * baseline[y,x,None]) @ poses[i][:,:3]
    distant = centers[i] + (rays * far[:,None]) @ poses[i][:,:3]
    witness = np.full(len(x), -1, np.int32)
    for j, donor in donors.items():
        if j == i or (witness >= 0).all():
            continue
        uv, z = project(xyz, poses[j], cameras[j])
        far_uv, far_z = project(distant, poses[j], cameras[j])
        separated = (far_z > 0) & (np.linalg.norm(uv - far_uv, axis=1) > 2)
        rows = np.flatnonzero((witness < 0) & separated & on_image(uv,z,donor.depth.shape))
        u, v = np.rint(uv[rows]).astype(int).T
        same = labels[j][v,u] == labels[i][y[rows],x[rows]]
        measured = np.abs(donor.depth[v,u] - z[rows]) < .01*z[rows]
        hits = rows[same & measured]
        for start in range(0, len(hits), 2048):
            r = hits[start:start+2048]
            score = patch_score(gray[i], xy[r], gray[j], uv[r], check_center=True)
            witness[r[score > .85]] = j
    return witness


def verification_frames(reference, donor, available):
    # Sample both sides of a track and between anchors. Temporal spacing only
    # proposes cameras; actual pixel parallax decides independence per point.
    pool = [v for v in available if v not in (reference, donor)]
    if not pool:
        return []
    span = donor - reference
    targets = [reference + span*f for f in (.5, 1.5, -.5, 2, -1)]
    return list(dict.fromkeys(min(pool, key=lambda v: abs(v-t)) for t in targets))


def independent_projection(world, ratio, origin, pose, camera, shape):
    # Place a competing point along the previous camera's ray. With a repeated
    # viewpoint both hypotheses still project to exactly the same pixel.
    alternative = origin + (world-origin)*ratio[:,None]
    uv, z = project(world, pose, camera)
    other, other_z = project(alternative, pose, camera)
    return (on_image(uv, z, shape) & (other_z > 0)
            & (np.linalg.norm(uv-other, axis=1) > 2))


def photo_witnesses(world, ratio, centers, poses, votes, single_allowed=None):
    """Find a pair of supporting photos with measurable parallax for each point."""
    frames = np.full((len(world), 2), -1, np.int32)
    scores = np.full((len(world), 2, 2), np.nan, np.float32)
    previous = []
    for frame, hits, evidence, camera, shape in votes:
        fresh = frames[hits, 0] < 0
        frames[hits[fresh], 0] = frame
        scores[hits[fresh], 0] = evidence[fresh]
        pending = frames[hits, 1] < 0
        if single_allowed is not None:
            pending &= ~single_allowed[hits]
        hits, evidence = hits[pending], evidence[pending]
        if not len(hits):
            continue
        for other, old_hits, old_evidence, old_camera, old_shape in previous:
            rows, current, old = np.intersect1d(hits, old_hits, assume_unique=True,
                                                return_indices=True)
            pending = frames[rows, 1] < 0
            rows, current, old = rows[pending], current[pending], old[pending]
            if not len(rows):
                continue
            # The two cameras can have different pixel scales. Either photo
            # can demonstrate that this pair resolves the alternative depths.
            independent = independent_projection(world[rows], ratio[rows], centers[other],
                                                  poses[frame], camera, shape)
            reverse = np.flatnonzero(~independent)
            if len(reverse):
                r = rows[reverse]
                independent[reverse] = independent_projection(world[r], ratio[r], centers[frame],
                                                               poses[other], old_camera, old_shape)
            paired = rows[independent]
            frames[paired] = (other, frame)
            scores[paired, 0] = old_evidence[old[independent]]
            scores[paired, 1] = evidence[current[independent]]
        pending = frames[hits, 1] < 0
        if pending.any():
            previous.append((frame, hits[pending], evidence[pending], camera, shape))
    return frames, scores


def choose_depth(i, baseline, eligible, donors, labels, gray, poses, cameras, centers, folder,
                 verification, surfaces, track_masks):
    near_normals = depth_normals(baseline, cameras[i], poses[i])
    near = baseline.ravel()
    low = np.full(near.shape, np.inf, np.float32)
    high = np.zeros_like(low)
    winner = np.zeros_like(low)
    normal = np.zeros((len(near), 3), np.float32)
    pair = np.full((len(near), 2), -1, np.int32)
    extra_frame = np.full(len(near), -1, np.int32)
    measured_pair = np.zeros_like(pair, dtype=bool)
    scores = np.full((len(near), 2, 2), np.nan, np.float32)
    extra_scores = np.full((len(near), 2), np.nan, np.float32)
    veto_frame = np.full(len(near), -1, np.int32)
    conflict_frame = veto_frame.copy()
    progress = np.zeros(len(near), np.uint8)
    attempt = pair.copy()
    attempt_scores = scores.copy()
    attempt_z = np.zeros_like(low)
    plane_depth = np.zeros_like(low)
    plane_track = np.full_like(extra_frame, -1)
    plane_witness = pair.copy()
    plane_scores = scores.copy()
    plane_selected = np.zeros(len(near), bool)
    plane_ambiguous = np.zeros_like(plane_selected)
    plane_normals = np.zeros_like(normal)
    available = verification[0] if verification is not None else sorted(donors)
    inverse = np.linalg.inv(cameras[i]).T @ poses[i][:,:3]

    def compare(frame, view, pixels, z, normals, xy=None):
        stage = np.empty(len(pixels), np.uint8)
        veto = np.empty(len(pixels), bool)
        photo = np.empty((len(pixels), 2), np.float32)
        for start in range(0, len(pixels), 2048):
            batch = slice(start, start+2048)
            stage[batch], veto[batch], photo[batch] = photo_pair(
                i, frame, pixels[batch], z[batch], normals[batch], baseline, near_normals,
                labels, gray, poses, cameras, centers, view, None if xy is None else xy[batch])
        veto_frame[pixels[veto]] = frame
        return stage, photo

    for j, donor in donors.items():
        if j == i:
            continue
        pixels, rows, far = project_donor(donor, poses[i], cameras[i], labels[i], baseline, eligible)
        if not len(rows):
            continue
        low[pixels] = np.minimum(low[pixels], far)
        high[pixels] = np.maximum(high[pixels], far)
        normals = donor.normals[rows]
        view = gray[j], labels[j], cameras[j], donor.depth
        stage, donor_score = compare(j, view, pixels, far, normals, donor.xy[rows])
        record = (attempt[pixels,0] < 0) | (stage > progress[pixels])
        dst = pixels[record]
        progress[dst] = stage[record]
        attempt[dst,0] = j
        attempt_z[dst] = far[record]
        attempt_scores[dst,0] = donor_score[record]
        wins = stage == 4
        if not np.any(wins):
            continue
        pixels, rows, far, normals, donor_score = (v[wins] for v in (pixels, rows, far, normals, donor_score))
        y, x = np.unravel_index(pixels, baseline.shape)
        rays = np.column_stack((x, y, np.ones(len(x)))) @ inverse
        world = centers[i] + rays*far[:,None]
        ratio = near[pixels]/far
        normals = np.where((normals*rays).sum(1)[:,None] > 0, -normals, normals)
        direct = donor.measured_sample[rows]
        votes = []
        for k in verification_frames(i, j, available):
            if k in donors:
                view = gray[k], labels[k], cameras[k], donors[k].depth
            else:
                view = verification[1](k)
            independent = independent_projection(world, ratio, centers[j], poses[k], view[2], view[0].shape)
            idx = np.flatnonzero(independent)
            if not len(idx):
                continue
            stage, check_score = compare(k, view, pixels[idx], far[idx], normals[idx])
            rank = 5 + stage
            record = rank > progress[pixels[idx]]
            chosen = idx[record]
            dst = pixels[chosen]
            progress[dst] = rank[record]
            attempt[dst] = (j, k)
            attempt_z[dst] = far[chosen]
            attempt_scores[dst,0] = donor_score[chosen]
            attempt_scores[dst,1] = check_score[record]
            good = stage == 4
            if good.any():
                votes.append((k, idx[good], check_score[good], view[2], view[0].shape))

        witnesses, witness_scores = photo_witnesses(world, ratio, centers, poses, votes, direct)
        first, second = witnesses.T
        confirmed = (first >= 0) & (direct | (second >= 0))
        existing = winner[pixels] > 0
        disagrees = ((abs(winner[pixels]-far) >= .01*np.minimum(winner[pixels],far))
                     | ((normal[pixels]*normals).sum(1) < np.cos(np.deg2rad(10))))
        conflict_frame[pixels[confirmed & existing & disagrees]] = j
        take = confirmed & ~existing
        dst = pixels[take]
        winner[dst], normal[dst] = far[take], normals[take]
        pair[dst,0], pair[dst,1] = j, first[take]
        extra_frame[dst] = second[take]
        measured_pair[dst,0] = direct[take]
        scores[dst,0], scores[dst,1] = donor_score[take], witness_scores[take,0]
        extra_scores[dst] = witness_scores[take,1]

    from track_surfaces import surface_candidates
    from surface_photos import verify_surface
    intersections = list(surface_candidates(surfaces, i, labels[i], cameras[i], poses[i], baseline, eligible))
    front_z = np.full_like(low, np.inf)
    for _, pix, z, _ in intersections:
        front_z[pix] = np.minimum(front_z[pix], z)
    blocked_far = winner > 1.05*front_z
    for surface, pix, z, normals in intersections:
        # Multiple overlapping masks can explain one photograph, but an opaque
        # surface behind an observed foreground surface cannot be visible here.
        # If the front intersection cannot be verified, keep the original.
        take = (z > 1.05*near[pix]) & (z <= 1.02*front_z[pix])
        pix, z, normals = pix[take], z[take], normals[take]
        if not len(pix):
            continue
        low[pix] = np.minimum(low[pix], z)
        high[pix] = np.maximum(high[pix], z)
        witnesses, photo, veto = verify_surface(
            i, pix, z, normals, surface, baseline, near_normals, labels, gray,
            poses, cameras, centers, donors, verification, track_masks)
        ok = (witnesses >= 0).all(1) & (veto < 0)
        # Do not let one convenient surface win when another supported one is
        # physically different. Copies fitted to nested masks can agree on Z.
        plane_ambiguous[pix] |= ok & plane_selected[pix] & (
            abs(plane_depth[pix]-z) > .02*np.minimum(plane_depth[pix],z))
        record = (plane_track[pix] < 0) | (~plane_selected[pix] & ok)
        dst = pix[record]
        plane_depth[dst], plane_track[dst] = z[record], surface.label
        plane_witness[dst], plane_scores[dst] = witnesses[record], photo[record]
        plane_normals[dst] = normals[record]
        plane_selected[pix] |= ok
        veto_frame[pix[veto >= 0]] = veto[veto >= 0]

    # An unsupported overshoot abstains. Install a replacement only after two
    # original images independently supported the same geometrical intersection.
    # A separately verified nearer layer could occlude a supported plane.
    plane_ambiguous |= plane_selected & (winner>0) & (winner < .95*plane_depth)
    winner[blocked_far] = 0
    use_plane = plane_selected & ~plane_ambiguous
    winner[use_plane] = plane_depth[use_plane]
    normal[use_plane] = plane_normals[use_plane]
    pair[use_plane], scores[use_plane] = plane_witness[use_plane], plane_scores[use_plane]
    extra_frame[use_plane], extra_scores[use_plane], measured_pair[use_plane] = -1, np.nan, False
    # A disagreement between old, unconstrained depth donors cannot overrule a
    # separately verified surface. Two corroborated planes in conflict must abstain.
    conflict_frame[use_plane] = -1
    pending = np.flatnonzero((winner>0) & ~plane_ambiguous & (veto_frame<0) & (conflict_frame<0))
    if len(pending):
        veto_frame[pending] = supported_original(
            i, pending, baseline, winner[pending], donors, labels, gray, poses, cameras, centers)
    changed = (winner>0) & ~plane_ambiguous & (veto_frame<0) & (conflict_frame<0)
    proposed = np.flatnonzero(high>0)
    reason = np.zeros(len(proposed), np.uint8)
    reason[blocked_far[proposed]] = 4
    reason[veto_frame[proposed]>=0] = 1
    reason[(conflict_frame[proposed]>=0) | plane_ambiguous[proposed]] = 2
    reason[changed[proposed]] = 3
    np.savez_compressed(folder/f"{i:06d}.npz", shape=baseline.shape, pixel=proposed.astype(np.int32),
                        track_id=labels[i].ravel()[proposed], original_z=near[proposed],
                        far_min_z=low[proposed], far_max_z=high[proposed],
                        selected_z=np.where(changed[proposed],winner[proposed],near[proposed]),
                        witness_frames=pair[proposed], stereo_measurement=measured_pair[proposed],
                        near_far_photo_scores=scores[proposed], additional_frame=extra_frame[proposed],
                        additional_scores=extra_scores[proposed], near_veto_frame=veto_frame[proposed],
                        plane_z=plane_depth[proposed], plane_track=plane_track[proposed],
                        plane_witness_frames=plane_witness[proposed], plane_photo_scores=plane_scores[proposed],
                        plane_selected=(changed & use_plane)[proposed], farther_transfer_blocked=blocked_far[proposed],
                        conflict_donor_frame=conflict_frame[proposed], attempt_frames=attempt[proposed],
                        attempt_z=attempt_z[proposed], attempt_scores=attempt_scores[proposed],
                        progress=progress[proposed], progress_names=[
                            "proposed", "donor_separated", "donor_visible", "donor_textured", "donor_far_wins",
                            "independent_camera", "check_separated", "check_visible", "check_textured", "check_far_wins"],
                        reason=reason, reason_names=["insufficient_evidence","near_supported",
                                                    "conflicting_surfaces","far_selected","behind_supported_surface"])
    stats = dict(proposed=len(proposed), donor_far_wins=int((progress >= 4).sum()),
                 independent_far_wins=int((progress == 9).sum()), near_supported=int((reason == 1).sum()),
                 conflicting_surfaces=int((reason == 2).sum()), replaced=int(changed.sum()),
                 plane_replaced=int((use_plane & changed).sum()), behind_surface_abstained=int((reason==4).sum()))
    return changed.reshape(baseline.shape), winner[changed], normal[changed], stats


def refine_depths(depths, primary, final_stage, track_masks, objects, cameras, poses,
                  images, source, cache, plane_intervals, verification=None, excluded=None):
    labels = {i: t.core for i, t in track_masks.items()}
    gray = {i: cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY) for i,rgb in images.items()}
    centers = {i: -pose[:,:3].T @ pose[:,3] for i, pose in poses.items()}
    donors = observations(depths,primary,labels,objects,cameras,poses,source,plane_intervals)
    from track_surfaces import build_surfaces
    surfaces = build_surfaces(objects, labels, cameras, poses, track_masks)
    folder = cache/"tracked_depth"
    folder.mkdir(exist_ok=True)
    transfers, counts = {}, {}
    for i, depth in depths.items():
        eligible = final_stage[i] | primary[i]
        if excluded:
            eligible &= ~excluded[i]
        changed, z, normal, stats = choose_depth(
            i, depth, eligible, donors, labels, gray, poses, cameras, centers, folder,
            verification, surfaces, track_masks)
        # Donor maps were frozen before this loop. A replacement never votes for another.
        depth[changed] = z
        primary[i][changed] = False
        final_stage[i][changed] = False
        transfers[i] = changed, normal
        counts[i] = stats
        print(f"[SAM2 깊이 후보] frame {i}: 후보 {stats['proposed']:,} / "
              f"교체 {len(z):,} (정합점 평면 {stats['plane_replaced']:,}, "
              f"다른 시점 깊이 {len(z)-stats['plane_replaced']:,})", flush=True)
    (folder/"summary.json").write_text(json.dumps(counts,indent=2),encoding="utf-8")
    return transfers
