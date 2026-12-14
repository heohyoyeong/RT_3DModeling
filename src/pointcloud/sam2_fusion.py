"""Track-aware fusion and conservative free-space checks for SAM2 full-scene runs.
Unknown masks, occlusion, and isolated disagreements are not background evidence.
No object class, world up, or object dimensions are assumed.
"""
import json
import colorsys
from pathlib import Path

import cv2
import numpy as np


class TrackMasks:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.core = data['core_ids'].astype(np.int32, copy=False)
            self.ids = data['ids'].astype(np.int64, copy=False)
            self.bits = data['masks']
        self.index = {int(k): i for i, k in enumerate(self.ids)}
        self._dilated = {}
        if self.bits.shape != (len(self.ids), self.core.shape[0], (self.core.shape[1]+7)//8):
            raise ValueError(f'Invalid registered SAM2 masks: {path}')

    def contains(self, label, x, y):
        return (self.bits[self.index[int(label)], y, x//8] & (128 >> (x%8))) != 0

    def compatible(self, labels, x, y):
        """A conflict requires two known interiors and a visible reference ID.
        Parent/part overlaps are accepted when the reference mask contains the pixel.
        """
        other = self.core[y, x]
        conflict = np.zeros(len(x), bool)
        for label in np.unique(labels[(labels >= 0) & (other >= 0) & (other != labels)]):
            if int(label) not in self.index:
                continue  # disappeared/occluded/untracked ID: unknown
            rows = np.flatnonzero((labels == label) & (other >= 0) & (other != label))
            conflict[rows] = ~self.contains(label, x[rows], y[rows])
        return ~conflict

    def matching_track(self, labels, x, y):
        """Known reference IDs require actual membership, not an unknown-ID pass.
        Overlapping parent/part masks are handled by membership, not core equality.
        An unknown reference cannot establish a track vote.
        """
        match = np.zeros(len(x), bool)
        for label in np.unique(labels[labels >= 0]):
            if int(label) in self.index:
                rows = np.flatnonzero(labels == label)
                match[rows] = self.contains(label, x[rows], y[rows])
        return match

    def outside_track(self, labels, x, y, margin):
        """Only a present, nonempty track can contradict its projected location."""
        outside = np.zeros(len(x), bool)
        h,w = self.core.shape
        for label in np.unique(labels[labels >= 0]):
            if int(label) not in self.index or not self.bits[self.index[int(label)]].any():
                continue
            rows = np.flatnonzero(labels == label)
            key = (int(label),int(margin))
            if key not in self._dilated:
                mask = np.unpackbits(self.bits[self.index[int(label)]],axis=1,count=w)
                if margin:
                    mask = cv2.dilate(mask,np.ones((2*margin+1,2*margin+1),np.uint8))
                self._dilated[key] = np.packbits(mask,axis=1)
            packed = self._dilated[key]
            xx,yy = x[rows],y[rows]
            outside[rows] = (packed[yy,xx//8] & (128>>(xx%8)))==0
        return outside

    def selected(self, ids, x, y):
        keep = np.zeros(len(x), bool)
        for label in ids:
            if label in self.index:
                keep |= self.contains(label, x, y)
        return keep


def options(opts):
    config = dict(enabled=True, depth_margin=0.05, support_tolerance=0.02,
                  interior_depth_spread=0.04, min_angle_deg=15.0,
                  min_negative_views=2,
                  min_retained_fraction=0.55, retention_policy="apply",
                  min_interior_samples=5, max_validation_views=24, target_track_ids=[],
                  region_strict=True, region_margin_px=2, region_min_conflicts=2,
                  region_min_independent_views=2, remove_ground=False)
    config.update(opts or {})
    if not isinstance(config['remove_ground'], bool):
        raise ValueError("sam2_fusion.remove_ground must be a boolean")
    for k in ('depth_margin','support_tolerance','interior_depth_spread'):
        if not 0 < float(config[k]) < .5:
            raise ValueError(f'sam2_fusion.{k} must be in (0, 0.5)')
    if config['depth_margin'] <= config['support_tolerance']:
        raise ValueError('depth_margin must exceed support_tolerance')
    if not 0 < config['min_angle_deg'] < 90 or not 2 <= config['min_negative_views'] <= 8:
        raise ValueError('Invalid sam2_fusion angle or vote count')
    if config['max_validation_views'] < config['min_negative_views'] or not 0 < config['min_retained_fraction'] <= 1:
        raise ValueError('Invalid sam2_fusion validation limit')
    if not isinstance(config['target_track_ids'], list) or any(type(x) is not int or x < 0 for x in config['target_track_ids']):
        raise ValueError('target_track_ids must be a list of nonnegative SAM2 track IDs')
    if config["retention_policy"] not in ("apply", "abort"):
        raise ValueError("sam2_fusion.retention_policy must be apply or abort")
    if not 1 <= config["min_interior_samples"] <= 9:
        raise ValueError("sam2_fusion.min_interior_samples must be 1..9")
    if not 0 <= int(config["region_margin_px"]) <= 8 or not 2 <= int(config["region_min_conflicts"]) <= 8 or not 2 <= int(config["region_min_independent_views"]) <= 4:
        raise ValueError("Invalid SAM2 regional validation settings")
    return config


def project(points, pose, camera):
    cam = points @ pose[:, :3].T + pose[:, 3]
    pix = cam @ camera.T
    z = cam[:, 2]
    uv = pix[:, :2] / np.maximum(pix[:, 2:], 1e-12)
    return uv, z


def interior_depth(depth, primary, fused, core, spread, min_samples=5):
    """A locally consistent region (or unassigned patch) with corroborated depth.

    Missing neighbors abstain instead of making the entire patch invalid.
    A nearer supported neighbor or a known different region still blocks
    free-space certification. The center must itself have support.
    """
    valid = primary & fused & np.isfinite(depth) & (depth > 0)
    z = np.where(valid, depth, 0).astype(np.float32)
    kernel = np.ones((3, 3), np.uint8)
    samples = cv2.boxFilter(valid.astype(np.float32), -1, (3, 3), normalize=False,
                            borderType=cv2.BORDER_CONSTANT)
    low = cv2.erode(np.where(valid,z,np.inf).astype(np.float32), kernel,
                    borderType=cv2.BORDER_CONSTANT, borderValue=float('inf'))
    high = cv2.dilate(z, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    c = core.astype(np.float32)
    known_min = cv2.erode(np.where(core>=0,c,np.inf).astype(np.float32),kernel,
                          borderType=cv2.BORDER_CONSTANT,borderValue=float('inf'))
    known_max = cv2.dilate(c,kernel,borderType=cv2.BORDER_CONSTANT,borderValue=-1)
    same_region = ((core>=0) & (known_min==c) & (known_max==c)) | ((core<0) & (known_max<0))
    interior = (same_region & valid & (samples>=min_samples) & np.isfinite(low) & (low>0)
                & (high<=low*(1+spread)))
    return np.where(interior,low,0), z


def corroborated_depth(i, depths, primary, final_stage, fused, poses, cameras, tracks,
                       centers, graph, cfg):
    """Recover reliable witness pixels excluded by the old normal/fusion gate.

    Only all-stage confident reference depths with two depth-consistent,
    angularly independent source observations become additional witnesses.
    No depth value is interpolated or created by this function.
    """
    depth = depths[i]
    support = fused[i] & final_stage[i]
    y,x = np.nonzero(primary[i] & ~support)
    if not len(x):
        return support
    P = poses[i]
    pix = np.column_stack((x,y,np.ones(len(x))))
    z = depth[y,x]
    points = ((pix @ np.linalg.inv(cameras[i]).T)*z[:,None]-P[:,3]) @ P[:,:3]
    labels = tracks[i].core[y,x]
    views = list(dict.fromkeys([*graph.get(i,[]), *diverse_views(i,points,centers,12)]))
    count = np.zeros(len(x),np.uint8)
    slots = np.zeros((len(x),2,3),np.float32)
    ref = centers[i]-points
    ref /= np.maximum(np.linalg.norm(ref,axis=1,keepdims=True),1e-12)
    cosine = np.cos(np.deg2rad(8))
    for j in views:
        if j==i or j not in centers:
            continue
        uv,zz = project(points,poses[j],cameras[j])
        h,w = depths[j].shape
        rows = np.flatnonzero((count<2)&(zz>0)&np.isfinite(uv).all(1)&
                              (uv[:,0]>=1)&(uv[:,0]<=w-2)&(uv[:,1]>=1)&(uv[:,1]<=h-2))
        if not len(rows):
            continue
        u,v = np.rint(uv[rows]).astype(int).T
        other = depths[j][v,u]
        rays = centers[j]-points[rows]
        rays /= np.maximum(np.linalg.norm(rays,axis=1,keepdims=True),1e-12)
        good = (final_stage[j][v,u] & (other>0) &
                (abs(other-zz[rows])<=cfg['support_tolerance']*zz[rows]) &
                ((ref[rows]*rays).sum(1)<cosine) &
                ((labels[rows]<0) | tracks[j].matching_track(labels[rows],u,v)))
        independent_add(slots,count,rows[good],rays[good],cosine)
    support[y[count>=2],x[count>=2]] = True
    return support


def write_candidates(path, points, colors):
    """Binary PLY including a valid zero-vertex header when there are no hits."""
    n = sum(len(p) for p in points)
    dtype = np.dtype([('x','<f8'),('y','<f8'),('z','<f8'),
                      ('red','u1'),('green','u1'),('blue','u1')])
    pending = path.with_suffix('.tmp')
    with pending.open('wb') as f:
        f.write((f'ply\nformat binary_little_endian 1.0\nelement vertex {n}\n'
                 'property double x\nproperty double y\nproperty double z\n'
                 'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n').encode('ascii'))
        for xyz,rgb in zip(points,colors):
            if len(xyz)!=len(rgb):
                raise ValueError('candidate XYZ/RGB count mismatch')
            rec = np.empty(len(xyz),dtype=dtype)
            rec['x'],rec['y'],rec['z'] = xyz.T
            rec['red'],rec['green'],rec['blue'] = np.rint(np.clip(rgb,0,1)*255).astype(np.uint8).T
            rec.tofile(f)
    pending.replace(path)


def init_audit(cache, status, cfg=None, **details):
    audit = cache/'sam2_fusion'
    audit.mkdir(parents=True,exist_ok=True)
    write_candidates(audit/'rejected_candidates.ply',[],[])
    report = dict(policy='sam2_track_fusion_v3',status=status,settings=cfg,
                  proposed_removed=0,removed=0,applied=False,**details)
    (audit/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return audit


def diverse_views(origin, points, centers, limit):
    ids = [i for i in centers if i != origin]
    if len(ids) <= limit:
        return ids
    center = np.median(points, axis=0)
    rays = np.asarray([centers[i]-center for i in ids])
    rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-12)
    ref = centers[origin]-center
    ref /= max(np.linalg.norm(ref), 1e-12)
    # Farthest angular sampling, preserving multiple viewing directions.
    nearest = rays @ ref
    chosen = []
    for _ in range(limit):
        j = int(nearest.argmin())
        chosen.append(ids[j])
        nearest = np.maximum(nearest, rays @ rays[j])
        nearest[[ids.index(i) for i in chosen]] = np.inf
    return chosen


def independent_add(slots, count, rows, rays, cosine):
    if not len(rows):
        return
    valid = count[rows] < slots.shape[1]
    rows, rays = rows[valid], rays[valid]
    if not len(rows):
        return
    used = np.arange(slots.shape[1])[None, :] < count[rows, None]
    separate = (~used | ((slots[rows] * rays[:, None]).sum(2) < cosine)).all(1)
    rows, rays = rows[separate], rays[separate]
    slots[rows, count[rows]] = rays
    count[rows] += 1


def classify(points, labels, origin, views, poses, cameras, tracks, surfaces, centers, cfg):
    """Reject if distinct cameras observe a farther reliable surface through the candidate.
    A closer return means occlusion, not rejection. Matching reliable depths contribute positive evidence, not an absolute veto.
    Unknown source IDs may be tested against known destination interiors.
    """
    n = len(points)
    minimum = cfg['min_negative_views']
    neg = np.zeros(n, np.uint8)
    pos = np.zeros(n, np.uint8)
    cap = max(8, minimum)
    neg_rays = np.zeros((n, cap, 3), np.float32)
    pos_rays = np.zeros((n, cap, 3), np.float32)
    cos = np.cos(np.deg2rad(cfg['min_angle_deg']))
    region_neg = np.zeros(n,np.uint8)
    region_rays = np.zeros((n,cap,3),np.float32)
    for j in views:
        if j == origin:
            continue
        low, supported = surfaces[j]
        h,w = low.shape
        uv,z = project(points, poses[j], cameras[j])
        rows = np.flatnonzero((z > 0) & np.isfinite(uv).all(1) & (uv[:,0] >= 1) &
                              (uv[:,0] <= w-2) & (uv[:,1] >= 1) & (uv[:,1] <= h-2))
        if not len(rows):
            continue
        x,y = np.rint(uv[rows]).astype(np.int32).T
        ray = centers[j]-points[rows]
        ray /= np.maximum(np.linalg.norm(ray,axis=1,keepdims=True), 1e-12)
        zz = z[rows]
        # Do not delete if any nearby high-confidence pixel agrees (rounding/pose uncertainty).
        match = np.zeros(len(rows), bool)
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                value = supported[y+dy,x+dx]
                close = (value > 0) & (abs(value-zz) <= cfg['support_tolerance']*zz)
                # Unknown or nested masks can provide geometric support; known conflicts cannot.
                if close.any():
                    k = np.flatnonzero(close)
                    close[k] &= ((labels[rows[k]]<0) | tracks[j].matching_track(labels[rows[k]], x[k]+dx, y[k]+dy))
                match |= close
        independent_add(pos_rays, pos, rows[match], ray[match], cos)
        far = (low[y,x] > zz*(1+cfg['depth_margin'])) & ~match
        # Unknown source ID is not a reason to skip a positive free-space observation.
        independent_add(neg_rays, neg, rows[far], ray[far], cos)
        if cfg['region_strict']:
            # A different visible region at the same or a farther supported depth
            # is a contradiction. A nearer surface can occlude the candidate.
            # Require a stable local witness; missing depth/track is not negative evidence.
            outside = tracks[j].outside_track(labels[rows],x,y,cfg['region_margin_px'])
            visible = (low[y,x]>0) & (zz <= low[y,x]*(1+cfg['support_tolerance']))
            conflict = outside & visible & ~match & (tracks[j].core[y,x]>=0)
            independent_add(region_rays,region_neg,rows[conflict],ray[conflict],cos)
    free = (neg >= minimum) & (neg.astype(np.int16) >= 2*pos.astype(np.int16)+1)
    region = (region_neg >= cfg['region_min_conflicts']) & (region_neg > pos)
    return free | region, neg, pos, region


def filter_fused(xyz, colors, normals, depths, primary, final_stage, poses, cameras,
                 frame_ids, tracks, cache, cfg, fusion_stats, graph):
    """Freeze witnesses, audit every outcome, then synchronize output masks and PLY."""
    audit = init_audit(cache,'running',cfg)
    print(f'[SAM2 전역 검증 시작] {len(frame_ids)}시점 / {audit}',flush=True)
    fused, surfaces, witness_stats = {}, {}, {}
    centers = {i:-poses[i][:,:3].T @ poses[i][:,3] for i in frame_ids}
    for index,i in enumerate(frame_ids):
        path = cache/f'{i:06d}_fused.png'
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise OSError(path)
        fused[i] = image > 0
        if int(fused[i].sum())!=len(xyz[index]):
            raise ValueError(f'SAM2 fusion raster/point count mismatch in frame {i}')
    # Never reuse a depth pixel already explicitly rejected by the preceding
    # visibility-pruning stage as a witness or a positive match.
    witness_primary, witness_final = dict(primary), dict(final_stage)
    for i in frame_ids:
        removed_path = cache/'free_space_deletions'/f'{i:06d}.npz'
        if removed_path.is_file():
            with np.load(removed_path,allow_pickle=False) as data:
                x,y = data['origin_xy'].T
            witness_primary[i] = primary[i].copy()
            witness_final[i] = final_stage[i].copy()
            witness_primary[i][y,x] = False
            witness_final[i][y,x] = False
    for i in frame_ids:
        support = corroborated_depth(i,depths,witness_primary,witness_final,fused,poses,cameras,tracks,centers,graph,cfg)
        low,z = interior_depth(depths[i],witness_final[i],support,tracks[i].core,
                               cfg['interior_depth_spread'],cfg['min_interior_samples'])
        surfaces[i] = low,z
        witness_stats[i] = dict(fused=int(fused[i].sum()),known_core=int((tracks[i].core>=0).sum()),
                                extra_verified=int((support&~fused[i]).sum()),
                                supported=int((z>0).sum()), free_space_pixels=int((low>0).sum()))
    removals, summary = [], {}
    selected = cfg['target_track_ids']
    if selected and not any(set(selected) & set(t.index) for t in tracks.values()):
        raise ValueError('None of target_track_ids are present in the registered SAM2 masks')
    for index,i in enumerate(frame_ids):
        points = xyz[index]
        y,x = np.nonzero(fused[i])
        labels = tracks[i].core[y,x]
        remove = np.zeros(len(points), bool)
        negatives = np.zeros(len(points), np.uint8)
        positives = np.zeros(len(points), np.uint8)
        region_conflicts = np.zeros(len(points),bool)
        if len(points):
            views = diverse_views(i, points, centers, cfg['max_validation_views'])
            for start in range(0,len(points),16384):
                sl = slice(start,start+16384)
                remove[sl], negatives[sl], positives[sl], region_conflicts[sl] = classify(points[sl], labels[sl], i, views,
                                                poses,cameras,tracks,surfaces,centers,cfg)
        target_remove = ~tracks[i].selected(selected,x,y) if selected else np.zeros(len(points),bool)
        removals.append(remove | target_remove)
        summary[i] = dict(before=len(points), free_space_or_region=int(remove.sum()), region_conflicts=int(region_conflicts.sum()),
                          outside_selected_tracks=int(target_remove.sum()),
                          proposed_removed=int((remove|target_remove).sum()),
                          unknown_source_region=int((labels<0).sum()),
                          unknown_source_rejected=int((remove&(labels<0)).sum()),
                          any_negative=int((negatives>0).sum()),
                          two_view_support=int((positives>=2).sum()),
                          negative_views_histogram=np.bincount(negatives,minlength=9).tolist(),
                          positive_views_histogram=np.bincount(positives,minlength=9).tolist())
        print(f'[SAM2 검증] {index+1}/{len(frame_ids)} frame {i}: 후보 {int(removals[-1].sum()):,}/{len(points):,}',flush=True)
    before = sum(len(p) for p in xyz)
    removed = sum(int(m.sum()) for m in removals)
    fraction = (before-removed)/max(before,1)
    low_retention = fraction < cfg['min_retained_fraction'] and not selected
    abort = (before>0 and removed==before) or (low_retention and cfg['retention_policy']=='abort')
    rejected_xyz = [p[m] for p,m in zip(xyz,removals) if m.any()]
    rejected_rgb = [c[m] for c,m in zip(colors,removals) if m.any()]
    write_candidates(audit/'rejected_candidates.ply',rejected_xyz,rejected_rgb)
    report = dict(policy='sam2_track_fusion_v3',status='aborted' if abort else ('applied' if removed else 'no_candidates'),
                  settings=cfg,before=before,proposed_removed=removed,applied=not abort,
                  removed=0 if abort else removed,retained=before if abort else before-removed,
                  proposed_retained_fraction=fraction,low_retention_warning=bool(low_retention),
                  witness_pixels=sum(v['free_space_pixels'] for v in witness_stats.values()),
                  witness_frames=witness_stats,frames=summary,fusion_votes=fusion_stats)
    if report['witness_pixels']==0:
        report['warning']='No valid SAM2 interior free-space witness pixels; no free-space removal is possible.'
        print('[SAM2 경고] 유효한 관측 근거 픽셀 0개',flush=True)
    if low_retention:
        print(f'[SAM2 경고] 보존율 {fraction:.1%} / retention_policy={cfg["retention_policy"]}',flush=True)
    if abort:
        (audit/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        raise ValueError(f'SAM2 removal aborted; candidate PLY saved: {audit}')
    for index,i in enumerate(frame_ids):
        remove = removals[index]
        if not remove.any():
            continue
        y,x = np.nonzero(fused[i])
        keep = ~remove
        xyz[index],colors[index],normals[index] = xyz[index][keep],colors[index][keep],normals[index][keep]
        fused[i][y[remove],x[remove]] = False
        for name in ('fused','recovered'):
            path = cache/f'{i:06d}_{name}.png'
            image = cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
            if image is None or not cv2.imwrite(str(path),np.where(fused[i],image,0).astype(np.uint8)):
                raise OSError(path)
    (audit/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f'[SAM2 전역 검증 완료] {before:,}점 / 후보 {removed:,} / 실제 삭제 {removed:,} / 남음 {before-removed:,}',flush=True)
    print(f'[SAM2 삭제 후보 PLY] {audit/"rejected_candidates.ply"}',flush=True)
    return surfaces


def export_regions(cache, frame_ids, xyz, tracks):
    """Exactly the same point order as the RGB PLY. Retain raw mask membership
    through source frame/pixel so a parent track can include its child parts."""
    frames, xy, labels, rgb = [], [], [], []
    counts = {}
    for i,points in zip(frame_ids,xyz):
        mask = cv2.imread(str(cache/f'{i:06d}_fused.png'),cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise OSError(f'Missing final raster for frame {i}')
        y,x = np.nonzero(mask)
        if len(x)!=len(points):
            raise ValueError(f'SAM2 provenance count mismatch: {i}')
        ids = tracks[i].core[y,x]
        frames.append(np.full(len(x),i,np.int32))
        xy.append(np.column_stack((x,y)).astype(np.int32))
        labels.append(ids)
        colors = np.full((len(x),3),0.45,np.float32)
        for label in np.unique(ids):
            sel = ids==label
            counts[int(label)] = counts.get(int(label),0)+int(sel.sum())
            if label>=0:
                colors[sel] = colorsys.hsv_to_rgb((int(label)*0.61803398875)%1.,.78,.95)
        rgb.append(colors)
    if len(frame_ids)!=len(xyz):
        raise ValueError('SAM2 provenance frame count mismatch')
    audit=cache/'sam2_fusion'
    np.savez_compressed(audit/'point_regions.npz',frame=np.concatenate(frames),
                        xy=np.concatenate(xy),track_id=np.concatenate(labels))
    write_candidates(audit/'region_points.ply',xyz,rgb)
    unknown=[p[l<0] for p,l in zip(xyz,labels)]
    write_candidates(audit/'unknown_region_points.ply',unknown,
                     [np.full((len(p),3),.65,np.float32) for p in unknown])
    (audit/'region_counts.json').write_text(json.dumps(dict(points=sum(counts.values()),primary_track_counts=counts,
                    unknown=counts.get(-1,0), available_track_ids=sorted({int(k) for t in tracks.values() for k in t.ids})),indent=2),encoding='utf-8')
    print(f'[SAM2 영역 출처] {sum(counts.values()):,}점 / 미분류 {counts.get(-1,0):,}점',flush=True)
