"""Triangulate local RGB cloud samples only where another camera observes the patch."""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.spatial import Delaunay, QhullError, cKDTree


@dataclass
class View:
    grid: np.ndarray
    depth: np.ndarray
    camera: np.ndarray
    pose: np.ndarray
    center: np.ndarray
    measured: np.ndarray


def _project(points, pose, camera):
    local = points @ pose[:, :3].T + pose[:, 3]
    uv = local @ camera.T
    return uv[..., :2] / np.maximum(uv[..., 2:], 1e-8), local[..., 2]


def _visible_cloud_samples(xyz, pose, camera, measured):
    """Z-buffer the surviving PLY. Only keep exact-ray, observed depth matches."""
    h, w = measured.shape
    nearest = np.full(h*w, np.inf)
    indices = np.full(h*w, -1, np.int32)
    chunk = 200_000
    for start in range(0, len(xyz), chunk):
        uv, z = _project(xyz[start:start+chunk], pose, camera)
        good = (np.isfinite(z) & (z > 0) & (uv[:,0] >= 0) & (uv[:,0] <= w-1)
                & (uv[:,1] >= 0) & (uv[:,1] <= h-1))
        rows = np.flatnonzero(good)
        x, y = np.rint(uv[rows]).astype(np.int32).T
        pixels = y*w + x
        # Keep the nearest point even if its depth later fails the check:
        # a different point behind an occluder cannot certify this camera ray.
        order = np.lexsort((z[rows], pixels))
        if not len(order):
            continue
        first = order[np.r_[True, np.diff(pixels[order]) != 0]]
        dst = pixels[first]
        src = rows[first]
        closer = z[src] < nearest[dst]
        dst, src = dst[closer], src[closer]
        nearest[dst] = z[src]
        indices[dst] = start + src
    mz = measured.ravel()
    agrees = (indices >= 0) & (mz > 0) & (np.abs(nearest-mz) <= .012*mz)
    grid = np.where(agrees, indices, -1).reshape(h,w)
    depth = np.where(agrees, nearest, 0).astype(np.float32).reshape(h,w)
    return grid, depth


def _load_views(xyz, provenance, root, poses, fusion):
    explicit = Path(provenance).is_file()
    frames = xy = None
    if explicit:
        with np.load(provenance) as data:
            frames, xy = data["frame"], data["xy"]
        if len(frames) != len(xyz) or xy.shape != (len(xyz), 2):
            raise ValueError("점군과 프레임별 픽셀 기록의 크기가 다릅니다.")
        ids = np.unique(frames)
    else:
        files = sorted(Path(fusion).glob("*_fused.png"))
        ids = [int(p.name.split("_")[0]) for p in files]
        coords = []
        for path in files:
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise OSError(path)
            coords.append(np.argwhere(image != 0)[:, ::-1])
        if coords and sum(map(len, coords)) == len(xyz):
            frames = np.repeat(ids, list(map(len, coords)))
            xy = np.concatenate(coords)
        del coords
        if not ids:
            ids = sorted(int(p.stem) for p in Path(root).glob("*.npz") if p.stem.isdecimal())

    def read_views(use_order):
        views = {}
        footprint = np.zeros(len(xyz), np.float32)
        for frame in ids:
            with np.load(root / f"{frame:06d}.npz") as data:
                camera, pose = data["K"], data["pose"]
                raw = data["depth"]
                measured = np.zeros(raw.shape, np.float32)
                if "photo_pass" in data:
                    valid = data["photo_pass"].astype(bool) & np.isfinite(raw) & (raw > 0)
                    measured[valid] = raw[valid]
            if not np.allclose(pose, poses[frame]):
                raise ValueError(f"캐시와 등록 카메라 불일치: {frame}")
            focal = np.sqrt(camera[0,0]*camera[1,1])
            if use_order:
                rows = np.flatnonzero(frames == frame)
                x,y = xy[rows].T
                in_bounds = ((x >= 0) & (x < raw.shape[1]) & (y >= 0) & (y < raw.shape[0])).all()
                uv,z = _project(xyz[rows], pose, camera)
                valid = (z > 0) & np.isfinite(z) & (np.linalg.norm(uv - xy[rows], axis=1) <= 2)
                if not in_bounds or (len(rows) and valid.mean() < .95):
                    if explicit:
                        raise ValueError(f"점군 출처와 영상 투영 불일치: {frame}")
                    return None
                grid = np.full(raw.shape, -1, np.int32)
                depth = np.zeros(raw.shape, np.float32)
                grid[y[valid],x[valid]] = rows[valid]
                depth[y[valid],x[valid]] = z[valid]
                footprint[rows[valid]] = z[valid]/focal
            else:
                grid, depth = _visible_cloud_samples(xyz, pose, camera, measured)
                present = grid >= 0
                rows = grid[present]
                scale = depth[present]/focal
                old = footprint[rows]
                footprint[rows] = np.where(old > 0, np.minimum(old,scale), scale)
                # Without provenance an unmeasured pixel must never borrow a
                # neighbour's depth and certify the projected point as a witness.
                measured[measured == 0] = np.nan
            views[int(frame)] = View(grid, depth, camera, pose, -pose[:, :3].T @ pose[:, 3], measured)
        return views, footprint

    if frames is not None:
        ordered = read_views(True)
        if ordered is not None:
            return ordered
    return read_views(False)


def _local_faces(v):
    # A coarse sample is sufficient on an uninterrupted sheet. Keep the original
    # sampling at thin strips and depth steps so both sides of their width survive.
    y, x = np.nonzero(v.grid >= 0)
    if len(x) < 3:
        return
    z = v.depth[y,x]
    pad = np.pad(v.depth, 1)
    neighbours = np.zeros(len(x), np.uint8)
    jump = np.zeros(len(x), bool)
    for dy, dx in ((0,1),(0,-1),(1,0),(-1,0),(1,1),(-1,1),(1,-1),(-1,-1)):
        other = pad[y+1+dy, x+1+dx]
        close = abs(other-z) <= .018*z
        neighbours += close
        jump |= (other > 0) & ~close
    bins = np.floor(np.log(z) / np.log(1.12)).astype(np.int32)
    cell = (y//3)*(v.grid.shape[1]//3+1) + x//3
    cost = abs(x%3-1) + abs(y%3-1)
    order = np.lexsort((cost, bins, cell))
    first = np.r_[True, (np.diff(cell[order]) != 0) | (np.diff(bins[order]) != 0)]
    keep = (neighbours <= 4) | jump
    keep[order[first]] = True
    x, y, bins = x[keep], y[keep], bins[keep]
    coords = np.column_stack((x,y))
    for band in np.unique(bins):
        rows = np.flatnonzero((bins == band) | (bins == band+1))
        if len(rows) < 3:
            continue
        try:
            tri = rows[Delaunay(coords[rows]).simplices]
        except QhullError:
            continue
        uv = coords[tri]
        lengths = np.linalg.norm(uv - uv[:,[1,2,0]], axis=2)
        local = (bins[tri].min(1) == band) & (lengths.max(1) <= 6.5)
        if local.any():
            yield v.grid[y[tri[local]],x[tri[local]]]


def _observed(samples, view):
    uv, z = _project(samples, view.pose, view.camera)
    h,w = view.grid.shape
    uv = np.rint(uv).astype(np.int32)
    x, y = uv[...,0], uv[...,1]
    inside = (x>=1) & (x<w-1) & (y>=1) & (y<h-1) & (z>0)
    x = np.clip(x, 1,w-2)
    y = np.clip(y, 1,h-2)
    central = view.depth[y,x]
    # An observed occluder cannot certify a triangle behind it. Nor can a gap
    # containing a clearly seen background certify a bridge across free space.
    tol = .012*z
    agrees = abs(central-z) <= tol
    # Fused samples are authoritative. At empty pixels use the confident
    # depth measured on this exact camera ray before considering neighbours.
    measured = view.measured[y, x]
    agrees |= (central == 0) & (measured > 0) & (abs(measured-z) <= tol)
    missing = (central == 0) & (measured == 0)
    for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
        agrees |= missing & (abs(view.depth[y+dy,x+dx]-z) <= tol)
    return (inside & agrees).all(1)


def _sparse_patches(xyz, normals, footprint, views, used):
    """Connect interleaved observations where no single raster has enough neighbours."""
    if not used.any():
        return
    source = np.full(len(xyz), -1, np.int32)
    seeds = []
    existing = cKDTree(xyz[used])
    for frame,v in views.items():
        y,x = np.nonzero(v.grid >= 0)
        ids = v.grid[y,x]
        source[ids] = frame
        z = v.depth[y,x]
        pad = np.pad(v.depth,1)
        neighbours = np.zeros(len(ids),np.uint8)
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,1),(1,-1),(-1,-1)):
            neighbours += abs(pad[y+1+dy,x+1+dx]-z) < .018*z
        ids = ids[(neighbours <= 4) & ~used[ids]]
        dist = existing.query(xyz[ids],workers=4)[0]
        seeds.extend(ids[dist > footprint[ids]].tolist())
    if not seeds:
        return
    del existing
    tree = cKDTree(xyz)
    bins = 8
    print(f"[메시] 영상 격자에서 연결되지 않은 관측점 {len(seeds):,}개 검사",flush=True)
    seeds = np.array(seeds)
    for start in range(0,len(seeds),1536):
        ids = seeds[start:start+1536]
        scale = footprint[ids]
        N = normals[ids]
        helper = np.eye(3)[np.argmin(abs(N),axis=1)]
        U = np.cross(N,helper)
        U /= np.maximum(np.linalg.norm(U,axis=1,keepdims=True),1e-10)
        V = np.cross(N,U)
        dist, near = tree.query(xyz[ids],k=min(40,len(xyz)),workers=4)
        delta = xyz[near]-xyz[ids,None]
        height = np.einsum('nkj,nj->nk',delta,N)
        alignment = np.einsum('nkj,nj->nk',normals[near],N)
        same = ((abs(height) < .75*scale[:,None]) & (alignment>.5)
                & (source[near]>=0) & (dist <= 4*scale[:,None]))
        selectable = same & (dist > .55*scale[:,None]) & (dist < 3.2*scale[:,None])
        angle = np.arctan2(np.einsum('nkj,nj->nk',delta,V),np.einsum('nkj,nj->nk',delta,U))
        sector = np.floor((angle+np.pi)*bins/(2*np.pi)).astype(int)%bins
        local = np.arange(len(ids))
        ring = np.full((len(ids),bins),-1,int)
        for side in range(bins):
            cost = np.where(selectable & (sector==side),abs(dist-1.8*scale[:,None]),np.inf)
            col = cost.argmin(1)
            hit = np.isfinite(cost[local,col])
            ring[hit,side] = near[hit,col[hit]]
        # A missing sector is an open boundary. Never fan across that gap.
        r,side = np.nonzero((ring>=0)&(np.roll(ring,-1,axis=1)>=0))
        faces = np.column_stack((ids[r],ring[r,side],ring[r,(side+1)%bins]))
        if not len(r):
            continue
        p = xyz[faces]; fn = np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])
        area = np.linalg.norm(fn,axis=1)
        facing = np.einsum('nj,nj->n',fn,N[r])
        valid = (facing>.6*area) & (area>.18*scale[r]**2)
        r,faces,p = r[valid],faces[valid],p[valid]
        # A witness needs separate samples on this tangent patch, close to ALL
        # three corners. It must actually see the center without a measured depth
        # step. The two witnesses must have distinct lines of sight.
        center = p.mean(1)
        first = np.full(len(r),-1,int)
        first_ray = np.zeros_like(center)
        confirmed = np.zeros(len(r),bool)
        for frame in np.unique(source[near][same]):
            members = same & (source[near]==frame)
            rows = np.flatnonzero(~confirmed & (members.sum(1)[r]>=2))
            if not len(rows):
                continue
            v = views[frame]
            uv,z = _project(center[rows],v.pose,v.camera)
            x,y = np.rint(uv).astype(int).T
            h,w = v.depth.shape
            inside = (z>0)&(x>=0)&(x<w)&(y>=0)&(y<h)
            rows,x,y,z = rows[inside],x[inside],y[inside],z[inside]
            observed = v.depth[y,x]
            measured = v.measured[y,x]
            observed = np.where(observed > 0, observed, measured)
            rows = rows[(observed==0) | (abs(observed-z)<.012*z)]
            for corner in range(3):
                sample = xyz[near[r[rows]]]-p[rows,corner,None]
                close = np.einsum('nkj,nkj->nk',sample,sample)<(1.8*scale[r[rows],None])**2
                rows = rows[(close & members[r[rows]]).any(1)]
            ray = center[rows]-v.center
            ray /= np.maximum(np.linalg.norm(ray,axis=1,keepdims=True),1e-10)
            cosine = (ray*first_ray[rows]).sum(1)
            confirmed[rows] |= (first[rows]>=0) & (cosine>0) & (cosine<np.cos(np.deg2rad(2)))
            fresh = first[rows]<0
            first[rows[fresh]],first_ray[rows[fresh]] = frame,ray[fresh]
        if confirmed.any():
            yield faces[confirmed].astype(np.int32)


def _weld(xyz, colors, normals, footprints, triangles):
    # Snap to an actual input vertex. Grid size scales with the local projected
    # pixel, and opposite-facing samples of thin sheets remain separate.
    used, inv = np.unique(triangles, return_inverse=True)
    scale = footprints[used]
    exponent = np.floor(np.log2(scale)).astype(np.int32)
    width = np.exp2(exponent.astype(float))
    cell = np.floor((xyz[used]-xyz[used].min(0))/width[:,None]).astype(np.int64)
    n = normals[used]
    axis = np.argmax(abs(n), axis=1)
    side = axis*2 + (n[np.arange(len(n)),axis] < 0)
    keys = np.column_stack((exponent, cell, side))
    _, first, vertex = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    pts = used[first]
    tri = vertex[inv.reshape(-1,3)].astype(np.int32)
    valid = (tri[:,0]!=tri[:,1]) & (tri[:,1]!=tri[:,2]) & (tri[:,0]!=tri[:,2])
    tri = tri[valid]
    _, unique = np.unique(np.sort(tri,axis=1), axis=0, return_index=True)
    tri = tri[np.sort(unique)]
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(xyz[pts]),
                                     o3d.utility.Vector3iVector(tri))
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors[pts])
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh


def _mesh_depths(mesh, views):
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    depths = {}
    for frame, v in views.items():
        y, x = np.indices(v.depth.shape)
        # Unnormalised camera rays: t_hit is camera Z, as in the saved maps.
        rays = np.stack((x, y, np.ones_like(x)), axis=-1) @ np.linalg.inv(v.camera).T
        direction = rays @ v.pose[:, :3]
        origin = np.broadcast_to(v.center, direction.shape)
        camera_rays = np.concatenate((origin, direction), axis=2).astype(np.float32)
        depths[frame] = scene.cast_rays(o3d.core.Tensor(camera_rays))["t_hit"].numpy()
    return depths


def _missing_in_mesh(samples, view, rendered):
    uv, z = _project(samples, view.pose, view.camera)
    x, y = np.rint(uv).astype(int).transpose(2, 0, 1)
    h, w = rendered.shape
    inside = (z > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    hit = rendered[y.clip(0,h-1), x.clip(0,w-1)]
    # An occluded sample or a surface already present at the observed depth
    # supplies no evidence of a hole. Require the center and a majority of rays.
    missing = inside & (hit > 1.012*z)
    return missing[:, -1] & (missing.sum(axis=1) >= 4)


def build_mesh(cloud, provenance_path, depth_root, poses, fused_root=None, base_mesh=None):
    xyz, colors, normals = (np.asarray(a) for a in (cloud.points, cloud.colors, cloud.normals))
    if not len(xyz) or colors.shape != xyz.shape or normals.shape != xyz.shape:
        raise ValueError("RGB 및 법선이 있는 점군이 필요합니다.")
    views, footprint = _load_views(xyz, provenance_path, depth_root, poses, fused_root or depth_root)
    rendered = _mesh_depths(base_mesh, views) if base_mesh is not None else {}
    parts = []
    candidate_count = 0
    frame_stats = {}
    for frame, v in views.items():
        # Include nearby camera positions across the loop closure and temporal
        # neighbours. For each face, use actual ray separation to verify parallax.
        by_position = sorted((j for j in views if j!=frame),key=lambda j:np.linalg.norm(views[j].center-v.center))
        by_time = sorted(by_position,key=lambda j:abs(j-frame))
        others = list(dict.fromkeys(by_time[:8]+by_position[:12]))
        confirmed = 0
        for local in _local_faces(v):
            for start in range(0,len(local),4096):
                tri = local[start:start+4096]
                p = xyz[tri]
                edges = p[:,[1,2,0]]-p
                fn = np.cross(edges[:,0], -edges[:,2])
                area = np.linalg.norm(fn,axis=1)
                scale = footprint[tri].mean(1)
                face_n = fn / np.maximum(area[:,None],1e-12)
                align = np.einsum('ij,ikj->ik',face_n,normals[tri])
                ok = ((area > .08*scale**2) & (np.linalg.norm(edges,axis=2).max(1) < 12*scale)
                      & (abs(np.median(align,axis=1)) > .45))
                tri, p, align = tri[ok], p[ok], align[ok]
                flipped = np.median(align,axis=1)<0
                tri[flipped] = tri[flipped][:,[0,2,1]]
                center = p.mean(1)
                samples = np.concatenate((p,(p+p[:,[1,2,0]])*.5,center[:,None]),axis=1)
                ok = _observed(samples, v)
                if rendered:
                    ok &= _missing_in_mesh(samples, v, rendered[frame])
                tri,samples,center = tri[ok],samples[ok],center[ok]
                candidate_count += len(tri)
                accepted = np.zeros(len(tri),bool)
                ray = center-v.center
                length = np.linalg.norm(ray,axis=1)
                for j in others:
                    rows = np.flatnonzero(~accepted)
                    if not len(rows):
                        break
                    view = views[j]
                    b = center[rows]-view.center
                    cosine = (ray[rows]*b).sum(1)/np.maximum(length[rows]*np.linalg.norm(b,axis=1),1e-12)
                    # Avoid both coincident camera rays and viewing a thin surface
                    # through its back. Also reject edge-on triangles in the witness.
                    rows = rows[(cosine<np.cos(np.deg2rad(2))) & (cosine>0)]
                    if not len(rows):
                        continue
                    uv,_ = _project(samples[rows,:3],view.pose,view.camera)
                    a,b = uv[:,1]-uv[:,0],uv[:,2]-uv[:,0]
                    rows = rows[abs(a[:,0]*b[:,1]-a[:,1]*b[:,0])>.35]
                    if len(rows):
                        hit = _observed(samples[rows],view)
                        if rendered:
                            hit &= _missing_in_mesh(samples[rows], view, rendered[j])
                        accepted[rows] = hit
                if accepted.any():
                    parts.append(tri[accepted])
                    confirmed += int(accepted.sum())
        frame_stats[frame] = confirmed
        print(f"[관측 메시] frame {frame}: {confirmed:,}면 확인",flush=True)
    if not parts and rendered:
        return None, dict(local_candidates=candidate_count, output_faces=0)
    if not parts:
        raise ValueError("두 시점에서 연결이 확인된 이웃 점이 없습니다.")
    used = np.zeros(len(xyz),bool)
    for part in parts:
        used[part] = True
    sparse_count = 0
    for patch in (() if rendered else _sparse_patches(xyz,normals,footprint,views,used)):
        parts.append(patch)
        sparse_count += len(patch)
    tri = np.concatenate(parts)
    mesh = _weld(xyz,colors,normals,footprint,tri)
    return mesh, dict(local_candidates=candidate_count, multiview_confirmed=len(tri),
                      interleaved_view_faces=sparse_count, output_faces=len(mesh.triangles),
                      confirmed_by_frame=frame_stats)


def _boundary_edges(faces):
    edges = faces[:, [[0,1],[1,2],[2,0]]].reshape(-1,2)
    edges.sort(axis=1)
    edge, count = np.unique(edges, axis=0, return_counts=True)
    return edge[count == 1]


def join_surface(base, patch, voxel):
    """Join matching open edges within one voxel, leaving unsupported gaps open."""
    if patch is None:
        return base, 0
    if len(patch.triangles) > 600000:
        patch = patch.simplify_quadric_decimation(600000, boundary_weight=4.)
    patch.compute_vertex_normals()
    base_edges = _boundary_edges(np.asarray(base.triangles))
    patch_edges = _boundary_edges(np.asarray(patch.triangles))
    nb = len(base.vertices)
    mapping = nb + np.arange(len(patch.vertices))
    if len(base_edges) and len(patch_edges):
        a = np.unique(base_edges)
        b = np.unique(patch_edges)
        tree = cKDTree(np.asarray(base.vertices)[a])
        distance, local = tree.query(np.asarray(patch.vertices)[b])
        nearest = a[local]
        normals = np.asarray(patch.vertex_normals)[b]
        alignment = np.abs((normals*np.asarray(base.vertex_normals)[nearest]).sum(1))
        target = np.full(len(mapping), -1)
        keep = (distance <= voxel) & (alignment > .8)
        target[b[keep]] = nearest[keep]
        pairs = np.sort(target[patch_edges], axis=1)
        # Snap only a pair of endpoints that share an actual open base edge.
        keys = base_edges[:,0].astype(np.int64)*nb + base_edges[:,1]
        matches = (pairs[:,0]>=0) & np.isin(pairs[:,0]*nb+pairs[:,1], keys)
        vertices = np.unique(patch_edges[matches])
        mapping[vertices] = target[vertices]
    joined = base + patch
    original = np.asarray(base.triangles)
    extra = mapping[np.asarray(patch.triangles)]
    joined.triangles = o3d.utility.Vector3iVector(np.vstack([original,extra]).astype(np.int32))
    joined.remove_degenerate_triangles()
    joined.remove_duplicated_triangles()
    joined.remove_unreferenced_vertices()
    joined.compute_vertex_normals()
    return joined, int(np.count_nonzero(mapping < nb))
