"""Extend locally repeating surface profiles across holes in a gravity-aligned mesh."""
import cv2
import numpy as np
import open3d as o3d

o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
from scipy.ndimage import distance_transform_edt
from scipy.spatial import Delaunay, QhullError, cKDTree


def horizontal_axes(normals):
    # Vertical faces vote for the two perpendicular building directions.
    n = normals[np.abs(normals[:, 2]) < .35, :2]
    theta = np.arctan2(n[:, 1], n[:, 0])
    hist, _ = np.histogram(theta % (np.pi/2), bins=90, range=(0, np.pi/2))
    peak = np.argmax(sum(np.roll(hist, shift) for shift in range(-3, 4)))
    angle = np.deg2rad(peak + .5) if len(n) else 0.
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]])


def vertical_hits(scene, xy, bottom):
    rays = np.zeros((len(xy), 6), np.float32)
    rays[:, :2], rays[:, 2], rays[:, 5] = xy, bottom, 1.
    hit = scene.cast_rays(o3d.core.Tensor(rays))
    return hit["t_hit"].numpy() + np.float32(bottom), hit["primitive_ids"].numpy()


def profiles(z, normal_z, step, span):
    """Interpolate between opposing observations, favouring flat runs along a tread."""
    measured = np.isfinite(z)
    if not measured.any():
        return np.array([],int), np.array([],int), np.empty(0), np.empty(0)
    near = distance_transform_edt(~measured, return_distances=False, return_indices=True)
    base = cv2.medianBlur(z[tuple(near)], 5)
    density = cv2.boxFilter(measured.astype(np.float32), -1, (5,5))
    support = measured & (normal_z > .42) & (np.abs(z-base) < .10) & (density > .26)
    dist = cv2.distanceTransform((~support).astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.nonzero((~support) & (dist*step <= span*.55))
    if not len(x):
        return y, x, np.empty(0), np.empty(0)
    h, w = z.shape
    # Work from measured heights only. New samples never seed another extension.
    def end(dy, dx):
        ids = np.arange(len(x))
        distance = np.full(len(x), np.inf, np.float32)
        height = np.zeros(len(x), np.float32)
        for k in range(1, int(span/step)+1):
            yy = y[ids] + round(k*dy)
            xx = x[ids] + round(k*dx)
            valid = (yy>=0) & (xx>=0) & (yy<h) & (xx<w)
            ids, yy, xx = ids[valid], yy[valid], xx[valid]
            ok = support[yy, xx]
            distance[ids[ok]] = k*step
            height[ids[ok]] = base[yy[ok], xx[ok]]
            ids = ids[~ok]
            if not len(ids):
                break
        return height, distance

    heights, weights = [], []
    for angle in np.arange(12)*np.pi/12:
        dy, dx = np.sin(angle), np.cos(angle)
        a, da = end(dy, dx)
        b, db = end(-dy, -dx)
        length = da+db
        dz = np.abs(a-b)
        ok = (length <= span) & (dz < .072 + .085*length)
        weight = np.zeros(len(x), np.float32)
        guess = np.zeros(len(x), np.float32)
        guess[ok] = a[ok] + (b[ok]-a[ok])*da[ok]/length[ok]
        # A slanted line crossing two stair levels should lose to the level profile.
        weight[ok] = 1/((.12+length[ok]) * (1+(dz[ok]/.055)**2))
        weights.append(weight)
        heights.append(guess)
    values, votes = np.stack(heights), np.stack(weights)
    best = values[votes.argmax(0), np.arange(len(x))]
    votes[np.abs(values-best) > .085] = 0.
    total = votes.sum(0)
    pred = (values*votes).sum(0)/np.maximum(total, 1e-6)
    good = ((votes > 0).sum(0) >= 2) | (total > 1.4)
    # Neighbouring layers may overlap in plan view. Interpolate each height band
    # separately, so a canopy cannot pull an estimate up from the ground.
    rows, cols = np.nonzero(support)
    pitch = max(1, int(.10/step))
    _, sample = np.unique((rows//pitch)*w + cols//pitch, return_index=True)
    xy = np.column_stack([cols[sample], rows[sample]])
    heights = base[rows[sample], cols[sample]]
    query = np.column_stack([x,y])
    cost = np.where(good, 0., np.inf)
    for level in np.unique(np.floor(heights/.15)):
        band = np.abs(heights-(level+1)*.15) <= .16
        anchors = xy[band]
        if len(anchors)<4 or np.linalg.matrix_rank(anchors-anchors[0])<2:
            continue
        try:
            tri = Delaunay(anchors)
        except QhullError:
            continue
        corners = anchors[tri.simplices]
        zz = heights[band][tri.simplices]
        side = np.linalg.norm(corners-np.roll(corners,1,axis=1),axis=2).max(1)*step
        spread = np.ptp(zz,axis=1)
        accept = (side < span) & (spread < .10+.105*side)
        if not accept.any():
            continue
        inside = (query>=anchors.min(0)).all(1) & (query<=anchors.max(0)).all(1)
        missing = np.flatnonzero(inside & ~good)
        cells = tri.find_simplex(query[missing])
        score = side[cells] + 2*spread[cells]
        ok = (cells>=0) & accept[cells] & (score < cost[missing])
        if not ok.any():
            continue
        index = missing[ok]
        inv = tri.transform[cells[ok]]
        uv = np.einsum("nij,nj->ni",inv[:,:2],query[index]-inv[:,2])
        weights = np.column_stack([uv,1-uv.sum(1)])
        pred[index] = (zz[cells[ok]]*weights).sum(1)
        cost[index] = score[ok]
    good |= np.isfinite(cost)
    good &= (z[y,x] > pred+.32)
    # Require a neighbourhood of near-level surface, not isolated foliage
    # or fragments of background at approximately the same elevation.
    stable = support & (normal_z>.82) & (density>.58)
    sy, sx = np.nonzero(stable)
    terrain = np.column_stack([sy*step, sx*step, z[sy,sx]*6.25])
    query = np.column_stack([y[good]*step, x[good]*step, pred[good]*6.25])
    nearby = cKDTree(terrain).query_ball_point(query, 1.5, return_length=True)
    good[good] = nearby*step**2 > .13
    return y[good], x[good], pred[good], dist[y[good],x[good]]*step


def suggest(mesh, scene, step, span):
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)
    normals = np.asarray(mesh.vertex_normals)
    axes = horizontal_axes(normals)
    local = vertices @ axes.T
    origin = local.min(0)[:2] - step
    w, h = np.ceil((local.max(0)[:2]-origin)/step).astype(int) + 2
    if w*h > 12_000_000:
        raise ValueError("Surface completion exceeds the raster limit. Increase grid_m.")
    y, x = np.indices((h,w), np.float32)
    xy = (np.column_stack([x.ravel(),y.ravel()])*step + origin) @ axes[:2,:2]
    bottom = vertices[:,2].min() - 1
    z, f = vertical_hits(scene, xy, bottom)
    nz = np.zeros(len(z), np.float32)
    valid = np.isfinite(z)
    nz[valid] = normals[faces[f[valid]],2].mean(1)
    y, x, height, distances = profiles(z.reshape(h,w),nz.reshape(h,w),step,span)
    points = np.column_stack([xy[y*w+x], height])
    stabilize(points, step)
    return points, distances


def stabilize(points, step):
    # Resolve competing height-band assignments inside a gap, without moving
    # measured points. Keep isolated levels separate and restrain edge drift.
    edges = cKDTree(points[:,:2]).query_pairs(2.6*step,output_type="ndarray")
    if not len(edges):
        return
    i,j = np.vstack([edges, edges[:,::-1]]).T
    h = points[:,2].copy()
    for _ in range(8):
        delta = points[j,2]-points[i,2]
        weight = np.maximum(0., 1.-(delta/.42)**2)
        total = np.bincount(i, weight, minlength=len(points))
        mean = np.bincount(i, weight*points[j,2], minlength=len(points))
        points[:,2] = (mean+.9*h)/(total+.9)


def projected_depth(points, pose, frame, scale, clearance=None, depth_mm=None, K=None):
    """Sample registered, verified camera Z at the candidate world positions."""
    walk, i = frame
    R, t = pose[:,:3], pose[:,3]
    center = -R.T@t
    local = points@R.T+t
    visible = (local[:,2]>.30) & (local[:,2]<10)
    if clearance is not None:
        visible &= center[2]-points[:,2] > np.maximum(.10*local[:,2], clearance)
    ids = np.flatnonzero(visible)
    if not len(ids):
        return None
    if K is None:
        with np.load(walk.depths/f"{i:06d}.npz") as data:
            K = data["K"]
    depth = np.load(walk.verified/f"{i:06d}.npy",mmap_mode="r") if depth_mm is None else depth_mm
    uv = local[ids]@K.T
    u,v = np.rint(uv[:,:2]/uv[:,2,None]).astype(int).T
    inside = (u>=2)&(v>=2)&(u<depth.shape[1]-2)&(v<depth.shape[0]-2)
    ids, u, v = ids[inside], u[inside], v[inside]
    if not len(ids):
        return None
    observed = depth[v,u]*scale if depth_mm is None else depth[v,u].astype(np.float32)*np.float32(1e-3)
    z = local[ids,2]
    tol = .06+.045*z
    free = observed > z+tol
    supported = (observed>0)&(np.abs(observed-z)<=tol)
    return ids,u,v,z,observed,supported,free,K,depth.shape


def verify(points, distance, scene, poses, frames, scale, views, raster, depths_mm=None, K_list=None):
    """Veto measured free space and check agreement in the original photographs."""
    size = len(points)
    through = np.zeros(size, np.int32)
    agree = np.zeros_like(through)
    samples = np.full((size, len(views), 3), np.nan, np.float32)
    centers = []
    clearance = np.minimum(1.1*distance, .55)
    for column, k in enumerate(views):
        walk, i = frames[k]
        R, t = poses[k][:,:3], poses[k][:,3]
        center = -R.T@t
        centers.append(center)
        result = projected_depth(
            points, poses[k], frames[k], scale[k], clearance,
            depth_mm=None if depths_mm is None else depths_mm[k],
            K=None if K_list is None else K_list[k],
        )
        if result is None:
            continue
        ids,u,v,z,observed,supported,free,K,shape = result
        through[ids[free]] += 1
        agree[ids[supported]] += 1
        valid = (observed==0)|supported
        ids, u, v = ids[valid], u[valid], v[valid]
        if not len(ids):
            continue
        delta = points[ids]-center
        rays = np.column_stack([np.broadcast_to(center,delta.shape),delta])
        length = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))["t_hit"].numpy()
        visible = length > 1-.07/z[valid]
        if not visible.any():
            continue
        image, mask = raster(walk,i,shape,K)
        visible &= mask[v,u]
        rgb = cv2.GaussianBlur(image,(5,5),1.)
        samples[ids[visible],column] = rgb[v[visible],u[visible]]/255.

    seen = np.isfinite(samples[:,:,0]).any(1)
    median = np.zeros((size,3))
    independent = np.zeros(size, bool)
    centers = np.asarray(centers)
    # Bound the temporary array used for pose distances on larger captures.
    observed_ids = np.flatnonzero(seen)
    for start in range(0,len(observed_ids),4096):
        rows = observed_ids[start:start+4096]
        rgb = samples[rows]
        median[rows] = np.nanmedian(rgb,axis=1)
        consistent = np.abs(rgb-median[rows,None]).mean(2) < .105
        first = consistent.argmax(1)
        baseline = np.linalg.norm(centers[first,None]-centers,axis=2)
        independent[rows] = ((baseline>.25)&consistent).any(1)
    blocked = (through>=2)&(through>=agree)
    keep = ~blocked & (independent | (seen & (agree>=1)) | ((distance<.085)&seen))
    stats = dict(proposed=int(size), free_space_veto=int(blocked.sum()),
                 accepted=int(keep.sum()), multi_view_color=int((keep&independent).sum()))
    return keep, median, stats


def open_edges(faces, size):
    import trimesh
    edges = np.concatenate([faces[:,[0,1]], faces[:,[1,2]], faces[:,[2,0]]])
    keys = edges.min(1).astype(np.int64)*size+edges.max(1)
    return edges[trimesh.grouping.group_rows(keys, require_count=1)], keys


def attach(mesh, points, colors, step, scene):
    """Share original rim vertices and discard disconnected or overlapping facets."""
    import trimesh
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)
    base = len(vertices)
    if len(points)<3:
        return 0
    rim, _ = open_edges(faces, base)
    ids = np.unique(rim)
    close = cKDTree(points).query(vertices[ids],distance_upper_bound=step*3)[0]
    ids = ids[np.isfinite(close)]
    if not len(ids):
        return 0
    # Reduce slivers by using the measured boundary in place of very close proposals.
    far = cKDTree(vertices[ids]).query(points)[0] > .35*step
    points, colors = points[far],colors[far]
    if len(points)<3:
        return 0
    local = np.vstack([vertices[ids],points])
    indices = np.r_[ids,base+np.arange(len(points))]
    try:
        cells = Delaunay(local[:,:2]).simplices
    except QhullError:
        return 0
    cells = cells[(cells>=len(ids)).any(1)]
    delta = local[cells]-local[np.roll(cells,1,axis=1)]
    # Do not drape triangles across storeys, stair edges or unsupported widths.
    ok = (np.linalg.norm(delta[:,:,:2],axis=2).max(1)<2.45*step)
    ok &= (np.abs(delta[:,:,2]) < .042+np.linalg.norm(delta[:,:,:2],axis=2)*.78).all(1)
    cells = cells[ok]
    if not len(cells):
        return 0
    centroids = local[cells].mean(1)
    old, _ = vertical_hits(scene, centroids[:,:2], vertices[:,2].min()-1)
    cells = cells[(old-centroids[:,2])>.11]
    # If a patch joins two original vertices, the common edge must be open
    # and its directed use in the new triangle must oppose the original winding.
    faces_new = indices[cells]
    pairs = np.stack([faces_new,np.roll(faces_new,-1,axis=1)],axis=2)
    both = (pairs<base).all(2)
    a,b = pairs[both].T
    seam = np.zeros_like(both)
    seam[both] = np.isin(b*base+a, rim[:,0].astype(np.int64)*base+rim[:,1])
    valid = (~both | seam).all(1)
    faces_new, seam = faces_new[valid], seam[valid]
    if not seam.any():
        return 0
    # A connected patch needs contact with the original surface along an edge.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    adj = trimesh.graph.face_adjacency(faces=faces_new)
    graph = coo_matrix((np.ones(len(adj)),adj.T),shape=(len(faces_new),)*2)
    count, label = connected_components(graph,directed=False)
    anchored = np.bincount(label[seam.any(1)], minlength=count)>=2
    faces_new = faces_new[anchored[label]]
    if not len(faces_new):
        return 0
    used = np.unique(faces_new[faces_new>=base])-base
    new = faces_new>=base
    faces_new[new] = base+np.searchsorted(used,faces_new[new]-base)
    mesh.vertices = o3d.utility.Vector3dVector(np.vstack([vertices,points[used]]))
    mesh.vertex_colors = o3d.utility.Vector3dVector(np.vstack([np.asarray(mesh.vertex_colors),colors[used]]))
    mesh.triangles = o3d.utility.Vector3iVector(np.vstack([faces,faces_new]))
    mesh.compute_vertex_normals()
    return len(faces_new)


def seal_slits(mesh, poses, frames, scale, views, depths_mm=None, K_list=None):
    """Close short, nearly planar boundary loops even on vertical risers."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    normals = np.asarray(mesh.vertex_normals)
    size = len(vertices)
    rim, keys = open_edges(faces, size)
    if not len(rim):
        return 0
    verts, indices = np.unique(rim, return_inverse=True)
    indices = indices.reshape(-1,2)
    graph = coo_matrix((np.ones(len(rim)),indices.T),shape=(len(verts),)*2)
    _, labels = connected_components(graph,directed=False)
    groups = np.split(np.argsort(labels), np.cumsum(np.bincount(labels))[:-1])
    degree = np.bincount(indices[:,0],minlength=len(verts))
    arrivals = np.bincount(indices[:,1],minlength=len(verts))
    successor = np.empty(size, np.int32)
    successor[rim[:,0]] = rim[:,1]
    patches = []
    for group in groups:
        if not 3 <= len(group) <= 96 or (degree[group]!=1).any() or (arrivals[group]!=1).any():
            continue
        loop = [verts[group[0]]]
        while len(loop)<len(group):
            loop.append(successor[loop[-1]])
        points = vertices[loop]
        if np.ptp(points,axis=0).max()>.80:
            continue
        # A hole winds against the surrounding surface. Keep outside contours open.
        centered = points-points.mean(0)
        normal = np.cross(np.roll(centered,-1,axis=0),centered).sum(0)
        area2 = np.linalg.norm(normal)
        if area2<1e-6 or area2>.22:
            continue
        normal /= area2
        if normals[loop].mean(0)@normal<.66 or np.max(np.abs(centered@normal))>.042:
            continue
        if len(loop)==3:
            patches.append(np.array([loop[::-1]]))
            continue
        u = np.cross(normal,np.eye(3)[np.argmin(np.abs(normal))])
        u /= np.linalg.norm(u)
        xy = np.column_stack([centered@u,centered@np.cross(normal,u)])
        try:
            cells = Delaunay(xy).simplices
        except QhullError:
            continue
        contour = xy.astype(np.float32)
        inside = [cv2.pointPolygonTest(contour, tuple(c),False)>0 for c in xy[cells].mean(1)]
        cells = cells[inside]
        if len(cells)!=len(loop)-2:
            continue
        sides = {(u,v) for a,b,c in cells for u,v in ((a,b),(b,c),(c,a))}
        if all(((i+1)%len(loop),i) in sides for i in range(len(loop))):
            patches.append(np.asarray(loop)[cells])
    if not patches:
        return 0
    # Check the actual interior of the proposed faces against depth, not just the rim.
    added = np.vstack(patches)
    test = vertices[added].mean(1)
    hits = np.zeros(len(test),int)
    free = np.zeros_like(hits)
    for k in views:
        result = projected_depth(
            test, poses[k], frames[k], scale[k],
            depth_mm=None if depths_mm is None else depths_mm[k],
            K=None if K_list is None else K_list[k],
        )
        if result is not None:
            ids, _, _, _, _, supported, through, _, _ = result
            hits[ids] += supported
            free[ids] += through
    starts = np.r_[0,np.cumsum(list(map(len,patches)))[:-1]]
    valid = (np.maximum.reduceat(hits, starts)>=2) & (np.maximum.reduceat(free, starts)<2)
    # Interior diagonals cannot reuse an edge already carrying two faces.
    a, b = added.astype(np.int64), np.roll(added,-1,axis=1)
    proposed = np.minimum(a,b)*size + np.maximum(a,b)
    interior = ~np.isin(proposed, rim.min(1).astype(np.int64)*size+rim.max(1))
    occupied = np.isin(proposed,keys) & interior
    valid &= ~np.logical_or.reduceat(occupied.any(1), starts)
    new = added[np.repeat(valid, list(map(len,patches)))]
    if len(new):
        mesh.triangles = o3d.utility.Vector3iVector(np.vstack([faces,new]))
        mesh.compute_vertex_normals()
    return len(new)


def complete_surface(mesh, settings, poses, frames, scale, views, raster, depths_mm=None, K_list=None):
    step = float(settings.get("grid_m", .035))
    span = float(settings.get("max_span_m", 2.6))
    if not (.015 <= step <= .08 and 3*step <= span <= 4.):
        raise ValueError("Check surface_completion grid_m and max_span_m")
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    nv, nf = len(mesh.vertices), len(mesh.triangles)
    points, distance = suggest(mesh, scene, step, span)
    print(f"[복원] 표면 후보 {len(points):,}개 / 촬영 시점 {len(views)}개", flush=True)
    stats = dict(proposed=0, accepted=0, free_space_veto=0, multi_view_color=0)
    if len(points):
        keep, colors, stats = verify(points,distance,scene,poses,frames,scale,views,raster,depths_mm=depths_mm,K_list=K_list)
        attach(mesh,points[keep],colors[keep],step,scene)
    stats["slit_faces"] = seal_slits(mesh,poses,frames,scale,views,depths_mm=depths_mm,K_list=K_list)
    stats.update(grid_m=step, max_span_m=span, original_vertices=nv, original_faces=nf,
                 added_vertices=len(mesh.vertices)-nv, added_faces=len(mesh.triangles)-nf)
    print(f"[복원] 새 정점 {stats['added_vertices']:,}개 / 새 면 {stats['added_faces']:,}개",flush=True)
    return stats
