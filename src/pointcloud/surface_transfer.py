"""Bounded surface proposals and visibility-aware image evidence on registered rasters."""
import cv2
import numpy as np


def validation_views(i, graph):
    ordered = list(graph)
    extra = [ordered[t] for t in np.linspace(0,len(ordered)-1,min(12,len(ordered)),dtype=int)]
    return [v for v in dict.fromkeys([*graph[i], *extra]) if v != i]


def surface_patches(i, layers, graph, poses, cameras, limits):
    """Fit inverse-depth tiles, then verify their footprint in a second camera."""
    P = poses[i]
    inverse = np.linalg.inv(cameras[i])
    center = -P[:, :3].T @ P[:, 3]
    patches = []
    views = validation_views(i, graph)
    visible = np.zeros(layers[0][i][0].shape, np.float32)
    for layer in layers:
        depth, scores, valid = layer[i]
        strong = valid & (scores > limits[:, None, None]).all(axis=0)
        h, w = depth.shape
        for side in (24, 72):
            for top in range(0, h, side):
                for left in range(0, w, side):
                    sl = np.s_[top:min(h, top+side):2, left:min(w, left+side):2]
                    y, x = np.nonzero(strong[sl])
                    if len(y) < 16:
                        continue
                    y, x = top + 2*y, left + 2*x
                    uv = np.column_stack((x, y, np.ones(len(y))))
                    z = depth[y, x]
                    plane = np.linalg.lstsq(uv, 1/z, rcond=None)[0]
                    # Trim a minority of inconsistent returns before the final fit.
                    error = np.abs((uv @ plane)*z-1)
                    keep = error <= np.quantile(error, .75)
                    plane = np.linalg.lstsq(uv[keep], 1/z[keep], rcond=None)[0]
                    keep = np.abs((uv @ plane)*z-1) < .01
                    if keep.sum() < 16 or keep.mean() < .75:
                        continue
                    # Probe across the measured footprint, not along a single edge.
                    samples = uv[keep][np.linspace(0, keep.sum()-1, min(64, keep.sum()), dtype=int)]
                    world = ((samples @ inverse.T)/(samples @ plane)[:, None]-P[:, 3]) @ P[:, :3]
                    corroborated = np.zeros(len(samples), bool)
                    for j in views:
                        Q = poses[j]
                        cam = world @ Q[:, :3].T + Q[:, 3]
                        proj = cam @ cameras[j].T
                        u, v = np.rint(proj[:, :2]/np.maximum(proj[:, 2:], 1e-8)).astype(np.int64).T
                        ray = world-center
                        other = world + Q[:, :3].T @ Q[:, 3]
                        view = np.abs((ray*other).sum(1)) < .9962*np.linalg.norm(ray, axis=1)*np.linalg.norm(other, axis=1)
                        on = view & (cam[:, 2]>0) & (u>=0) & (u<w) & (v>=0) & (v<h)
                        rows = np.flatnonzero(on)
                        for source in layers:
                            d, confidence, ok = source[j]
                            yy, xx = v[rows], u[rows]
                            hit = ok[yy, xx] & (confidence[:, yy, xx] > limits[:, None]).all(0)
                            hit &= np.abs(d[yy, xx]/cam[rows, 2]-1) < .01
                            corroborated[rows[hit]] = True
                        if corroborated.all():
                            break
                    if corroborated.sum() < 8:
                        continue
                    hull = cv2.convexHull(samples[corroborated, :2].astype(np.float32)).reshape(-1, 2)
                    if cv2.contourArea(hull) < .25*side**2:
                        continue
                    footprint = np.zeros((min(side,h-top), min(side,w-left)), np.uint8)
                    cv2.fillConvexPoly(footprint, (hull-[left,top]).astype(np.int32), 1)
                    # Use the measured footprint on the full raster for occlusion.
                    yy, xx = np.nonzero(footprint)
                    yy, xx = yy+top, xx+left
                    zz = depth[yy,xx]
                    agrees = strong[yy,xx] & (np.abs(zz*(xx*plane[0]+yy*plane[1]+plane[2])-1)<.01)
                    replace = agrees & ((visible[yy,xx]==0) | (zz<visible[yy,xx]))
                    visible[yy[replace],xx[replace]] = zz[replace]
                    # Limited continuation outside the measured footprint is a proposal only.
                    hull = hull.mean(0) + 1.5*(hull-hull.mean(0))
                    corners = np.column_stack((hull, np.ones(len(hull))))
                    iz = corners @ plane
                    if iz.min() <= 0:
                        continue
                    patches.append(((corners @ inverse.T)/iz[:, None]-P[:, 3]) @ P[:, :3])
    return patches, visible


def project_patches(i, patches, P, K, shape):
    """Rasterize the front and back proposals with perspective-correct depth."""
    h, w = shape
    front = np.full(shape, np.inf, np.float32)
    back = np.zeros(shape, np.float32)
    donors = np.full((2,h,w), -1, np.int32)
    for j, surfaces in patches.items():
        if j == i:
            continue
        for world in surfaces:
            cam = world @ P[:, :3].T + P[:, 3]
            if cam[:, 2].min() <= 0:
                continue
            uvz = cam @ K.T
            uv = uvz[:, :2]/uvz[:, 2:]
            x, y = np.maximum(np.floor(uv.min(0)), 0).astype(int)
            X, Y = np.minimum(np.ceil(uv.max(0))+1, [w,h]).astype(int)
            if X <= x or Y <= y:
                continue
            # Restrict plane intersection to its finite projected polygon.
            mask = np.zeros((Y-y,X-x), np.uint8)
            cv2.fillConvexPoly(mask, np.rint(uv-[x,y]).clip(-1000000,1000000).astype(np.int32), 1)
            v,u = np.nonzero(mask)
            v,u = v+y,u+x
            coeff = np.linalg.lstsq(np.column_stack((uv,np.ones(len(uv)))), 1/cam[:,2], rcond=None)[0]
            iz = coeff[0]*u + coeff[1]*v + coeff[2]
            ok = iz > 0
            u,v,z = u[ok],v[ok],1/iz[ok]
            for k, (raster, take) in enumerate(((front,z<front[v,u]),(back,z>back[v,u]))):
                raster[v[take],u[take]] = z[take]
                donors[k,v[take],u[take]] = j
    front[~np.isfinite(front)] = 0
    return front, back, donors


def image_score(ref, source, depth, rays, rotation, translation, K, visible_depth):
    """Warp original image samples. Only textured, continuous visible patches vote."""
    if not np.any(depth):
        return np.full(depth.shape, -2., np.float32), np.zeros(depth.shape, bool), np.zeros(depth.shape, bool)
    cam = (rays @ rotation.T)*depth[:,:,None]+translation
    proj = cam @ K.T
    uv = (proj[:,:,:2]/np.maximum(proj[:,:,2:],1e-8)).astype(np.float32)
    h,w = depth.shape
    on = (depth>0) & (cam[:,:,2]>0) & (uv[:,:,0]>=0) & (uv[:,:,0]<w-1) & (uv[:,:,1]>=0) & (uv[:,:,1]<h-1)
    free = np.zeros(depth.shape, bool)
    measured_here = np.zeros(depth.shape, bool)
    if visible_depth is not None:
        observed = cv2.remap(visible_depth, uv, None, cv2.INTER_NEAREST)
        free = on & (observed > 1.03*cam[:,:,2])
        measured_here = on & (np.abs(observed-cam[:,:,2]) < .01*cam[:,:,2])
        on &= (observed==0) | (observed>=.98*cam[:,:,2])
    warped = cv2.remap(source, uv, None, cv2.INTER_LINEAR)
    result = np.full(depth.shape, -2., np.float32)
    # Use broad context on smooth surfaces, and small windows on thin structures.
    weight = on.astype(np.float32)
    stats = np.stack((weight,weight*ref,weight*warped,weight*ref**2,
                      weight*warped**2,weight*ref*warped),axis=-1)
    for size in (25,13,7,3):
        moments = cv2.boxFilter(stats,-1,(size,size),borderType=cv2.BORDER_CONSTANT)
        fraction,a,b,aa,bb,ab = moments.transpose(2,0,1)
        scale = np.maximum(fraction,1e-6)
        va,vb = aa-a*a/scale, bb-b*b/scale
        kernel = np.ones((size,size), np.uint8)
        smooth = cv2.dilate(depth,kernel) <= 1.15*cv2.erode(depth,kernel)
        usable = on & smooth & (fraction>.85) & (va>9*scale) & (vb>9*scale)
        score = (ab-a*b/scale)/np.sqrt(np.maximum(va*vb,1e-7))
        # Prefer the largest informative footprint.
        use = usable & (result == -2)
        result[use] = score[use].clip(-1,1)
    return result, free, measured_here


def surrounding_support(matches, measured, depth):
    """Borrow texture inside a jointly measured continuous patch, never across a gap."""
    # All rays in the window must hit matching observed surfaces in both cameras.
    window = np.ones((17,17), np.uint8)
    interior = cv2.erode(measured.astype(np.uint8), window, borderType=cv2.BORDER_CONSTANT,
                         borderValue=0).astype(bool)
    interior &= cv2.dilate(depth,window) <= 1.10*cv2.erode(depth,window)
    if not interior.any():
        return interior
    eligible = (matches & measured).astype(np.float32)
    # Require discriminative image evidence surrounding the pixel in this view pair.
    for anchor in ((0,0),(8,0),(0,8),(8,8)):
        neighbors = cv2.boxFilter(eligible,-1,(9,9),anchor=anchor,normalize=False,
                                  borderType=cv2.BORDER_CONSTANT)
        interior &= neighbors >= 3
    return interior


def photo_decision(i, images, graph, poses, cameras, visible, proposals):
    """Compare distinct hypotheses in the same images before accepting either."""
    P = poses[i]
    h,w = proposals[0].shape
    yy,xx = np.indices((h,w),dtype=np.float32)
    rays = np.stack((xx,yy,np.ones_like(xx)),axis=-1) @ np.linalg.inv(cameras[i]).astype(np.float32).T
    center = -P[:,:3].T @ P[:,3]
    active = [(z>0) & ((visible[i]==0) | ((z <= 1.02*visible[i]) & (visible[i] <= 1.03*z)))
              for z in proposals]
    world = [(rays*z[:,:,None]) @ P[:,:3].astype(np.float32)+center.astype(np.float32) for z in proposals]
    ref_direction = rays @ P[:,:3].astype(np.float32)
    ref_direction /= np.linalg.norm(ref_direction,axis=2,keepdims=True)
    votes = np.zeros((len(proposals),h,w),np.uint8)
    first = np.zeros((len(proposals),h,w,3),np.float32)
    # Include more than the closely spaced images used to estimate network depth.
    views = validation_views(i, graph)
    witnesses = np.zeros((len(proposals),(len(views)+7)//8,h,w),np.uint8)
    # If only one distinct depth is on offer, a high correlation alone can
    # reflect repeated texture. Probe displacement in both depth directions.
    lone = []
    for k,z in enumerate(proposals):
        unchallenged = active[k].copy()
        for rival,other in enumerate(proposals):
            unchallenged &= ~(active[rival] & (np.abs(z-other) > .02*np.minimum(z,other)))
        lone.append(unchallenged)
    for slot,j in enumerate(views):
        Q = poses[j]
        rotation = (Q[:,:3] @ P[:,:3].T).astype(np.float32)
        translation = (Q[:,:3] @ center + Q[:,3]).astype(np.float32)
        measured = [image_score(images[i],images[j],z,rays,rotation,translation,
                                cameras[j].astype(np.float32),visible[j]) for z in proposals]
        scores = [entry[0] for entry in measured]
        for k,z in enumerate(proposals):
            support = active[k] & ~measured[k][1] & (scores[k] >= .75)
            probe = lone[k] & support
            if probe.any():
                for factor in (.92,1.08):
                    # Compare to displaced image samples. These controls never vote
                    # as surfaces; visibility was checked for the real hypothesis.
                    shifted, _, _ = image_score(images[i],images[j],z*factor,rays,rotation,translation,
                                                cameras[j].astype(np.float32),None)
                    support &= ~probe | ((shifted >= -1) & (scores[k] > shifted+.08))
            for rival,other in enumerate(proposals):
                distinct = active[rival] & (np.abs(z-other) > .02*np.minimum(z,other))
                # An unobservable rival supplies no head-to-head evidence.
                support &= ~distinct | ((scores[rival] >= -1) & (scores[k] > scores[rival]+.08))
            measured_here = lone[k] & measured[k][2] & (np.abs(visible[i]-z) < .01*z)
            support |= surrounding_support(support, measured_here, z)
            direction = world[k] + (Q[:,:3].T @ Q[:,3]).astype(np.float32)
            direction /= np.maximum(np.linalg.norm(direction,axis=2,keepdims=True),1e-8)
            independent = np.abs((direction*ref_direction).sum(2)) < .9962
            independent &= (votes[k]==0) | (np.abs((direction*first[k]).sum(2)) < .9962)
            take = support & independent & (votes[k]<2)
            first[k][take & (votes[k]==0)] = direction[take & (votes[k]==0)]
            votes[k,take] += 1
            witnesses[k,slot//8,take] |= np.uint8(1 << (slot%8))
    passed = votes>=2
    winner = np.full((h,w),-1,np.int8)
    # Prefer the original measurement when two estimates describe the same surface.
    for k,z in enumerate(proposals):
        select = passed[k] & (winner<0)
        for rival,other in enumerate(proposals):
            select &= ~(passed[rival] & (np.abs(z-other) > .02*np.minimum(z,other)))
        winner[select] = k
    return winner, witnesses, np.asarray(views)
