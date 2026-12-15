"""Metric, gravity-aligned walking captures with changing visibility between views."""
import cv2
import numpy as np
import open3d as o3d
import torch
from torch.nn.functional import grid_sample


def capture_bounds(points, pose, supported, limit):
    """Limit each cost volume to the local scene, excluding distant skyline tracks."""
    xyz = np.asarray([p for k,p in points.items() if k in supported]).reshape(-1,3)
    z = xyz @ pose[2,:3]+pose[2,3]
    z = z[np.isfinite(z) & (z > .25) & (z < limit)]
    if len(z) < 12:
        return .5, float(limit)
    near, far = np.percentile(z, [1, 98])
    return max(.25, float(near*.72)), min(float(limit), float(far*1.2))


def track_surface(points, pose, K, shape, limit):
    """Piecewise inverse-depth proposals between observed tracks, pending validation."""
    from scipy.spatial import Delaunay
    h,w = shape
    result = np.zeros(shape,np.float32)
    xyz = np.asarray(list(points.values())).reshape(-1,3)
    local = xyz @ pose[:,:3].T + pose[:,3]
    local = local[(local[:,2]>.25)&(local[:,2]<limit)]
    projected = local @ K.T
    uv = projected[:,:2]/projected[:,2:]
    valid = (uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
    uv,z = uv[valid],local[valid,2]
    if len(uv)<6 or np.linalg.matrix_rank(uv-uv.mean(0))<2:
        return result
    tri = Delaunay(uv).simplices
    corners = uv[tri]
    depths = z[tri]
    edges = np.linalg.norm(corners-np.roll(corners,1,axis=1),axis=2)
    dz = abs(depths-np.roll(depths,1,axis=1))
    # Skip long unsupported spans and large depth jumps on short edges.
    ok = (edges.max(1)<.28*min(h,w)) & (edges.min(1)>1.)
    ok &= (dz < depths.min(1)[:,None]*(.045+3.5*edges/K[0,0])).all(1)
    ok &= (depths.max(1)<1.5*depths.min(1))
    coeff = np.concatenate([corners,np.ones((len(tri),3,1))],axis=2)
    ok &= abs(np.linalg.det(coeff)) > 2
    if not np.any(ok):
        return result
    planes = np.linalg.solve(coeff[ok],1/depths[ok,:,None])[:,:,0]
    raster = np.full(shape,-1,np.int32)
    for idx,polygon in enumerate(np.rint(16*corners[ok]).astype(np.int32)):
        cv2.fillConvexPoly(raster,polygon,idx,shift=4)
    y,x = np.nonzero(raster>=0)
    a,b,c = planes[raster[y,x]].T
    result[y,x] = 1/np.maximum(a*x+b*y+c,1e-5)
    result[result>limit] = 0
    return result


def verified_depth(i, others, maps, strong, poses, K, rays):
    """Check depths in other registered cameras, accounting for parallax and occlusion."""
    ref = maps[i][0]
    h,w = ref.shape
    device = rays.device
    def tensor(values):
        return torch.as_tensor(values, device=device, dtype=rays.dtype)
    pose = poses[i]
    src = np.stack([poses[j] for j in others])
    rot = src[:,:,:3] @ pose[:,:3].T
    shift = src[:,:,3] - rot @ pose[:,3]
    rotation, translation = tensor(rot), tensor(shift)[:,None,:]
    direction = rays @ rotation.transpose(1,2)
    points = direction * ref.reshape(1,-1,1) + translation
    projected = points @ tensor(np.stack([K[j].T for j in others]))
    z = projected[:,:,2]
    # Project into pixel-centred coordinates on each source raster.
    uv = projected[:,:,:2]/z.clamp_min(.01).unsqueeze(2)
    grid = ((uv + .5)*tensor([2/w,2/h])-1).reshape(-1,h,w,2)
    sample = grid_sample(torch.stack([maps[j] for j in others]),grid,
                         mode="nearest",padding_mode="zeros",align_corners=False)
    seen = sample[:,0].flatten(1)
    valid = (z > .1) & (seen > 0) & (sample[:,1].flatten(1) > 0)
    # Require a transverse baseline. Pure rotation cannot validate depth.
    unit = direction/torch.linalg.vector_norm(direction,dim=-1,keepdim=True)
    axial = (translation*unit).sum(-1)
    transverse = ((translation**2).sum(-1)-axial**2).clamp_min(0).sqrt()
    along = (points*unit).sum(-1)
    usable = valid & (transverse > along*.009)
    error = seen-z
    is_patch = sample.shape[1]>2
    agree = usable & (error.abs() < (.032 if is_patch else .024)*z)
    if is_patch:
        delta = (sample[:,2:]-maps[i][None,2:]).abs().mean(1).flatten(1)
        agree &= delta < 23
    support = agree.sum(0)
    parallax = (agree & (transverse > along*.027)).any(0)
    # Nearer objects can occlude a sample. A farther surface sees through it.
    conflict = (usable & (error > .04*z)).sum(0)
    keep = (ref.flatten()>0) & (support >= 2) & parallax & (support >= conflict)
    keep &= strong.flatten() | (support >= 3)
    correction = (error*direction[:,:,2]*agree).sum(0)/(support+1)
    out = torch.where(keep,ref.flatten()+correction,0.).reshape(h,w)
    return out.cpu().numpy()


@torch.inference_mode()
def check_visibility(world, projections, centers, observations):
    """Reject geometry in the camera path or in front of measured surfaces."""
    h,w = observations.shape[-2:]
    keep = []
    for start in range(0,len(world),16384):
        p = torch.as_tensor(world[start:start+16384],device=projections.device,dtype=projections.dtype)
        # In this metre-scale mode the nearest supported depth is 25 cm.
        # Test clearance against all camera positions, including non-keyframes.
        closest = torch.cdist(p,centers).amin(1)
        uvz = projections[:,:,:3] @ p.T + projections[:,:,3:]
        z = uvz[:,2]
        uv = uvz[:,:2]/z[:,None].clamp_min(.05)
        uv[:,0].add_(.5).mul_(2/w).sub_(1.)
        uv[:,1].add_(.5).mul_(2/h).sub_(1.)
        other = grid_sample(observations,uv.transpose(1,2)[:,:,None,:],
                            mode="nearest",align_corners=False)[:,0,:,0]
        seen = (other>0)&(z>.05)
        dz = other-z
        agrees = seen & (dz.abs() < .035*z+.035)
        through = seen & (dz > .09*z+.10)
        # Closer views have more pixels on the same surface. A single
        # contrary measurement at a silhouette is insufficient to carve it.
        weight = z.clamp_min(.4).reciprocal()
        pos = (weight*agrees).sum(0)
        neg = (weight*through).sum(0)
        blocked = (through.sum(0)>=3)&(neg>pos)
        keep.append(((closest>.25)&~blocked).cpu().numpy())
    return np.concatenate(keep) if keep else np.empty(0,bool)


@torch.inference_mode()
def fuse_capture(depths, masks, last, images, poses, cameras, graph, source, cache, objects, limit):
    """Retain per-frame depth provenance for TSDF before reducing the exported cloud."""
    dest = cache/"verified"
    dest.mkdir(exist_ok=True)
    device = torch.device("cuda",torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    frames = list(graph)
    maps = {i:torch.as_tensor(np.stack([depths[i],last[i]]),device=device,
                              dtype=torch.float32) for i in frames}
    h,w = depths[frames[0]].shape
    y,x = np.indices((h,w),dtype=np.float32)
    pixels = np.stack([x,y,np.ones_like(x)],axis=-1).reshape(-1,3)
    checks = {}
    for i in frames:
        proposal = track_surface(objects[i],poses[i],cameras[i],(h,w),limit)
        rgb = cv2.GaussianBlur(images[i],(5,5),1.2)
        checks[i] = torch.as_tensor(np.stack([proposal,proposal>0,*rgb.transpose(2,0,1)]),
                                    device=device,dtype=torch.float32)
    for idx,i in enumerate(frames):
        rays = pixels @ np.linalg.inv(cameras[i]).astype(np.float32).T
        nearby = frames[max(idx-7,0):idx+8]
        others = sorted((set(nearby)|set(graph[i]))-{i})
        depth = verified_depth(i, others, maps, torch.as_tensor(masks[i],device=device),
                               poses,cameras,torch.as_tensor(rays,device=device))
        depth[~last[i]] = 0
        patch = verified_depth(i,others,checks,checks[i][1]>0,poses,cameras,
                               torch.as_tensor(rays,device=device))
        # Only add observations in gaps. Keep direct stereo measurements intact.
        take = (depth==0)&(patch>0)
        take &= ~masks[i] | (abs(depths[i]-patch)<.045*patch)
        depth[take] = patch[take]
        # Remove isolated pixels without interpolating across empty regions.
        n = cv2.boxFilter((depth>0).astype(np.uint8),-1,(3,3),normalize=False)
        depth[n<4] = 0
        np.save(dest/f"{i:06d}.npy",depth)
        print(f"[Metric MVS] {idx+1}/{len(frames)} frame {i} pixels {np.sum(depth>0):,} "
              f"patch {np.sum(take & (depth>0)):,}",flush=True)
    del maps, checks
    # Use a frozen set of observations so visibility votes are independent
    # of traversal order. Rebuild the PLY and TSDF input from the same votes.
    observations = torch.as_tensor(np.stack([np.load(dest/f"{i:06d}.npy") for i in frames]),
                                   device=device,dtype=torch.float32)[:,None]
    projections = torch.as_tensor(np.stack([cameras[i]@poses[i] for i in frames]),
                                  device=device,dtype=torch.float32)
    centers = torch.as_tensor(np.stack([-p[:,:3].T@p[:,3] for p in poses.values()]),
                              device=device,dtype=torch.float32)
    cloud = o3d.geometry.PointCloud()
    for idx,i in enumerate(frames):
        depth = observations[idx,0].cpu().numpy().copy()
        rays = pixels @ np.linalg.inv(cameras[i]).astype(np.float32).T
        match = depth.ravel()>0
        pose = poses[i]
        xyz = (rays[match]*depth.ravel()[match,None]-pose[:,3]) @ pose[:,:3]
        retain = check_visibility(xyz,projections,centers,observations)
        depth.ravel()[np.flatnonzero(match)[~retain]] = 0
        np.save(dest/f"{i:06d}.npy",depth)
        match = depth.ravel()>0
        xyz = xyz[retain]
        normal = np.load(source/f"{i:06d}_normal.npy").reshape(3,-1)[:,match].T @ pose[:,:3]
        normal[np.sum(normal*(rays[match]@pose[:,:3]),axis=1)>0] *= -1
        part = o3d.geometry.PointCloud()
        part.points = o3d.utility.Vector3dVector(xyz)
        part.colors = o3d.utility.Vector3dVector(images[i].reshape(-1,3)[match]/255.)
        part.normals = o3d.utility.Vector3dVector(normal)
        cloud += part
        if (idx+1)%40 == 0:
            cloud = cloud.voxel_down_sample(.012)
        print(f"[Visibility] {idx+1}/{len(frames)} frame {i} retained {len(xyz):,}/{len(retain):,}",flush=True)
    return cloud.voxel_down_sample(.018)
