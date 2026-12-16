"""Register overlapping Android walks with GPS proposals and repeated SIFT observations."""
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
import sqlite3
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from common.data_io import ROOT, input_signature, segmented_frames, sha256, video_identity


def reusable_session(name, cfg):
    """Check the same capture, camera settings, files and depth policy as the individual stages."""
    from camera_registration.capture import Capture
    video = ROOT.parent/"input"/name/"video.mp4"
    output = ROOT.parent/"output"/name
    manifest = output/"pointcloud"/"depth_cache"/"manifest.json"
    if not manifest.is_file():
        return False
    try:
        walk = Walk(name)
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        frames, masks, key = segmented_frames(output)
        frame_file = walk.seg/"frames.json"
        if json.loads(frame_file.read_text(encoding="utf-8"))["identity"] != video_identity(video):
            return False
        if any(p.stat().st_mtime_ns > walk.reg.stat().st_mtime_ns
               for p in video.parent.iterdir() if p.suffix in (".csv", ".json")):
            return False
        if saved["input_signature"] != input_signature(frames,masks,key,walk.reg,walk.shape,cfg):
            return False
        capture = Capture(video,frame_file)
        opts = cfg["registration"]
        db = capture.cache(output,key,opts,capture.keyframes(opts["anchor_step"]))/"sfm.db"
        return db.is_file() and all((walk.depths/f"{i:06d}.npz").is_file() and
                                    (walk.verified/f"{i:06d}.npy").is_file() for i in walk.ids)
    except (OSError, KeyError, IndexError, ValueError) as error:
        print(f"[캐시 확인] {name} / {error}", flush=True)
        return False


class Walk:
    def __init__(self, name, origin=None, require_gps=True):
        if not name or Path(name).name != name or name in (".",".."):
            raise ValueError("Expected a session folder name")
        self.name = name
        self.output = ROOT.parent/"output"/name
        self.input = ROOT.parent/"input"/name
        self.seg = self.output/"segmentation"
        gps_path = self.input / "gps.csv"
        fixes = []
        if gps_path.is_file():
            with gps_path.open(encoding="utf-8-sig") as f:
                fixes = [r for r in csv.DictReader(f) if r["provider"]=="gps" and
                         r["accuracy_m"] and 0<float(r["accuracy_m"])<20]
        if require_gps and len(fixes)<6:
            raise ValueError(f"Too few GPS fixes for {name}")
        self.frames = json.loads((self.seg/"frames.json").read_text(encoding="utf-8"))["frames"]
        result = json.loads((self.seg/"segmentation_result.json").read_text(encoding="utf-8"))
        cache = self.output/"pointcloud"/"depth_cache"
        rec = json.loads((cache/"manifest.json").read_text(encoding="utf-8"))
        self.depths = cache/rec["depth_workspace"]
        self.verified = cache/rec["workspace"]/rec["verified_depths"]
        self.reg = self.output/"camera_registration"/"registration.npz"
        if rec["status"]!="complete" or rec["input_signature"]["registration_sha256"]!=sha256(self.reg):
            raise ValueError(f"Registration and depth cache do not match for {name}")
        with np.load(self.reg) as data:
            if "capture_alignment" not in data:
                raise ValueError("Metric Android sessions required")
            if result["frame_count"]!=len(self.frames) or str(data["video_key"])!=result["video_key"]:
                raise ValueError(f"Segmentation and registered cameras differ for {name}")
            self.K = data["K"]
            self.dist = data["distortion"]
            self.shape = tuple(map(int,data["image_hw"]))
            self.ids = np.array(rec["anchors"],int)
            registered = data["ids"]
            if (not len(self.ids) or (np.diff(self.ids)<=0).any() or self.ids[0]<0 or
                    self.ids[-1]>=len(self.frames) or not np.isin(self.ids,registered).all()):
                raise ValueError(f"Invalid depth frame indices for {name}")
            self.P = data["w2c"][np.searchsorted(registered,self.ids)]
        self.C = -np.einsum("nji,nj->ni",self.P[:,:,:3],self.P[:,:,3])
        if len(fixes) >= 6 and "mid_exposure_ns" in self.frames[0] and "sensor_timestamp_ns" in self.frames[0]:
            ll = np.array([[float(r["longitude"]),float(r["latitude"])] for r in fixes])
            self.origin = ll[0] if origin is None else origin
            gps = (ll-self.origin)*[111320*np.cos(np.deg2rad(self.origin[1])),111320]
            start = self.frames[0]["sensor_timestamp_ns"]
            epochs = np.array([(int(r["elapsed_realtime_ns"])-start)*1.e-9 for r in fixes])
            self.t = np.array([(self.frames[i]["mid_exposure_ns"]-start)*1.e-9 for i in self.ids])
            camera_xy = np.column_stack([np.interp(epochs,self.t,x) for x in self.C.T[:2]])
            overlap = (epochs>=self.t[0]) & (epochs<=self.t[-1])
            if overlap.sum()<6:
                if require_gps:
                    raise ValueError("GPS does not overlap the registered trajectory")
                self.offset = np.zeros(3)
                self.radius = 5.0
            else:
                self.offset = np.r_[np.median((gps-camera_xy)[overlap],axis=0),0.]
                self.radius = float(np.median([float(r["accuracy_m"]) for r in fixes]))
        else:
            if require_gps:
                raise ValueError(f"Too few GPS fixes for {name}")
            self.origin = np.zeros(2) if origin is None else origin
            self.t = np.arange(len(self.ids), dtype=np.float64)
            self.offset = np.zeros(3)
            self.radius = 5.0
        self.features = {}

    def read_features(self, stride, device):
        import torch
        paths = self.reg.parent.glob("sfm_cache/*/sfm.db")
        for path in paths:
            db = sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)
            lookup = {int(Path(s).stem):k for k,s in db.execute("select image_id,name from images")}
            if not set(self.ids).issubset(lookup):
                db.close()
                continue
            with np.load(self.reg) as data:
                for idx in range(0,len(self.ids),stride):
                    frame = self.ids[idx]
                    def fetch(table, dtype):
                        nr,nc,blob = db.execute("select rows,cols,data from "+table+
                                                " where image_id=?",(lookup[frame],)).fetchone()
                        return np.frombuffer(blob,dtype).reshape(nr,nc)
                    pts = fetch("keypoints",np.float32)[:,:2]-.5
                    uv = data[f"uv_{frame}"]
                    dist,j = cKDTree(pts).query(uv)
                    if len(dist) and dist.max()>.01:
                        self.features.clear()
                        break
                    pick = np.unique(j,return_index=True)[1]
                    desc = fetch("descriptors",np.uint8)[j[pick]]
                    d = torch.as_tensor(desc,device=device,dtype=torch.float32)
                    if device=="cuda":
                        d = torch.nn.functional.normalize(d, dim=1)
                    self.features[idx] = (d,uv[pick],data[f"xyz_{frame}"][pick],data[f"ids_{frame}"][pick])
                else:
                    db.close()
                    return
            db.close()
        raise ValueError(f"No compatible COLMAP descriptor cache for {self.name}")


def candidate_pairs(a, b, stride):
    # GPS has metre-scale noise. Use it for search only, never as a point match.
    radius = np.clip(a.radius+b.radius+2,7.,16.)
    for i in range(0,len(a.ids),stride):
        delta = (a.C[i]+a.offset)[:2]-(b.C+b.offset)[:,:2]
        nearby = np.linalg.norm(delta,axis=1)<radius
        facing = b.P[:,2,:3]@a.P[i,2,:3] > .53
        allowed = nearby & facing
        if a is b:
            allowed &= b.t-a.t[i]>20.
        for j in np.flatnonzero(allowed[::stride])*stride:
            yield i,int(j)


def correspondences(left,right):
    """Mutual SIFT ratio on GPU. CPU uses the same Euclidean test."""
    import torch
    if left.is_cuda:
        with torch.inference_mode():
            sim = left @ right.T
            s_row, cols = sim.topk(2, dim=1, largest=True)
            s_col, rows = sim.topk(2, dim=0, largest=True)
            x = torch.arange(len(left), device=left.device)
            y = cols[:, 0]
            r2 = .76 ** 2
            good = (((1.0 - s_row[:, 0]).clamp_min_(0.0) < r2 * (1.0 - s_row[:, 1]).clamp_min_(0.0)) &
                    (rows[0, y] == x) &
                    ((1.0 - s_col[0, y]).clamp_min_(0.0) < r2 * (1.0 - s_col[1, y]).clamp_min_(0.0)))
            return torch.stack([x[good], y[good]]).cpu().numpy()
    matcher = cv2.BFMatcher()
    def matches(x,y):
        return {(m.queryIdx,m.trainIdx) for m,n in matcher.knnMatch(x.numpy(),y.numpy(),k=2)
                if m.distance<.76*n.distance}
    return np.array(sorted(matches(left,right)&{(y,x) for x,y in matches(right,left)}),int).reshape(-1,2).T


def _verify_pnp(a, b, i, j, l, k):
    _, ui, xi, ti = a.features[i]
    _, uj, xj, tj = b.features[j]
    def pnp(points, pixels, walk):
        ok, _, _, inliers = cv2.solvePnPRansac(
            points, pixels, walk.K, walk.dist,
            iterationsCount=120, reprojectionError=3., flags=cv2.SOLVEPNP_EPNP,
        )
        return inliers.ravel() if ok and inliers is not None else []
    fwd = pnp(xi[l], uj[k], b)
    if len(fwd) < 9:
        return None
    valid = np.intersect1d(fwd, pnp(xj[k], ui[l], a)).astype(int)
    if len(valid) < 8:
        return None
    l, k = l[valid], k[valid]
    if min(np.ptp(ui[l], axis=0).min(), np.ptp(uj[k], axis=0).min()) < 48:
        return None
    x, y = xi[l], xj[k]
    residual = x - y
    center = np.median(residual, axis=0)
    consistent = np.linalg.norm(residual - center, axis=1) < .6
    if consistent.sum() < 7:
        return None
    return np.column_stack([np.full(len(l), i), np.full(len(l), j), ti[l], tj[k], x, y])[consistent]


def verified_pairs(a, b, i, j):
    di, _, _, _ = a.features[i]
    dj, _, _, _ = b.features[j]
    if min(len(di), len(dj)) < 12:
        return None
    l, k = correspondences(di, dj)
    if len(l) < 10:
        return None
    return _verify_pnp(a, b, i, j, l, k)


def discover(walks, stride=2, progress=None):
    import torch
    cv2.setNumThreads(4)
    cv2.setRNGSeed(123)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for idx, walk in enumerate(walks, 1):
        walk.read_features(stride, device)
        if progress is not None:
            progress.update(2.0 + 6.0 * idx / len(walks), f"특징점 로드 {idx}/{len(walks)}")
    blocks = []
    workers = min(12, os.cpu_count() or 4)
    total_pairs = len(walks) * (len(walks) + 1) // 2
    pair_done = 0
    for n, a in enumerate(walks):
        for m in range(n, len(walks)):
            b = walks[m]
            pairs = list(candidate_pairs(a, b, stride))
            matched_cands = []
            for i, j in pairs:
                di, dj = a.features[i][0], b.features[j][0]
                if min(len(di), len(dj)) < 12:
                    continue
                l, k = correspondences(di, dj)
                if len(l) >= 10:
                    matched_cands.append((i, j, l, k))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                observations = [
                    res for res in pool.map(lambda it: _verify_pnp(a, b, *it), matched_cands) if res is not None
                ]
            pair_done += 1
            if progress is not None:
                progress.update(8.0 + 10.0 * pair_done / max(total_pairs, 1), f"세션 쌍 매칭 {pair_done}/{total_pairs}")
            if not observations:
                continue
            # Keep one observation per pair of tracks, from a well-supported view pair.
            all_matches = np.vstack(sorted(observations, key=lambda arr: (-len(arr), int(arr[0, 0]), int(arr[0, 1]))))
            _, ix, count = np.unique(all_matches[:, 2:4], axis=0, return_index=True, return_counts=True)
            blocks.append(np.column_stack([np.full(len(ix), n), np.full(len(ix), m), all_matches[ix], count]))
    for walk in walks:
        walk.features.clear()
    if device == "cuda":
        torch.cuda.empty_cache()
    if not blocks:
        raise ValueError("No visually verified overlap")
    return np.vstack(blocks)


def split_tracks(matches):
    # Exclude entire landmark identities, including repeat observations from other photos.
    rng = np.random.default_rng(581)
    ids = matches[:,[0,4]].astype(np.int64)
    uniq,inv = np.unique(ids,axis=0,return_inverse=True)
    hold = (rng.random(len(uniq))<.20)[inv.ravel()]
    withheld = {tuple(x) for x in np.vstack([matches[hold][:,[0,4]],matches[hold][:,[1,5]]])}
    train = np.array([tuple(row[[0,4]]) not in withheld and tuple(row[[1,5]]) not in withheld
                      for row in matches])
    return train,hold


def residuals(walks, matches, centers, rotations, scale):
    cuts = np.cumsum([0]+[len(w.ids) for w in walks])
    old = np.vstack([w.C for w in walks])
    mapped = []
    for side in range(2):
        i = cuts[matches[:,side].astype(int)]+matches[:,side+2].astype(int)
        xyz = matches[:,6+3*side:9+3*side]
        mapped.append(centers[i]+np.einsum("nij,nj->ni",rotations[i],xyz-old[i])*scale[i,None])
    return mapped[0]-mapped[1]


def fit(walks, matches, iterations=17, surfaces=None):
    """Sparse similarity pose graph. Correct drift smoothly along each walk."""
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    from camera_registration.bundle import cross_matrix
    cuts = np.cumsum([0]+[len(w.ids) for w in walks])
    old = np.vstack([w.C for w in walks])
    initial = np.vstack([w.C+w.offset-walks[0].offset for w in walks])
    n = len(old)
    pos = initial.copy()
    scale = np.ones(n)
    rot = np.tile(np.eye(3),(n,1,1))
    prev = np.concatenate([np.arange(l,r-1) for l,r in zip(cuts,cuts[1:])])
    nxt = prev+1
    def move(i,v):
        return np.einsum("nij,nj->ni",rot[i],v)*scale[i,None]
    i = cuts[matches[:,0].astype(int)]+matches[:,2].astype(int)
    j = cuts[matches[:,1].astype(int)]+matches[:,3].astype(int)
    x,y = matches[:,6:9]-old[i],matches[:,9:12]-old[j]
    def jac(index,v,s_corr=None):
        s_col = v if s_corr is None else (v - s_corr)
        return np.concatenate([np.broadcast_to(np.eye(3),(len(index),3,3)),
                               -cross_matrix(v),s_col[:,:,None]],axis=2)
    def matrix(idx,blocks):
        cols = (idx[:,None,None]*7+np.arange(7)).repeat(3,axis=1)
        return sparse.csr_matrix((blocks.ravel(),cols.ravel(),np.arange(0,blocks.size+1,7)),
                                 shape=(3*len(idx),7*n))
    # Relative rotation/scale priors, broad GPS position priors, and a global mean log-scale anchor.
    diff = sparse.coo_matrix((np.tile([-1.,1.],len(prev)),
            (np.arange(len(prev)).repeat(2),np.column_stack([prev,nxt]).ravel())),shape=(len(prev),n))
    mean_scale = sparse.csr_matrix(
        (np.full(n, 1.0 / (np.sqrt(n) * 0.01)), (np.zeros(n, int), np.arange(n) * 7 + 6)),
        shape=(1, 7 * n),
    )
    regular = sparse.vstack([sparse.kron(sparse.eye(n),sparse.diags(1/np.array(
            [3.,3.,.38,.035,.035,.17,.06]))),
            sparse.kron(diff,sparse.diags([0.,0.,0.,700.,700.,380.,450.])),
            mean_scale]).tocsr()
    delta = (old[nxt]-old[prev])*.5
    capacity = np.minimum(1.,matches[:,12]/3.)**.5
    for it in range(iterations+(16 if surfaces else 0)):
        a,b = move(i,x),move(j,y)
        sbar = np.sqrt(scale[i]*scale[j])
        raw_err = pos[i]+a-pos[j]-b
        error = raw_err / sbar[:,None]
        sigma = np.maximum(.035,.012*(np.linalg.norm(a,axis=1)+np.linalg.norm(b,axis=1))/sbar)
        radius = max(.16,1.3*.77**it)
        weight = capacity/(sigma*np.sqrt(1.+np.sum(error**2,axis=1)/radius**2))
        J = (matrix(i,jac(i,a,0.5*raw_err))-matrix(j,jac(j,b,-0.5*raw_err))).multiply((weight/sbar).repeat(3)[:,None])
        # Transport the measured inter-camera step by the two adjacent corrections.
        da,db = move(prev,delta),move(nxt,delta)
        s_step = np.sqrt(scale[prev]*scale[nxt])
        raw_loc = pos[prev]+da+db-pos[nxt]
        local = raw_loc / s_step[:,None]
        B = (matrix(prev,jac(prev,da,0.5*raw_loc))-matrix(nxt,jac(nxt,-db,-0.5*raw_loc))).multiply((1.0/(.009*s_step)).repeat(3)[:,None])
        state = np.column_stack([pos-initial,Rotation.from_matrix(rot).as_rotvec(),np.log(scale)]).ravel()
        matrices = [J,B,regular]
        rhs = np.r_[(error*weight[:,None]).ravel(),local.ravel()/.009,regular@state]
        if surfaces and it>=iterations:
            gate=max(.08,.55*.85**(it-iterations))
            for l,k,f,g,d,normals in surface_pairs(surfaces,cuts,pos,rot,scale,gate):
                sb = np.sqrt(scale[l]*scale[k])
                raw_gap = np.sum(normals*d,axis=1)
                gap = raw_gap / sb
                w = 1/(.05*np.sqrt(1+(gap/(gate*.46))**2))
                gl = np.einsum("ni,nij->nj",normals,jac(l,f,0.5*d))
                gk = -np.einsum("ni,nij->nj",normals,jac(k,g,-0.5*d))
                grad = np.concatenate([gl,gk],axis=1) / sb[:,None]
                cols = (np.column_stack([l,k])[:,:,None]*7+np.arange(7)).ravel()
                matrices.append(sparse.csr_matrix(((grad*w[:,None]).ravel(),cols,
                         np.arange(0,grad.size+1,14)),shape=(len(gap),7*n)))
                rhs = np.r_[rhs,gap*w]
        H = sparse.vstack(matrices,format="csr")
        update = spsolve((H.T@H).tocsc(),-H.T@rhs).reshape(n,7)
        pos += update[:,:3]
        rot = Rotation.from_rotvec(update[:,3:6]).as_matrix()@rot
        scale *= np.exp(update[:,6])
    return pos,rot,scale


def sample_surfaces(walk):
    """Estimate surface normals from the actual verified depth rasters in parallel."""
    def sample_one(j):
        i = walk.ids[j]
        z = np.load(walk.verified / f"{i:06d}.npy")
        with np.load(walk.depths / f"{i:06d}.npz") as frame:
            K = frame["K"]
        y, x = np.mgrid[7:z.shape[0] - 7:12, 7:z.shape[1] - 7:12]

        def points(yy, xx):
            return (np.stack([xx, yy, np.ones_like(xx)], axis=-1) @ np.linalg.inv(K).T
                    * z[yy, xx, None]) @ walk.P[j, :, :3]

        p = points(y, x)
        left, right = points(y, x - 6), points(y, x + 6)
        up, down = points(y - 6, x), points(y + 6, x)
        normal = np.cross(right - left, down - up)
        length = np.linalg.norm(normal, axis=2)
        normal /= np.maximum(length, .000001)[:, :, None]
        tolerance = .016 * z[y, x] + .015
        valid = (length > 1e-5) & (z[y, x] > .5) & (z[y, x] < 8)
        for other in (left, right, up, down):
            valid &= np.linalg.norm(other - p, axis=2) < .08 * z[y, x]
            valid &= np.abs(((other - p) * normal).sum(2)) < tolerance
        return np.column_stack([p[valid], normal[valid], np.full(valid.sum(), j)])

    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        samples = list(pool.map(sample_one, range(0, len(walk.ids), 4)))
    return np.vstack(samples)


def surface_pairs(surfaces,cuts,pos,rot,scale,radius):
    rng = np.random.default_rng(415)
    clouds=[]
    for offset,s in zip(cuts,surfaces):
        idx = offset+s[:,6].astype(int)
        pts = np.einsum("nij,nj->ni",rot[idx],s[:,:3])*scale[idx,None]
        normals = np.einsum("nij,nj->ni",rot[idx],s[:,3:6])
        world = pts+pos[idx]
        clouds.append((idx,pts,world,normals,cKDTree(world)))
    for l,(a,x,u,nx,_) in enumerate(clouds):
        for m,(b,y,v,ny,tree) in enumerate(clouds):
            if l==m or not len(a) or not len(b):
                continue
            p=rng.choice(len(a),min(len(a),60000),replace=False)
            dist,q=tree.query(u[p],distance_upper_bound=radius,workers=-1)
            finite=dist<radius
            p,q=p[finite],q[finite]
            good=np.abs((nx[p]*ny[q]).sum(1))>.93
            p,q=p[good],q[good]
            if len(p):
                yield a[p],b[q],x[p],y[q],u[p]-v[q],ny[q]
