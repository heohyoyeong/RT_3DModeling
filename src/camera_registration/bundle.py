"""Visual-inertial adjustment of a walking session using COLMAP feature tracks."""
import os
import numpy as np
os.environ.setdefault("GLOG_minloglevel", "2")
import pycolmap as pc

pc.logging.minloglevel = pc.logging.ERROR
pc.logging.stderrthreshold = pc.logging.ERROR
pc.logging.alsologtostderr = False
pc.logging.logtostderr = False
from scipy import sparse
from scipy.integrate import cumulative_trapezoid
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

from camera_registration.capture import columns, read_csv


def sensor_path(capture, frames, seed):
    # Resolve the otherwise arbitrary horizontal heading from visual/GPS alignment.
    t = capture.times[frames]
    turns = [seed[i].cam_from_world().rotation.matrix().T@capture.rot[i].T
             for i in frames if i in seed]
    rotation = Rotation.from_matrix(np.median(turns,axis=0)).as_matrix()
    device = rotation @ capture.rot @ capture.mount
    # A slowly varying vertical correction handles gyro bias without following
    # the compass heading as the phone passes steel structures.
    rows = read_csv(capture.folder,"imu_rotation")
    rv = Slerp(capture.clock(rows),Rotation.from_quat(columns(rows,"qx","qy","qz","qw")))(capture.times)
    observed = (device @ rv.inv().apply([0,0,1])[:,:,None])[:,:,0]
    up = gaussian_filter1d(observed, 2/np.median(np.diff(capture.times)),axis=0)
    device = Rotation.from_rotvec(np.cross(up,[0.,0.,1.])).as_matrix() @ device
    gyro = device[frames] @ capture.mount.T

    rows = read_csv(capture.folder,"imu_accel")
    ta = capture.clock(rows)
    attitude = Slerp(capture.times,Rotation.from_matrix(device))(ta.clip(*capture.times[[0,-1]]))
    acc = attitude.apply(columns(rows,"ax_mps2","ay_mps2","az_mps2"))
    acc -= gaussian_filter1d(acc, 3/np.median(np.diff(ta)),axis=0)
    def integrate(values):
        return cumulative_trapezoid(values,ta,axis=0,initial=0.)
    def sample(clock,values):
        return np.column_stack([np.interp(t,clock,v) for v in values.T])
    # Only second differences enter the fit. Never treat double-integrated
    # accelerometer measurements as absolute positions.
    inertial = sample(ta,integrate(integrate(acc)))
    rows = [r for r in read_csv(capture.folder,"gps") if r["provider"]=="gps" and
            r["accuracy_m"] and 0<float(r["accuracy_m"])<20]
    ll = columns(rows,"longitude","latitude")
    locations = (ll-ll[0])*[111320*np.cos(np.deg2rad(ll[0,1])),111320]
    xy = sample(capture.clock(rows,"elapsed_realtime_ns"),gaussian_filter1d(locations,.8,axis=0))
    rows = read_csv(capture.folder,"barometer")
    altitude = sample(capture.clock(rows),columns(rows,"baro_altitude_m"))
    altitude -= altitude[0]
    position = np.column_stack([xy,altitude])
    return t,gyro,position,inertial


def feature_tracks(db, cam):
    # Join only geometrically verified SIFT matches. Reject ambiguous tracks
    # that contain multiple distinct features from one image.
    images = sorted(db.read_all_images(),key=lambda im:im.name)
    frames = [int(im.name.split(".")[0]) for im in images]
    keypoints = [db.read_keypoints(im.image_id)[:,:2].copy() for im in images]
    sizes = [len(x) for x in keypoints]
    offsets = np.cumsum([0]+sizes)
    first = dict(zip((im.image_id for im in images),offsets))
    pair_ids,geometries = db.read_two_view_geometries()
    links = np.vstack([g.inlier_matches + np.array([first[i] for i in pc.pair_id_to_image_pair(p)])
                       for p,g in zip(pair_ids,geometries) if len(g.inlier_matches)])
    size = offsets[-1]
    graph = sparse.coo_matrix((np.ones(len(links),np.uint8),links.T),shape=(size,size))
    _,labels = sparse.csgraph.connected_components(graph,directed=False)
    counts = np.bincount(labels)
    kept = np.flatnonzero((counts[labels]>=3)&(counts[labels]<=40))
    kept = kept[np.argsort(labels[kept],kind="stable")]
    which = np.repeat(np.arange(len(images)),sizes)
    same = (np.diff(labels[kept])==0) & (np.diff(which[kept])==0)
    bad = np.zeros(len(counts),bool)
    bad[labels[kept[:-1][same]]] = True
    kept = kept[~bad[labels[kept]]]
    _,group,lengths = np.unique(labels[kept],return_inverse=True,return_counts=True)
    group = group.ravel()
    centers = np.cumsum(lengths)-1-lengths//2
    xy = np.vstack(keypoints)[kept].astype(float)
    rays = np.column_stack([cam.cam_from_img(xy),np.ones(len(xy))])
    rays /= np.linalg.norm(rays,axis=1,keepdims=True)
    return frames,which[kept],group,centers,rays,xy


def derivative(t):
    row=np.arange(len(t)-1)
    return sparse.coo_matrix((np.r_[1/np.diff(t),-1/np.diff(t)],
            (np.tile(row,2),np.r_[row+1,row])),shape=(len(t)-1,len(t))).tocsr()


def priors(t, gps, inertial):
    # GPS anchors long-range drift, barometry constrains only relative height.
    # Short-baseline velocity changes and turn increments constrain local scale.
    diff=derivative(t)
    accel=sparse.diags([-np.ones(len(t)-2),np.ones(len(t)-2)],[0,1],
                       shape=(len(t)-2,len(t)-1)) @ diff
    motion=sparse.kron(accel,sparse.eye(3))/.066
    gps_fit=sparse.kron(sparse.eye(len(t)),sparse.diags([1/1.45,1/1.45,1/.17]))
    rot_fit=sparse.vstack([sparse.kron(sparse.eye(len(t)),sparse.diags([55.,55.,16.])),
                           sparse.kron(sparse.diags(np.diff(t))@diff,sparse.eye(3))/.009])
    matrix=sparse.block_diag([sparse.vstack([motion,gps_fit]),rot_fit],format="csr")
    target=np.r_[motion@inertial.ravel(),gps_fit@gps.ravel(),np.zeros(rot_fit.shape[0])]
    return matrix,target


def cross_matrix(x):
    a,b,c=x.T
    z=np.zeros(len(a))
    return np.stack([z,-c,b,c,z,-a,-b,a,z],axis=1).reshape(-1,3,3)

def solve(t,gyro,gps,inertial,which,group,centers,rays,focal,verbose=False):
    n=len(t)
    A,b=priors(t,gps,inertial)
    sensor=(A.T@A).tocsc()
    position=sparse.linalg.spsolve(sensor,A.T@b)[:3*n].reshape(n,3)
    rotation=gyro.copy()
    lengths=np.bincount(group)
    rng=np.random.default_rng(5)
    use=(rng.random(len(centers)) < np.minimum(1.,.075*lengths))
    obs=np.flatnonzero(use[group] & (np.arange(len(which))!=centers[group]))
    ref=centers[group[obs]]
    _,landmark=np.unique(group[obs],return_inverse=True)
    landmark=landmark.ravel()
    i,j=which[ref],which[obs]
    # The depth of each feature is a scalar inverse distance on its anchor
    # ray. Eliminate it from the normal equations before solving camera updates.
    block=np.column_stack([i,j,i+n,j+n])
    cols=(3*block[:,:,None]+np.arange(3)).reshape(-1,12)
    idx=np.repeat(cols,3,axis=0).astype(np.int32).ravel()
    ptr=np.arange(0,len(idx)+1,12,dtype=np.int32)
    for it in range(24):
        unit=np.einsum("nij,nj->ni",rotation[which],rays)
        u,v=unit[ref],unit[obs]
        diff=position[j]-position[i]
        def dot(x,y):
            return np.einsum("ij,ij->i",x,y)
        def total(a):
            return np.bincount(landmark,weights=a)
        trans=diff-v*dot(v,diff)[:,None]
        sq=dot(trans,trans)
        dotprod=dot(u,trans)
        rho=(total(dotprod)/np.maximum(total(sq),1e-9)).clip(.005,2.)
        if it:
            rho=(total(dotprod*weight)/np.maximum(total(sq*weight),1e-12)).clip(.005,2.)
        inv=rho[landmark,None]
        proj=u-inv*diff
        along=dot(proj,v)
        residual=proj-along[:,None]*v
        errors=np.linalg.norm(residual,axis=1)*focal
        robust=max(1.75,12*.8**it)
        weight=(1+(errors/robust)**2)**(-.7 if it<7 else -1.)
        weight*=np.where(along>.2,1.,.001)
        # Keep the weight of a frame finite even with thousands of highly
        # correlated features on brick, paving or grass.
        weight*= (focal/(4 if it<5 else 2.5))**2
        tangent=np.eye(3)-v[:,:,None]*v[:,None,:]
        move=tangent*inv[:,:,None]
        jac=np.concatenate([move,-move,-tangent@cross_matrix(u),
                            along[:,None,None]*cross_matrix(v)],axis=2)
        jac*=np.sqrt(weight)[:,None,None]
        J=sparse.csr_matrix((jac.ravel(),idx,ptr),shape=(3*len(i),6*n))
        D=sparse.csr_matrix(((-trans*np.sqrt(weight)[:,None]).ravel(),
                    np.repeat(landmark,3),np.arange(3*len(i)+1)),shape=(3*len(i),len(rho)))
        r=(residual*np.sqrt(weight)[:,None]).ravel()
        scale=1/(total(sq*weight)+1e-3)
        scale[(rho<=.005)|(rho>=2.)]=0
        coupling=D.T@J
        project=coupling.T@sparse.diags(scale)
        omega=Rotation.from_matrix(rotation@gyro.transpose(0,2,1)).as_rotvec()
        prior=A@np.r_[position.ravel(),omega.ravel()]-b
        lhs=J.T@J-project@coupling+sensor
        rhs=-J.T@r+project@(D.T@r)-A.T@prior
        update=sparse.linalg.spsolve(lhs.tocsc(),rhs).reshape(2,n,3)
        factor=.75 if it<5 else .95
        position+=factor*update[0]
        rotation=Rotation.from_rotvec(factor*update[1]).as_matrix()@rotation
        if verbose:
            print("[VIO]",it,np.percentile(errors,[50,90]).round(2),
                  "step",np.linalg.norm(update[0],axis=1).max().round(4),
                  "pos",np.std(position-gps,axis=0).round(3),
                  "angles",np.rad2deg(abs(omega).max(axis=0)).round(2),flush=True)
        if it>12 and np.max(abs(update))<1e-4:
            break
    return position,rotation

def triangulate(position, rotation, which, group, centers, rays, focal):
    """Robust line intersection. Reject tracks at infinity and gross outliers."""
    unit=np.einsum("nij,nj->ni", rotation[which],rays)
    basis=np.eye(3)-unit[:,:,None]*unit[:,None,:]
    start=np.r_[0,1+np.flatnonzero(np.diff(group))]
    cameras=position[which]
    weight=np.ones(len(which))
    for _ in range(4):
        mat=basis*weight[:,None,None]
        lhs=np.add.reduceat(mat,start,axis=0)
        rhs=np.add.reduceat(np.einsum("nij,nj->ni",mat,cameras),start,axis=0)
        xyz=np.linalg.solve(lhs+1e-10*np.eye(3),rhs[:,:,None])[:,:,0]
        ray=xyz[group]-cameras
        length=np.einsum("ij,ij->i",ray,unit)
        error=focal*np.linalg.norm(ray-length[:,None]*unit,axis=1)/np.maximum(length,.01)
        weight=1/(1+(error/1.5)**2)
    ok=(length>.25)&(error<2.3)
    spread=np.linalg.norm(unit-unit[centers[group]],axis=1)
    valid=(np.bincount(group,weights=ok)>=3)&(np.maximum.reduceat(spread*ok,start)>.022)
    return xyz,ok&valid[group]


def as_model(camera, images, frames, position, rotation, which, group, centers, rays, xy):
    xyz,ok=triangulate(position,rotation,which,group,centers,rays,camera.focal_length)
    model=pc.Reconstruction()
    rig=pc.Rig(rig_id=1)
    rig.add_ref_sensor(camera.sensor_id)
    model.add_camera(camera)
    model.add_rig(rig)
    index=np.zeros(len(which),dtype=int)
    for k,i in enumerate(frames):
        obs=np.flatnonzero((which==k)&ok)
        index[obs]=np.arange(len(obs))
        im=pc.Image(name=f"{i:06d}.png",keypoints=xy[obs],camera_id=camera.camera_id,image_id=k+1)
        im.frame_id=k+1
        frame=pc.Frame(frame_id=k+1,rig_id=1)
        frame.add_data_id(im.data_id)
        model.add_frame(frame)
        model.add_image(im)
        pose=pc.Rigid3d(pc.Rotation3d(rotation[k].T),-rotation[k].T@position[k])
        model.frames[k+1].set_cam_from_world(camera.camera_id,pose)
        model.register_frame(k+1)
    selected=np.flatnonzero(ok)
    for indices in np.split(selected,1+np.flatnonzero(np.diff(group[selected]))):
        track=pc.Track([pc.TrackElement(int(which[k]+1),int(index[k])) for k in indices])
        model.add_point3D(xyz[group[indices[0]]],track)
    model.update_point_3d_errors()
    model.extract_colors_for_all_images(str(images))
    return model

def adjust(seed, capture, database, images):
    from pathlib import Path
    camera=next(iter(seed.cameras.values()))
    db=pc.Database.open(str(database))
    try:
        frames,which,group,centers,rays,xy=feature_tracks(db,camera)
    finally:
        db.close()
    seed_images={int(Path(im.name).stem):im for im in seed.images.values() if im.has_pose}
    t,gyro,gps,inertial=sensor_path(capture,frames,seed_images)
    position,rotation=solve(t,gyro,gps,inertial,which,group,centers,rays,camera.focal_length)
    capture.stats.update(accelerometer_constraints=len(t)-2,verified_tracks=len(centers),
                         sensor_bundle=True,initial_model_frames=len(seed_images))
    return as_model(camera,images,frames,position,rotation,which,group,centers,rays,xy)
