"""Transfer observed depth samples inside the common footprints of two SAM2 regions."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Footprint:
    mask_id: int
    bits: np.ndarray
    tracks: dict

    def contains(self, x, y):
        return (self.bits[y, x//8] & (128 >> (x%8))) != 0


def footprints(paths, objects, depths, lower, foreground, poses, cameras, track_labels=None):
    targets, sources = {}, {}
    for i,z in depths.items():
        h,w = z.shape
        ids = np.asarray(sorted(objects[i]), np.int64)
        xyz = np.asarray([objects[i][t] for t in ids]).reshape(-1,3)
        cam = xyz @ poses[i][:,:3].T + poses[i][:,3]
        pix = cam @ cameras[i].T
        uv = pix[:,:2]/np.maximum(pix[:,2:],1e-8)
        inside = (cam[:,2]>0) & (uv>=2).all(1) & (uv<=[w-3,h-3]).all(1)
        ids,uv,track_z = ids[inside],uv[inside],cam[inside,2]
        x,y = np.rint(uv).astype(int).T
        visible = (foreground[i][y,x]==0) | (foreground[i][y,x] >= .98*track_z)
        measured = np.abs(z[y,x]-track_z) < .02*track_z
        # Split even a single mask at depth gaps and occlusion boundaries.
        upper = cv2.dilate(z,np.ones((5,5),np.uint8))
        continuous = (lower[i]>0) & (upper < 1.05*lower[i])
        targets[i], sources[i] = [], []
        with np.load(paths[i]) as regions:
            packed_masks = regions["masks"]
            mask_ids = regions["ids"] if track_labels is not None else range(len(packed_masks))
            for label, packed in zip(mask_ids, packed_masks):
                if track_labels is None:
                    mask = np.unpackbits(packed,axis=1,count=w)
                    core = cv2.erode(mask,np.ones((5,5),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)
                else:
                    core = (track_labels[i] == label).astype(np.uint8)
                members = (core[y,x]!=0) & visible
                if members.sum()<3:
                    continue
                targets[i].append(Footprint(label,np.packbits(core,axis=1),dict(zip(ids[members],uv[members]))))
                _, component = cv2.connectedComponents((core.astype(bool)&continuous).astype(np.uint8),
                                                        connectivity=4)
                labels = component[y,x]
                for part in np.unique(labels[members & measured]):
                    same = members & measured & (labels==part)
                    if part and same.sum()>=3:
                        sources[i].append(Footprint(label,np.packbits(component==part,axis=1),
                                                    dict(zip(ids[same],uv[same]))))
        # Prefer a locally identified part when overlapping proposals cover it.
        targets[i].sort(key=lambda s:len(s.tracks))
        sources[i].sort(key=lambda s:len(s.tracks))
    return targets,sources


def in_track_hull(tracks, common, shape, x, y):
    vertices = np.float32([tracks[t] for t in common])
    hull = cv2.convexHull(vertices)
    if cv2.contourArea(hull)<4:
        return np.zeros(len(x),bool)
    polygon = np.zeros(shape,np.uint8)
    cv2.fillConvexPoly(polygon,np.rint(hull).astype(np.int32),1)
    return polygon[y,x]!=0


def matched_interiors(source, target, shape, x, y, u, v, same_track=False):
    """Only authorize individual measured samples, never a whole plane or mask."""
    labels = np.full((len(x),2),-1,np.int32)
    for src in source:
        rows = np.flatnonzero((labels[:,0]<0) & src.contains(x,y))
        if not len(rows):
            continue
        for dst in target:
            if same_track and src.mask_id != dst.mask_id:
                continue
            common = src.tracks.keys() & dst.tracks.keys()
            if len(common)<3:
                continue
            selected = rows[(labels[rows,0]<0) & dst.contains(u[rows],v[rows])]
            if len(selected):
                inside = in_track_hull(src.tracks,common,shape,x[selected],y[selected])
                inside &= in_track_hull(dst.tracks,common,shape,u[selected],v[selected])
                labels[selected[inside]] = src.mask_id,dst.mask_id
    return labels
