"""Click-free region proposals and bounded-memory SAM2 video tracking."""
from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch


def read_frame(path, side):
    image = cv2.imread(str(path))
    if image is None:
        raise OSError(path)
    h,w = image.shape[:2]
    if max(h,w)>side:
        scale = side/max(h,w)
        image = cv2.resize(image,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
    return image


def seed_tracks(generator, image, previous, next_id):
    proposals = generator.generate(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
    proposals = [p for p in proposals if p["area"]>0]
    # Match on the same frame: previous holds predictions from the preceding clip.
    # One-to-one matching keeps overlapping parent and part masks independent.
    pairs = []
    for obj,old in previous.items():
        area = np.count_nonzero(old)
        for index,proposal in enumerate(proposals):
            other_area = proposal["area"]
            if min(area,other_area)<.65*max(area,other_area):
                continue
            overlap = np.count_nonzero(old & proposal["segmentation"])
            iou = overlap/(area+other_area-overlap)
            if iou>=.65:
                pairs.append((iou,obj,index))
    assigned, used = {}, set()
    for _,obj,index in sorted(pairs,reverse=True):
        if obj not in used and index not in assigned:
            assigned[index] = obj
            used.add(obj)
    tracks = previous.copy()
    detected = []
    for index,proposal in enumerate(proposals):
        obj = assigned.get(index)
        if obj is None:
            obj = next_id
            next_id += 1
        tracks[obj] = proposal["segmentation"]
        detected.append(obj)
    return tracks,next_id,detected


def track_clip(model, folder, seeds, count, batch_size=4):
    frames = [{} for _ in range(count)]
    if not seeds:
        return frames
    state = model.init_state(video_path=str(folder),offload_video_to_cpu=True,
                             offload_state_to_cpu=True,async_loading_frames=False)
    ids = list(seeds)
    for start in range(0,len(ids),batch_size):
        model.reset_state(state)
        batch = ids[start:start+batch_size]
        for obj in batch:
            model.add_new_mask(state,frame_idx=0,obj_id=obj,mask=seeds[obj])
        seen = set()
        for frame,objects,logits in model.propagate_in_video(state,start_frame_idx=0):
            seen.add(frame)
            if set(objects)!=set(batch):
                raise RuntimeError("SAM2 track IDs changed within a clip")
            bits = (logits[:,0]>0).cpu().numpy()
            for obj,mask in zip(objects,bits):
                # The seed frame is an actual automatic proposal (or an exact handoff).
                if frame==0:
                    mask = seeds[obj]
                if mask.any():
                    frames[frame][int(obj)] = np.packbits(mask,axis=1)
        if seen != set(range(count)):
            raise RuntimeError("SAM2 did not return every input frame")
    model.reset_state(state)
    return frames


def track_regions(paths, folder, opts, identity):
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2_video_predictor_hf
    from tracking_review import write_review

    if not torch.cuda.is_available():
        raise RuntimeError("SAM2 영역 추적에는 CUDA GPU가 필요합니다")
    side = int(opts["max_side"])
    if side<1:
        raise ValueError("segmentation.max_side must be positive")
    n = len(paths)
    review = opts.get("review_frames",[0,24])
    if (not isinstance(review,list) or len(review)!=2 or any(type(v) is not int for v in review)
            or not 0<=review[0]<=review[1]):
        raise ValueError("review_frames must be [first, last], inclusive and zero-based")
    first,last = review
    if first>=n:
        first,last = 0,min(n-1,last-first)
    last = min(last,n-1)
    run = folder/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    masks_dir = run/"masks"
    masks_dir.mkdir(parents=True)
    model = build_sam2_video_predictor_hf(opts["model_id"],device="cuda",apply_postprocessing=False).eval()
    generator = SAM2AutomaticMaskGenerator(model,points_per_batch=8,crop_n_layers=1,
                                           crop_n_points_downscale_factor=2)
    # Every clip includes the next seed frame as a look-ahead prediction.
    starts = sorted(set(range(0,first,32)) | set(range(first,n,32)))
    active, next_id = {}, 1
    proposal_ids = {}
    precision = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    with torch.inference_mode(), torch.autocast("cuda",dtype=precision):
        for start, stop in zip(starts,starts[1:]+[n]):
            image = read_frame(paths[start],side)
            h,w = image.shape[:2]
            if not first<start<=last:
                active,next_id,detected = seed_tracks(generator,image,active,next_id)
                proposal_ids[start] = detected
            end = min(n,stop+1)
            with TemporaryDirectory(dir=run) as tmp:
                for fid in range(start,end):
                    frame = image if fid==start else read_frame(paths[fid],side)
                    if frame.shape[:2]!=(h,w):
                        raise ValueError("Video dimensions changed during tracking")
                    dest = Path(tmp)/f"{fid-start:06d}.jpg"
                    if not cv2.imwrite(str(dest),frame,[cv2.IMWRITE_JPEG_QUALITY,95]):
                        raise OSError(dest)
                packed = track_clip(model,Path(tmp),active,end-start)
            for fid in range(start,stop):
                tracks = packed[fid-start]
                ids = sorted(tracks)
                data = np.stack([tracks[k] for k in ids]) if ids else np.empty((0,h,(w+7)//8),np.uint8)
                np.savez_compressed(masks_dir/f"{fid:06d}.npz",ids=np.asarray(ids,np.int32),shape=[h,w],masks=data)
            if stop<n:
                active = {k:np.unpackbits(bits,axis=1,count=w).astype(bool) for k,bits in packed[-1].items()}
            print(f"[SAM2 자동 추적] {stop}/{n}",flush=True)
            if start<=last<stop:
                write_review(paths,masks_dir,first,last,run/"review.html",proposal_ids[first])
                print(f"[구간 확인] {run/'review.html'}",flush=True)
    info = dict(video_key=identity,model_id=opts["model_id"],frame_count=n,max_side=side,
                review_frames=[first,last],automatic_seed_ids=proposal_ids)
    (run/"result.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    # Publish a pointer only after the entire run succeeds.
    pending = run/"latest.tmp"
    pending.write_text(json.dumps({"run":run.name,"review":f"{run.name}/review.html"}),encoding="utf-8")
    pending.replace(folder/"latest.json")
