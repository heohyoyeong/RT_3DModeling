"""Interactive component masks used as SAM2 video prompts."""
import base64

import cv2
import numpy as np


def decode(prompt):
    data = np.frombuffer(base64.b64decode(prompt["png"]), np.uint8)
    mask = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError("저장된 구성요소 마스크를 읽을 수 없습니다.")
    return mask > 0


def collect(model, state, frames, indices, first_id, ui_side):
    width, height = state["video_width"], state["video_height"]
    scale = min(1, ui_side / max(width, height))
    size = (round(width * scale), round(height * scale))
    window = "SAM2 regions"
    frame = indices[0]
    component = first_id
    saved = {}
    radius = 5
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    try:
        while True:
            image = cv2.imread(str(frames[frame]))
            if image is None:
                raise OSError(frames[frame])
            preview = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            mask = saved.get((frame, component), np.zeros((height, width), np.uint8)).copy()
            other = np.zeros_like(mask)
            for (idx, obj), confirmed in saved.items():
                if idx == frame and obj != component:
                    other |= confirmed
            history = []
            brush = bool(mask.any())
            points, labels = [], []
            box = None
            pending = []
            last = None
            dirty = False
            hint = ""

            def mouse(event, x, y, flags, _):
                nonlocal last, dirty
                xy = (min(width-1, max(0, x * width // size[0])),
                      min(height-1, max(0, y * height // size[1])))
                down = event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN)
                if not brush:
                    if down:
                        pending.append((xy, int(event == cv2.EVENT_LBUTTONDOWN)))
                    return
                if down:
                    history.append(mask.copy())
                    del history[:-16]
                    last = xy
                if event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
                    last = None
                if last is not None and (down or event == cv2.EVENT_MOUSEMOVE):
                    erase = event == cv2.EVENT_RBUTTONDOWN or flags & cv2.EVENT_FLAG_RBUTTON
                    cv2.line(mask, last, xy, 0 if erase else 1, 2 * radius + 1)
                    last = xy
                    dirty = True

            cv2.setMouseCallback(window, mouse)
            while True:
                if pending:
                    for xy, label in pending:
                        points.append(xy)
                        labels.append(label)
                    pending.clear()
                    model.reset_state(state)
                    _, ids, logits = model.add_new_points_or_box(
                        state, frame_idx=frame, obj_id=component, box=box,
                        points=np.asarray(points, np.float32), labels=np.asarray(labels, np.int32))
                    mask[:] = (logits[list(ids).index(component), 0] > 0).cpu().numpy()
                    dirty = True
                display = preview.copy()
                for layer, color in ((other, (255, 160, 20)), (mask, (40, 225, 55))):
                    active = cv2.resize(layer, size, interpolation=cv2.INTER_NEAREST) != 0
                    display[active] = display[active] * 0.5 + np.array(color) * 0.5
                lines = [f"Frame {frame}   ID {component}   {'BRUSH' if brush else 'POINT'}   radius {radius}",
                         "B box | P brush | L/R add/erase | -/+ size | U undo brush",
                         "Enter save | N new | [ ] ID | A/D view | J/L frame",
                         "F finish | X discard edits | Esc cancel", hint]
                for row, line in enumerate(lines):
                    cv2.putText(display, line, (4, 17 + 17*row), 0, .40, (0, 0, 0), 3)
                    cv2.putText(display, line, (4, 17 + 17*row), 0, .40, (255, 255, 255), 1)
                cv2.imshow(window, display)
                key = cv2.waitKey(25) & 255
                if key == 255:
                    if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                        raise RuntimeError("영역 선택 취소")
                    continue
                if key == 27:
                    raise RuntimeError("영역 선택 취소")
                if key == ord("b"):
                    roi = cv2.selectROI("Component box", preview, fromCenter=False)
                    cv2.destroyWindow("Component box")
                    x, y, w, h = roi
                    if w and h:
                        box = np.array([x, y, x+w, y+h], np.float32)
                        box *= np.tile([width/size[0], height/size[1]], 2)
                        model.reset_state(state)
                        _, _, logits = model.add_new_points_or_box(state, frame_idx=frame, obj_id=component, box=box)
                        mask[:] = (logits[0, 0] > 0).cpu().numpy()
                        points.clear()
                        labels.clear()
                        history.clear()
                        brush, dirty = False, True
                elif key == ord("p"):
                    brush = True
                elif key in (ord("+"), ord("="), ord("-")):
                    radius = max(1, min(64, radius + (1 if key != ord("-") else -1)))
                elif key == ord("u") and history:
                    mask[:] = history.pop()
                    dirty = True
                elif key in (10, 13):
                    if mask.any():
                        saved[frame, component] = mask.copy()
                        dirty, brush, hint = False, True, "Saved"
                    else:
                        hint = "Empty mask: draw first"
                elif key == ord("x"):
                    break
                elif key in map(ord, "nadjl[]f"):
                    if dirty:
                        hint = "Enter to save or X to discard edits first"
                        continue
                    if key == ord("f"):
                        if not saved:
                            hint = "Save at least one component first"
                            continue
                        prompts = []
                        for (idx, obj), layer in sorted(saved.items()):
                            ok, png = cv2.imencode(".png", layer * 255)
                            if not ok:
                                raise ValueError("영역 마스크 인코딩 실패")
                            prompts.append(dict(frame_idx=idx, object_id=obj,
                                                png=base64.b64encode(png).decode("ascii")))
                        return prompts
                    last_id = max((obj for _, obj in saved), default=first_id-1)
                    if key == ord("n"):
                        component = last_id + 1
                    elif key in (ord("["), ord("]")):
                        component = max(first_id, min(last_id+1, component + (1 if key == ord("]") else -1)))
                    elif key == ord("a"):
                        frame = max((idx for idx in indices if idx < frame), default=0)
                    elif key == ord("d"):
                        frame = min((idx for idx in indices if idx > frame), default=len(frames)-1)
                    else:
                        frame = int(np.clip(frame + (1 if key == ord("l") else -1), 0, len(frames)-1))
                    break
    finally:
        cv2.destroyAllWindows()
        model.reset_state(state)


def track(model, state, prompts, paths, clean):
    """Track one component at a time and union masks on disk to bound memory."""
    components = sorted({p["object_id"] for p in prompts})
    for number, obj in enumerate(components):
        model.reset_state(state)
        anchors = {}
        for p in prompts:
            if p["object_id"] == obj:
                mask = decode(p)
                size = (state["video_width"], state["video_height"])
                if mask.shape[::-1] != size:
                    mask = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
                anchors[p["frame_idx"]] = mask
        for idx, mask in sorted(anchors.items()):
            model.add_new_mask(state, frame_idx=idx, obj_id=obj, mask=mask)
        start = min(anchors)
        written = set()
        print(f"[SAM2] 구성요소 {number+1}/{len(components)} ID {obj} / 기준 {sorted(anchors)}", flush=True)
        for reverse in ([False, True] if start else [False]):
            for idx, ids, logits in model.propagate_in_video(state, start_frame_idx=start, reverse=reverse):
                if idx in written:
                    continue
                binary = anchors.get(idx)
                if binary is None:
                    binary = (logits[list(ids).index(obj), 0] > 0).cpu().numpy()
                mask = clean(binary)
                if number:
                    previous = cv2.imread(str(paths[idx]), cv2.IMREAD_GRAYSCALE)
                    if previous is None:
                        raise OSError(paths[idx])
                    mask = cv2.bitwise_or(previous, mask)
                if not cv2.imwrite(str(paths[idx]), mask):
                    raise OSError(paths[idx])
                written.add(idx)
                if len(written) % 100 == 0:
                    print(f"[SAM2] ID {obj} / {len(written)}/{len(paths)}", flush=True)
        if len(written) != len(paths):
            raise RuntimeError(f"ID {obj}: 추적 누락 {len(paths)-len(written)}프레임")
