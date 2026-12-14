# RT_3DModeling

일반 RGB 동영상에서 카메라 위치와 자세를 추정하고, 다중 시점 깊이 및 표면 관측을 융합하여 RGB Point Cloud, Triangle Mesh 및 Texture Mesh(GLB)를 생성하는 3D 복원 파이프라인이다.

- 현재 기본 입력: `input/complex.mp4` (전체 장면 복원)
- 처리 방식: 저장된 영상 기반 오프라인 복원. 실시간 성능은 아직 검증하지 않았다.
- 설계 원칙: 객체 이름, 크기, Track ID 및 수직 방향을 하드코딩하지 않고, 영상과 다중 시점 관측 근거를 이용한다.
- Point Cloud와 Mesh 단계를 독립적으로 실행할 수 있다. Mesh는 단순히 점군에 Poisson을 적용하는 방식이 아니라, 저장된 깊이 관측 및 카메라 정보를 다시 사용한다.

## 1. 전체 처리 프로세스

```mermaid
flowchart TD
    A[RGB Video] --> B[1. Segmentation / SAM2.1]
    B --> C[2. Camera Registration / PyCOLMAP]
    B --> D[3. Point Cloud Reconstruction]
    C --> D
    D --> D1[Omnidata V2 Normal + GoMVS Depth]
    D1 --> D2[Track-aware Depth Refinement]
    D2 --> D3[Multiview Fusion / Visibility Validation]
    D3 --> D4[Supported Patch Recovery]
    D4 --> P[RGB Point Cloud + Provenance]
    P --> E[4. Mesh Reconstruction]
    D1 --> E
    C --> E
    E --> E1[Multibaseline Stereo + Scalable TSDF]
    E1 --> E2[Multiview Gap Repair]
    E2 --> M[Vertex-colored Mesh]
    M --> T[Photo Projection / UV / Seam Correction]
    T --> G[Textured GLB]
    P --> V[Open3D Viewer]
    M --> V
```

## 2. 단계별 상세 처리

### STEP 1. Segmentation

**소스:** [segment.py](src/segmentation/segment.py), [auto_tracking.py](src/segmentation/auto_tracking.py), [tracking_review.py](src/segmentation/tracking_review.py)

1. OpenCV로 입력 영상의 전체 프레임을 JPEG로 추출하고 프레임 목록을 기록한다.
2. 기본 `full_scene` 모드에서는 SAM2.1 자동 마스크 생성 및 Video Predictor를 이용하여 장면의 영역을 검출하고 추적한다.
3. 영상 구간별 마스크를 연결하여 Track ID를 유지하고 프레임별 영역 마스크를 압축 NPZ로 저장한다.
4. 지정 프레임의 분할 결과를 HTML로 확인할 수 있다. `review_frames: [600, 624]`는 검토 범위이며 전체 추적 범위를 제한하는 설정이 아니다.

`full_scene`에서는 단일 객체 이진 마스크를 사용하지 않는다. 별도의 객체 선택 모드와 `scene_roi` 모드도 구현되어 있다.

**출력:** `segmentation/frames/`, `frames.json`, `segmentation_result.json`, `auto_tracking/<run>/masks/*.npz`, `review.html`, `result.json`, `auto_tracking/latest.json`.

### STEP 2. Camera Registration

**소스:** [register.py](src/camera_registration/register.py), [cross_view.py](src/camera_registration/cross_view.py)

1. 기본 12프레임 간격으로 Keyframe을 선택하고 마지막 프레임을 포함한다.
2. PyCOLMAP의 CPU 특징점 추출, 순차 매칭 및 Incremental SfM을 수행한다. 카메라 모델은 `SIMPLE_RADIAL`, 단일 카메라 설정이다.
3. 등록 이미지 수가 가장 많은 SfM 모델을 선택한다. 순차 매칭의 기본 인접 Keyframe 수는 4이며 loop detection 및 quadratic overlap은 비활성화되어 있다.
4. Keyframe 사이의 프레임은 양방향 Lucas–Kanade Optical Flow와 `solvePnPRansac`으로 자세를 추정한다. 누락 프레임은 가까운 등록 Keyframe에서 제한적으로 재시도한다.
5. 카메라 내부 파라미터, 왜곡 계수, World-to-Camera 행렬, Sparse 3D 특징점, 관측 및 COLMAP 바이너리 데이터를 `registration.npz`에 저장한다.

좌표 관계:

```text
X_camera = R @ X_world + t
Camera center = -R.T @ t
```

COLMAP과 OpenCV의 픽셀 중심 차이를 보정한다. 외부 기준 거리로 보정하지 않은 SfM 좌표에는 실제 m 단위의 절대 스케일이 보장되지 않는다.

### STEP 3. Point Cloud Reconstruction

**진입점:** [reconstruct.py](src/pointcloud/reconstruct.py)

#### 3.1 영상 준비 및 시점 선택

- [data_io.py](src/common/data_io.py): 영상, 마스크, 정합 데이터 일치 검증 및 왜곡 보정. RGB와 마스크를 등록 영상 해상도로 로딩한다.
- 공통 SfM 특징점과 삼각측량 각도에 따른 점수로 참조 시점별 비교 영상을 선택한다. 기본 비교 영상 수는 4개이며 각 활성 시점에는 최소 3개의 연결 시점이 필요하다.
- [tracked_regions.py](src/pointcloud/tracked_regions.py): SAM2 추적 마스크를 등록 및 깊이 영상 좌표계로 변환한다. 주 영역 ID가 확실하지 않은 픽셀은 -1로 관리한다.

#### 3.2 표면 법선 및 깊이 추정

**소스:** [gomvs_backend.py](src/pointcloud/gomvs_backend.py), [region_guidance.py](src/pointcloud/region_guidance.py), `GoMVS/`, `omnidata/`, `omnidata_timm/`

- Omnidata V2(DPT Normal)로 픽셀별 표면 법선을 추론한다.
- GoMVS로 RGB, 카메라 투영 행렬, 법선 정보를 사용하여 다단계 깊이를 추정한다. 기본 깊이 영상 최대 변 길이는 512px, 단계별 신뢰도 설정은 [0.3, 0.3, 0.3]이다.
- SfM 특징점 및 영역 근거로 깊이 탐색 범위를 정하고, 전체 장면에서는 near/far 깊이 후보를 추가 검증한다.
- 깊이, 신뢰도, 법선, 카메라 및 후보 검증 정보를 캐시에 저장한다.

#### 3.3 Track 기반 깊이 보정 (Track-aware Depth Refinement)

**소스:** [tracked_depth.py](src/pointcloud/tracked_depth.py), [track_surfaces.py](src/pointcloud/track_surfaces.py), [surface_photos.py](src/pointcloud/surface_photos.py)

기본 전체 장면 + SAM2 융합 경로에서 점군 융합 전에 실행한다.

1. 여러 시점의 유효 깊이 및 Track 관측에서 표면 근거를 수집한다.
2. 다른 시점의 관측 또는 Track별 표면 모델에서 대체 깊이 후보를 투영한다.
3. 기존 깊이 후보와 대체 후보를 실제 사진 패치의 재투영 유사도, 가시성 및 독립적인 관측 방향으로 비교한다.
4. 검증을 통과한 깊이와 법선만 후속 융합에 반영한다. 동일한 Track ID 자체를 깊이의 정답으로 간주하지 않는다.

#### 3.4 다중 시점 깊이 융합 및 공간 검증

**소스:** [gomvs_backend.py](src/pointcloud/gomvs_backend.py)의 `fuse()`, [sam2_fusion.py](src/pointcloud/sam2_fusion.py), [multiview_boundaries.py](src/pointcloud/multiview_boundaries.py), [visibility_pruning.py](src/pointcloud/visibility_pruning.py)

- 유효 깊이를 3D 좌표로 역투영하고 다른 시점에 재투영한다. 순·역방향 상대 깊이 오차 1% 및 왕복 재투영 오차 2px 미만 등의 기하학 검증과 법선, 관측 방향 조건을 사용한다.
- `region_strict`가 활성화되면 알려진 Track ID에 대해 영역 일치 및 독립 관측 방향을 추가 검사한다.
- 깊이 불연속 경계를 가로지르는 위치 평균화를 제한하고, 낮은 초기 신뢰도의 복구 후보를 다시점 근거로 재검증한다.
- 실제 표면 앞의 빈 공간, 가시성 및 영역 충돌을 검사한다. 가려진 표면은 단순 불일치로 취급하지 않는다.
- `retention_policy: apply`는 보존율이 기준 미만이어도 경고 후 삭제를 적용하는 정책이다.
- 객체 이진 마스크 모드에서는 [global_consistency.py](src/pointcloud/global_consistency.py)의 방향 균형 실루엣 검증을 추가 적용한다. ROI 모드에서는 선택 영역에 맞게 점군을 자른다.

#### 3.5 관측 근거 기반 점군 표면 복구 (Supported Patch Recovery)

**소스:** [supported_patch.py](src/pointcloud/supported_patch.py), [tracked_planes.py](src/pointcloud/tracked_planes.py)

기본 전체 장면의 SAM2 최종 융합·공간 검증 이후, 최종 점군 저장 전에 실행한다.

1. 이미 보존된 점과 출처 픽셀을 이용하여 동일 영역의 국소 평면을 추정한다.
2. 초기 깊이 단계의 신뢰도는 유효하지만 최종 단계에서 누락된 픽셀 중 기존 깊이 및 국소 표면 근거가 있는 후보를 찾는다.
3. 필요시 인접 등록 시점의 표면 또는 제한된 평면 연장 후보를 사용한다.
4. 독립적인 시점의 깊이·표면 지지와 SAM2 영역, 빈 공간 충돌 여부를 재검증한다.
5. 검증된 점의 XYZ, RGB, Normal을 추가하고 픽셀 순서, fused/recovered 래스터 및 영역 출처를 갱신한다.

이미 제거된 동일 깊이층은 다시 복구하지 않도록 제한하며, 새로 복구된 점은 또 다른 복구점의 증인으로 사용하지 않는다. 임의의 구멍을 완전히 메우는 방식은 아니다.

무늬가 적고 누락이 많은 넓은 영역에서는 여러 시점에 걸쳐 같은 마스크에 속한 원래 융합점으로 평면을 추정한다. 평면의 관측 범위와 마스크 내부가 겹치는 곳에서만 후보를 만들고, 서로 다른 방향의 다른 카메라 두 대 이상에서 깊이·주변 깊이·색상이 일치해야 채택한다. 등록된 특징점을 가리는 후보와 이미 확인한 앞쪽 물체를 덮는 후보는 제외한다.

`sam2_fusion_summary.json`에서 국소 복구점 수는 `patch_points_added`, 추적 평면 복구점 수는 `tracked_plane_points`, 특징점과 충돌한 후보 수는 `tracked_plane_sparse_conflicts`, 최종 점 수는 `final_points`로 확인한다.

#### 3.6 결과 저장

| 파일 | 내용 |
|---|---|
| `object_points.ply` | 최종 XYZ, RGB, Normal |
| `point_regions.npz` | PLY와 동일한 정점 순서의 frame, xy, track_id (깊이 영상 좌표) |
| `region_points.ply` | 주 Track ID별 색상 점군 |
| `unknown_region_points.ply` | ID -1 점군 |
| `region_counts.json` | 영역별 개수 및 ID |
| `rejected_candidates.ply` | SAM2 공간 검증 삭제 후보 |
| `region_gate_rejected.ply` | 엄격한 영역 융합 경로의 탈락 후보 |
| `sam2_fusion_summary.json` | 융합, 삭제 및 표면 복구 통계 |
| `result.json`, `depth_cache/manifest.json` | 실행 상태, 입력 서명, 점군 해시, 시점 및 캐시 경로 |

영역별 출력은 전체 장면 + SAM2 융합 모드에 해당한다. 영역 게이트 탈락 후보는 모든 MVS 탈락점을 의미하지 않는다.

### STEP 4. Mesh Reconstruction

**진입점:** [generate.py](src/mesh/generate.py)

현재 메서드 식별자:

```text
OpenCV multibaseline stereo + Open3D scalable TSDF v1 + multiview gap repair v1
```

Mesh 단계는 GoMVS 추론을 처음부터 다시 수행하지 않는다. 다만 PLY 하나만으로 실행하는 방식도 아니다. 최종 점군과 출처 데이터, 등록 영상, 카메라 자세 및 깊이/융합 캐시를 함께 사용한다.

#### 4.1 저장된 점군의 깊이 래스터 복원

**소스:** [depth_surface.py](src/mesh/depth_surface.py)

1. 입력 서명, 카메라 정합 및 PLY SHA256을 검사한다.
2. 점군의 관측 프레임 출처를 이용하여 최종 보존점들을 각 카메라의 깊이 래스터에 다시 투영한다.
3. 등록 해상도로 변환하고 유효 마스크를 적용한다. 출처가 없는 경로에서는 기존 깊이 및 사진 검증 결과와 일치하는 보존점만 사용한다.

#### 4.2 Multibaseline Stereo 기반 세부 깊이 보완

**소스:** [stereo_detail.py](src/mesh/stereo_detail.py), [depth_surface.py](src/mesh/depth_surface.py)

- 등록 사진과 상대 카메라 자세를 이용하여 Stereo Rectification 및 OpenCV StereoSGBM을 수행한다.
- 서로 다른 두 baseline의 깊이가 1.8% 이내에서 일치하고 기존 보존 점군 근처에 있는 추가 후보만 채택한다.
- 기존 유효 깊이를 덮어쓰지 않고 비어 있는 픽셀에만 추가한다.
- 등록 영상 해상도에서 처리하므로 저해상도 GoMVS 관측의 세부 표면을 보완할 수 있다. 관측이 부족한 모든 영역을 복원하는 것은 아니다.

#### 4.3 Scalable TSDF Integration

**소스:** [depth_surface.py](src/mesh/depth_surface.py)

Open3D `ScalableTSDFVolume`으로 RGB-D 관측을 통합하고 Triangle Mesh를 추출한다.

- Voxel length = 1.5 × 관측 깊이 기반 픽셀 footprint 중앙값
- SDF truncation = 2.5 × voxel length
- RGB8 색상 통합, depth sampling stride = 1
- 추출 면 수가 1,200,000을 초과하면 Quadric Decimation을 적용하여 1,200,000면을 목표로 단순화한다. 경계 가중치는 4이다.
- Vertex Normal을 계산한다.

Voxel 크기는 SfM 좌표계에 맞춰 자동 결정되며 고정된 실제 m 단위가 아니다. 현재 설정 파일의 `mesh.depth: 9`는 이전 Poisson 방식의 설정이며 현재 TSDF 진입 경로에서 사용되지 않는다.

#### 4.4 Multiview Gap Repair

**소스:** [observed_surface.py](src/mesh/observed_surface.py)

1. 보존 점군의 관측 픽셀 이웃 관계를 이용하여 국소 삼각형 후보를 만든다.
2. 면적, 변 길이, 법선 방향 및 기존 깊이 관측으로 후보를 검증한다.
3. 기존 TSDF Mesh를 각 카메라로 raycast하여 실제로 누락된 표면 후보를 찾는다.
4. 다른 촬영 방향의 깊이 관측이 뒷받침하는 후보만 추가한다.
5. 기존 Mesh와 추가 Mesh의 경계를 voxel 거리 및 법선 정렬 조건으로 연결한다. 지지 근거가 없는 구멍은 열린 상태로 남긴다.

TSDF 단순화 이후 보완 면이 추가되므로 최종 삼각형 수는 1,200,000을 초과할 수 있다.

#### 4.5 사진 기반 Texture Mapping

**소스:** [texture.py](src/mesh/texture.py)

- 장면 중심에 대한 촬영 방향을 기준으로 텍스처 후보 시점을 선택한다(15° 방향 간격).
- 삼각형 정점을 등록 사진으로 투영하고 마스크 경계 및 삼각형 투영 범위를 검사한다.
- Open3D RaycastingScene으로 삼각형 중심의 가시성을 확인한다.
- 거리와 입사각 기반의 투영 샘플링 점수 및 인접 면 정보를 이용해 사진을 선택한다.
- 사진 간 경계 색상 보정 후 사진의 필요한 영역을 잘라 UV를 생성한다.
- 사진을 할당하지 못한 면은 Vertex Color fallback(`frame_-1`)으로 보존한다.
- 사진별 Mesh 그룹과 이미지 텍스처를 GLB에 내장한다. 단일 Texture Atlas로 통합하지는 않는다.

현재 RGB 로딩은 카메라 등록 해상도(`registration.max_side: 800`)로 축소하고 왜곡을 보정한 이미지를 사용한다. 따라서 원본 영상의 전체 해상도를 그대로 사용하는 텍스처는 아직 아니다. 재질의 metallicFactor는 0, roughnessFactor는 1이며 물리적 재질 파라미터를 추정하는 기능은 아니다.

#### 4.6 결과 및 검증

- `surface.ply`: Vertex Color와 Normal이 있는 Triangle Mesh.
- `surface_textured.glb`: 사진 기반 UV/Texture와 fallback Vertex Color가 포함된 모델.
- `comparisons/`: 등록 카메라에서 점군 및 Mesh를 투영한 비교 결과.
- `result.json`: 메서드, 입력 서명, 점군 해시, 비교/텍스처 프레임, 삼각형 수, TSDF 관측 및 gap repair 통계.

가능하면 MVS 참조 시점에 사용하지 않은 프레임을 검증에 사용하고, 텍스처와 스테레오 후보에서 제외한다. 이는 실제 측량 기준의 정량 정확도 검증과는 다르다.

## 3. 디렉터리 구조

```text
RT_3DModeling/
├── input/
│   ├── Chair.mp4
│   ├── complex.mp4
│   └── weights/                 # 별도 준비
│       ├── gomvs_tnt.ckpt
│       └── omnidata_dpt_normal_v2.ckpt
├── requirements.txt
├── src/
│   ├── main.py
│   ├── config.json
│   ├── view_model.py
│   ├── common/
│   ├── segmentation/
│   ├── camera_registration/
│   ├── pointcloud/
│   │   ├── reconstruct.py
│   │   ├── gomvs_backend.py
│   │   ├── tracked_depth.py
│   │   ├── track_surfaces.py
│   │   ├── surface_photos.py
│   │   ├── sam2_fusion.py
│   │   ├── supported_patch.py
│   │   ├── visibility_pruning.py
│   │   ├── GoMVS/
│   │   ├── omnidata/
│   │   └── omnidata_timm/
│   └── mesh/
│       ├── generate.py
│       ├── depth_surface.py
│       ├── stereo_detail.py
│       ├── observed_surface.py
│       └── texture.py
└── tests/
    └── test_supported_patch.py
```

## 4. 실행 환경 및 실행 방법

NVIDIA CUDA GPU 및 CUDA 호환 PyTorch, torchvision, SAM2.1 환경이 필요하다. [requirements.txt](requirements.txt)는 기존 torch 2.8.0+cu128, torchvision 및 SAM2 환경을 재사용하는 전제로 작성되어 있다. Open3D 0.19.0, PyCOLMAP 3.13.0, OpenCV 4.10 이상, trimesh 4.4 이상 등의 의존성이 명시되어 있다. 실제 소스에는 SciPy 의존성도 있다. GoMVS 및 Omnidata 체크포인트는 별도로 준비해야 한다. SAM2 모델은 다운로드 또는 기존 캐시가 필요할 수 있다.

기존 CUDA/PyTorch/SAM2 환경에서 프로젝트 루트 기준:

```powershell
python -m pip install -r requirements.txt
python src/main.py
```

`src/config.json`의 input_video와 output_dir은 `src/` 기준 상대 경로이다. 현재 기본 설정은 다음과 같다.

```json
{
  "input_video": "../input/complex.mp4",
  "output_dir": "../output/complex",
  "run_stages": {
    "segmentation": false,
    "camera_registration": false,
    "pointcloud": true,
    "mesh": false
  }
}
```

위 JSON은 관련 항목만 발췌한 예시이며 전체 config.json을 대체하지 않는다.

| 실행 목적 | segmentation | camera_registration | pointcloud | mesh |
|---|---|---|---|---|
| 최초 전체 실행 | true | true | true | true |
| Point Cloud 개선 반복 (기본) | false | false | true | false |
| Mesh만 개선 | false | false | false | true |
| Point Cloud + Mesh | false | false | true | true |

`main.py`는 각 단계를 별도 Python 프로세스로 실행하며 실패 시 이후 단계를 중단한다.

개별 실행:

```powershell
python src/segmentation/segment.py
python src/camera_registration/register.py
python src/pointcloud/reconstruct.py
python src/mesh/generate.py
```

**캐시 재사용:** 입력 서명, 모델 리비전 및 깊이 정책, 시점 목록 등이 일치하고 이전 실행이 완료된 경우 깊이·법선 캐시를 재사용한다. `pointcloud.sam2_fusion` 설정은 깊이 캐시 비교에서 제외되므로 융합만 반복할 수 있다. 기존 PLY는 성공 시 갱신되므로 비교용 결과는 백업한다. Mesh 단계는 동일 입력 및 메서드의 완료 결과를 재사용하며 GLB가 누락된 경우 텍스처를 다시 생성할 수 있다.

## 5. 주요 설정

| 경로 | 현재 기본값 | 역할 |
|---|---|---|
| segmentation.selection_mode | full_scene | 전체 장면 |
| segmentation.auto_tracking | true | 자동 영역 추적 |
| segmentation.model_id | facebook/sam2.1-hiera-small | SAM2 모델 |
| segmentation.max_side | 960 | 추적 해상도 상한 |
| registration.backend | video_sfm | 카메라 정합 |
| registration.anchor_step | 12 | Keyframe 간격 |
| registration.max_side | 800 | 등록 영상 최대 변 길이 |
| registration.neighbor_anchors | 4 | 순차 매칭 인접 Keyframe 수 |
| pointcloud.method | GoMVS-3ff3c51-TNT-OmnidataV2 | 깊이 모델 설정 |
| pointcloud.max_image_size | 512 | 깊이 추론 최대 변 길이 |
| pointcloud.source_views | 4 | 비교 영상 수 |
| pointcloud.stage_confidence_thresholds | [0.3, 0.3, 0.3] | 단계별 깊이 신뢰도 |
| pointcloud.gpu_index | 0 | GPU 인덱스 |
| pointcloud.validation_stride | 17 | 검증 시점 추출 간격 |
| mesh.depth | 9 | 이전 Poisson 설정 (현재 경로 미사용) |

`pointcloud.sam2_fusion`의 주요 설정:

| 설정 | 현재 기본값 | 역할 |
|---|---|---|
| enabled | true | SAM2 융합 활성화 |
| target_track_ids | [] | 전체 영역 대상 |
| remove_ground | false | 등록점과 깊이로 확인한 지면을 융합 전에 제외 |
| region_strict | true | 엄격한 영역 융합 |
| region_min_independent_views | 2 | 최소 독립 영역 지지 방향 |
| region_margin_px | 2 | 영역 판정 경계 여유 |
| region_min_conflicts | 2 | 영역 충돌 판정 기준 |
| depth_margin | 0.05 | 빈 공간 상대 깊이 여유 |
| support_tolerance | 0.02 | 상대 깊이 지지 오차 |
| interior_depth_spread | 0.04 | 내부 깊이 분산 기준 |
| min_angle_deg | 15 | 관측 방향 분리 기준 |
| min_negative_views | 2 | 최소 부정 관측 |
| max_validation_views | 24 | 추가 검증 시점 상한 |
| min_interior_samples | 5 | 내부 깊이 최소 샘플 |
| min_retained_fraction | 0.55 | 점군 보존율 기준 |
| retention_policy | apply | 보존율 미달 시 경고 후 적용 |

`full_scene`에서 자동 추적과 SAM2 융합을 사용할 때 `pointcloud.sam2_fusion.remove_ground`를 `true`로 지정하면 지면 제거를 켤 수 있다. 등록된 카메라의 위쪽 방향과 희소점 분포, 여러 깊이 영상의 하단을 함께 검사한다. 근거가 부족하면 전체 장면을 처리한다. 깊이 추론 뒤에 지면 내부를 융합 후보에서 빼고, 마지막에 표면 방향으로 남은 지면 조각을 검사한다. 제외한 후보 수와 최종 제거점 수는 `sam2_fusion_summary.json`의 `ground_plane`에 기록한다.

현재 TSDF voxel 크기, SDF truncation, stereo 검증 및 gap repair의 주요 상수는 Mesh 소스코드에서 결정된다.

## 6. 출력 구조 (기본 전체 장면 모드)

```text
output/complex/
├── segmentation/
│   ├── frames/
│   ├── frames.json
│   ├── segmentation_result.json
│   └── auto_tracking/
│       ├── latest.json
│       └── <run>/
│           ├── masks/*.npz
│           ├── review.html
│           └── result.json
├── camera_registration/
│   └── registration.npz
├── pointcloud/
│   ├── object_points.ply
│   ├── region_points.ply
│   ├── unknown_region_points.ply
│   ├── point_regions.npz
│   ├── region_counts.json
│   ├── rejected_candidates.ply
│   ├── region_gate_rejected.ply
│   ├── sam2_fusion_summary.json
│   ├── result.json
│   └── depth_cache/
│       ├── manifest.json
│       └── gomvs_<run>/
│           ├── *_normal.npy
│           ├── *.npz
│           ├── *_fused.png
│           ├── *_recovered.png
│           ├── tracked_regions/
│           ├── tracked_depth/
│           ├── region_boundaries/
│           ├── free_space_deletions/
│           └── sam2_fusion/
│               ├── summary.json
│               ├── point_regions.npz
│               └── neighbor_patch_pixels.npz
└── mesh/
    └── <run>/
        ├── surface.ply
        ├── surface_textured.glb
        ├── comparisons/
        └── result.json
```

재융합 시 깊이 원본 및 최신 융합 결과의 폴더가 다를 수 있다. 실제 경로는 매니페스트의 `depth_workspace`, `workspace`를 확인한다. 일부 진단 출력은 모드와 실행 경로에 따라 달라진다.

## 7. 3D Viewer

```powershell
python src/view_model.py
```

현재 Open3D 뷰어는 다음 두 가지 모드를 지원한다.

| 키 | 기능 |
|---|---|
| 1 | RGB Point Cloud |
| 2 | 현재 점군과 일치하는 완성된 Vertex Color Mesh (surface.ply) |

Mesh는 완료 상태 및 입력 서명/점군 해시가 일치하는 최신 결과를 선택한다. 현재 뷰어는 텍스처 GLB 표시 및 이전 README의 영역별 진단 단축키를 구현하지 않는다. `surface_textured.glb`는 GLB를 지원하는 외부 뷰어에서 확인한다.

## 8. 검증 절차 및 현재 한계

1. SAM2 추적 결과에서 마스크 및 Track ID의 일관성을 확인한다.
2. `registration.npz`의 등록 시점, 카메라 정보 및 Sparse 관측을 확인한다.
3. Point Cloud와 영역/삭제 후보 PLY, `sam2_fusion_summary.json`에서 부유점, 정상 표면 보존 및 `patch_points_added`를 확인한다.
4. Mesh의 `result.json`에서 프레임별 기존/스테레오 추가 픽셀 수, TSDF voxel 크기 및 gap repair 통계를 비교한다.
5. `comparisons/`의 사진·점군·Mesh 투영 결과를 비교하여 누락, 잘못 연결된 표면 및 깊이 차이를 확인한다.
6. GLB의 텍스처 적용률(실행 로그의 사진 적용 면 수), 경계 색상, fallback 영역을 확인한다.

국소 평면 연장 제한에 대한 단위 테스트:

```powershell
python -m unittest discover -s tests
```

현재 한계:

- 저텍스처, 반사/투명 물체, 가림 및 작은 구조의 깊이 추정 오류와 누락 가능성.
- SAM2 영역의 일관성이 물리적으로 동일한 표면이나 정확한 깊이를 보장하지는 않는다.
- 관측 기반 복구는 근거 없는 구멍을 임의로 메우지 않으므로 열린 표면이 남을 수 있다. TSDF 통합과 단순화 과정에서도 얇은 구조가 소실될 수 있다.
- 사진의 촬영 조명 및 축소 해상도가 색상과 텍스처에 반영된다. 원본 해상도 UV atlas, 물리적 PBR 추정, 절대 스케일 보정 및 시뮬레이션용 충돌체 자동 생성은 현재 구현으로 보장되지 않는다.
- 실시간 처리 성능, 실제 측량 기준 형상 정확도, 새 환경에서의 전체 GPU 실행 및 모델별 상용 배포 라이선스는 별도 검증이 필요하다.

이 문서는 현재 main 브랜치의 실행 진입점 및 설정을 기준으로 정리한 구현 설명이다. 전체 GPU 파이프라인을 새로 실행한 벤치마크 결과를 의미하지 않는다.
