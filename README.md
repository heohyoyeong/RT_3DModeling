# RT_3DModeling

RGB 동영상으로부터 카메라의 위치와 자세를 추정하고, 다중 시점 깊이 정보를 융합하여 RGB Point Cloud 및 Mesh를 생성하는 3D 복원 파이프라인이다.

- 기준 소스: `RT_3DModeling_SAM2_RegionGeometry.zip`
- 처리 방식: 저장된 영상 기반 오프라인 복원 (실시간 성능은 검증되지 않음)
- 설계 원칙: 특정 객체의 이름, 크기, Track ID, 수직 방향을 하드코딩하지 않는다. Point Cloud와 Mesh를 독립적으로 실행한다.

## 1. 전체 처리 프로세스

```mermaid
flowchart TD
    A[RGB Video] --> B[1. Segmentation / SAM2]
    B --> C[2. Camera Registration / PyCOLMAP]
    B --> D[3. Point Cloud Reconstruction]
    C --> D
    D --> E[4. Mesh Reconstruction / Open3D]
    D --> F[3D Viewer]
    E --> F
```

```text
RGB Video
    │
    ▼
1. Segmentation
    ├─ 영상 프레임 추출
    └─ SAM2 자동 영역 검출 및 Track ID 추적
    │
    ▼
2. Camera Registration
    ├─ Keyframe SfM / 특징점 매칭
    ├─ Optical Flow + PnP
    └─ Camera Pose, Intrinsic, Sparse Point Cloud 저장
    │
    ▼
3. Point Cloud Reconstruction
    ├─ 참조 및 비교 영상 선정
    ├─ 영상 왜곡 보정 / SAM2 마스크 좌표 변환
    ├─ Omnidata V2: 표면 법선 추정
    ├─ GoMVS: 다중 시점 깊이 추정
    ├─ Depth Confidence / Geometric Consistency
    ├─ SAM2-aware Depth Fusion
    ├─ Visibility / Free-space Validation
    ├─ Region Geometry Validation
    └─ RGB Point Cloud + Track ID 저장
    │
    ▼
4. Mesh Reconstruction
    ├─ Screened Poisson Surface Reconstruction
    ├─ 관측 근거가 부족한 삼각형 제거
    └─ 원본 사진 기반 Texture Mapping
    │
    ▼
3D Viewer: RGB / Region / Rejected Points / Mesh / Texture Mesh
```

## 2. 단계별 상세 처리

### STEP 1. Segmentation

**소스:** `src/segmentation/segment.py`, `auto_tracking.py`, `tracking_review.py`

1. OpenCV로 입력 동영상의 전체 프레임을 JPEG로 추출하고 프레임 번호와 시간 정보를 기록한다.
2. 기본 `full_scene` 모드에서는 SAM2.1 자동 마스크 생성기로 영역을 검출한다.
3. SAM2 Video Predictor로 검출 영역을 영상 구간에 걸쳐 추적하고 이전 구간과 연결해 Track ID를 유지한다.
4. 프레임별 영역 마스크를 압축 NPZ로 저장한다. `review.html`을 생성해 지정한 구간의 분할 결과를 확인한다.

입력: RGB 동영상. 출력: `frames/`, `frames.json`, `segmentation_result.json`, `auto_tracking/<run>/masks/*.npz`, `review.html`, `result.json`, `auto_tracking/latest.json`.

기본 `review_frames: [600, 624]`는 검토용 HTML 범위이며, 실제 추적은 전체 영상에 대해 수행된다. `full_scene`에서는 단일 객체의 이진 마스크 대신 별도의 다중 영역 추적 결과를 사용한다. `scene_roi` 및 객체 마스크 기반 모드도 소스에 있지만, 아래 설명은 현재 기본 모드인 `full_scene` 기준이다.

### STEP 2. Camera Registration

**소스:** `src/camera_registration/register.py`, `cross_view.py`

1. 12프레임 간격(기본값)으로 Keyframe을 선정하고 마지막 프레임을 포함한다.
2. PyCOLMAP을 이용해 특징점 추출, 순차 매칭 및 Incremental SfM을 수행한다. 카메라 모델은 `SIMPLE_RADIAL`, 특징점 추출·매칭은 CPU로 실행한다.
3. 등록 영상 수가 가장 많은 SfM 모델을 선택한다.
4. Keyframe 사이의 프레임은 양방향 Optical Flow와 `solvePnPRansac`으로 자세를 추정한다. 추적 실패 프레임은 가까운 등록 Keyframe을 이용해 제한적으로 재시도한다.
5. Camera Intrinsic `K`, 왜곡 계수, World-to-Camera 행렬 `w2c`, Sparse 3D 특징점 및 COLMAP 바이너리 데이터를 저장한다.

입력: STEP 1의 프레임과 영상 식별 정보. 출력: `camera_registration/registration.npz`.

좌표 관계는 `X_camera = R @ X_world + t`, 카메라 중심은 `C = -R.T @ t`이다. 카메라 내부 파라미터를 이용해 `u, v`로 투영한다. 외부 기준 거리로 스케일을 보정하지 않은 SfM 좌표는 실제 m 단위가 아니다.

### STEP 3. Point Cloud Reconstruction

**진입점:** `src/pointcloud/reconstruct.py`

#### 3.1. 영상 준비 및 시점 선정

- `common/data_io.py`: 영상 및 정합 데이터 일치 여부 확인, OpenCV 왜곡 보정, RGB·마스크 로딩.
- Keyframe 간 공통 SfM 특징점과 삼각측량 각도를 평가해 비교 영상을 선택한다(기본 4개).
- `tracked_regions.py`: SAM2 추적 마스크를 정합 및 깊이 영상 좌표로 변환한다. 영역 경계 등 불확실한 픽셀은 주 영역 ID `-1`로 관리한다.

#### 3.2. 표면 법선 및 깊이 추정

**소스:** `gomvs_backend.py`, `GoMVS/`, `omnidata/`, `omnidata_timm/`, `region_guidance.py`

- Omnidata V2(DPT Normal): RGB 이미지로부터 픽셀별 표면 법선 벡터를 추론한다.
- GoMVS: 카메라 투영 행렬, RGB 및 법선을 이용해 깊이를 3단계로 추정한다. 깊이 후보 개수는 `[48, 32, 8]`이다.
- SfM 특징점으로 깊이 탐색 범위를 설정한다. 전체 장면 모드에서는 지역별 추가 원거리 깊이 탐색 및 후보 검증을 수행한다.
- 깊이, 단계별 신뢰도, 법선, 카메라 정보를 캐시에 저장한다. 기본 최대 영상 크기는 512px이며 네트워크 입력 크기는 32의 배수로 조정된다.

#### 3.3. 다중 시점 깊이 융합 및 SAM2 영역 검사

**소스:** `gomvs_backend.py`의 `fuse()`, `sam2_fusion.py`, `multiview_boundaries.py`

- 참조 영상의 유효 깊이를 3D 좌표로 역투영하고 비교 영상으로 다시 투영한다.
- 순·역방향 깊이 상대 오차 1% 미만, 왕복 재투영 오차 2px 미만, 법선 각도 차이 10° 미만의 기하학 검증을 수행한다.
- 일반 융합은 2개 이상의 추가 관측과 시점 분리 근거를 요구한다. 초기 신뢰도가 부족하지만 최종 단계가 유효한 후보에 대해서는 별도의 복구·재검증 경로가 존재한다.
- `region_strict`가 활성화되면 알려진 Track ID에 대해 동일 추적 마스크 관측과 독립적인 촬영 방향을 요구한다(기본 최소 2개 방향).
- 검증된 3D 좌표를 융합한다. 확인된 깊이 불연속 경계를 가로지르는 위치 평균화는 제한한다. 복구점 및 미분류점의 원래 위치를 보호하는 조건이 있다.

SAM2는 2D 영역 정보를 제공할 뿐 깊이의 정확성을 직접 보장하지 않는다. 같은 ID 안에서도 잘못된 깊이가 반복되면 부유점이 생성될 수 있다. ID `-1`은 무조건 제거하지 않는다.

#### 3.4. 공간 가시성 검증

**소스:** `visibility_pruning.py`, `sam2_fusion.py`의 `filter_fused()`

여러 시점의 깊이와 영역 마스크를 이용해 실제 관측된 표면 앞의 빈 공간에 존재하는 후보 및 영역 충돌을 검사한다. 가림으로 인해 보이지 않는 표면은 단순 불일치로 처리하지 않도록 한다. 삭제 근거, 후보 및 실제 삭제 수를 기록한다. 기본 `retention_policy: apply`는 보존율 기준 미달 시 경고하되 삭제를 적용하는 정책이다.

#### 3.5. 영역별 기하학 검증 (RegionGeometry)

**소스:** `src/pointcloud/region_geometry.py`

기존 SAM2 융합 및 가시성 검사 이후, 최종 PLY 저장 전에 실행한다.

1. 영역별로 점과 생성 프레임을 모은다. 기본 최소 600점 및 5개 프레임을 요구한다.
2. 프레임 균형 샘플링, RANSAC 평면 후보 탐색 및 고유벡터 기반 정밀화를 수행한다.
3. 전체 점 및 프레임별 평면 지지 비율을 검사한다. 충분한 평면 지지 근거(기본 94%)가 없거나 선형 분포이면 평면 제약을 적용하지 않는다.
4. 평면에서 크게 벗어난 점을 후보로 지정한다. 임계 거리는 영역의 강건한 공간 크기에 비례하므로 특정 높이 또는 객체 크기에 고정되지 않는다.
5. 다른 촬영 구간에서 기존 후보 위치를 반복 관측했다면 보호한다. 중간 정도의 오차는 대체 표면의 공간 지지 근거를 추가로 확인한다.
6. 여러 프레임에서 반복적으로 포함되는 SAM2 상하위 마스크 관계를 분석한다. 매우 강한 상위 평면(기본 98%)이 있고 하위 영역의 독립적인 평면 모델이 없을 때 추가 검증한다. 서로 모순되는 상위 평면이 있으면 해당 하위 영역을 보류한다.
7. 삭제된 점에 대응하는 RGB, Normal 및 `*_fused.png`, `*_recovered.png`를 함께 갱신한다. 최종 점군과 출처 배열의 순서를 일치시켜 저장한다.

**현재 구현 범위:** 강한 평면 근거 기반 이상점 삭제. 평면 위로 점을 이동하거나 새 깊이를 생성하지 않는다. 비평면 영역·미분류 영역에 대한 범용 곡면 복원 및 표면 구멍 채우기는 미구현이다. 큰 평면 안의 실제 소형 구조물을 잘못 제거할 가능성도 있으므로 `G` 단축키로 삭제점을 확인한다.

#### 3.6. 결과 저장

- `object_points.ply`: 최종 XYZ, RGB, Normal.
- `point_regions.npz`: 최종 PLY와 동일한 정점 순서의 `frame`, `xy`, `track_id` 배열. `xy`는 깊이 영상 좌표이다.
- `region_points.ply`: 동일 위치에 주 Track ID별 색상을 적용한 점군.
- `unknown_region_points.ply`: ID `-1` 점군.
- `region_counts.json`: 주 Track ID별 개수와 사용 가능한 Track ID 목록. 중첩 마스크의 전체 포함점 개수와는 다를 수 있다.
- `rejected_candidates.ply`: SAM2 최종 공간 검증에서 판정한 삭제 후보.
- `region_gate_rejected.ply`: 기존 일반 융합 조건과 비교해 엄격한 영역 융합 경로에서 탈락한 후보. 전체 MVS 탈락점과 동일하지 않다.
- `region_geometry_rejected.ply`: 신규 영역 기하학 검사에서 실제 제거된 점.
- `sam2_fusion_summary.json`, `region_geometry_summary.json`: 각 검증 단계의 통계(집계 시점이 서로 다름).
- `result.json`, `depth_cache/manifest.json`: 입력 서명, 카메라·점군 해시, 사용 시점, 캐시 경로, 실행 상태.

### STEP 4. Mesh Reconstruction

**소스:** `src/mesh/generate.py`, `texture.py`

1. Point Cloud 결과와 현재 영상, 카메라 정합, 설정의 서명 및 SHA256을 비교한다.
2. RGB와 방향이 있는 Normal을 포함한 최종 PLY를 읽어 Open3D Screened Poisson Surface Reconstruction을 수행한다(기본 `depth: 9`).
3. 점군 및 카메라 가시성 근거가 부족한 삼각형을 제거한다.
4. 복원에 사용하지 않은 검증 프레임(가능한 경우)과 원본 영상을 이용해 비교 이미지를 생성한다.
5. 가시성이 적합한 원본 사진을 삼각형별로 선택하고 UV 및 색상 경계 보정을 수행하여 GLB 텍스처 모델을 저장한다.

Mesh 단계는 MVS를 다시 수행하지 않는다. 다만 최종 PLY 외에도 정합 데이터, 영상 및 매니페스트를 사용한다. 동일 입력 및 설정의 완성 Mesh가 존재하면 기존 Mesh를 재사용하여 텍스처를 생성할 수 있다.

## 3. 소스 및 입력 디렉터리

```text
RT_3DModeling/
├── input/
│   ├── Chair.mp4                 # 예시 입력 영상
│   └── weights/
│       ├── gomvs_tnt.ckpt
│       └── omnidata_dpt_normal_v2.ckpt
├── src/
│   ├── main.py
│   ├── config.json
│   ├── view_model.py
│   ├── common/                   # 데이터 입출력, ROI
│   ├── segmentation/             # SAM2 및 추적
│   ├── camera_registration/      # SfM 및 PnP
│   ├── pointcloud/               # 깊이 추정, 융합, 영역 기하 검증
│   │   ├── GoMVS/                # 추론용 모델 코드
│   │   ├── omnidata/             # 추론용 모델 코드
│   │   └── omnidata_timm/         # 모델 의존 코드
│   └── mesh/                     # Poisson 및 텍스처
└── output/
    └── Chair/
```

환경 요구사항: NVIDIA CUDA 지원 GPU, CUDA 사용이 가능한 PyTorch, SAM2.1 (`sam2`), PyCOLMAP, OpenCV, NumPy, SciPy, Open3D, trimesh, Pillow 및 포함된 모델의 의존 라이브러리. SAM2의 Hugging Face 모델 로드 기능은 최초 실행 시 모델 다운로드 또는 기존 캐시가 필요할 수 있다. GoMVS 및 Omnidata 체크포인트는 ZIP에 포함되어 있지 않으므로 위 경로에 준비해야 한다. 소스에는 검증된 의존성 버전 목록이 없으므로 기존에 동작하는 환경을 유지하는 것을 권장한다.

## 4. 실행 방법

프로젝트 루트에서 실행한다. `config.json`의 `input_video`, `output_dir` 상대경로는 `src/`를 기준으로 해석한다.

```powershell
python src/main.py
```

`run_stages`에서 실행 단계를 선택한다. `main.py`는 순서대로 별도 Python 프로세스를 호출하며 한 단계가 실패하면 다음 단계로 진행하지 않는다.

| 실행 목적 | segmentation | camera_registration | pointcloud | mesh |
|---|---|---|---|---|
| 최초 전체 실행 | true | true | true | true |
| Point Cloud 개선 반복 (현재 기본값) | false | false | true | false |
| Mesh만 개선 | false | false | false | true |
| Point Cloud + Mesh | false | false | true | true |

예시: 기존 SAM2와 카메라 정합 결과를 유지하면서 Point Cloud만 생성한다.

```json
"run_stages": {
    "segmentation": false,
    "camera_registration": false,
    "pointcloud": true,
    "mesh": false
}
```

개별 단계 직접 실행도 가능하다.

```powershell
python src/segmentation/segment.py
python src/camera_registration/register.py
python src/pointcloud/reconstruct.py
python src/mesh/generate.py
```

**캐시 재사용:** 영상·프레임/마스크 정보, 정합 해시, 시점 목록, 모델 및 깊이 추론 설정이 일치하고 이전 실행이 완료된 경우 깊이·법선 캐시를 재사용한다. `sam2_fusion` 하위 설정(RegionGeometry 포함)은 깊이 캐시 비교에서 제외되므로 융합 단계부터 반복 실행할 수 있다. 캐시가 없거나 호환되지 않으면 깊이 추론부터 수행하며, 캐시 내부 카메라 정보가 불일치하면 오류를 발생시킨다. 이전 최종 PLY는 성공 시 갱신되므로 비교가 필요하면 미리 백업한다.

## 5. 주요 설정값 (`src/config.json`)

| 경로 | 기본값 | 역할 |
|---|---|---|
| `segmentation.selection_mode` | `full_scene` | 전체 장면 복원 |
| `segmentation.auto_tracking` | true | SAM2 영역 추적 |
| `segmentation.model_id` | `facebook/sam2.1-hiera-small` | 분할 모델 |
| `segmentation.max_side` | 960 | 자동 추적 해상도 상한 |
| `registration.anchor_step` | 12 | Keyframe 간격 |
| `registration.max_side` | 800 | 정합 해상도 상한 |
| `pointcloud.max_image_size` | 512 | 깊이 추론 해상도 상한 |
| `pointcloud.source_views` | 4 | GoMVS 비교 영상 수 |
| `pointcloud.stage_confidence_thresholds` | [0.3, 0.3, 0.3] | 단계별 깊이 신뢰도 |
| `pointcloud.gpu_index` | 0 | CUDA 장치 인덱스 |
| `pointcloud.validation_stride` | 17 | 검증 시점 추출 간격 |
| `mesh.depth` | 9 | Poisson Octree 깊이 |

`pointcloud.sam2_fusion`의 기본 설정 중 핵심 항목:

| 설정 | 기본값 | 역할 |
|---|---|---|
| `enabled` | true | SAM2 융합 활성화 |
| `target_track_ids` | [] | 비어 있으면 전체 장면; 특정 ID 지정 시 영역 선택 |
| `region_strict` | true | 알려진 영역에 대한 엄격한 융합 검사 |
| `region_min_independent_views` | 2 | 최소 독립 방향의 영역 지지 |
| `region_margin_px` | 2 | 마스크 외부 판정 여유 |
| `max_validation_views` | 24 | 추가 검증 시점 상한 |
| `depth_margin` | 0.05 | 빈 공간 깊이 여유 비율 |
| `support_tolerance` | 0.02 | 지지 깊이 상대 오차 |
| `retention_policy` | `apply` | 보존율이 낮아도 경고 후 적용 |

`pointcloud.sam2_fusion.region_geometry`:

| 설정 | 기본값 | 역할 |
|---|---|---|
| `enabled` | true | 영역 기하학 검증 활성화 |
| `min_points` / `min_frames` | 600 / 5 | 평면 추정 최소 관측 수 |
| `plane_fraction` | 0.94 | 평면 지지 비율 |
| `plane_tolerance` | 0.005 | 영역 크기에 대한 평면 허용 거리 비율 |
| `rejection_distance` | 0.015 | 영역 크기에 대한 기본 삭제 거리 비율 |
| `support_radius` | 0.035 | 대체 표면 검색 반경 비율 |
| `min_witness_groups` / `group_count` | 2 / 6 | 지지 관측 그룹 기준 |
| `min_angle_deg` | 8 | 공간 지지의 최소 각도 기준 |
| `containment` / `containment_fraction` / `containment_frames` | 0.95 / 0.8 / 3 | 마스크 포함 관계 판정 기준 |
| `gross_distance_factor` | 2.0 | 큰 평면 이탈 판정 배율 |
| `alternate_radius` / `alternate_min_groups` | 0.006 / 2 | 다른 실제 구조의 반복 관측 보호 |
| `nested_apply` | true | 상하위 영역 검증 적용 |
| `nested_plane_fraction` | 0.98 | 상위 평면 사용 최소 지지 비율 |

거리 비율 설정은 절대 m 단위가 아니다. 변경 시 정상 표면 보존과 부유점 감소를 동시에 평가해야 한다.

## 6. 출력 구조

```text
output/Chair/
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
│   ├── region_geometry_rejected.ply
│   ├── sam2_fusion_summary.json
│   ├── region_geometry_summary.json
│   ├── result.json
│   ├── sam2_regions/            # 지역별 깊이 탐색용 캐시
│   └── depth_cache/
│       ├── manifest.json
│       └── gomvs_<run>/          # 깊이/법선 원본 캐시 또는 융합 결과
│           ├── *_normal.npy
│           ├── *.npz
│           ├── *_fused.png
│           ├── *_recovered.png
│           ├── tracked_regions/
│           └── sam2_fusion/
└── mesh/
    └── <run>/
        ├── surface.ply
        ├── surface_textured.glb
        ├── comparisons/
        └── result.json
```

재융합 시 깊이/법선 원본 캐시와 최신 융합 작업 폴더가 다를 수 있다. 실제 경로는 매니페스트의 `depth_workspace`, `workspace`로 확인한다. 영역별 진단 파일은 기본 전체 장면 + SAM2 융합 모드 기준이다.

## 7. 3D Viewer

```powershell
python src/view_model.py
```

| 키 | 기능 |
|---|---|
| `1`, `5` | RGB Point Cloud |
| `4` | 정점색 Mesh |
| `6` | 텍스처 Mesh |
| `7` | SAM2 삭제 후보만 표시 |
| `8` | 정상 점군 + 빨간색 SAM2 삭제 후보 |
| `9` | SAM2 주 Track ID별 색상 |
| `T` | 선택한 Track ID의 점군(하위 영역 포함) |
| `U` | 미분류 점군 |
| `0` | 영역 융합 탈락 후보 |
| `G` | RegionGeometry 삭제점 |
| `O` | 다른 PLY, OBJ, GLB 열기 |
| `I`, `R` | 통계 저장 / 다시 읽기 |
| `A`, `W` | 좌표축 / 와이어프레임 전환 |
| `Y`, `H` | 화면·카메라 저장 / 도움말 |
| `Q`, `ESC` | 종료 |

좌클릭 드래그: 회전, 휠: 확대·축소, Ctrl+좌클릭 드래그: 이동.

## 8. 검증 절차 및 현재 한계

1. `review.html`로 SAM2 마스크와 Track ID의 일관성을 확인한다.
2. `5`, `9`, `T`, `U`로 부유점의 영역을 특정한다.
3. `7`, `0`, `G`로 어느 검증 과정에서 점이 제거됐는지 확인한다.
4. `sam2_fusion_summary.json`과 `region_geometry_summary.json`의 삭제 수, 평면 지지율, 영역 관계를 비교한다. `result.json`의 최종 점 수 및 상태를 함께 확인한다.
5. 정상적인 표면 및 얇은 구조물이 유지되는지 확인한 뒤 Mesh를 생성한다.

이전 실제 점군(3,475,181점)에 대한 RegionGeometry 오프라인 시험(`RegionGeometry_analysis.json`)에서는 1,774점이 추가로 제거되었으며, 3,473,407점이 보존되었다. 이는 카메라 자세와 전체 등록 마스크 없이 진행한 `offline_temporal_diagnostic` 결과이지 최신 GPU 파이프라인 전체 실행의 실측 결과는 아니다.

현재 남은 문제는 저텍스처 영역의 깊이 누락, 동일 영역의 반복적인 깊이 오류, 비평면·미분류 부유점, 정상 소형 구조의 오삭제 가능성이다. SAM2 영역이 동일하다고 동일한 물리적 표면을 보장하지 않는다. RegionGeometry는 점 삭제 단계로서 구멍 복원 또는 깊이 보정 자체를 제공하지 않는다. 전체 GPU 실행, 실제 형상 정확도, 실시간 성능 및 모델별 상용 배포 라이선스는 별도 검증이 필요하다.

