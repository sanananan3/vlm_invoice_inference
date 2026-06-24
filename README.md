# VLM 기반 송장 인식 추론 파이프라인 (Jetson Orin NX)

Arducam IMX586 → Poly-focus → YOLO OBB 크롭 → InternVL3-2B TRT-LLM 실시간 추론 파이프라인입니다.  
학습/머지된 체크포인트를 W&B에서 내려받아 Jetson 위에서 TRT/TRT-LLM 엔진을 빌드하고, ROS2로 자동 포커스를 조절하면서 송장 필드를 실시간 추출합니다.

## 📌 프로젝트 구성

```
vlm_invoice_inference/
 ┣ invoice_inference.py            # 메인 추론 루프 (카메라 → YOLO → InternVL)
 ┣ intern_profile.py               # InternVL 공통 유틸 (이미지 전처리, 파서 등)
 ┣ intern_profile_static.py        # 정적 448px 타일링 유틸
 ┣ docker-compose.yml              # 도커 컨테이너 정의
 ┣ arducam/
 ┃  └ watt_focus_ioctl.py          # V4L2 포커스 ioctl 헬퍼
 ┣ trtllm/
 ┃  ┣ fetch_and_build.sh           # W&B 다운로드 + ViT/LLM TRT 엔진 빌드 (메인 빌드 스크립트)
 ┃  ┣ export_llm.py                # InternVL merged → standalone Qwen2.5 LLM 추출
 ┃  ┣ export_internvl_visual_encoder_onnx.py  # ViT+MLP1 → ONNX 내보내기
 ┃  ┣ calibrate_smoothquant.py     # 비주얼 캘리브레이션 (SmoothQuant W8A8)
 ┃  ┣ build_visual_engine.py       # ONNX → TRT FP16 엔진 빌드
 ┃  ┗ internvl_static_trtllm_profile.py  # TRT-LLM 추론 코어 (메인 추론 코드)
 ┗ scripts/
    ┣ check_internvl_jetson_env.py  # 환경 점검 스크립트
    └ ...
```

## 🚀 Start inference 

### 0. 호스트 — ROS2 Humble 설치

Jetson Orin NX 호스트에 ROS2 Humble을 설치합니다.

```bash
# ROS2 Humble 공식 설치 (Ubuntu 22.04 / Jetson)

# 1. locale
sudo apt update && sudo apt install -y locales
sudo locale-gen en_US en_US.UTF-8
sudo update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8

# 2. 저장소 추가
sudo apt install -y software-properties-common curl
sudo add-apt-repository universe
curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key | sudo gpg --dearmor -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" | sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null

# 3. ROS2 Humble 설치 
sudo apt update
sudo apt install -y ros-humble-desktop python3-colcon-common-extensions python3-rosdep

echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc
source ~/.bashrc
```

Orbbec 카메라 드라이버 및 `box_height_estimater` 패키지를 `~/ros2_ws`에 빌드해 둡니다.

```bash
# 1. ROS2 워크스페이스 생성
mkdir -p ~/ros2_ws/src
cd ~/ros2_ws/src

# 2. orbbec_camera ROS2 패키지 클론
git clone https://github.com/orbbec/OrbbecSDK_ROS2.git

# 3. 의존성 설치
cd ~/ros2_ws
source /opt/ros/humble/setup.bash
sudo apt install -y libgflags-dev nlohmann-json3-dev \
  ros-humble-image-transport ros-humble-image-publisher \
  ros-humble-camera-info-manager ros-humble-diagnostic-updater \
  ros-humble-diagnostic-msgs ros-humble-statistics-msgs \
  ros-humble-backward-ros libdw-dev
rosdep install --from-paths src --ignore-src -r -y

# 4. 빌드 
pip install catkin_pkg lark
pip install empy==3.3.4
cd ~/ros2_ws
colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release

# 5. 환경 설정 
echo "source ~/ros2_ws/install/setup.bash" >> ~/.bashrc
source ~/.bashrc

```
---

### 1. Docker 이미지 빌드

`dustynv/tensorrt_llm:r36.4.0` 베이스 위에 필요한 패키지를 추가해 `vlm_dev_camera:latest` 이미지를 빌드합니다.

```bash
cd /home/watt/vlm_invoice_inference
docker compose build
```
---

### 2. Docker 컨테이너 생성

`docker-compose.yml`이 레포 루트에 있으므로 아래 명령 한 줄로 컨테이너를 띄웁니다.

```bash
cd /home/watt/vlm_invoice_inference
docker compose up -d
```

또는 직접 접속:

```bash
docker compose run --rm vlm_inference /bin/bash
```

> **수동 실행이 필요한 경우** (docker compose 없이):
> ```bash
> docker run -it \
>   --name vlm_inference \
>   --runtime nvidia \
>   --ipc=host \
>   --gpus all \
>   --privileged \
>   --network host \
>   -e DISPLAY=$DISPLAY \
>   -v /tmp/.X11-unix:/tmp/.X11-unix \
>   -v /home/watt/.Xauthority:/root/.Xauthority:ro \
>   -e XAUTHORITY=/root/.Xauthority \
>   -v /home/watt/vlm_invoice_inference:/workspace \
>   -v /opt/ros:/opt/ros \
>   -v /dev:/dev \
>   vlm_dev_camera:latest \
>   /bin/bash
> ```

---

### 3. W&B 체크포인트 다운로드 + TRT 엔진 빌드

컨테이너 내부에서 `trtllm/fetch_and_build.sh`를 실행합니다.  
ViT+MLP1 → TRT FP16, LLM → W8A8 SmoothQuant TRT-LLM 순서로 자동 빌드됩니다.
- **Prompt는 학습과 동일해야 합니다.** 학습 레포의 `--prompt` 값과 추론 시 `--task` / `--output-mode`가 일치하는지 확인하세요.
- **Prompt는 학습 모델별로 고정해야 합니다.** 학습 시 사용한 prompt를, 추론 시 입력 이미지가 바뀌더라도 동일하게 유지하여 사용해야 합니다.
```bash
# 컨테이너 내부에서
cd /workspace

# 비주얼 캘리브레이션 (실제 인보이스 이미지로 캘리브레이션)
ARTIFACT=<entity>/<project>/<name>:<alias> \
TRTLLM_QWEN=/opt/TensorRT-LLM/examples/qwen \
CALIB_LABELS=/workspace/dataset/invoice/train/labels.json \
CALIB_IMAGE_ROOT=/workspace/dataset/invoice/train/images \
CALIB_PROMPT="이 택배 송장에서 수취인 호수만 출력하세요." \
bash trtllm/fetch_and_build.sh
```

빌드가 완료되면 아래 경로에 엔진이 생성됩니다.

| 결과물 | 경로 |
|---|---|
| ViT TRT FP16 엔진 | `/workspace/trtllm_out/internvl3_2b_lora_finetuned/visual_fp16/visual_encoder_fp16.plan` |
| LLM TRT-LLM 엔진 | `/workspace/trtllm_out/internvl3_2b_lora_finetuned/trt_engine_w8a8_sq/` |
| Merged 체크포인트 | `/workspace/trtllm_out/internvl3_2b_lora_finetuned/merged_checkpoint/` |

> `OUT_ROOT` 환경 변수로 출력 경로를 변경할 수 있습니다.  
> `invoice_inference.py`의 기본 경로(`--engine-dir`, `--visual-engine`)와 맞춰야 합니다.

---

### 4. YOLO OBB 엔진 빌드

학습 레포에서 얻은 `.pt` 파일을 `/workspace/arducam/yolo/`에 배치한 뒤,  
컨테이너 내부에서 TensorRT 엔진으로 변환합니다.

```bash
# 컨테이너 내부에서
mkdir -p /workspace/arducam/yolo

# yolo26n-obb .pt 파일을 위 경로에 복사한 후
yolo export \
  model=/workspace/arducam/yolo/yolo26n_invoice_detect.pt \
  format=engine \
  device=0 \
  imgsz=640
```

변환 후 `.engine` 파일이 같은 디렉터리에 생성됩니다.

---

### 5. 실시간 추론

#### 호스트 — 터미널 3개 준비

**터미널 0** — X11 포워딩 허용 (미리보기 창 표시용)

```bash
xhost +
```

**터미널 1** — Orbbec depth 카메라 실행

```bash
source ~/ros2_ws/install/setup.bash
ros2 launch orbbec_camera gemini_330_series.launch.py
```

**터미널 2** — 박스 높이 추정 노드 실행 (for autofocus)

```bash
source ~/ros2_ws/install/setup.bash
ros2 run box_height_estimater box_height_node
```

#### 컨테이너 내부 — 추론 실행

```bash
# 컨테이너 진입
docker exec -it vlm_inference /bin/bash

# ROS2 소스
source /opt/ros/humble/setup.bash

# 추론 실행
python3 /workspace/invoice_inference.py \
  --cam-distance 1.2 \
  --device /dev/video0
```

| 키 | 동작 |
|---|---|
| `space` / `s` | 현재 프레임 캡처 → YOLO 크롭 → InternVL 추론 |
| `v` | 라플라시안 선명도 측정 |
| `+` / `-` | 포커스 ±8 수동 조절 |
| `q` | 종료 |

#### 주요 옵션

```bash
python3 /workspace/invoice_inference.py \
  --cam-distance 1.2 \                   # 카메라 높이 (미터, 필수)
  --device /dev/video0 \                 # 카메라 장치
  --model-id /workspace/models/internvl3-2b-invoice-merged \
  --engine-dir /workspace/trtllm_out/internvl3_2b_lora_finetuned/trt_engine_w8a8_sq \
  --visual-engine /workspace/trtllm_out/internvl3_2b_lora_finetuned/visual_fp16/visual_encoder_fp16.plan \
  --yolo-engine /workspace/arducam/yolo/yolo26n_invoice_detect.engine \
  --task invoice_unit \
  --output-mode compact \
  --max-new-tokens 48 \
  --outdir /workspace/captures
```

## ⚠️ 주의사항

- **Tiling은 학습과 반드시 일치해야 합니다.** `--max-num` / `--input-size` 값은 학습 시 `train_meta.json`에 기록된 값과 동일하게 설정해야 합니다.
- **Prompt는 학습과 동일해야 합니다.** 학습 레포의 `--prompt` 값과 추론 시 `--task` / `--output-mode`가 일치하는지 확인하세요.
- **Prompt는 학습 모델별로 고정해야 합니다.** 학습 시 사용한 prompt를, 추론 시 입력 이미지가 바뀌더라도 동일하게 유지하여 사용해야 합니다.
- **엔진 경로 일치.** `fetch_and_build.sh`의 `OUT_ROOT`와 `invoice_inference.py`의 `--engine-dir`, `--visual-engine` 기본값을 확인하세요. 기본값은 `trtllm_out_calib_64/`로 설정되어 있으므로 빌드 시 `OUT_ROOT`를 동일하게 맞추거나 추론 시 경로를 명시적으로 지정하세요.
