# MYIR MIC-B5760

Ubuntu 22.04 ARM64와 기본 Python 3.10 기준입니다. 보드의 일반 사용자 계정에서 설치합니다.

```bash
git clone https://github.com/billy7799/mic-b5760.git
cd mic-b5760
./install.sh --help
./install.sh mic_b5760_four_sensor
./mic_b5760_four_sensor/run.sh --demo
```

## 프로젝트별 실행

먼저 표의 프로젝트명으로 `./install.sh 프로젝트명`을 실행합니다.

| 프로젝트 | 저장소 루트에서 실행 | 필요한 장치·자료 |
| --- | --- | --- |
| `dxm1_stt` | `./dxm1_stt/run.sh --mic 5` | ALSA 마이크 또는 `--wav /path/to/file.wav` (16 kHz 모노 PCM16). 기본 CPU, `--backend dxm1`은 아래 하이브리드 서버 사용 |
| `elevator_demo` | `./elevator_demo/run.sh` | 데스크톱, UVC 카메라, ALSA 마이크. 기본 CPU 음성 인식. 포즈 인식은 DEEPX 런타임과 `yolov8-m-pose_640x640.dxnn` 필요 |
| `llm` | `./llm/run.sh web` 또는 `./llm/run.sh chat` | Qwen 0.5B와 llama.cpp. 웹은 기본 `http://127.0.0.1:8080`, 모델 서버는 `127.0.0.1:18080` |
| `mic_b5760_llm` | `./mic_b5760_llm/run.sh` 또는 `./mic_b5760_llm/run.sh --server` | Qwen 1.5B와 llama.cpp. API는 기본 `127.0.0.1:8081` |
| `mic_b5760_four_sensor` | `./mic_b5760_four_sensor/run.sh` | 시리얼 센서 또는 `--demo` |
| `mic_b5760_sensor_web` | `./mic_b5760_sensor_web/run.sh` | 4센서 앱이 기록한 로그. 기본 `http://127.0.0.1:8765` |
| `mic_b5760_sensevoice_rknn` | `./mic_b5760_sensevoice_rknn/run.sh --gui` 또는 `./mic_b5760_sensevoice_rknn/run.sh --seconds 5` | RK3576 드라이버와 `librknnrt.so`, 마이크 또는 WAV |
| `sensevoice_dxm1_probe_20261209` | `./sensevoice_dxm1_probe_20261209/run.sh --server` 또는 WAV 경로 지정 | DEEPX DX-M1 및 기존 하이브리드 변환 산출물. 서버는 `127.0.0.1:18081` |
| `myir_thermoeye_dxm1` | `./myir_thermoeye_dxm1/run.sh` | TMC256B, ARM64 TmSDK, DEEPX 런타임, YOLOv5s·DeepLabV3+ DXNN. `--demo`로 합성 영상 표시 |
| `winsen` | `./winsen/run_zphs01b.sh --console` | ZPHS01B. `--port /dev/ttyACM0`으로 포트 지정 |
| `sensor_update/mic_b5760_four_sensor` | `./sensor_update/mic_b5760_four_sensor/run.sh` | 4센서 앱의 별도 구현 |
| `thermoeye_update/myir_thermoeye_dxm1` | `./thermoeye_update/myir_thermoeye_dxm1/run.sh` | 열화상 앱의 별도 구현 |

## 보드 설정과 모델

- 설치 시 `config.example.json`에서 로컬 `config.json`을 처음 한 번 만듭니다. `arecord -l`, `v4l2-ctl --list-devices`, `ls /dev/serial/by-id/`로 장치를 확인하고 로컬 설정을 수정하세요. USB 시리얼 권한이 필요하면 `sudo usermod -aG dialout "$USER"` 실행 후 다시 로그인합니다.
- 설치 스크립트는 기본적으로 `~/nfs`의 기존 모델과 런타임을 재사용합니다. 다른 경로는 `MIC_ASSETS_DIR`로 지정합니다. 공개 SenseVoice CPU/RKNN 모델과 Qwen GGUF는 기존 파일이 없으면 다운로드합니다. 필요하면 `LLAMA_BIN_DIR` 및 `LLAMA_MODEL`로 직접 지정할 수 있습니다.
- RKNN은 보드의 커널 드라이버와 `librknnrt.so`가 필요합니다. DEEPX 및 TmSDK 바이너리는 공급사 설치본을 사용합니다. 하이브리드 STT는 기존 `sensevoice_dxm1_probe_20261209`의 ONNX 2개, DXNN, `wespeaker_coefficients.npz`, `source/vocab.txt`를 재사용합니다. `DX_PYTHON`으로 DEEPX 가상환경 Python을 지정할 수 있습니다.
- 열화상의 `sdk_root`, `dx_root`, `model`, `seg_model`은 설치 후 로컬 `config.json`에서 조정합니다. `./myir_thermoeye_dxm1/run.sh --diagnose --list-cameras`로 확인합니다.
- 엘리베이터에서 `ELEVATOR_CAMERA_DEVICE`, `ELEVATOR_DX_SUITE`, `ELEVATOR_DX_MODEL`을 지정할 수 있습니다. DX-M1 하이브리드 STT는 서버를 실행한 뒤 `ELEVATOR_STT_BACKEND=dxm1 ./elevator_demo/run.sh`로 연결합니다. 한국어 사건 요약은 `./llm/run.sh web`을 먼저 실행합니다.
- 센서 웹의 로그인 사용자명은 `sensor`입니다. 암호는 보드 로컬의 `${XDG_STATE_HOME:-$HOME/.local/state}/mic-b5760/sensor-web.password`에 생성됩니다. 4센서 앱과 웹을 각각 실행합니다. 다른 센서 폴더는 `MIC_SENSOR_DIR`의 절대 경로로 지정합니다.
- Duck DNS를 쓰는 경우 `python3 mic_b5760_sensor_web/duckdns_update.py /path/to/private.json`을 사용합니다. 로컬 JSON에 `domain`, `token`, 선택 항목 `ipv4`를 지정하고 파일 권한은 `600`으로 설정합니다.
