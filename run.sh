#!/usr/bin/env bash
set -euo pipefail

# ─── 색상 정의 ─────────────────────────────────────────────
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
BOLD='\033[1m'
RESET='\033[0m'

# ─── 유틸 함수 ─────────────────────────────────────────────
header() {
  echo ""
  echo -e "${CYAN}${BOLD}==============================${RESET}"
  echo -e "${CYAN}${BOLD}  ⚽  Futsal RL Arena          ${RESET}"
  echo -e "${CYAN}${BOLD}==============================${RESET}"
  echo ""
}

info()   { echo -e "${GREEN}▶ $*${RESET}"; }
warn()   { echo -e "${YELLOW}⚠ $*${RESET}"; }
err()    { echo -e "${RED}✗ $*${RESET}"; }
prompt() { echo -e "${BOLD}$*${RESET}"; }

press_enter() {
  echo ""
  read -rp "$(echo -e "${YELLOW}엔터를 눌러 메뉴로 돌아가세요...${RESET}")"
}

setup_conda_env() {
  # conda 초기화 (비대화형 셸에서도 conda 명령 사용 가능하도록)
  local conda_base
  conda_base="$(conda info --base 2>/dev/null)" || {
    err "conda가 설치되어 있지 않습니다."
    err "https://docs.conda.io/en/latest/miniconda.html 에서 설치 후 다시 실행하세요."
    exit 1
  }
  # shellcheck source=/dev/null
  source "${conda_base}/etc/profile.d/conda.sh"

  # futsal 환경이 없으면 생성
  if ! conda env list | grep -qE "^futsal[[:space:]]"; then
    echo ""
    info "futsal conda 환경이 없습니다. 새로 생성합니다..."
    conda create -y -n futsal python=3.12
    info "환경 생성 완료. 패키지 설치 중..."
    conda run -n futsal pip install -e ".[train,web]"
    info "설치 완료!"
    echo ""
  fi

  # 활성화되지 않은 경우 activate
  if [[ "${CONDA_DEFAULT_ENV:-}" != "futsal" ]]; then
    info "futsal 환경을 활성화합니다..."
    conda activate futsal
  fi
}

# ─── 실험 이름 선택 ────────────────────────────────────────
select_experiment() {
  local prompt_msg="${1:-실험 이름을 입력하세요}"
  local configs=()

  for f in configs/*.yaml; do
    [[ -f "$f" ]] && configs+=("$(basename "$f" .yaml)")
  done

  echo ""
  if [[ ${#configs[@]} -gt 0 ]]; then
    prompt "기존 설정 파일:"
    for i in "${!configs[@]}"; do
      echo "  $((i+1)). ${configs[$i]}"
    done
    echo ""
  fi

  read -rp "$(echo -e "${BOLD}${prompt_msg} (기본: my_agent): ${RESET}")" EXP_NAME
  EXP_NAME="${EXP_NAME:-my_agent}"
}

# ─── 1. 데모 관전 ──────────────────────────────────────────
menu_watch_demo() {
  info "데모 서버 시작 중..."
  echo "  브라우저에서 http://localhost:8000 접속 후 Start Match 클릭"
  echo "  (종료: Ctrl+C)"
  echo ""
  python scripts/watch.py
}

# ─── 2. 내 에이전트 관전 ──────────────────────────────────
menu_watch_mine() {
  select_experiment "관전할 실험 이름"
  info "에이전트 '${EXP_NAME}' 서버 시작 중..."
  echo "  브라우저에서 http://localhost:8000 접속"
  echo "  (종료: Ctrl+C)"
  echo ""
  python -m futsal_env.training.cli watch "$EXP_NAME"
}

# ─── 3. 새 실험 초기화 ────────────────────────────────────
menu_init() {
  select_experiment "새 실험 이름"

  if [[ -f "configs/${EXP_NAME}.yaml" ]]; then
    warn "configs/${EXP_NAME}.yaml 이미 존재합니다."
    read -rp "$(echo -e "${BOLD}덮어쓰시겠습니까? (y/N): ${RESET}")" confirm
    [[ "${confirm,,}" != "y" ]] && { info "취소됨."; press_enter; return; }
  fi

  info "실험 '${EXP_NAME}' 초기화 중..."
  python -m futsal_env.training.cli init "$EXP_NAME"
  echo ""
  info "생성됨: configs/${EXP_NAME}.yaml"
  info "파일을 열어 하이퍼파라미터를 수정한 뒤 훈련을 시작하세요."
  press_enter
}

# ─── 4. 훈련 ──────────────────────────────────────────────
menu_train() {
  select_experiment "훈련할 실험 이름"

  if [[ ! -f "configs/${EXP_NAME}.yaml" ]]; then
    err "configs/${EXP_NAME}.yaml 이 없습니다. 먼저 초기화하세요."
    press_enter; return
  fi

  info "훈련 시작: ${EXP_NAME}"
  echo "  출력 디렉토리: runs/${EXP_NAME}/"
  echo "  (종료: Ctrl+C — 체크포인트는 자동 저장됩니다)"
  echo ""
  python -m futsal_env.training.cli train "$EXP_NAME"
  press_enter
}

# ─── 5. 성능 평가 ─────────────────────────────────────────
menu_evaluate() {
  select_experiment "평가할 실험 이름"

  if [[ ! -f "runs/${EXP_NAME}/model.zip" ]]; then
    err "runs/${EXP_NAME}/model.zip 이 없습니다. 먼저 훈련하세요."
    press_enter; return
  fi

  echo ""
  prompt "상대 선택:"
  echo "  1. random (기본)"
  echo "  2. rule_based"
  echo "  3. demo_agent"
  read -rp "$(echo -e "${BOLD}선택 (1-3, 기본 1): ${RESET}")" opp_choice

  case "${opp_choice:-1}" in
    2) OPPONENT="rule_based" ;;
    3) OPPONENT="demo_models/demo_agent.zip" ;;
    *) OPPONENT="random" ;;
  esac

  read -rp "$(echo -e "${BOLD}에피소드 수 (기본: 10): ${RESET}")" EPISODES
  EPISODES="${EPISODES:-10}"

  info "성능 평가 시작: ${EXP_NAME} vs ${OPPONENT} (${EPISODES}회)"
  echo ""
  python -m futsal_env.training.cli eval "$EXP_NAME" --opponent "$OPPONENT" --episodes "$EPISODES"
  press_enter
}

# ─── 6. 제출 패키징 ───────────────────────────────────────
menu_submit() {
  select_experiment "제출할 실험 이름"

  if [[ ! -f "runs/${EXP_NAME}/model.zip" ]]; then
    err "runs/${EXP_NAME}/model.zip 이 없습니다. 먼저 훈련하세요."
    press_enter; return
  fi

  read -rp "$(echo -e "${BOLD}이름 (예: 홍길동): ${RESET}")" AUTHOR
  if [[ -z "$AUTHOR" ]]; then
    err "이름을 입력해야 합니다."
    press_enter; return
  fi

  info "제출 패키징: ${EXP_NAME} (by ${AUTHOR})"
  python -m futsal_env.training.cli submit "$EXP_NAME" --author "$AUTHOR"
  press_enter
}

# ─── 7. 실험 목록 ─────────────────────────────────────────
menu_list() {
  info "실험 목록:"
  echo ""
  python -m futsal_env.training.cli list
  press_enter
}

# ─── 8. 토너먼트 ──────────────────────────────────────────
menu_tournament() {
  if [[ ! -d "submissions" ]] || [[ -z "$(ls submissions/*.zip 2>/dev/null)" ]]; then
    err "submissions/ 에 .zip 파일이 없습니다. 먼저 제출하세요."
    press_enter; return
  fi

  info "토너먼트 시작 (submissions/ 내 모든 모델)"
  echo ""
  python scripts/tournament.py --models-dir ./submissions/ --format round_robin
  press_enter
}

# ─── 메인 메뉴 ────────────────────────────────────────────
main_menu() {
  while true; do
    clear
    header
    echo -e "  ${BOLD}1.${RESET} 데모 관전          (사전 훈련 AI 구경)"
    echo -e "  ${BOLD}2.${RESET} 내 에이전트 관전   (훈련된 내 모델 관전)"
    echo ""
    echo -e "  ${BOLD}3.${RESET} 새 실험 초기화     (YAML 설정 파일 생성)"
    echo -e "  ${BOLD}4.${RESET} 훈련 시작"
    echo -e "  ${BOLD}5.${RESET} 성능 평가"
    echo -e "  ${BOLD}6.${RESET} 제출 패키징"
    echo ""
    echo -e "  ${BOLD}7.${RESET} 실험 목록 보기"
    echo -e "  ${BOLD}8.${RESET} 토너먼트"
    echo ""
    echo -e "  ${BOLD}0.${RESET} 종료"
    echo ""
    read -rp "$(echo -e "${BOLD}메뉴 선택: ${RESET}")" choice

    case "$choice" in
      1) menu_watch_demo ;;
      2) menu_watch_mine ;;
      3) menu_init ;;
      4) menu_train ;;
      5) menu_evaluate ;;
      6) menu_submit ;;
      7) menu_list ;;
      8) menu_tournament ;;
      0) echo ""; info "종료합니다."; echo ""; exit 0 ;;
      *) warn "잘못된 선택입니다." ; sleep 1 ;;
    esac
  done
}

# ─── 진입점 ───────────────────────────────────────────────
cd "$(dirname "$0")"
setup_conda_env
main_menu
