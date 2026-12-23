#!/usr/bin/env bash
set -euo pipefail

project_dir=$(dirname -- "$(readlink -f -- "${BASH_SOURCE[0]}")")
cd -- "$project_dir"
backend_dir="$project_dir/algorithms/audioshield"
python_bin="$backend_dir/.venv/bin/python"
vite_entry="$project_dir/node_modules/vite/bin/vite.js"
session=algorithm-research-frontend
web_port=4173
api_port=18793

restart=false
case "${1:-}" in
  '') ;;
  --restart) restart=true ;;
  *) echo "用法：$0 [--restart]" >&2; exit 2 ;;
esac

for tool in tmux curl ss flock; do
  if ! command -v "$tool" >/dev/null; then
    echo "缺少 $tool，请安装后重试。" >&2
    exit 1
  fi
done

node_bin=$(command -v node || true)
if [[ -z "$node_bin" ]] && command -v mise >/dev/null; then
  node_bin=$(mise which node 2>/dev/null || true)
fi
if [[ ! -x "$node_bin" || ! -f "$vite_entry" || ! -x "$python_bin" ]]; then
  echo "项目依赖尚未安装完整，请先按 docs/audioshield/demo.md 配置环境。" >&2
  exit 1
fi

exec 9>"${XDG_RUNTIME_DIR:-/tmp}/audioshield-start-${UID}.lock"
if ! flock -n 9; then
  echo '已有启动操作正在进行，请稍候。'
  exit 1
fi

service_ready() {
  local url=$1 id_field=$2
  curl --noproxy '*' -fsS --max-time 2 "$url" 2>/dev/null |
    "$python_bin" -c 'import json, sys; sys.exit(json.load(sys.stdin).get(sys.argv[1]) != "audioshield")' "$id_field" 2>/dev/null
}

port_in_use() {
  [[ -n "$(ss -H -ltn "sport = :$1")" ]]
}

ensure_service() {
  local name=$1 label=$2 directory=$3 port=$4 url=$5 id_field=$6
  shift 6
  local target existing_dir
  # Query actual window IDs: display-message may fall back to the active window.
  target=$(tmux list-windows -t "=$session" -F '#{window_id}' -f "#{==:#{window_name},$name}" 2>/dev/null || true)
  if [[ -n "$target" ]]; then
    if [[ "$target" == *$'\n'* ]]; then
      echo "$label 存在多个同名 tmux 窗口，请检查会话 $session。" >&2
      return 1
    fi
    existing_dir=$(tmux display-message -p -t "$target" '#{pane_start_path}') || return 1
    if [[ ! "$existing_dir" -ef "$directory" ]]; then
      echo "$label 的同名 tmux 窗口属于其他目录，请检查会话 $session。" >&2
      return 1
    fi
  fi

  if [[ "$restart" == false ]] && service_ready "$url" "$id_field"; then
    if [[ -n "$target" ]]; then
      tmux set-option -w -t "$target" remain-on-exit on || return 1
    fi
    echo "${label}已在运行（端口 $port）。"
    return 0
  fi

  if [[ -n "$target" ]]; then
    tmux kill-window -t "$target" || return 1
    local release_deadline=$((SECONDS + 10))
    while port_in_use "$port" && ((SECONDS < release_deadline)); do
      sleep 0.2
    done
  fi

  if port_in_use "$port"; then
    echo "$label 启动失败，端口 $port 已被占用。" >&2
    ss -ltnp "sport = :$port" >&2
    return 1
  fi

  echo "正在启动$label……"
  if tmux has-session -t "=$session" 2>/dev/null; then
    target=$(tmux new-window -d -P -F '#{window_id}' -t "=$session" -n "$name" -c "$directory" "$@" 9>&-) || return 1
  else
    target=$(tmux new-session -d -P -F '#{window_id}' -s "$session" -n "$name" -c "$directory" "$@" 9>&-) || return 1
  fi
  tmux set-option -w -t "$target" remain-on-exit on || return 1

  local ready_deadline=$((SECONDS + 60))
  while ((SECONDS < ready_deadline)); do
    if service_ready "$url" "$id_field"; then
      echo "${label}启动成功（端口 $port）。"
      return 0
    fi
    if [[ "$(tmux display-message -p -t "$target" '#{pane_dead}' 2>/dev/null || true)" != 0 ]]; then
      break
    fi
    sleep 0.5
  done

  echo "$label 尚未通过启动检查，最近的服务日志如下。" >&2
  tmux capture-pane -p -S -30 -t "$target" >&2 || true
  return 1
}

failed=0
ensure_service api 后端 "$backend_dir" "$api_port" "http://127.0.0.1:$api_port/health" method_id \
  "$python_bin" -m uvicorn server:app --host 127.0.0.1 --port "$api_port" || failed=1
ensure_service web 前端 "$project_dir" "$web_port" "http://127.0.0.1:$web_port/methods/audioshield.json" id \
  "$node_bin" "$vite_entry" --host 127.0.0.1 --configLoader native --port "$web_port" --strictPort || failed=1

if ((failed)); then
  echo "启动未全部完成，可用 tmux attach -t $session 查看日志。" >&2
  exit 1
fi

echo
echo "演示页面：http://127.0.0.1:$web_port/#/methods/audioshield"
echo "服务已在后台运行。查看日志：tmux attach -t $session"
