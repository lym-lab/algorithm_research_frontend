# -*- coding: utf-8 -*-
"""算法服务启动入口（F0 合成匿名化 + T8 语音匿名化）。

用法：
  python run_server.py [--host 127.0.0.1] [--port 8765]

默认监听 127.0.0.1:8765，与 public/methods 下两份方法配置的 adapter.endpoint 一致：
  F0 -> POST http://127.0.0.1:8765/process
  T8 -> POST http://127.0.0.1:8765/process_t8
端口被占用时自动顺延到下一个空闲端口。
"""
import argparse
import os
import socket
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# 临时文件统一放在本服务输出目录内
_TMP = os.path.join(HERE, "server_outputs", ".tmp")
os.makedirs(_TMP, exist_ok=True)
os.environ["TMP"] = os.environ["TEMP"] = os.environ["TMPDIR"] = _TMP
tempfile.tempdir = _TMP


def _port_free(host, port):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()

    from server_app import create_server  # noqa: E402

    srv = None
    port = a.port
    for p in range(a.port, a.port + 20):
        if _port_free(a.host, p):
            try:
                srv = create_server(a.host, p)
                port = p
                break
            except OSError:
                continue
    if srv is None:
        print("端口 %d–%d 都被占用，无法启动服务。" % (a.port, a.port + 19))
        sys.exit(1)

    url = "http://%s:%d/" % (a.host, port)
    print("=" * 68)
    print("  语音匿名化算法服务（F0 合成匿名化 / T8 语音匿名化）")
    print("-" * 68)
    print("  算法接口 : POST %sprocess（F0）   POST %sprocess_t8（T8）" % (url, url))
    print("  健康检查 : GET  %shealth" % url)
    print("  结果文件 : GET  %sfiles/<文件名>   （保存在 algorithms/server/server_outputs/）" % url)
    print("  前端页面 : 在本仓库根目录 npm install && npm run dev，另开一个服务")
    print("  退出方法 : Ctrl+C")
    print("=" * 68, flush=True)

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止服务。")
    finally:
        try:
            srv.server_close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
