"""PhotoCritic Launcher - 一键启动服务器"""
import os
import sys
import subprocess
import time
import webbrowser
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).parent
PORT = 8080


def find_pids_by_port(port):
    """通过 netstat 查找占用指定端口的 PID"""
    pids = set()
    try:
        cmd = f'netstat -ano | findstr ":{port} " | findstr "LISTENING"'
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        for line in result.stdout.strip().splitlines():
            parts = line.strip().split()
            if parts:
                try:
                    pids.add(int(parts[-1]))
                except (ValueError, IndexError):
                    pass
    except Exception:
        pass
    return pids


def kill_pids(pids):
    """强制杀死指定 PID 列表"""
    for pid in pids:
        try:
            subprocess.run(f"taskkill /PID {pid} /F >nul 2>&1", shell=True)
            subprocess.run(f'wmic process where "ProcessId={pid}" delete >nul 2>&1', shell=True)
        except Exception:
            pass


def find_available_port(start_port=8080, max_attempts=10):
    """从 start_port 开始，找到第一个可用端口"""
    for port in range(start_port, start_port + max_attempts):
        if not find_pids_by_port(port):
            # 尝试绑定端口确认可用
            try:
                import socket
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.bind(("0.0.0.0", port))
                s.close()
                return port
            except OSError:
                continue
    return start_port  # 都不可用就返回起始端口


def main():
    os.chdir(str(BASE_DIR))

    # [1/4] 清理旧服务器进程
    print("[1/4] 清理旧服务器进程...")
    for port in range(8080, 8090):
        pids = find_pids_by_port(port)
        if pids:
            kill_pids(pids)
    time.sleep(2)

    # [2/4] 清理 Python 缓存
    print("[2/4] 清理 Python 缓存...")
    pycache = BASE_DIR / "__pycache__"
    if pycache.exists():
        shutil.rmtree(pycache, ignore_errors=True)

    # [3/4] 检测端口
    print("[3/4] 检测端口...")
    port = find_available_port(8080)
    print(f"      使用端口 {port}")

    # [4/4] 启动服务器
    print("[4/4] 启动 PhotoCritic 服务器...")
    url = f"http://localhost:{port}"
    print(f"\n  {'=' * 48}")
    print(f"   浏览器将自动打开 {url}")
    print(f"   关闭此窗口即可停止服务")
    print(f"  {'=' * 48}\n")

    # 设置环境变量并启动
    env = os.environ.copy()
    env["PHOTOC_PORT"] = str(port)

    # 延迟打开浏览器
    webbrowser.open(url)

    # 启动服务器（前台运行）
    proc = subprocess.run(
        [sys.executable, "webui.py"],
        cwd=str(BASE_DIR),
        env=env,
    )

    # 服务器退出后暂停
    input("\n服务器已停止，按 Enter 键退出...")


if __name__ == "__main__":
    main()
