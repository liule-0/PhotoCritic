"""
PhotoCritic Web UI - 通过浏览器操作检测
用法: python webui.py
然后浏览器打开 http://localhost:8080
"""

import json
import os
import re
import subprocess
import sys
import urllib.parse
from datetime import datetime
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

PORT = 8080
BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploads"

HISTORY_FILE = BASE_DIR / "detection_history.json"

CASE_CACHE = BASE_DIR / "case_library.json"

# 全局: 缓存案例库和历史
case_library = []
prediction_history = []


def startup():
    """服务启动时加载缓存数据"""
    global case_library, prediction_history

    # 加载案例库
    if CASE_CACHE.exists():
        try:
            case_library = json.loads(CASE_CACHE.read_text(encoding="utf-8"))
            total = case_library.get("_meta", {}).get("total_analyzed", 0)
            print(f"[Startup] 案例库已加载 ({total} 张分析)")
        except Exception:
            print("[Startup] 案例库加载失败，将在首次请求时生成")
    else:
        print("[Startup] 案例库未生成，首次请求时将自动构建")

    # 加载历史
    if HISTORY_FILE.exists():
        try:
            prediction_history = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
            print(f"[Startup] 检测历史已加载 ({len(prediction_history)} 条)")
        except Exception:
            prediction_history = []


def save_history():
    """保存检测历史到文件（自动处理 numpy 类型）"""
    import numpy as np
    class _NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return super().default(obj)
    HISTORY_FILE.write_text(
        json.dumps(prediction_history[-500:], ensure_ascii=False, indent=2, cls=_NumpyEncoder),
        encoding="utf-8"
    )


class PhotoCriticHandler(SimpleHTTPRequestHandler):

    def do_GET(self):
        if self.path.startswith("/api/image?"):
            self._serve_image()
        elif self.path == "/api/cases":
            self._serve_cases()
        elif self.path == "/api/history":
            self._serve_history()
        elif self.path == "/":
            self.path = "/index.html"
            super().do_GET()
        else:
            super().do_GET()

    def _serve_image(self):
        try:
            parsed = urllib.parse.urlparse(self.path)
            params = urllib.parse.parse_qs(parsed.query)
            img_path = params.get("path", [""])[0]
            if not img_path:
                self._send_json({"ok": False, "error": "缺少 path 参数"})
                return
            img_file = Path(img_path)
            if not img_file.is_file():
                self._send_json({"ok": False, "error": f"文件不存在: {img_path}"})
                return
            ext = img_file.suffix.lower()
            mime_map = {".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                        ".png": "image/png", ".bmp": "image/bmp", ".webp": "image/webp"}
            self.send_response(200)
            self.send_header("Content-Type", mime_map.get(ext, "image/jpeg"))
            self.send_header("Content-Length", img_file.stat().st_size)
            self.send_header("Cache-Control", "max-age=3600")
            self.end_headers()
            with open(img_file, "rb") as f:
                self.wfile.write(f.read())
        except Exception as e:
            self._send_json({"ok": False, "error": f"图片读取失败: {e}"})

    def _serve_cases(self):
        global case_library
        if not case_library:
            try:
                from analysis import build_case_library
                case_library = build_case_library(
                    ava_dir=str(BASE_DIR / "AVA Datasets/AVA"),
                    cache_path=str(CASE_CACHE),
                )
            except Exception as e:
                self._send_json({"ok": False, "error": f"案例库生成失败: {e}"})
                return
        self._send_json({"ok": True, "data": case_library})

    def _serve_history(self):
        self._send_json({"ok": True, "data": prediction_history[-200:]})

    def do_POST(self):
        try:
            if self.path == "/api/predict":
                self._handle_predict()
            elif self.path == "/api/history/clear":
                self._handle_clear_history()
            elif self.path == "/api/upload":
                self._handle_upload()
            else:
                self._send_json({"ok": False, "error": "404 路径不存在"})
        except Exception as e:
            import traceback
            self._send_json({"ok": False, "error": f"服务端内部错误: {e}", "_tb": traceback.format_exc()})

    def _handle_predict(self):
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length).decode("utf-8")
        params = urllib.parse.parse_qs(body)

        mode = params.get("mode", [""])[0]
        checkpoint = params.get("checkpoint", ["checkpoints/best_model.pth"])[0]
        backbone = params.get("backbone", ["resnet50"])[0]

        if mode == "single":
            image = params.get("image", [""])[0]
            if not image:
                self._send_json({"ok": False, "error": "请填写图片路径"})
                return
            cmd = [
                sys.executable, "main.py", "predict",
                "--checkpoint", checkpoint, "--image", image, "--backbone", backbone,
            ]
        elif mode == "batch":
            image_dir = params.get("image_dir", [""])[0]
            if not image_dir:
                self._send_json({"ok": False, "error": "请填写图片目录路径"})
                return
            output = params.get("output", ["batch_result.txt"])[0]
            cmd = [
                sys.executable, "main.py", "predict-batch",
                "--checkpoint", checkpoint, "--image-dir", image_dir,
                "--output", output, "--backbone", backbone,
            ]
        else:
            self._send_json({"ok": False, "error": f"未知模式: {mode}"})
            return

        try:
            result = subprocess.run(
                cmd, cwd=str(BASE_DIR), capture_output=True, text=True, timeout=600,
            )
            output_text = result.stdout or ""
            if result.stderr:
                output_text += "\n--- stderr ---\n" + result.stderr

            # 从输出中提取评分
            score = None
            try:
                for line in output_text.split("\n"):
                    m = re.search(r"美学评分:\s*([\d.]+)", line)
                    if m:
                        score = float(m.group(1))
                        break
            except Exception:
                pass

            resp = {
                "ok": result.returncode == 0,
                "mode": mode,
            }

            if mode == "single":
                resp["image_path"] = image
                resp["score"] = score
                # 多维分析
                try:
                    from analysis import analyze_image, format_scores
                    raw_scores = analyze_image(image)
                    analysis_scores = {k: float(v) for k, v in raw_scores.items()}
                    resp["analysis"] = format_scores(analysis_scores)

                    # 同时获取案例对比：低分维度关联案例库优秀示例
                    resp["case_comparisons"] = _get_case_comparisons(analysis_scores)
                except Exception as ae:
                    resp["analysis_error"] = str(ae)

                # 保存历史
                if result.returncode == 0:
                    _save_history(image, score, resp.get("analysis"))

            if mode == "batch":
                resp["output"] = output_text

            if mode == "batch" and result.returncode == 0:
                # 生成HTML报告
                try:
                    from analysis import generate_html_report
                    from pathlib import Path as PPath
                    # 解析batch结果
                    lines = (result.stdout or "").strip().split("\n")
                    report_results = []
                    for line in lines:
                        parts = line.strip().split()
                        # 从batch输出格式提取： 路径+分数
                        if parts and len(parts) >= 2:
                            try:
                                s = float(parts[-1])
                                p = " ".join(parts[:-1])
                                if s > 0 and s <= 10:
                                    report_results.append((p, s))
                            except ValueError:
                                pass
                    if report_results:
                        report_name = f"batch_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
                        report_path = generate_html_report(report_results, str(BASE_DIR / report_name))
                        resp["report"] = report_name
                except Exception as report_err:
                    resp["report_error"] = str(report_err)

            self._send_json(resp)

        except subprocess.TimeoutExpired:
            self._send_json({"ok": False, "error": "命令执行超时（>10分钟）"})
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            self._send_json({"ok": False, "error": f"子进程错误: {e}", "_tb": tb})

    def _handle_upload(self):
        """处理文件上传：解析 multipart/form-data，保存到 uploads/ 目录"""
        import re
        from datetime import datetime

        content_type = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in content_type:
            self._send_json({"ok": False, "error": "需要 multipart/form-data 格式"})
            return

        boundary_match = re.search(r'boundary=(.+)', content_type)
        if not boundary_match:
            self._send_json({"ok": False, "error": "缺少 boundary"})
            return
        boundary = boundary_match.group(1).strip().strip('"')

        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length)

        # 按 boundary 分割 multipart 各部分
        parts = body.split(("--" + boundary).encode())
        for part in parts:
            if part in (b"", b"--\r\n", b"\r\n"):
                continue
            # 去掉前导 \r\n
            if part.startswith(b"\r\n"):
                part = part[2:]
            # 查找 headers 和 body 的分隔
            header_end = part.find(b"\r\n\r\n")
            if header_end == -1:
                continue
            headers_bytes = part[:header_end]
            file_data = part[header_end + 4:]

            # 提取 filename
            fn_match = re.search(rb'filename="([^"]*)"', headers_bytes)
            if not fn_match:
                continue
            original_name = fn_match.group(1).decode("utf-8", errors="replace")

            # 去掉 body 末尾的 boundary 标记
            b_end = file_data.find(b"\r\n--")
            if b_end >= 0:
                file_data = file_data[:b_end]
            else:
                # 非末段：去掉尾部 \r\n
                if file_data.endswith(b"\r\n"):
                    file_data = file_data[:-2]

            if not file_data:
                continue

            UPLOAD_DIR.mkdir(exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            safe_name = f"{ts}_{original_name}"
            save_path = UPLOAD_DIR / safe_name
            save_path.write_bytes(file_data)

            self._send_json({"ok": True, "path": str(save_path.resolve())})
            return

        self._send_json({"ok": False, "error": "未能解析上传文件"})

    def _handle_clear_history(self):
        global prediction_history
        prediction_history = []
        save_history()
        self._send_json({"ok": True})

    def _send_json(self, data):
        import numpy as np
        class _NumpyEncoder(json.JSONEncoder):
            def default(self, obj):
                if isinstance(obj, (np.integer,)):
                    return int(obj)
                if isinstance(obj, (np.floating,)):
                    return float(obj)
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                return super().default(obj)
        body = json.dumps(data, ensure_ascii=False, cls=_NumpyEncoder).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", len(body))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        if args and isinstance(args[0], str) and "/api/" in args[0]:
            return
        super().log_message(format, *args)


def _get_case_comparisons(analysis_scores):
    """对检测结果中评分较低的维度，从案例库中提取优秀示例供对比参考。"""
    global case_library
    if not case_library or "_meta" not in case_library:
        return {}

    # 评分 < 7 视为"待改进"，需要案例对比
    THRESHOLD = 7.0
    dim_keys = ["brightness", "colorfulness", "sharpness", "contrast", "composition"]
    comparisons = {}

    for dim in dim_keys:
        score = analysis_scores.get(dim, 0)
        if score < THRESHOLD and dim in case_library:
            good_examples = case_library[dim].get("good", [])
            if good_examples:
                comparisons[dim] = {
                    "score": score,
                    "label": case_library[dim].get("label", dim),
                    "examples": good_examples[:3],  # 最多3张参考图
                }

    return comparisons


def _save_history(image_path, score, analysis_scores):
    """保存单条检测历史"""
    global prediction_history
    entry = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "image": image_path,
        "name": Path(image_path).name,
        "score": score,
        "analysis": analysis_scores,
    }
    prediction_history.append(entry)
    save_history()


def main():
    os.chdir(str(BASE_DIR))
    startup()
    server = HTTPServer(("0.0.0.0", PORT), PhotoCriticHandler)
    url = f"http://localhost:{PORT}"
    print(f"\n  == PhotoCritic Web UI 已启动! == ")
    print(f"  =================================")
    print(f"  浏览器打开: {url}")
    print(f"  按 Ctrl+C 停止服务\n")
    # 自动打开浏览器
    try:
        import webbrowser
        webbrowser.open(url)
    except Exception:
        pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
        server.server_close()


if __name__ == "__main__":
    main()
