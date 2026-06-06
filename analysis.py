"""
Multi-dimensional image analysis for aesthetic evaluation.
Computes objective metrics for brightness, color, sharpness, contrast, and composition.
All metrics are normalized to a 1-10 scale.
"""

from datetime import datetime
from urllib.parse import quote

import numpy as np
from PIL import Image, ImageFilter


def analyze_image(image_path):
    """
    Analyze an image and return multi-dimensional scores + overall score.

    Returns:
        dict with keys: brightness, colorfulness, sharpness, contrast,
                        composition, overall (average)
    """
    img = Image.open(image_path).convert("RGB")
    w, h = img.size

    # Convert to numpy arrays
    rgb = np.array(img, dtype=np.float32)  # [H, W, 3]
    gray = np.array(img.convert("L"), dtype=np.float32)  # [H, W]

    scores = {}

    # 1. 亮度 Brightness (0-10)
    #    Optimal brightness is around mid-gray; penalize too dark or too bright
    mean_brightness = np.mean(gray) / 255.0  # 0-1
    # Ideal around 0.5, falloff using inverted quadratic
    brightness = 10.0 * (1.0 - 2.0 * abs(mean_brightness - 0.5))
    brightness = np.clip(brightness, 1.0, 10.0)
    scores["brightness"] = round(brightness, 2)

    # 2. 色彩丰富度 Colorfulness (0-10)
    #    Based on color variance across channels
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    rg_diff = r - g
    yb_diff = 0.5 * (r + g) - b
    std_rg = np.std(rg_diff)
    std_yb = np.std(yb_diff)
    mean_rg = np.mean(rg_diff)
    mean_yb = np.mean(yb_diff)
    colorfulness = np.sqrt(std_rg ** 2 + std_yb ** 2) + 0.3 * np.sqrt(mean_rg ** 2 + mean_yb ** 2)
    # Normalize: typical range 0-60+, map to 1-10
    colorfulness = np.clip(colorfulness / 6.0, 1.0, 10.0)
    scores["colorfulness"] = round(colorfulness, 2)

    # 3. 清晰度 Sharpness (0-10)
    #    Use Laplacian variance as a sharpness metric
    lap = np.array(img.convert("L").filter(ImageFilter.Kernel((3, 3), (
        -1, -1, -1,
        -1,  8, -1,
        -1, -1, -1
    ), scale=1, offset=0)), dtype=np.float32)
    sharpness = np.var(lap)
    # Normalize: typical sharpness variance 50-2000+
    sharpness = np.clip(sharpness / 200.0, 1.0, 10.0)
    scores["sharpness"] = round(sharpness, 2)

    # 4. 对比度 Contrast (0-10)
    #    Standard deviation of grayscale, normalized
    contrast = np.std(gray) / 255.0  # 0-1 range
    # Ideal contrast around 0.3-0.5, map to 1-10
    contrast = 10.0 * np.clip(contrast * 2.5, 0.1, 1.0)
    scores["contrast"] = round(contrast, 2)

    # 5. 构图 Composition (0-10)
    #    Simplified: edge distribution relative to rule-of-thirds grid
    #    Strong edges near thirds lines = better composition
    edges = np.array(
        img.convert("L").filter(ImageFilter.FIND_EDGES),
        dtype=np.float32
    )
    # Normalize edges
    edges = edges / (np.max(edges) + 1e-8)

    # Create rule-of-thirds weight map: higher weight on thirds lines
    yy, xx = np.mgrid[0:h, 0:w]
    # Normalize to 0-1
    yy_norm = yy / h
    xx_norm = xx / w

    # Distance to nearest thirds line (1/3 and 2/3 positions)
    thirds_x = np.minimum(
        np.abs(xx_norm - 1 / 3), np.abs(xx_norm - 2 / 3)
    )
    thirds_y = np.minimum(
        np.abs(yy_norm - 1 / 3), np.abs(yy_norm - 2 / 3)
    )
    dist_to_thirds = np.minimum(thirds_x, thirds_y)

    # Weight: close to thirds lines = high weight
    weight = np.exp(-dist_to_thirds * 8)

    # Composition score: weighted edge energy near thirds lines
    weighted_edges = edges * weight
    comp_raw = np.sum(weighted_edges) / (np.sum(edges) + 1e-8)
    composition = np.clip(comp_raw * 15.0, 1.0, 10.0)
    scores["composition"] = round(composition, 2)

    # Overall = average of all dimensions
    scores["overall"] = round(
        np.mean([scores[k] for k in scores]), 2
    )

    return scores


def _get_advice(key, value):
    """Generate professional advice based on dimension and score."""
    advices = {
        "brightness": [
            (9, "⭐ 曝光非常出色，明暗把控精准"),
            (7, "亮度适中，画面通透自然"),
            (5, "偏暗或偏亮，建议调整曝光补偿"),
            (0, "⚠ 曝光严重不足/过度，需大幅调整"),
        ],
        "colorfulness": [
            (9, "⭐ 色彩丰富鲜明，视觉感染力强"),
            (7, "色彩自然舒适"),
            (5, "色彩偏平淡，可适当增加饱和度"),
            (0, "⚠ 色彩过于寡淡，建议后期加强"),
        ],
        "sharpness": [
            (9, "⭐ 细节锐利清晰，画质优秀"),
            (7, "清晰度良好"),
            (5, "画面偏软/模糊，建议使用更快的快门或三脚架"),
            (0, "⚠ 严重模糊，需检查对焦或镜头"),
        ],
        "contrast": [
            (9, "⭐ 明暗层次丰富，画面立体感强"),
            (7, "对比度适中"),
            (5, "偏灰偏平，建议后期拉大反差"),
            (0, "⚠ 对比度过低或过高，细节丢失严重"),
        ],
        "composition": [
            (9, "⭐ 构图优秀，主体位置符合视觉重心"),
            (7, "构图合理"),
            (5, "构图有待改进，建议尝试三分法或引导线"),
            (0, "⚠ 构图散乱，缺乏明确主体"),
        ],
    }

    rules = advices.get(key, [])
    for threshold, text in rules:
        if value >= threshold:
            return text
    return ""


def format_scores(scores):
    """Return a dict with label, value, color, and advice for each dimension."""
    labels = {
        "overall": "总体",
        "brightness": "亮度",
        "colorfulness": "色彩",
        "sharpness": "清晰度",
        "contrast": "对比度",
        "composition": "构图",
    }
    colors = {
        "overall": "#1a73e8",
        "brightness": "#f9a825",
        "colorfulness": "#e040fb",
        "sharpness": "#43a047",
        "contrast": "#fb8c00",
        "composition": "#5c6bc0",
    }
    icons = {
        "overall": "🏆",
        "brightness": "☀️",
        "colorfulness": "🎨",
        "sharpness": "🔍",
        "contrast": "🌓",
        "composition": "📐",
    }
    result = []
    for key in ["overall", "brightness", "colorfulness", "sharpness", "contrast", "composition"]:
        val = scores.get(key, 0)
        result.append({
            "key": key,
            "label": labels.get(key, key),
            "value": val,
            "color": colors.get(key, "#999"),
            "icon": icons.get(key, ""),
            "advice": _get_advice(key, val),
        })
    return result


# ============================================================
# 案例库
# ============================================================

import json
import random
from pathlib import Path

DIM_LABELS = {
    "overall": "总体", "brightness": "亮度",
    "colorfulness": "色彩", "sharpness": "清晰度",
    "contrast": "对比度", "composition": "构图",
}

SAMPLE_COUNT = 800   # 采样图片数


def build_case_library(ava_dir="AVA Datasets/AVA", cache_path="case_library.json",
                       force=False):
    """
    Scan AVA images, analyze them, and build a case library.
    Finds top-6 and bottom-6 examples for each dimension.
    Results are cached to a JSON file.
    """
    cache_file = Path(cache_path)
    if cache_file.exists() and not force:
        print(f"[CaseLib] 从缓存加载: {cache_path}")
        with open(cache_file, "r") as f:
            return json.load(f)

    ava_path = Path(ava_dir)
    if not ava_path.is_dir():
        print(f"[CaseLib] AVA目录不存在: {ava_dir}")
        return {}

    # 收集所有图片
    all_images = sorted(ava_path.glob("*.jpg"))
    if not all_images:
        print("[CaseLib] 未找到图片")
        return {}

    # 随机采样
    random.shuffle(all_images)
    samples = all_images[:SAMPLE_COUNT]
    print(f"[CaseLib] 采样 {len(samples)} 张图片进行分析...")

    # 逐张分析
    results = []
    for i, img_path in enumerate(samples):
        try:
            raw_scores = analyze_image(str(img_path))
            # 转成 Python 原生 float，避免 numpy 类型无法 JSON 序列化
            scores = {k: float(v) for k, v in raw_scores.items()}
            results.append({
                "path": str(img_path.resolve()),
                "name": img_path.name,
                "scores": scores,
            })
        except Exception as e:
            pass
        if (i + 1) % 100 == 0:
            print(f"[CaseLib] 进度 {i + 1}/{len(samples)}")

    if not results:
        print("[CaseLib] 没有成功分析的图片")
        return {}

    # 每个维度找最高/最低
    dims = ["overall", "brightness", "colorfulness", "sharpness", "contrast", "composition"]
    library = {}
    for dim in dims:
        sorted_items = sorted(results, key=lambda x: x["scores"].get(dim, 0))
        low = [{"path": r["path"], "name": r["name"], "score": round(float(r["scores"].get(dim, 0)), 2)}
               for r in sorted_items[:6]]
        high = [{"path": r["path"], "name": r["name"], "score": round(float(r["scores"].get(dim, 0)), 2)}
                for r in sorted_items[-6:]]
        high.reverse()
        library[dim] = {
            "label": DIM_LABELS.get(dim, dim),
            "good": high,
            "poor": low,
        }

    library["_meta"] = {
        "total_analyzed": len(results),
        "description": "基于AVA数据集采样的案例库，每个维度展示6张最高分和6张最低分图片",
    }

    # 缓存到文件
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(library, f, ensure_ascii=False, indent=2)
    print(f"[CaseLib] 案例库已保存至 {cache_path} ({len(results)} 张分析)")

    return library


def generate_html_report(results, output_path):
    """Generate an HTML report with thumbnails for batch prediction results."""
    lines = [
        "<!DOCTYPE html><html lang='zh-CN'><head><meta charset='UTF-8'>",
        "<title>PhotoCritic 批量检测报告</title>",
        "<style>",
        "body{font-family:-apple-system,sans-serif;max-width:960px;margin:40px auto;padding:0 20px;background:#f5f6f8}",
        "h1{font-size:24px;margin-bottom:4px}",
        ".meta{color:#888;font-size:14px;margin-bottom:24px}",
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:16px}",
        ".card{background:#fff;border-radius:8px;overflow:hidden;box-shadow:0 1px 4px rgba(0,0,0,.08)}",
        ".card img{width:100%;height:160px;object-fit:cover;display:block}",
        ".card-body{padding:10px 12px}",
        ".card-body .name{font-size:12px;color:#666;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}",
        ".card-body .score{font-size:18px;font-weight:700;color:#1a73e8}",
        ".card-body .score-label{font-size:11px;color:#999}",
        ".summary{background:#fff;border-radius:8px;padding:16px 20px;margin-bottom:20px;box-shadow:0 1px 4px rgba(0,0,0,.06)}",
        ".summary .stat{display:inline-block;margin-right:24px}",
        ".summary .stat-num{font-size:22px;font-weight:700;color:#333}",
        ".summary .stat-label{font-size:12px;color:#888}",
        "</style></head><body>",
    ]

    scores_list = [score for _, score in results]
    avg_score = sum(scores_list) / len(scores_list) if scores_list else 0
    max_score = max(scores_list) if scores_list else 0
    min_score = min(scores_list) if scores_list else 0

    lines.append(f"<h1>PhotoCritic 批量检测报告</h1>")
    lines.append(f"<div class='meta'>共 {len(results)} 张图片 | 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M')}</div>")

    lines.append("<div class='summary'>")
    lines.append(f"<div class='stat'><div class='stat-num'>{avg_score:.2f}</div><div class='stat-label'>平均分</div></div>")
    lines.append(f"<div class='stat'><div class='stat-num'>{max_score:.2f}</div><div class='stat-label'>最高分</div></div>")
    lines.append(f"<div class='stat'><div class='stat-num'>{min_score:.2f}</div><div class='stat-label'>最低分</div></div>")
    lines.append("</div>")

    lines.append("<div class='grid'>")
    for img_path, score in results:
        lines.append("<div class='card'>")
        lines.append(f"<img src='/api/image?path={quote(img_path)}' alt='' loading='lazy'>")
        lines.append("<div class='card-body'>")
        lines.append(f"<div class='score'>{score:.2f}</div>")
        lines.append(f"<div class='score-label'>评分</div>")
        lines.append(f"<div class='name'>{Path(img_path).name}</div>")
        lines.append("</div></div>")

    lines.append("</div></body></html>")

    html = "\n".join(lines)
    Path(output_path).write_text(html, encoding="utf-8")
    print(f"[Report] HTML报告已保存至 {output_path}")
    return output_path
