#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Project 4 图文检索 Web Demo 的后端（仅用 Python 标准库 + NumPy + Pillow）。

为什么不用 FastAPI/Flask？
    课程只安装了 numpy 与 Pillow。验收机往往离线，用标准库的 ThreadingHTTPServer
    就能把同一套纯 NumPy OpenCLIP 双塔直接部署成网页，零额外依赖、启动即用。

三个接口承载了整个演示：
    POST /api/search/text   一句话 -> 文本塔 -> 对图库 10 个图像向量算余弦 -> Top-5 图片
    POST /api/search/image  一张图 -> 图像塔 -> 对 10 条图文描述算余弦 -> Top-5 标题/说明
    GET  /api/bootstrap     图库元数据、10 个精选样例、运行环境

模型代码固定使用上一级目录（project4上传）的三个提交文件，不修改课程 starter；
课程目录只提供权重 openclip.npz、预处理辅助文件和 demo_data。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import mimetypes
import os
import platform
import re
import sys
import tempfile
import threading
import time
import traceback
import webbrowser
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
from PIL import Image, UnidentifiedImageError

WEBAPP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WEBAPP_DIR.parent            # 内含三个答案文件与 report/
STATIC_DIR = WEBAPP_DIR / "static"
DEFAULT_COURSE = PROJECT_ROOT.parent / "project4" / "student" / "project4-multimodal-student"
COURSE = Path(os.environ.get("P4_COURSE_DIR", str(DEFAULT_COURSE))).resolve()
CACHE_DIR = WEBAPP_DIR / ".cache"
CACHE_FILE = CACHE_DIR / "gallery_embeddings.npz"
INDEX_VERSION = "p4-webapp-index-v1"

MAX_QUERY_CHARS = 2000
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
ALLOWED_FORMATS = {"JPEG": "JPG", "PNG": "PNG", "WEBP": "WEBP", "BMP": "BMP", "GIF": "GIF", "TIFF": "TIFF"}
TOP_K_DEFAULT = 5


class ApiError(Exception):
    """带 HTTP 状态码的可展示错误（中文提示直接显示在网页上）。"""

    def __init__(self, message: str, status: int = HTTPStatus.BAD_REQUEST):
        super().__init__(message)
        self.message = message
        self.status = int(status)


def _load_canonical_clip():
    """加载提交目录里的三个答案文件，返回 course.CLIP(path=权重) 实例。

    为什么用 importlib 按文件路径加载？
        clip.py 里有 `from image_encoder import ImageEncoder` 这样的绝对导入。
        课程目录里还躺着未填写的 starter 文件，直接 import 会命中 starter。
        这里先把“本仓库的三个最终文件”按模块名注册进 sys.modules，
        再把课程目录加入 sys.path 供 helpers/preprocess 导入，最后才加载 clip。
    """
    sys.path.insert(0, str(COURSE))
    for name in ("image_encoder", "text_encoder", "clip"):
        path = PROJECT_ROOT / f"{name}.py"
        if not path.is_file():
            raise FileNotFoundError(f"缺少提交实现文件：{path}")
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"无法加载模块：{path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules["clip"].CLIP(path=str(COURSE / "openclip.npz"))


class RetrievalService:
    """持有模型与图库嵌入；所有请求共享只读索引，推理时串行加锁。"""

    def __init__(self, course_dir: Path = COURSE, cache_dir: Path = CACHE_DIR):
        self.course_dir = Path(course_dir).resolve()
        self.demo_dir = self.course_dir / "demo_data"
        self.cache_dir = Path(cache_dir)
        self.started = time.perf_counter()
        self.load_seconds = 0.0
        self.index_seconds = 0.0
        self.index_source = "computed"
        self._infer_lock = threading.Lock()

        missing = [str(p) for p in (self.course_dir / "openclip.npz", self.demo_dir / "cases.json",
                                    self.course_dir / "helpers.py", self.course_dir / "preprocess_image.py",
                                    self.course_dir / "preprocess_text.py") if not p.exists()]
        if missing:
            raise FileNotFoundError("课程运行环境不完整，缺少：\n  " + "\n  ".join(missing) +
                                    "\n请用 --course-dir 或环境变量 P4_COURSE_DIR 指向解压后的学生包目录。")
        t0 = time.perf_counter()
        self.model = _load_canonical_clip()
        self.load_seconds = time.perf_counter() - t0
        with (self.demo_dir / "cases.json").open("r", encoding="utf-8") as f:
            self.demo = json.load(f)
        self.gallery: list[dict[str, Any]] = self.demo["gallery"]
        self.cases: list[dict[str, Any]] = self.demo.get("cases", [])
        self.gallery_size = len(self.gallery)
        self._load_or_build_index()
        self.ready_seconds = time.perf_counter() - self.started

    # ---------------------------- 索引 ----------------------------
    def _fingerprint(self) -> str:
        """索引缓存指纹：实现/预处理/权重/图库任一变化都会使旧缓存失效。"""
        h = hashlib.sha256(INDEX_VERSION.encode())
        for p in (PROJECT_ROOT / "image_encoder.py", PROJECT_ROOT / "text_encoder.py", PROJECT_ROOT / "clip.py",
                  self.course_dir / "helpers.py", self.course_dir / "preprocess_image.py",
                  self.course_dir / "preprocess_text.py"):
            h.update(p.read_bytes())
        st = (self.course_dir / "openclip.npz").stat()
        h.update(f"{st.st_size}:{st.st_mtime_ns}".encode())
        for row in self.gallery:
            h.update(row["text"].encode("utf-8"))
            h.update((self.demo_dir / row["image"]).read_bytes())
        return h.hexdigest()

    def _load_or_build_index(self) -> None:
        t0 = time.perf_counter()
        fp = self._fingerprint()
        try:
            with np.load(CACHE_FILE, allow_pickle=False) as data:
                if str(data["fingerprint"]) == fp:
                    images = data["images"]
                    texts = data["texts"]
                    if images.shape == (self.gallery_size, 512) and texts.shape == (self.gallery_size, 512):
                        self.image_vectors = np.ascontiguousarray(images, dtype=np.float32)
                        self.text_vectors = np.ascontiguousarray(texts, dtype=np.float32)
                        self.index_source = "cache"
                        self.index_seconds = time.perf_counter() - t0
                        return
        except (OSError, ValueError, KeyError, EOFError):
            pass  # 缓存不存在或已损坏：重建即可

        with self._infer_lock:
            # 为什么一次批量？同一批 10 张图共享权重读取，比 10 次独立调用省时。
            t1 = time.perf_counter()
            image_features = [self.model.encode_image(self.demo_dir / row["image"]) for row in self.gallery]
            self.image_vectors = np.concatenate(image_features, axis=0).astype(np.float32, copy=False)
            self.text_vectors = np.asarray(self.model.encode_text([row["text"] for row in self.gallery]),
                                           dtype=np.float32)
        self.index_seconds = time.perf_counter() - t1
        self.index_source = "computed"
        try:
            # 为什么缓存？模型前向约几秒，验收演示刷新/重启时可秒开；缓存可由指纹自动失效。
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = CACHE_FILE.with_suffix(".tmp.npz")
            np.savez(tmp, fingerprint=np.array(fp), images=self.image_vectors, texts=self.text_vectors)
            os.replace(tmp, CACHE_FILE)
        except OSError as exc:
            print(f"[warn] 索引缓存写入失败（不影响演示）：{exc}", file=sys.stderr, flush=True)

    # ---------------------------- 检索 ----------------------------
    def _pack(self, scores: np.ndarray, top_k: int, started: float, mode: str, query: dict[str, Any]) -> dict[str, Any]:
        k = max(1, min(int(top_k), self.gallery_size))
        # rank() 是课程给出的稳定降序排序：分数相同保留图库原顺序，不引入额外偏差。
        order = self.model.rank(scores)[:k]
        ranking = []
        for rank, raw_index in enumerate(order, start=1):
            i = int(raw_index)
            row = self.gallery[i]
            ranking.append({
                "rank": rank,
                "index": i,
                "article_id": row["article_id"],
                "headline": row["headline"],
                "caption": row["caption"],
                "text": row["text"],
                "url": row.get("url", ""),
                "topic": row.get("topic", ""),
                "image_url": f"/api/gallery/{i}/image",
                "score": float(scores[i]),  # 单位向量点积 = 余弦，越接近 1 越相似
            })
        return {
            "ok": True,
            "mode": mode,
            "query": query,
            "top_k": k,
            "candidate_count": self.gallery_size,
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 1),
            "ranking": ranking,
        }

    def search_text(self, query: str, top_k: int = TOP_K_DEFAULT) -> dict[str, Any]:
        query = " ".join(str(query).split())
        if not query:
            raise ApiError("请输入要检索的英文描述。")
        if len(query) > MAX_QUERY_CHARS:
            raise ApiError(f"查询过长：最多 {MAX_QUERY_CHARS} 个字符。")
        t0 = time.perf_counter()
        with self._infer_lock:
            # 文本塔：BPE -> [B,77] -> 因果 Transformer -> EOT 池化 -> 512 维单位向量。
            text_vector = np.asarray(self.model.encode_text([query]), dtype=np.float32)  # [1,512]
            if text_vector.shape != (1, 512) or not np.isfinite(text_vector).all():
                raise RuntimeError("文本编码输出形状异常或包含非有限数值")
            scores = self.model.similarity(self.image_vectors, text_vector)[:, 0]       # [10]
        return self._pack(scores, top_k, t0, "text_to_image", {"type": "text", "text": query})

    def search_gallery_image(self, index: int, top_k: int = TOP_K_DEFAULT) -> dict[str, Any]:
        if not 0 <= index < self.gallery_size:
            raise ApiError("图库中没有这张图片。")
        t0 = time.perf_counter()
        with self._infer_lock:
            # 选的是图库图片，可直接复用已经算好的图像向量（结果与重新编码一致）。
            scores = self.model.similarity(self.image_vectors[index:index + 1], self.text_vectors)[0]  # [10]
        row = self.gallery[index]
        return self._pack(scores, top_k, t0, "image_to_text",
                          {"type": "gallery_image", "index": index, "headline": row["headline"],
                           "image_url": f"/api/gallery/{index}/image"})

    def search_uploaded_image(self, data: bytes, filename: str = "", top_k: int = TOP_K_DEFAULT) -> dict[str, Any]:
        if not data:
            raise ApiError("没有收到图片内容。")
        if len(data) > MAX_UPLOAD_BYTES:
            raise ApiError(f"图片过大：上限 {MAX_UPLOAD_BYTES // (1024 * 1024)} MB。", HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
        try:
            with Image.open(io.BytesIO(data)) as probe:
                fmt = probe.format or ""
                width, height = probe.size
                if fmt not in ALLOWED_FORMATS:
                    raise ApiError("暂不支持这种图片格式，请使用 JPG / PNG / WEBP / BMP / GIF / TIFF。", HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
                if width < 1 or height < 1 or width * height > MAX_IMAGE_PIXELS:
                    raise ApiError("图片像素尺寸过大或无效，请换一张较小的图片。")
                probe.verify()  # 截断或损坏的文件在这里报错，避免喂给模型后出现误导性结果
        except ApiError:
            raise
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
            raise ApiError("无法识别这张图片：文件可能损坏或并非图像。", HTTPStatus.UNSUPPORTED_MEDIA_TYPE) from exc

        safe_name = Path(filename or "上传图片").name[:120] or "上传图片"
        t0 = time.perf_counter()
        tmp_path: Path | None = None
        try:
            # 为什么要落临时文件？课程的 PreprocessImage.__call__ 接收路径并打开 Pillow 图像。
            # 复用课程的预处理才能和 test.py / 报告中的预处理保持逐像素一致。
            with tempfile.NamedTemporaryFile(prefix="p4web_", suffix=".img", delete=False) as tmp:
                tmp.write(data)
                tmp_path = Path(tmp.name)
            with self._infer_lock:
                image_vector = np.asarray(self.model.encode_image(tmp_path), dtype=np.float32)  # [1,512]
                if image_vector.shape != (1, 512) or not np.isfinite(image_vector).all():
                    raise RuntimeError("图像编码输出形状异常或包含非有限数值")
                scores = self.model.similarity(image_vector, self.text_vectors)[0]  # [10]
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
        return self._pack(scores, top_k, t0, "image_to_text",
                          {"type": "upload", "filename": safe_name, "width": int(width), "height": int(height),
                           "format": ALLOWED_FORMATS.get(fmt, fmt)})

    # ---------------------------- 元数据 ----------------------------
    def bootstrap(self, host_url: str = "") -> dict[str, Any]:
        texts = []
        images = []
        for case in self.cases:
            row = self.gallery[case["query_index"]]
            if case["direction"] == "text_to_image":
                texts.append({"case_id": case["case_id"], "label": row["headline"], "query": row["text"],
                              "expected_article_id": case["expected_article_id"],
                              "expected_index": case["query_index"]})
            elif case["direction"] == "image_to_text":
                images.append({"case_id": case["case_id"], "label": row["headline"], "index": case["query_index"],
                               "article_id": row["article_id"], "expected_article_id": case["expected_article_id"],
                               "image_url": f"/api/gallery/{case['query_index']}/image"})
        gallery = [{"index": i, "article_id": row["article_id"], "headline": row["headline"],
                    "caption": row["caption"], "topic": row.get("topic", ""),
                    "image_url": f"/api/gallery/{i}/image"} for i, row in enumerate(self.gallery)]
        return {
            "ok": True,
            "app": "OpenCLIP Studio · Project 4",
            "model": "OpenCLIP ViT-B/32（纯 NumPy 前向）",
            "embedding_dim": 512,
            "gallery": gallery,
            "examples": {"text_to_image": texts, "image_to_text": images},
            "runtime": {"python": platform.python_version(), "numpy": np.__version__, "pillow": Image.__version__,
                        "device": "CPU · NumPy", "load_seconds": round(self.load_seconds, 2),
                        "ready_seconds": round(self.ready_seconds, 2), "index_source": self.index_source},
            "notes": {"top_k": TOP_K_DEFAULT, "max_query_chars": MAX_QUERY_CHARS,
                      "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
                      "score": "余弦相似度（单位向量点积），不是概率；图库为课程提供的 10 条精选演示数据。"},
        }


# ---------------------------- HTTP 层 ----------------------------
class DemoServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    service: RetrievalService
    verbose: bool = True


class Handler(BaseHTTPRequestHandler):
    server_version = "P4Demo/1.0"
    protocol_version = "HTTP/1.1"

    # ---------- 小工具 ----------
    def log_message(self, fmt: str, *args: Any) -> None:
        if self.server.verbose:  # type: ignore[attr-defined]
            print(f"[{self.log_date_time_string()}] {self.address_string()} {fmt % args}", flush=True)

    def _send(self, status: int, body: bytes, content_type: str, cache: str = "no-store") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "same-origin")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"ok": False, "error": message})

    def _read_body(self, limit: int) -> bytes:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            raise ApiError("请求缺少 Content-Length。", HTTPStatus.LENGTH_REQUIRED)
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ApiError("Content-Length 无效。") from exc
        if length < 0 or length > limit:
            raise ApiError(f"请求体过大：上限 {limit // (1024 * 1024) if limit >= 1024 * 1024 else limit}。", HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
        data = self.rfile.read(length)
        if len(data) != length:
            raise ApiError("请求体不完整。")
        return data

    def _target(self) -> str:
        return urlsplit(self.path).path

    def _serve_static(self, name: str) -> None:
        # 白名单化：只服务 static/ 目录中真实存在的文件，拒绝 ../ 路径穿越。
        if name in ("", "/"):
            name = "/index.html"
        rel = name.lstrip("/")
        path = (STATIC_DIR / rel).resolve()
        if STATIC_DIR.resolve() not in path.parents or not path.is_file():
            self._error(HTTPStatus.NOT_FOUND, "页面资源不存在。")
            return
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "image/svg+xml"):
            ctype += "; charset=utf-8"
        self._send(HTTPStatus.OK, path.read_bytes(), ctype, cache="no-cache")

    # ---------- GET ----------
    def do_GET(self) -> None:
        try:
            path = self._target()
            service: RetrievalService = self.server.service  # type: ignore[attr-defined]
            if path == "/api/health":
                self._json(200, {"ok": True, "ready": True, "model": "OpenCLIP ViT-B/32 · NumPy", "gallery": service.gallery_size})
            elif path == "/api/bootstrap":
                self._json(200, service.bootstrap())
            elif (m := re.fullmatch(r"/api/gallery/(\d+)/image", path)):
                index = int(m.group(1))
                if not 0 <= index < service.gallery_size:
                    raise ApiError("图库图片不存在。", HTTPStatus.NOT_FOUND)
                image_path = service.demo_dir / service.gallery[index]["image"]
                ctype = mimetypes.guess_type(image_path.name)[0] or "image/jpeg"
                self._send(200, image_path.read_bytes(), ctype, cache="public, max-age=3600")
            elif path == "/favicon.ico":
                self._serve_static("/favicon.svg")
            elif path.startswith("/static/"):
                self._serve_static(path[len("/static"):])
            elif path == "/" or path == "/index.html":
                self._serve_static("/index.html")
            else:
                self._error(HTTPStatus.NOT_FOUND, "找不到该地址。")
        except ApiError as exc:
            self._error(exc.status, exc.message)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as exc:  # noqa: BLE001 - 演示服务必须把失败转成可读信息而不是断开页面
            traceback.print_exc()
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"服务器内部错误：{type(exc).__name__}: {exc}")

    do_HEAD = do_GET

    # ---------- POST ----------
    def do_POST(self) -> None:
        try:
            path = self._target()
            service: RetrievalService = self.server.service  # type: ignore[attr-defined]
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if path == "/api/search/text":
                if ctype != "application/json":
                    raise ApiError("文本检索请求必须是 application/json。", HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
                try:
                    payload = json.loads(self._read_body(64 * 1024).decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ApiError("请求不是合法的 JSON。") from exc
                if not isinstance(payload, dict) or not isinstance(payload.get("query"), str):
                    raise ApiError("请在 query 字段中提供要检索的文本。")
                top_k = payload.get("top_k", TOP_K_DEFAULT)
                if isinstance(top_k, bool) or not isinstance(top_k, int):
                    raise ApiError("top_k 必须是整数。")
                self._json(200, service.search_text(payload["query"], top_k))
            elif path == "/api/search/image":
                if ctype == "application/json":
                    try:
                        payload = json.loads(self._read_body(16 * 1024).decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        raise ApiError("请求不是合法的 JSON。") from exc
                    if not isinstance(payload, dict):
                        raise ApiError("请求格式错误。")
                    index = payload.get("index")
                    article_id = payload.get("article_id")
                    if index is None and isinstance(article_id, str):
                        matches = [i for i, row in enumerate(service.gallery) if row["article_id"] == article_id]
                        if not matches:
                            raise ApiError("图库中没有这条记录。", HTTPStatus.NOT_FOUND)
                        index = matches[0]
                    if isinstance(index, bool) or not isinstance(index, int):
                        raise ApiError("请提供图库图片的 index。")
                    top_k = payload.get("top_k", TOP_K_DEFAULT)
                    if isinstance(top_k, bool) or not isinstance(top_k, int):
                        raise ApiError("top_k 必须是整数。")
                    self._json(200, service.search_gallery_image(index, top_k))
                elif ctype.startswith("image/") or ctype == "application/octet-stream":
                    data = self._read_body(MAX_UPLOAD_BYTES + 1)
                    filename = ""
                    try:
                        from urllib.parse import unquote
                        filename = unquote(self.headers.get("X-Filename") or "")
                    except Exception:  # noqa: BLE001
                        filename = ""
                    top_k_raw = self.headers.get("X-Top-K") or str(TOP_K_DEFAULT)
                    try:
                        top_k = int(top_k_raw)
                    except ValueError:
                        top_k = TOP_K_DEFAULT
                    self._json(200, service.search_uploaded_image(data, filename, top_k))
                else:
                    raise ApiError("请用 application/json 选择图库图片，或直接上传 image/* 二进制图片。", HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            else:
                self._error(HTTPStatus.NOT_FOUND, "找不到该地址。")
        except ApiError as exc:
            self._error(exc.status, exc.message)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"服务器内部错误：{type(exc).__name__}: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Project 4 纯 NumPy OpenCLIP 图文检索 Web Demo")
    parser.add_argument("--host", default=os.environ.get("P4_WEB_HOST", "127.0.0.1"),
                        help="监听地址；局域网其他设备访问时可设 0.0.0.0（默认仅本机）")
    parser.add_argument("--port", type=int, default=int(os.environ.get("P4_WEB_PORT", "8000")), help="监听端口（默认 8000）")
    parser.add_argument("--course-dir", default=str(COURSE), help="解压后的课程学生包目录（含 openclip.npz 与 demo_data）")
    parser.add_argument("--open-browser", action="store_true", help="启动完成后自动打开默认浏览器")
    parser.add_argument("--warmup-only", action="store_true", help="只加载模型、建立/检查索引缓存后退出，用于课前预演")
    parser.add_argument("--quiet", action="store_true", help="不打印逐条访问日志")
    args = parser.parse_args()

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass
    try:
        service = RetrievalService(Path(args.course_dir))
    except Exception as exc:  # noqa: BLE001
        print(f"[启动失败] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    if args.warmup_only:
        print(json.dumps({"ok": True, "gallery": service.gallery_size, "load_seconds": round(service.load_seconds, 3),
                          "index_seconds": round(service.index_seconds, 3), "index_source": service.index_source,
                          "ready_seconds": round(service.ready_seconds, 3),
                          "image_shape": list(service.image_vectors.shape), "text_shape": list(service.text_vectors.shape),
                          "weights_mb": round((service.course_dir / "openclip.npz").stat().st_size / 1024 / 1024, 1)},
                         ensure_ascii=False, indent=2))
        return 0

    try:
        server = DemoServer((args.host, args.port), Handler)
    except OSError as exc:
        print(f"[启动失败] 无法监听 {args.host}:{args.port}：{exc}\n可换端口：python -B app.py --port 8010", file=sys.stderr)
        return 3
    server.service = service
    server.verbose = not args.quiet
    shown_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    url = f"http://{shown_host}:{args.port}"
    print("=" * 64)
    print("  OpenCLIP Studio · Project 4 图文检索 Web Demo")
    print(f"  本地访问 : {url}")
    print(f"  模型     : OpenCLIP ViT-B/32（纯 NumPy，512 维）")
    print(f"  图库     : {service.gallery_size} 张图片 / {service.gallery_size} 条图文描述")
    print(f"  启动耗时 : {service.ready_seconds:.2f}s（索引来自 {service.index_source}）")
    print("  停止服务 : 在此窗口按 Ctrl+C（或关闭窗口）")
    print("=" * 64, flush=True)
    if args.open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，正在关闭演示服务……")
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
