/* OpenCLIP Studio · Project 4 — 纯原生 JS，无框架、无外网资源 */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const el = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const pad2 = (n) => String(n).padStart(2, "0");
  const reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const state = {
    config: null,
    ready: false,
    busy: false,
    mode: "text",
    seq: 0,
    expectedTextId: null,
    activeTextButton: null,
    previewUrl: null,
    previewName: "",
  };

  // 界面上的短标签只是方便现场演示；真正送入模型的仍是课程提供的完整 text。
  const TEXT_TAGS = {
    "T2I-01": "Naomi Watts · 艺术与纹身",
    "T2I-02": "Frosty Scoop · 冰淇淋",
    "T2I-03": "Mary Todd Lincoln · 老照片",
    "T2I-04": "Hatch · 母婴店橱窗",
    "T2I-05": "Airbnb · 湿地候鸟",
  };
  const IMAGE_LABELS = {
    "I2T-01": { name: "The Athletic 办公室", tag: "两位创始人 · 人物" },
    "I2T-02": { name: "Tucker 48 老式汽车", tag: "复古红车 · 户外" },
    "I2T-03": { name: "成都大熊猫", tag: "木台上休息 · 动物" },
    "I2T-04": { name: "米开朗基罗手稿", tag: "红粉笔画 · 艺术" },
    "I2T-05": { name: "画作修复现场", tag: "头戴设备 · 博物馆" },
  };
  // 这些自然短句是额外的自由输入示例；它们不是课程 cases.json 里的官方查询。
  const SHORT_QUERIES = [
    "a panda relaxing at a zoo",
    "a vintage car parked outdoors",
    "a bowl of colorful ice cream",
    "Michelangelo drawings at the Met",
    "a woman wearing a headset restoring a painting",
  ];
  const STARTER_QUERY = "a panda relaxing at a zoo";

  const ui = {
    studio: $("studio"),
    status: $("server-status"),
    statusText: $("status-text"),
    textarea: $("text-query"),
    counter: $("text-counter"),
    textGo: $("text-go"),
    examples: $("text-examples"),
    shortcuts: $("text-shortcuts"),
    dropzone: $("dropzone"),
    dropIdle: $("drop-idle"),
    dropPreview: $("drop-preview"),
    dropBusy: $("drop-busy"),
    previewImg: $("preview-img"),
    previewCaption: $("preview-caption"),
    fileInput: $("file-input"),
    imageExamples: $("image-examples"),
    results: $("result-section"),
    resultsHeading: $("results-heading"),
    hitBadge: $("hit-badge"),
    timingBadge: $("timing-badge"),
    errorBox: $("error-box"),
    errorTitle: $("error-box").querySelector("strong"),
    errorText: $("error-text"),
    loading: $("loading-box"),
    resultBody: $("result-body"),
    queryKicker: $("query-kicker"),
    queryDisplay: $("query-display"),
    resultsList: $("results-list"),
    scoreChart: $("score-chart"),
  };

  // ------------------------------ 网络 ------------------------------
  async function callApi(url, options) {
    let response;
    try {
      response = await fetch(url, options);
    } catch (_) {
      throw new Error("无法连接本地推理服务，请确认终端里的 app.py 仍在运行，然后刷新页面。");
    }
    const raw = await response.text();
    let data;
    try {
      data = JSON.parse(raw);
    } catch (_) {
      throw new Error(`服务返回了无法解析的响应（HTTP ${response.status}）。`);
    }
    if (!response.ok || data.ok === false) {
      throw new Error(data.error || `请求失败（HTTP ${response.status}）。`);
    }
    return data;
  }

  // ------------------------------ 状态与模式 ------------------------------
  function interactiveButtons() {
    return [...document.querySelectorAll(".example-chip, .shortcut, .gallery-card")];
  }

  function setBusy(busy, kind = "") {
    state.busy = busy;
    interactiveButtons().forEach((button) => { button.disabled = busy || !state.ready; });
    ui.textGo.disabled = busy || !state.ready;
    ui.textarea.disabled = busy;
    ui.fileInput.disabled = busy;
    ui.textGo.classList.toggle("is-loading", busy && kind === "text");
    ui.dropBusy.hidden = !(busy && kind === "upload");
    ui.dropzone.setAttribute("aria-busy", String(busy && kind === "upload"));
  }

  function setMode(mode, moveFocus = false) {
    state.mode = mode;
    ui.studio.dataset.mode = mode;
    const tabs = [...document.querySelectorAll(".tab")];
    tabs.forEach((tab) => {
      const active = tab.dataset.mode === mode;
      tab.classList.toggle("active", active);
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
      if (active && moveFocus) tab.focus();
    });
    $("panel-text").hidden = mode !== "text";
    $("panel-text").classList.toggle("active", mode === "text");
    $("panel-image").hidden = mode !== "image";
    $("panel-image").classList.toggle("active", mode === "image");
  }

  function autoGrow() {
    ui.textarea.style.height = "auto";
    const next = Math.min(Math.max(ui.textarea.scrollHeight + 2, 88), 230);
    ui.textarea.style.height = `${next}px`;
    ui.counter.textContent = `${ui.textarea.value.length} / 2000`;
  }

  function scrollToResults() {
    window.requestAnimationFrame(() => {
      ui.results.scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
    });
  }

  function showLoading(mode) {
    ui.results.hidden = false;
    ui.errorBox.hidden = true;
    ui.loading.hidden = false;
    ui.resultBody.hidden = true;
    ui.hitBadge.hidden = true;
    ui.timingBadge.hidden = true;
    ui.resultsHeading.textContent = mode === "text" ? "文搜图 · 正在检索…" : "图搜文 · 正在检索…";
    scrollToResults();
  }

  function showError(title, message) {
    ui.results.hidden = false;
    ui.loading.hidden = true;
    ui.resultBody.hidden = true;
    ui.errorBox.hidden = false;
    ui.errorTitle.textContent = title;
    ui.errorText.textContent = message;
    ui.hitBadge.hidden = true;
    ui.timingBadge.hidden = true;
    ui.resultsHeading.textContent = "检索没有完成";
    scrollToResults();
  }

  // ------------------------------ 初始化：样例与图库 ------------------------------
  function renderExamples(config) {
    ui.examples.replaceChildren();
    config.examples.text_to_image.forEach((item) => {
      const button = el("button", "example-chip");
      button.type = "button";
      button.dataset.caseId = item.case_id;
      button.dataset.query = item.query;
      button.title = `${item.case_id} · ${item.label}\n${item.query}`;
      button.setAttribute("aria-label", `精选验收样例 ${item.case_id}：${item.label}，点击检索`);
      button.append(el("span", "chip-code", item.case_id), el("span", "chip-label", TEXT_TAGS[item.case_id] || item.label));
      button.addEventListener("click", () => {
        if (state.busy) return;
        ui.examples.querySelectorAll(".example-chip").forEach((b) => b.classList.remove("active"));
        button.classList.add("active");
        state.activeTextButton = button;
        state.expectedTextId = item.expected_article_id;
        ui.shortcuts.querySelectorAll(".shortcut").forEach((b) => b.classList.remove("active"));
        ui.textarea.value = item.query;
        autoGrow();
        runTextSearch(item.query, item.expected_article_id);
      });
      ui.examples.append(button);
    });

    ui.shortcuts.replaceChildren();
    SHORT_QUERIES.forEach((query) => {
      const button = el("button", "shortcut", query);
      button.type = "button";
      button.dataset.query = query;
      button.title = "点击填入并检索（自由输入示例）";
      button.addEventListener("click", () => {
        if (state.busy) return;
        ui.shortcuts.querySelectorAll(".shortcut").forEach((b) => b.classList.remove("active"));
        button.classList.add("active");
        ui.examples.querySelectorAll(".example-chip").forEach((b) => b.classList.remove("active"));
        state.activeTextButton = null;
        state.expectedTextId = null;
        ui.textarea.value = query;
        autoGrow();
        runTextSearch(query, null);
      });
      ui.shortcuts.append(button);
    });
  }

  function renderImageExamples(config) {
    ui.imageExamples.replaceChildren();
    config.examples.image_to_text.forEach((item) => {
      const labels = IMAGE_LABELS[item.case_id] || { name: item.label, tag: "课程精选样例" };
      const button = el("button", "gallery-card");
      button.type = "button";
      button.dataset.caseId = item.case_id;
      button.dataset.index = String(item.index);
      button.title = `${item.label}\n点击用这张图检索 Top-5 图文描述`;
      button.setAttribute("aria-label", `精选样例 ${item.case_id}：${labels.name}，点击检索`);

      const thumb = el("span", "gallery-thumb");
      const image = el("img");
      image.src = item.image_url;
      image.alt = labels.name;
      image.draggable = false;
      thumb.append(image, el("span", "thumb-code", item.case_id));
      const meta = el("span", "gallery-meta");
      meta.append(el("span", "gallery-name", labels.name), el("span", "gallery-tag", labels.tag));
      button.append(thumb, meta);
      button.addEventListener("click", () => {
        if (state.busy) return;
        ui.imageExamples.querySelectorAll(".gallery-card").forEach((b) => b.classList.remove("active"));
        button.classList.add("active");
        clearPreview();
        runGallerySearch(item);
      });
      ui.imageExamples.append(button);
    });
  }

  async function init() {
    setBusy(true, "");
    ui.statusText.textContent = "正在加载 NumPy 模型与图库…";
    try {
      const config = await callApi("/api/bootstrap");
      state.config = config;
      state.ready = true;
      ui.status.classList.add("online");
      ui.status.classList.remove("offline");
      ui.statusText.textContent = "推理引擎已就绪 · CPU · NumPy";
      $("stat-gallery").textContent = String(config.gallery.length);
      $("footer-runtime").textContent = `${config.model} · Python ${config.runtime.python} · NumPy ${config.runtime.numpy} · Pillow ${config.runtime.pillow}`;
      renderExamples(config);
      renderImageExamples(config);
      ui.textarea.value = STARTER_QUERY;
      autoGrow();
      setBusy(false);
    } catch (error) {
      state.ready = false;
      ui.status.classList.add("offline");
      ui.statusText.textContent = "无法连接推理引擎";
      setBusy(true, "");
      showError("演示服务没有就绪", error.message);
    }
  }

  // ------------------------------ 文搜图 ------------------------------
  async function runTextSearch(query, expectedArticleId = null) {
    if (state.busy || !state.ready) return;
    const clean = query.trim();
    if (!clean) {
      showError("还没有输入描述", "请先输入一句英文描述，或点击一个精选演示语句。");
      ui.textarea.focus();
      return;
    }
    const seq = ++state.seq;
    setBusy(true, "text");
    showLoading("text");
    try {
      const data = await callApi("/api/search/text", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: clean, top_k: 5 }),
      });
      if (seq !== state.seq) return;
      renderResults(data, expectedArticleId);
    } catch (error) {
      if (seq === state.seq) showError("文搜图没有完成", error.message);
    } finally {
      if (seq === state.seq) {
        setBusy(false);
        ui.loading.hidden = true;
      }
    }
  }

  // ------------------------------ 图搜文 ------------------------------
  async function runGallerySearch(item) {
    if (state.busy || !state.ready) return;
    const seq = ++state.seq;
    setBusy(true, "gallery");
    showLoading("image");
    try {
      const data = await callApi("/api/search/image", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ index: item.index, top_k: 5 }),
      });
      if (seq !== state.seq) return;
      renderResults(data, item.expected_article_id);
    } catch (error) {
      if (seq === state.seq) showError("图搜文没有完成", error.message);
    } finally {
      if (seq === state.seq) {
        setBusy(false);
        ui.loading.hidden = true;
      }
    }
  }

  function clearPreview() {
    if (state.previewUrl) {
      URL.revokeObjectURL(state.previewUrl);
      state.previewUrl = null;
    }
    ui.previewImg.removeAttribute("src");
    ui.dropPreview.hidden = true;
    ui.dropIdle.hidden = false;
  }

  function handleFile(file) {
    if (!file || state.busy || !state.ready) return;
    const maxMb = state.config.notes.max_upload_mb;
    if (file.size === 0) {
      showError("这个文件是空的", "请选择一张正常的图片文件。");
      return;
    }
    if (file.size > maxMb * 1024 * 1024) {
      showError("图片过大", `这张图片有 ${(file.size / 1024 / 1024).toFixed(1)} MB，超过 ${maxMb} MB 上限，请换一张较小的图片。`);
      return;
    }
    const allowed = ["image/jpeg", "image/png", "image/webp", "image/bmp", "image/gif", "image/tiff", "image/jpg"];
    if (file.type && !allowed.includes(file.type)) {
      showError("暂不支持这种文件", "请选择 JPG / PNG / WEBP / BMP / GIF / TIFF 图片。");
      return;
    }
    ui.imageExamples.querySelectorAll(".gallery-card").forEach((b) => b.classList.remove("active"));
    if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
    state.previewUrl = URL.createObjectURL(file);
    state.previewName = file.name || "上传图片";
    ui.previewImg.src = state.previewUrl;
    ui.previewCaption.textContent = file.name || "上传图片";
    ui.dropIdle.hidden = true;
    ui.dropPreview.hidden = false;
    runUploadSearch(file);
  }

  async function runUploadSearch(file) {
    if (!state.ready) return;
    const seq = ++state.seq;
    setBusy(true, "upload");
    showLoading("image");
    try {
      // 直接把图片二进制作为请求体上传给本机服务；不用 base64，省内存也避免额外解码。
      const data = await callApi("/api/search/image", {
        method: "POST",
        headers: {
          "Content-Type": file.type || "application/octet-stream",
          "X-Filename": encodeURIComponent(file.name || "upload-image"),
          "X-Top-K": "5",
        },
        body: file,
      });
      if (seq !== state.seq) return;
      renderResults(data, null);
    } catch (error) {
      if (seq === state.seq) showError("图片检索没有完成", error.message);
    } finally {
      if (seq === state.seq) {
        setBusy(false);
        ui.loading.hidden = true;
      }
    }
  }

  // ------------------------------ 结果渲染 ------------------------------
  function formatLatency(ms) {
    if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`;
    return `${Math.max(1, Math.round(ms))} ms`;
  }

  function renderQuery(query) {
    ui.queryDisplay.replaceChildren();
    if (query.type === "text") {
      ui.queryKicker.textContent = "查询文本";
      ui.queryDisplay.textContent = `“${query.text}”`;
      return;
    }
    ui.queryKicker.textContent = query.type === "upload" ? "上传图片" : "查询图片";
    const wrap = el("div", "query-image-info");
    const thumb = el("img", "query-thumb");
    thumb.alt = "本次用于图搜文的查询图片";
    const meta = el("div", "query-image-meta");
    if (query.type === "gallery_image") {
      thumb.src = query.image_url;
      meta.append(
        el("strong", "", `图库图片 #${pad2(query.index + 1)}`),
        el("small", "", query.headline),
      );
    } else {
      thumb.src = state.previewUrl || "";
      meta.append(
        el("strong", "", query.filename),
        el("small", "", `${query.format} · ${query.width} × ${query.height} px · 只在本地处理`),
      );
    }
    wrap.append(thumb, meta);
    ui.queryDisplay.append(wrap);
  }

  function scorePercent(score, min, max) {
    if (max - min < 1e-9) return 100;
    return Math.max(3, ((score - min) / (max - min)) * 100);
  }

  function renderResults(data, expectedArticleId) {
    const isTextToImage = data.mode === "text_to_image";
    ui.loading.hidden = true;
    ui.errorBox.hidden = true;
    ui.resultBody.hidden = false;
    ui.resultsHeading.textContent = isTextToImage
      ? `文搜图 · Top-${data.top_k} 最相似图片`
      : `图搜文 · Top-${data.top_k} 最相似描述`;

    // 延迟：图库选择复用预计算向量，几乎瞬时；文本/自定义上传会现场做一次完整前向。
    ui.timingBadge.hidden = false;
    ui.timingBadge.textContent = data.query.type === "gallery_image"
      ? "复用预计算向量 · 即时排序"
      : `编码 + 排序 ${formatLatency(data.latency_ms)}`;

    ui.hitBadge.hidden = true;
    ui.hitBadge.className = "result-badge hit-badge";
    if (expectedArticleId) {
      const hit = data.ranking[0].article_id === expectedArticleId;
      ui.hitBadge.hidden = false;
      ui.hitBadge.classList.add(hit ? "hit" : "miss");
      ui.hitBadge.textContent = hit ? "✓ 精选样例 Top-1 命中" : "Top-1 与精选参考答案不同";
    } else if (data.query.type === "upload") {
      ui.hitBadge.hidden = false;
      ui.hitBadge.classList.add("neutral");
      ui.hitBadge.textContent = "自选图片 · 自由检索";
    }

    renderQuery(data.query);
    const scores = data.ranking.map((row) => row.score);
    const maxScore = Math.max(...scores);
    const minScore = Math.min(...scores);

    ui.resultsList.replaceChildren();
    data.ranking.forEach((row) => {
      const percent = scorePercent(row.score, minScore, maxScore);
      const card = el("article", "result-card");
      card.dataset.articleId = row.article_id;
      const media = el("div", "result-media");
      const img = el("img");
      img.src = row.image_url;
      img.alt = row.headline;
      img.loading = row.rank <= 2 ? "eager" : "lazy";
      img.decoding = "async";
      const badge = el("span", "rank-badge", `#${row.rank}`);
      badge.setAttribute("aria-label", `第 ${row.rank} 名`);
      media.append(img, badge);

      const main = el("div", "result-main");
      const topLine = el("div", "result-topline");
      topLine.append(
        el("span", "rank-word", row.rank === 1 ? "TOP 1 · 最相似" : `TOP ${row.rank}`),
        el("span", "candidate-id", `候选 #${pad2(row.index + 1)}`),
      );
      main.append(topLine, el("h3", "", row.headline), el("p", "result-caption", row.caption));

      const scoreCol = el("div", "result-score");
      scoreCol.append(el("span", "score-label", "余弦相似度"), el("strong", "", row.score.toFixed(4)), (() => {
        const bar = el("span", "score-bar");
        const fill = el("i");
        fill.style.width = `${percent}%`;
        bar.append(fill);
        return bar;
      })());
      card.append(media, main, scoreCol);
      ui.resultsList.append(card);
    });

    ui.scoreChart.replaceChildren();
    const fillTargets = [];
    data.ranking.forEach((row) => {
      const percent = scorePercent(row.score, minScore, maxScore);
      const line = el("div", "chart-row");
      const label = el("div", "chart-label");
      label.title = row.headline;
      label.append(el("span", "chart-rank", `#${pad2(row.rank)}`), el("span", "chart-text", row.headline));
      const track = el("div", "chart-track");
      const fill = el("div", "chart-fill");
      track.append(fill);
      fillTargets.push([fill, percent]);
      line.append(label, track, el("div", "chart-value", row.score.toFixed(4)));
      ui.scoreChart.append(line);
    });
    // 下一帧再设宽度，让 CSS transition 能看到从 0 到目标值的增长动画。
    window.requestAnimationFrame(() => {
      window.requestAnimationFrame(() => fillTargets.forEach(([fill, percent]) => { fill.style.width = `${percent}%`; }));
    });
  }

  // ------------------------------ 事件绑定 ------------------------------
  const tabs = [...document.querySelectorAll(".tab")];
  tabs.forEach((tab, index) => {
    tab.addEventListener("click", () => setMode(tab.dataset.mode, false));
    tab.addEventListener("keydown", (event) => {
      let next = null;
      if (event.key === "ArrowRight" || event.key === "ArrowDown") next = (index + 1) % tabs.length;
      else if (event.key === "ArrowLeft" || event.key === "ArrowUp") next = (index - 1 + tabs.length) % tabs.length;
      else if (event.key === "Home") next = 0;
      else if (event.key === "End") next = tabs.length - 1;
      if (next !== null) {
        event.preventDefault();
        setMode(tabs[next].dataset.mode, true);
      }
    });
  });

  ui.textGo.addEventListener("click", () => runTextSearch(ui.textarea.value, state.expectedTextId));
  ui.textarea.addEventListener("input", () => {
    if (state.activeTextButton && ui.textarea.value !== state.activeTextButton.dataset.query) {
      state.activeTextButton.classList.remove("active");
      state.activeTextButton = null;
      state.expectedTextId = null;
    }
    if (!state.activeTextButton) ui.shortcuts.querySelectorAll(".shortcut").forEach((b) => b.classList.remove("active"));
    autoGrow();
  });
  ui.textarea.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      runTextSearch(ui.textarea.value, state.expectedTextId);
    }
  });

  ui.dropzone.addEventListener("click", () => {
    if (state.busy || !state.ready) return;
    ui.fileInput.value = "";
    ui.fileInput.click();
  });
  ui.dropzone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      if (!state.busy && state.ready) {
        ui.fileInput.value = "";
        ui.fileInput.click();
      }
    }
  });
  ui.fileInput.addEventListener("change", () => {
    const file = ui.fileInput.files && ui.fileInput.files[0];
    if (file) handleFile(file);
  });
  ["dragenter", "dragover"].forEach((name) => {
    ui.dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      event.stopPropagation();
      if (!state.busy && state.ready) ui.dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "dragend"].forEach((name) => {
    ui.dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      ui.dropzone.classList.remove("dragover");
    });
  });
  ui.dropzone.addEventListener("drop", (event) => {
    event.preventDefault();
    event.stopPropagation();
    ui.dropzone.classList.remove("dragover");
    if (state.busy || !state.ready) return;
    const files = event.dataTransfer && event.dataTransfer.files;
    if (files && files.length) handleFile(files[0]);
  });

  window.addEventListener("resize", autoGrow);
  init();
})();
