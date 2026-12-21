// 真实 Chrome 冒烟测试：只用 Node 内置 WebSocket 直连 Chrome DevTools Protocol，无第三方依赖。
// 用法：先启动 app.py，再运行 `node tests/browser_smoke.mjs [url] [debug_port]`。
import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const baseUrl = process.argv[2] || "http://127.0.0.1:8000";
const debugPort = process.argv[3] || "9222";
const docsDir = path.resolve(here, "../docs");
const shotsDir = path.join(docsDir, "screenshots");
await fs.mkdir(shotsDir, { recursive: true });

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const targets = await (await fetch(`http://127.0.0.1:${debugPort}/json/list`)).json();
const target = targets.find((item) => item.type === "page");
if (!target) throw new Error("没有找到 Chrome 页面目标");

const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((resolve, reject) => {
  ws.addEventListener("open", resolve, { once: true });
  ws.addEventListener("error", reject, { once: true });
});

let nextId = 1;
const pending = new Map();
const waiters = [];
const consoleErrors = [];
ws.addEventListener("message", (event) => {
  const message = JSON.parse(event.data);
  if (message.id) {
    const entry = pending.get(message.id);
    if (!entry) return;
    pending.delete(message.id);
    if (message.error) entry.reject(new Error(`CDP ${entry.method}: ${message.error.message}`));
    else entry.resolve(message.result);
  } else {
    for (let i = waiters.length - 1; i >= 0; i -= 1) {
      if (waiters[i].method === message.method) {
        const waiter = waiters.splice(i, 1)[0];
        waiter.resolve(message.params);
      }
    }
    if (message.method === "Runtime.exceptionThrown") {
      consoleErrors.push(message.params.exceptionDetails.text || "Runtime exception");
    } else if (message.method === "Runtime.consoleAPICalled" && message.params.type === "error") {
      consoleErrors.push(message.params.args.map((arg) => arg.value ?? arg.description).join(" "));
    } else if (message.method === "Log.entryAdded" && message.params.entry.level === "error") {
      consoleErrors.push(message.params.entry.text);
    }
  }
});

function send(method, params = {}) {
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject, method });
    ws.send(JSON.stringify({ id, method, params }));
  });
}

async function evaluate(expression) {
  const response = await send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
  if (response.exceptionDetails) throw new Error(`页面脚本异常：${response.exceptionDetails.text}`);
  return response.result.value;
}

async function waitFor(expression, label, timeout = 60000) {
  const deadline = Date.now() + timeout;
  while (Date.now() < deadline) {
    if (await evaluate(`Boolean(${expression})`)) return;
    await sleep(150);
  }
  throw new Error(`等待超时：${label}`);
}

async function navigate(url) {
  const loaded = new Promise((resolve) => waiters.push({ method: "Page.loadEventFired", resolve }));
  await send("Page.navigate", { url });
  await Promise.race([loaded, sleep(15000)]);
  await waitFor("document.querySelector('#server-status')?.classList.contains('online') && !document.querySelector('#text-go').disabled", "前端初始化完成");
}

async function screenshot(name, fullPage = true) {
  // 结果出现时页面会平滑滚动；截整页前先回到顶部，避免 position:sticky 的顶栏被画在页面中间。
  await evaluate("window.scrollTo(0, 0)");
  await sleep(250);
  const params = { format: "png" };
  if (fullPage) {
    const { cssContentSize } = await send("Page.getLayoutMetrics");
    params.captureBeyondViewport = true;
    params.clip = { x: 0, y: 0, width: Math.ceil(cssContentSize.width), height: Math.ceil(cssContentSize.height), scale: 1 };
  }
  const result = await send("Page.captureScreenshot", params);
  const file = path.join(shotsDir, name);
  await fs.writeFile(file, Buffer.from(result.data, "base64"));
  return file;
}

const snapshots = {};
const checks = [];
function check(name, condition, detail = "") {
  checks.push({ name, pass: Boolean(condition), detail });
  if (!condition) throw new Error(`检查失败：${name} ${detail}`);
}

await send("Page.enable");
await send("Runtime.enable");
await send("Log.enable");
await send("DOM.enable");
await send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 1000, deviceScaleFactor: 1, mobile: false });

// 1) 首屏
await navigate(baseUrl);
const initial = await evaluate(`({
  title: document.title,
  status: document.querySelector('#status-text').textContent,
  gallery: document.querySelectorAll('.gallery-card').length,
  examples: document.querySelectorAll('.example-chip').length,
  shortcuts: document.querySelectorAll('.shortcut').length,
  starter: document.querySelector('#text-query').value,
  footer: document.querySelector('#footer-runtime').textContent,
  horizontalOverflow: document.documentElement.scrollWidth > innerWidth + 1
})`);
check("首屏标题", initial.title.includes("OpenCLIP"), initial.title);
check("引擎在线", initial.status.includes("已就绪"), initial.status);
check("5 个图库卡片", initial.gallery === 5);
check("5 个官方文本样例", initial.examples === 5);
check("5 个自由短句", initial.shortcuts === 5);
check("桌面无横向溢出", !initial.horizontalOverflow);
snapshots.initial = initial;
await screenshot("01-home.png");

// 2) 默认自由短句：文搜图
await evaluate("document.querySelector('#text-go').click()");
await waitFor("!document.querySelector('#result-body').hidden && document.querySelector('#loading-box').hidden && document.querySelector('#results-heading').textContent.startsWith('文搜图')", "文搜图结果");
await waitFor("[...document.querySelectorAll('.result-card img')].every(img => img.complete && img.naturalWidth > 0)", "五张结果图片加载完成", 15000);
const panda = await evaluate(`({
  heading: document.querySelector('#results-heading').textContent,
  timing: document.querySelector('#timing-badge').textContent,
  query: document.querySelector('#query-display').textContent,
  firstId: document.querySelector('.result-card').dataset.articleId,
  firstHeadline: document.querySelector('.result-card h3').textContent,
  cards: [...document.querySelectorAll('.result-card')].map(c => ({
    id: c.dataset.articleId, headline: c.querySelector('h3').textContent,
    score: c.querySelector('.result-score strong').textContent,
    imageLoaded: c.querySelector('img').complete && c.querySelector('img').naturalWidth > 0
  })),
  chartRows: document.querySelectorAll('.chart-row').length
})`);
check("自由短句返回 5 条", panda.cards.length === 5 && panda.chartRows === 5);
check("冰箱里的熊猫排第一", panda.cards[0].headline.includes("Chengdu"), panda.cards[0].headline);
check("结果图片已加载", panda.cards.every((card) => card.imageLoaded));
snapshots.textSearch = panda;
await screenshot("02-text-search.png");

// 3) 精选 T2I-02：应显示 Top-1 命中徽章
const config = await evaluate("fetch('/api/bootstrap').then(r => r.json())");
const expectedT2I = config.examples.text_to_image.find((item) => item.case_id === "T2I-02").expected_article_id;
await evaluate("document.querySelector('.example-chip[data-case-id=\"T2I-02\"]').click()");
await waitFor(`!document.querySelector('#result-body').hidden && document.querySelector('#loading-box').hidden && document.querySelector('.result-card')?.dataset.articleId === ${JSON.stringify(expectedT2I)}`, "精选 T2I-02 命中");
const curatedText = await evaluate(`({
  badge: document.querySelector('#hit-badge').textContent,
  hitClass: document.querySelector('#hit-badge').classList.contains('hit'),
  id: document.querySelector('.result-card').dataset.articleId,
  score: document.querySelector('.result-score strong').textContent,
  queryLength: document.querySelector('#text-query').value.length
})`);
check("精选 T2I-02 Top-1 命中", curatedText.hitClass && curatedText.badge.includes("命中"), JSON.stringify(curatedText));
snapshots.curatedText = curatedText;

// 4) 刷新后切到图搜文标签，检查初始界面
await navigate(baseUrl);
await evaluate("document.querySelector('.tab[data-mode=\"image\"]').click()");
await waitFor("!document.querySelector('#panel-image').hidden", "图搜文面板");
const imageTab = await evaluate(`({ selected: document.querySelector('#tab-image').getAttribute('aria-selected'), cards: document.querySelectorAll('.gallery-card').length })`);
check("图搜文标签切换", imageTab.selected === "true" && imageTab.cards === 5);
await screenshot("03-image-tab.png");

// 5) 点击图库中的熊猫卡片：图搜文 Top-5
const expectedI2T = config.examples.image_to_text.find((item) => item.case_id === "I2T-03").expected_article_id;
await evaluate("document.querySelector('.gallery-card[data-case-id=\"I2T-03\"]').click()");
await waitFor(`!document.querySelector('#result-body').hidden && document.querySelector('#loading-box').hidden && document.querySelector('.result-card')?.dataset.articleId === ${JSON.stringify(expectedI2T)}`, "图搜文结果");
const gallerySearch = await evaluate(`({
  heading: document.querySelector('#results-heading').textContent,
  badge: document.querySelector('#hit-badge').textContent,
  timing: document.querySelector('#timing-badge').textContent,
  kicker: document.querySelector('#query-kicker').textContent,
  firstId: document.querySelector('.result-card').dataset.articleId,
  firstHeadline: document.querySelector('.result-card h3').textContent,
  cards: [...document.querySelectorAll('.result-card')].map(c => ({ id: c.dataset.articleId, score: c.querySelector('.result-score strong').textContent }))
})`);
check("图搜文返回 5 条", gallerySearch.cards.length === 5);
check("熊猫图搜回自己的描述", gallerySearch.cards[0].id === expectedI2T && gallerySearch.firstHeadline.includes("Chengdu"));
check("图库复用预计算向量", gallerySearch.timing.includes("复用预计算"));
snapshots.gallerySearch = gallerySearch;
await screenshot("04-image-search.png");

// 6) 真实上传：通过 CDP 给隐藏 file input 塞一张课程图片，再触发 change
const uploadImage = path.resolve(here, "../../../project4/student/project4-multimodal-student/demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg");
await fs.access(uploadImage);
const root = await send("DOM.getDocument", { depth: 1 });
const fileNode = await send("DOM.querySelector", { nodeId: root.root.nodeId, selector: "#file-input" });
await send("DOM.setFileInputFiles", { files: [uploadImage], nodeId: fileNode.nodeId });
await evaluate("document.querySelector('#file-input').dispatchEvent(new Event('change', { bubbles: true }))");
await waitFor("!document.querySelector('#result-body').hidden && document.querySelector('#loading-box').hidden && document.querySelector('#query-kicker').textContent === '上传图片'", "上传图片检索结果", 90000);
const uploadResult = await evaluate(`({
  heading: document.querySelector('#results-heading').textContent,
  badge: document.querySelector('#hit-badge').textContent,
  timing: document.querySelector('#timing-badge').textContent,
  kicker: document.querySelector('#query-kicker').textContent,
  meta: document.querySelector('.query-image-meta strong')?.textContent,
  previewVisible: !document.querySelector('#drop-preview').hidden,
  previewLoaded: document.querySelector('#preview-img').naturalWidth > 0,
  firstId: document.querySelector('.result-card').dataset.articleId,
  firstHeadline: document.querySelector('.result-card h3').textContent,
  scores: [...document.querySelectorAll('.result-score strong')].map(el => el.textContent)
})`);
check("上传图片有预览", uploadResult.previewVisible && uploadResult.previewLoaded);
check("上传的熊猫图排第一", uploadResult.firstHeadline.includes("Chengdu"), JSON.stringify(uploadResult));
check("上传检索 5 条分数", uploadResult.scores.length === 5, JSON.stringify(uploadResult.scores));
snapshots.uploadSearch = uploadResult;
await screenshot("05-upload-search.png");

// 7) 空文本的友好错误提示
await evaluate(`(() => {
  document.querySelector('.tab[data-mode="text"]').click();
  const el = document.querySelector('#text-query');
  el.value = '   ';
  el.dispatchEvent(new Event('input', { bubbles: true }));
  document.querySelector('#text-go').click();
})()`);
await waitFor("!document.querySelector('#error-box').hidden", "空输入错误提示");
const emptyError = await evaluate("({title: document.querySelector('#error-box strong').textContent, message: document.querySelector('#error-text').textContent})");
check("空输入有中文提示", emptyError.title.includes("还没有输入描述") && emptyError.message.length > 0);
snapshots.emptyError = emptyError;

// 8) 手机尺寸：无横向溢出，首屏可读
await send("Emulation.setDeviceMetricsOverride", { width: 390, height: 844, deviceScaleFactor: 1, mobile: true });
await navigate(baseUrl);
const mobile = await evaluate(`({
  width: innerWidth, scrollWidth: document.documentElement.scrollWidth,
  status: document.querySelector('#status-text').textContent,
  galleryCards: document.querySelectorAll('.gallery-card').length,
  textareaHeight: Math.round(document.querySelector('#text-query').getBoundingClientRect().height)
})`);
check("手机无横向溢出", mobile.scrollWidth <= mobile.width + 1, JSON.stringify(mobile));
check("手机端完成初始化", mobile.status.includes("已就绪") && mobile.galleryCards === 5);
snapshots.mobile = mobile;
await screenshot("06-mobile-home.png");
await evaluate("document.querySelector('.tab[data-mode=\"image\"]').click()");
await waitFor("!document.querySelector('#panel-image').hidden", "手机图搜文面板");
const mobileImage = await evaluate("({ width: innerWidth, scrollWidth: document.documentElement.scrollWidth, cards: document.querySelectorAll('.gallery-card').length })");
check("手机图搜文面板无横向溢出", mobileImage.scrollWidth <= mobileImage.width + 1 && mobileImage.cards === 5, JSON.stringify(mobileImage));
snapshots.mobileImage = mobileImage;
await screenshot("07-mobile-image-tab.png");

await send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 1000, deviceScaleFactor: 1, mobile: false });
check("浏览器控制台无报错", consoleErrors.length === 0, consoleErrors.join(" | "));
await fs.writeFile(path.join(docsDir, "smoke-report.json"), JSON.stringify({ checkedAt: new Date().toISOString(), url: baseUrl, checks, snapshots, consoleErrors }, null, 2));
console.log(JSON.stringify({ checks: checks.length, passed: checks.filter((c) => c.pass).length, snapshots, consoleErrors }, null, 2));
ws.close();
