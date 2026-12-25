// node tests/test_overlay.js — 用实际网页的播放头选择和插值逻辑回放，无需摄像头。
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const html = fs.readFileSync(path.join(__dirname, "../static/index.html"), "utf8");
const script = html.split("<script>")[1].split("</script>")[0];
new vm.Script(script);
const ctx = {modalCh: null, drawBoxesOn() {}, showDetoff() {}, clockOffset: 0, performance};
const planStart = script.indexOf("function playbackPlan(");
vm.runInNewContext(script.slice(planStart, script.indexOf("setInterval(manageBuffers", planStart)), ctx);
const start = script.indexOf("function frameIndex(");
vm.runInNewContext(script.slice(start, script.indexOf("setInterval(", start)), ctx);
function replay(xs, times, id = 1) {
  const tile = {mode: "h264", ch: 2, tracks: new Map(), detFrames: [], poseFrames: [], mediaClock: true};
  xs.forEach((x, i) => ctx.bufferOverlay(tile, {
    type: "det", mediaMs: times[i], ts: 999999 + i,
    boxes: x === null ? [] : [[Array.isArray(id) ? id[i] : id, x, .1, .1, .3, .9]],
  }));
  return t => {
    ctx.renderOverlays(tile, t);
    return [...tile.tracks.values()].map(b => b.x);
  };
}
const times = [0, 67, 133, 200, 267, 333, 400];
const motion = replay(times.map(t => .1 + .0003*t), times);
for (const t of [0, 25, 67, 91, 149, 200, 270, 360, 400]) {
  assert.ok(Math.abs(motion(t)[0] - (.1 + .0003*t)) < 1e-9, "匀速移动不得滞后");
}
const jitter = replay([.1, .106, .1, .106, .1, .106, .1], times);
assert.ok(Math.abs(jitter(67)[0] - .103) < 1e-9);
assert.equal(jitter(0)[0], .1);
assert.equal(jitter(333)[0], .106, "成熟轨迹沿用原坐标");
assert.deepEqual(jitter(-1), []);
assert.deepEqual(jitter(650), []);
const gap = replay([.1, .106, null, .1], times);
assert.equal(gap(67)[0], .106);
assert.deepEqual(gap(166), [], "不能填补空快照");
assert.equal(replay([.1, .106, .2], times, [1, 1, 2])(67)[0], .106);
assert.equal(replay([.1, .106, .2], [0, 67, 500])(67)[0], .106);

// JPEG 用图像帧头时间，不能再减去浏览器与服务端的时钟差。
const jpeg = {mode: "jpeg", ch: 16, tracks: new Map(), detFrames: [], poseFrames: [], mediaClock: false};
ctx.resetOverlays = t => { t.detFrames.length = t.poseFrames.length = 0; };
ctx.clockOffset = 12345;
for (const [i, x] of [.1, .106, .1].entries()) {
  const ts = 1700000000000 + 67*i;
  ctx.bufferOverlay(jpeg, {type: "det", ts, mediaMs: ts, boxes: [[1, x, .1, .1, .3, .9]]});
}
assert.equal(jpeg.mediaClock, true);
ctx.renderOverlays(jpeg, 1700000000067);
assert.ok(Math.abs(jpeg.tracks.get(1).x - .103) < 1e-9);
ctx.clockOffset = 0;

// CH02 抽查时视频尾部比最新检测快 2.447 秒。追帧时必须保留可用结果。
const end = 1036.980, latest = 1034.533;
const jump = ctx.playbackPlan(1031, end, 1031.05, 2, latest);
assert.ok(jump.seek <= latest - .34);
assert.ok(jump.seek >= end - 2 - 1.25);
assert.ok(ctx.playbackPlan(1031, end, 1034.44, 2, latest).rate < 1);
assert.equal(ctx.playbackPlan(1031, end, 1034.44, 2, null).rate, 1);
assert.equal(ctx.playbackPlan(1031, end, 1031.05, 2, null).seek, end - 2);
assert.equal(ctx.playbackPlan(1031, end, 1031.05, 2, latest-20).seek, undefined);
const video = {currentTime: 1034.44, playbackRate: 1, paused: false};
const tile = {video, mode: "h264", mediaClock: true, detFrames: [], poseFrames: [],
              sb: {buffered: {length: 1, start: () => 1031, end: () => end}}};
Object.assign(ctx, {tiles: [tile], latencyMs: 2000, mediaOffsetMs: 0});
ctx.bufferOverlay(tile, {type: "det", mediaMs: 1034533, boxes: []});
ctx.manageBuffers();
assert.ok(video.playbackRate < 1);
assert.equal(video.currentTime, 1034.44, "不应回放已经过的帧");
tile.lastDetAt -= 1300;
ctx.manageBuffers();
assert.equal(video.playbackRate, 1, "检测中断时视频继续正常播放");
console.log("视频时间、冷启动、匀速运动、断帧、换人和检测积压回归通过");
