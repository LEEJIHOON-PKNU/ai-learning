"""Step 6: Compile ultra-clean, zero-CDN offline 3D Steelworks Digital Twin web app (index.html).

Minimal 3-part layout:
  1. Slim Top Bar + 3 Big Hero KPI Cards
  2. Center Hero: Side-by-Side 3D Simulation (Overhead Top-Down Default View + Intuitive Turntable Drag
     + NVIDIA Isaac Sim 5.0 RTX Tab) + Compact 3-Column Live Telemetry Strip (Power, Sway, Polar Radar)
  3. Bottom Compact 5-Row Comparison Table ONLY (Zero ROI simulator, zero EDA/prose clutter)
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from config import (
    ANIM_DIR,
    BRIDGE_Z,
    COIL_LENGTH,
    COIL_RADIUS,
    HALL_X,
    HALL_Y,
    OBSTACLES,
    OUTPUTS_DIR,
    PLANT_PEAK_CAP_KW,
    PROJECT_DIR,
)

# Minimal valid 1x1 GIF89a & 1x1 PNG used ONLY during `--mock-test` to verify base64 RTX embedding
_TINY_GIF_BYTES = base64.b64decode("R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7")
_TINY_PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SteelCrane-IsaacRL — 광양 대우스틸 3D 크레인 강화학습</title>
<style>
  :root {
    --bg: #060b16;
    --surface: #0c1426;
    --surface2: #111c34;
    --border: rgba(148, 163, 184, 0.16);
    --border-strong: rgba(148, 163, 184, 0.28);
    --text: #f1f5f9;
    --muted: #94a3b8;
    --cyan: #22d3ee;
    --amber: #f59e0b;
    --green: #22c55e;
    --red: #ef4444;
    --nvidia: #76b900;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: 'Pretendard', 'Apple SD Gothic Neo', 'Malgun Gothic', 'Segoe UI', system-ui, -apple-system, sans-serif;
    background: radial-gradient(ellipse at 50% -10%, #101e3b 0%, var(--bg) 55%);
    color: var(--text);
    line-height: 1.5;
    word-break: keep-all;
    -webkit-font-smoothing: antialiased;
  }
  .wrap {
    max-width: 1460px;
    margin: 0 auto;
    padding: 16px 20px 32px;
  }

  /* 1. Slim Top Bar + 3 Big Hero KPIs */
  .topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    flex-wrap: wrap;
    margin-bottom: 16px;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 12px;
  }
  .logo {
    width: 36px;
    height: 36px;
    border-radius: 10px;
    background: linear-gradient(135deg, var(--nvidia), var(--cyan));
    color: #050914;
    font-weight: 900;
    font-size: 15px;
    display: grid;
    place-items: center;
  }
  .brand h1 {
    font-size: 20px;
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.2;
  }
  .brand p {
    font-size: 12.5px;
    color: var(--muted);
  }
  .gpu-badge {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 6px 13px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
    color: #bef264;
    background: rgba(118, 185, 0, 0.14);
    border: 1px solid rgba(118, 185, 0, 0.42);
  }
  .gpu-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--nvidia);
    box-shadow: 0 0 8px var(--nvidia);
  }

  .hero-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 14px;
    margin-bottom: 18px;
  }
  @media (max-width: 840px) { .hero-grid { grid-template-columns: 1fr; } }
  .kpi-card {
    background: linear-gradient(180deg, rgba(17, 28, 52, 0.88), rgba(12, 20, 38, 0.96));
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 16px 20px;
    position: relative;
    overflow: hidden;
  }
  .kpi-card::before {
    content: '';
    position: absolute;
    left: 0; right: 0; top: 0;
    height: 3px;
    background: var(--cyan);
  }
  .kpi-card.green::before { background: var(--green); }
  .kpi-card.amber::before { background: var(--amber); }
  .kpi-label {
    font-size: 12.5px;
    font-weight: 700;
    color: var(--muted);
  }
  .kpi-value {
    font-size: clamp(24px, 2.5vw, 31px);
    font-weight: 800;
    letter-spacing: -0.03em;
    font-variant-numeric: tabular-nums;
    margin: 4px 0 2px;
  }
  .kpi-sub {
    font-size: 12.5px;
    color: var(--muted);
    font-weight: 600;
    font-variant-numeric: tabular-nums;
  }

  /* 2. Side-by-Side Single-Screen Cockpit Grid */
  .cockpit-grid {
    display: grid;
    grid-template-columns: minmax(0, 2.08fr) minmax(320px, 1fr);
    gap: 14px;
    align-items: stretch;
    margin-bottom: 16px;
  }
  @media (max-width: 1120px) {
    .cockpit-grid { grid-template-columns: 1fr; }
  }
  .stage-shell {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 14px 16px 14px;
    box-shadow: 0 18px 42px rgba(0, 0, 0, 0.34);
    display: flex;
    flex-direction: column;
  }
  .telemetry-col {
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .stage-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
    margin-bottom: 14px;
  }
  .seg-tabs {
    display: inline-flex;
    padding: 4px;
    gap: 4px;
    border-radius: 11px;
    background: rgba(6, 11, 22, 0.85);
    border: 1px solid var(--border);
  }
  .seg-btn {
    border: none;
    background: transparent;
    color: var(--muted);
    font-family: inherit;
    font-size: 13px;
    font-weight: 700;
    padding: 7px 14px;
    border-radius: 8px;
    cursor: pointer;
    transition: 0.15s;
  }
  .seg-btn:hover { color: var(--text); }
  .seg-btn.active { background: var(--cyan); color: #050914; }
  .seg-btn.rtx.active { background: var(--nvidia); color: #050914; }

  .scenario-pills {
    display: flex;
    gap: 7px;
    flex-wrap: wrap;
  }
  .pill-btn {
    font-family: inherit;
    font-size: 12.5px;
    font-weight: 700;
    padding: 6px 13px;
    border-radius: 999px;
    border: 1px solid var(--border-strong);
    background: var(--surface2);
    color: var(--muted);
    cursor: pointer;
    transition: 0.15s;
  }
  .pill-btn:hover { color: var(--text); border-color: rgba(34, 211, 238, 0.5); }
  .pill-btn.active {
    background: rgba(34, 211, 238, 0.16);
    color: var(--cyan);
    border-color: var(--cyan);
  }
  .hidden { display: none !important; }

  /* Side-by-Side 3D Viewports */
  .sim-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
  }
  @media (max-width: 900px) { .sim-grid { grid-template-columns: 1fr; } }
  .viewport {
    position: relative;
    background: #060b16;
    border: 1px solid var(--border);
    border-radius: 14px;
    overflow: hidden;
    transition: border-color 0.2s, box-shadow 0.2s;
  }
  .viewport.ours { border-color: rgba(34, 211, 238, 0.42); }
  .viewport.breach {
    border-color: rgba(239, 68, 68, 0.85);
    box-shadow: 0 0 22px rgba(239, 68, 68, 0.22);
  }
  .vp-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 9px 14px;
    background: rgba(12, 20, 38, 0.92);
    border-bottom: 1px solid var(--border);
    font-size: 13.5px;
    font-weight: 800;
  }
  .vp-cycle {
    font-size: 12px;
    font-weight: 700;
    padding: 2px 9px;
    border-radius: 999px;
    font-variant-numeric: tabular-nums;
  }
  .vp-cycle.base { background: rgba(245, 158, 11, 0.14); color: var(--amber); }
  .vp-cycle.ours { background: rgba(34, 211, 238, 0.14); color: var(--cyan); }
  .vp-canvas {
    width: 100%;
    height: 440px;
    display: block;
    cursor: grab;
    touch-action: none;
  }
  .vp-canvas:active { cursor: grabbing; }

  .vp-overlay {
    position: absolute;
    left: 12px;
    top: 50px;
    pointer-events: none;
    background: rgba(6, 11, 22, 0.82);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 10px;
    padding: 8px 12px;
    font-size: 12.5px;
    font-weight: 700;
    line-height: 1.6;
    font-variant-numeric: tabular-nums;
  }
  .vp-overlay span.lbl { color: var(--muted); font-weight: 600; margin-right: 6px; }
  .vp-status {
    position: absolute;
    right: 12px;
    top: 50px;
    pointer-events: none;
    padding: 5px 11px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 800;
    border: 1px solid;
    backdrop-filter: blur(8px);
  }
  .vp-hint {
    position: absolute;
    right: 10px;
    bottom: 8px;
    pointer-events: none;
    font-size: 11px;
    color: rgba(148, 163, 184, 0.72);
    background: rgba(6, 11, 22, 0.62);
    padding: 2px 8px;
    border-radius: 999px;
  }

  /* Simple Playback Bar */
  .playbar {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
    margin-top: 12px;
    padding: 8px 12px;
    border-radius: 12px;
    background: rgba(6, 11, 22, 0.72);
    border: 1px solid var(--border);
  }
  .ctrl-btn {
    font-family: inherit;
    font-size: 12.5px;
    font-weight: 700;
    padding: 7px 13px;
    border-radius: 9px;
    border: 1px solid var(--border-strong);
    background: var(--surface2);
    color: var(--text);
    cursor: pointer;
    transition: 0.15s;
  }
  .ctrl-btn:hover { background: #1a2a4d; }
  .ctrl-btn.primary { background: var(--cyan); color: #050914; border-color: var(--cyan); }
  .ctrl-btn.primary:hover { filter: brightness(1.08); }
  input[type=range] {
    flex: 1;
    min-width: 160px;
    accent-color: var(--cyan);
    cursor: pointer;
  }
  .time-lbl {
    font-size: 13px;
    font-weight: 800;
    color: var(--cyan);
    font-variant-numeric: tabular-nums;
    min-width: 104px;
    text-align: right;
  }

  /* Right Telemetry Stack (3 Live Graphs Visible Simultaneously) */
  .scope-card {
    flex: 1;
    display: flex;
    flex-direction: column;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 10px 12px 10px;
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.28);
  }
  .scope-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    margin-bottom: 6px;
    font-size: 12.5px;
    font-weight: 800;
    color: var(--text);
  }
  .scope-tag {
    font-size: 10.5px;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 999px;
    background: rgba(148, 163, 184, 0.12);
    color: var(--muted);
    white-space: nowrap;
  }
  .scope-tag.red { background: rgba(239, 68, 68, 0.14); color: #f87171; }
  .scope-tag.green { background: rgba(34, 197, 94, 0.14); color: #4ade80; }
  .scope-canvas {
    width: 100%;
    flex: 1;
    min-height: 148px;
    height: 156px;
    display: block;
    border-radius: 10px;
    background: #070d1b;
  }

  /* RTX Tab Panel */
  .rtx-panel {
    background: #060b16;
    border: 1px solid rgba(118, 185, 0, 0.36);
    border-radius: 14px;
    padding: 14px;
  }
  .rtx-img {
    display: block;
    width: 100%;
    height: auto;
    max-height: 520px;
    object-fit: contain;
    border-radius: 10px;
    background: #04070f;
  }
  .rtx-caption {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
    margin-top: 10px;
    font-size: 12.5px;
    color: var(--muted);
  }
  .rtx-empty {
    padding: 40px 20px;
    text-align: center;
    color: var(--muted);
    font-size: 13.5px;
  }
  .rtx-empty strong {
    display: block;
    font-size: 15.5px;
    color: #bef264;
    margin-bottom: 6px;
  }

  /* 3. Bottom Compact 5-Row Comparison Table ONLY */
  .table-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 18px 22px;
    overflow-x: auto;
  }
  .card-title {
    font-size: 15.5px;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin-bottom: 10px;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 14px;
    font-variant-numeric: tabular-nums;
  }
  th, td {
    padding: 11px 12px;
    border-bottom: 1px solid var(--border);
    text-align: right;
  }
  th:first-child, td:first-child { text-align: left; }
  th {
    font-size: 12.5px;
    font-weight: 700;
    color: var(--muted);
  }
  th.ours-col { color: var(--cyan); }
  tr:last-child td { border-bottom: none; }
  td.ours-val { font-weight: 800; color: var(--text); }
  td.good { font-weight: 800; color: var(--green); }
  td.neutral { font-weight: 700; color: var(--muted); }
</style>
</head>
<body>

<div class="wrap">
  <!-- 1. SLIM TOP BAR + 3 BIG KPI CARDS -->
  <header class="topbar">
    <div class="brand">
      <div class="logo">SC</div>
      <div>
        <h1>SteelCrane-IsaacRL</h1>
        <p>광양 대우스틸 (DAEWOO Steel Co. Ltd., UCI #851) 3D 크레인 강화학습</p>
      </div>
    </div>
    <div class="gpu-badge">
      <span class="gpu-dot"></span>
      <span id="gpu-badge-text">NVIDIA RTX GPU</span>
    </div>
  </header>

  <section class="hero-grid" id="hero-kpis"></section>

  <!-- 2. COCKPIT HERO — LEFT: 3D STAGE + PLAYBAR | RIGHT: 3 LIVE GRAPHS STACKED -->
  <section class="cockpit-grid">
    <div class="stage-shell">
      <div class="stage-topbar">
        <div class="seg-tabs">
          <button class="seg-btn active" id="tab-sim">실시간 3D 좌우 비교</button>
          <button class="seg-btn rtx" id="tab-rtx">NVIDIA Isaac Sim 5.0 RTX 실사 렌더링</button>
        </div>
        <div class="scenario-pills" id="scenario-pills"></div>
      </div>

      <!-- TAB A: INTERACTIVE 3D SIDE-BY-SIDE -->
      <div id="panel-sim">
        <div class="sim-grid">
          <div class="viewport" id="wrap-left">
            <div class="vp-head">
              <span style="color:var(--amber)">기존 표준 LQR</span>
              <span class="vp-cycle base" id="left-cycle-pill">--초</span>
            </div>
            <canvas id="canvas-left" class="vp-canvas"></canvas>
            <div class="vp-overlay" id="hud-left"></div>
            <div class="vp-status" id="badge-left">안전 이송 중</div>
            <div class="vp-hint">드래그 회전 · 휠 확대</div>
          </div>

          <div class="viewport ours" id="wrap-right">
            <div class="vp-head">
              <span style="color:var(--cyan)">우리 강화학습 AI</span>
              <span class="vp-cycle ours" id="right-cycle-pill">--초</span>
            </div>
            <canvas id="canvas-right" class="vp-canvas"></canvas>
            <div class="vp-overlay" id="hud-right"></div>
            <div class="vp-status" id="badge-right">안전 이송 중</div>
            <div class="vp-hint">좌우 동시 시점 회전</div>
          </div>
        </div>

        <div class="playbar">
          <button id="btn-play" class="ctrl-btn primary">⏸ 일시정지</button>
          <button id="btn-restart" class="ctrl-btn">↺ 처음부터</button>
          <button id="btn-reset-cam" class="ctrl-btn">⌖ 시점 초기화</button>
          <input type="range" id="scrubber" min="0" max="100" value="0" step="1" />
          <div class="time-lbl" id="time-readout">0.0초 / 0.0초</div>
        </div>
      </div>

      <!-- TAB B: NVIDIA ISAAC SIM 5.0 RTX RENDER -->
      <div id="panel-rtx" class="hidden">
        <div class="rtx-panel" id="rtx-stage-body"></div>
      </div>
    </div>

    <!-- RIGHT TELEMETRY COLUMN: ALL 3 LIVE GRAPHS STACKED VERTICALLY -->
    <aside class="telemetry-col">
      <div class="scope-card">
        <div class="scope-head">
          <span>⚡ 실시간 공장 총전력 vs 500kW</span>
          <span class="scope-tag red">상한 500kW</span>
        </div>
        <canvas id="scope-power" class="scope-canvas"></canvas>
      </div>
      <div class="scope-card">
        <div class="scope-head">
          <span>📐 코일 흔들림 각도 (°)</span>
          <span class="scope-tag green">착지 허용 1.5°</span>
        </div>
        <canvas id="scope-sway" class="scope-canvas"></canvas>
      </div>
      <div class="scope-card">
        <div class="scope-head">
          <span>🎯 흔들림 위상 레이더 (앞뒤·좌우)</span>
          <span class="scope-tag">주황 LQR · 시안 AI</span>
        </div>
        <canvas id="scope-polar" class="scope-canvas"></canvas>
      </div>
    </aside>
  </section>

  <!-- 3. BOTTOM COMPACT 5-ROW COMPARISON TABLE ONLY -->
  <section class="table-card">
    <h2 class="card-title">핵심 성능 비교 (광양 대우스틸 미학습 11월–12월 2,048회)</h2>
    <table id="summary-table"></table>
  </section>
</div>

<script id="appDataJson" type="application/json">__APP_DATA_JSON__</script>
<script>
const APP_DATA = JSON.parse(document.getElementById('appDataJson').textContent);

const CTRL_BASE = 'safe_lqr';
const CTRL_OURS = 'ppo_eco_safe';
const HALL = APP_DATA.hall;
const OBS = APP_DATA.eval.obstacles || [];
const PEAK_CAP = Number(APP_DATA.eval.peak_cap_kw || 500.0);

const SCENARIO_KO = {
  maximum_onpeak: '주간 최대부하 385kW · 20톤',
  medium_midpeak: '주간 중간부하 199kW · 15톤',
};

const RAW_SCENARIOS = APP_DATA.eval.scenarios || [];
const CLEAN_SCENARIOS = (() => {
  const daytime = RAW_SCENARIOS.filter(s => s.id === 'maximum_onpeak' || s.id === 'medium_midpeak');
  return daytime.length ? daytime : RAW_SCENARIOS;
})();

let curScIdx = 0;
let playing = true;
let playFrameFloat = 0;
let lastTs = null;
let activeTab = 'sim';

// Default Initial View: Front-Left Upper 3/4 View (pickup clearly left-foreground, lifting height Z dramatic, target right-background)
const DEFAULT_CAM = { yaw: 0.58, pitch: 0.54, zoom: 1.06 };
const cam = { yaw: DEFAULT_CAM.yaw, pitch: DEFAULT_CAM.pitch, zoom: DEFAULT_CAM.zoom, dragging: false, lastX: 0, lastY: 0 };

function getCurScenario() { return CLEAN_SCENARIOS[curScIdx]; }
function getLeftTraj() { return getCurScenario().trajectories[CTRL_BASE]; }
function getRightTraj() { return getCurScenario().trajectories[CTRL_OURS]; }
function getMaxFrames() { return Math.max(getLeftTraj().frames.length, getRightTraj().frames.length); }

function getBenchPair() {
  const bm = {};
  (APP_DATA.eval.benchmarks || []).forEach(b => { bm[b.controller] = b; });
  return { base: bm[CTRL_BASE], rl: bm[CTRL_OURS] };
}

// ============================================================
// RIGHT-HANDED 3D CAMERA PROJECTION (True Depth + Natural Turntable)
// ============================================================
function project3D(wx, wy, wz, W, H) {
  const cx = HALL.x * 0.5, cy = HALL.y * 0.5, cz = HALL.bridge_z * 0.42;
  const x = wx - cx, y = wy - cy, z = wz - cz;

  const cyaw = Math.cos(cam.yaw), syaw = Math.sin(cam.yaw);
  const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);

  // Rotate world around vertical Z axis (yaw=0 -> West left, East right, North away)
  const rx = x * cyaw - y * syaw;
  const ry = x * syaw + y * cyaw;
  const rz = z;

  // Elevation pitch from horizontal (0) to straight top-down (pi/2)
  const camX = rx;
  const camY = ry * sp + rz * cp;
  const camZ = ry * cp - rz * sp; // positive = farther into screen

  const dist = 52.0 / cam.zoom;
  const depth = Math.max(8.0, dist + camZ);
  const fov = Math.min(W * 1.02, H * 1.38);
  const scale = fov / depth;
  return {
    sx: W * 0.5 + camX * scale,
    sy: H * 0.52 - camY * scale,
    depth,
    scale,
  };
}

function shadeHex(hex, factor) {
  const c = hex.replace('#', '');
  const r = Math.min(255, Math.max(0, Math.round(parseInt(c.slice(0, 2), 16) * factor)));
  const g = Math.min(255, Math.max(0, Math.round(parseInt(c.slice(2, 4), 16) * factor)));
  const b = Math.min(255, Math.max(0, Math.round(parseInt(c.slice(4, 6), 16) * factor)));
  return `rgb(${r},${g},${b})`;
}

function buildBoxFaces(x0, x1, y0, y1, z0, z1, baseHex, alpha, label) {
  const pts = [
    [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
    [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
  ];
  const faces = [
    { idx: [4, 5, 6, 7], shade: 1.15, isTop: true },
    { idx: [0, 1, 5, 4], shade: 0.78 },
    { idx: [2, 3, 7, 6], shade: 0.64 },
    { idx: [1, 2, 6, 5], shade: 0.90 },
    { idx: [3, 0, 4, 7], shade: 0.58 },
  ];
  return faces.map(f => ({
    pts: f.idx.map(i => pts[i]),
    fill: shadeHex(baseHex, f.shade),
    alpha,
    stroke: 'rgba(226,232,240,0.34)',
    label: f.isTop ? label : null,
    labelPos: f.isTop ? [(x0 + x1) * 0.5, (y0 + y1) * 0.5, z1 + 0.3] : null,
  }));
}

function setupHiDPI(canvas, minW, minH) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.getBoundingClientRect();
  const W = Math.max(minW, Math.round(rect.width));
  const H = Math.max(minH, Math.round(rect.height));
  if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, W, H };
}

function draw3DStage(canvas, scenario, traj, frameIdx, accentHex, nowSec) {
  const { ctx, W, H } = setupHiDPI(canvas, 320, 240);

  const bgGrad = ctx.createLinearGradient(0, 0, 0, H);
  bgGrad.addColorStop(0, '#081022');
  bgGrad.addColorStop(1, '#040811');
  ctx.fillStyle = bgGrad;
  ctx.fillRect(0, 0, W, H);

  const fIdx = Math.min(frameIdx, traj.frames.length - 1);
  const fr = traj.frames[fIdx];

  // Factory floor & subtle grid
  const fl = [
    project3D(0, 0, 0, W, H), project3D(HALL.x, 0, 0, W, H),
    project3D(HALL.x, HALL.y, 0, W, H), project3D(0, HALL.y, 0, W, H),
  ];
  ctx.beginPath();
  ctx.moveTo(fl[0].sx, fl[0].sy);
  for (let i = 1; i < 4; i++) ctx.lineTo(fl[i].sx, fl[i].sy);
  ctx.closePath();
  ctx.fillStyle = '#0d1526';
  ctx.fill();
  ctx.strokeStyle = '#243556';
  ctx.lineWidth = 1.3;
  ctx.stroke();

  ctx.strokeStyle = 'rgba(51, 74, 117, 0.30)';
  ctx.lineWidth = 0.8;
  for (let gx = 6; gx < HALL.x; gx += 6) {
    const a = project3D(gx, 0, 0, W, H), b = project3D(gx, HALL.y, 0, W, H);
    ctx.beginPath(); ctx.moveTo(a.sx, a.sy); ctx.lineTo(b.sx, b.sy); ctx.stroke();
  }
  for (let gy = 5.5; gy < HALL.y; gy += 5.5) {
    const a = project3D(0, gy, 0, W, H), b = project3D(HALL.x, gy, 0, W, H);
    ctx.beginPath(); ctx.moveTo(a.sx, a.sy); ctx.lineTo(b.sx, b.sy); ctx.stroke();
  }

  function drawPad(wx, wy, col, txt) {
    const rad = 1.65;
    const ring = [];
    for (let k = 0; k < 16; k++) {
      const a = (k / 16) * Math.PI * 2;
      ring.push(project3D(wx + Math.cos(a) * rad, wy + Math.sin(a) * rad, 0.06, W, H));
    }
    ctx.beginPath();
    ctx.moveTo(ring[0].sx, ring[0].sy);
    ring.slice(1).forEach(p => ctx.lineTo(p.sx, p.sy));
    ctx.closePath();
    ctx.fillStyle = col + '28';
    ctx.fill();
    ctx.strokeStyle = col;
    ctx.lineWidth = 1.8;
    ctx.stroke();
    const c = project3D(wx, wy, 0.1, W, H);
    ctx.fillStyle = col;
    ctx.font = '800 11px Pretendard, system-ui';
    ctx.textAlign = 'center';
    ctx.fillText(txt, c.sx, c.sy + 3);
  }
  drawPad(scenario.start_xyz[0], scenario.start_xyz[1], '#38bdf8', '출발');
  drawPad(scenario.goal_xyz[0], scenario.goal_xyz[1], '#22c55e', '목표');

  // Hall columns & overhead rails
  ctx.strokeStyle = 'rgba(71, 85, 105, 0.50)';
  ctx.lineWidth = 1.6;
  for (const cx of [0.4, 12.0, 24.0, HALL.x - 0.4]) {
    for (const cy of [0.4, HALL.y - 0.4]) {
      const p0 = project3D(cx, cy, 0, W, H), p1 = project3D(cx, cy, HALL.bridge_z, W, H);
      ctx.beginPath(); ctx.moveTo(p0.sx, p0.sy); ctx.lineTo(p1.sx, p1.sy); ctx.stroke();
    }
  }
  for (const cy of [0.4, HALL.y - 0.4]) {
    const r0 = project3D(0, cy, HALL.bridge_z, W, H), r1 = project3D(HALL.x, cy, HALL.bridge_z, W, H);
    ctx.strokeStyle = '#64748b';
    ctx.lineWidth = 2.8;
    ctx.beginPath(); ctx.moveTo(r0.sx, r0.sy); ctx.lineTo(r1.sx, r1.sy); ctx.stroke();
  }

  // Depth-sorted 3D obstacles (far-to-near Painter's Algorithm)
  let allFaces = [];
  for (const o of OBS) {
    const lbl = o.id === 'eaf_furnace' ? '전기로' : (o.id === 'rolling_mill' ? '압연기' : '적재대');
    allFaces = allFaces.concat(buildBoxFaces(o.x_min, o.x_max, o.y_min, o.y_max, 0, o.z_top, o.color, 0.72, lbl));
  }
  const projFaces = allFaces.map(f => {
    const pp = f.pts.map(p => project3D(p[0], p[1], p[2], W, H));
    const avgDepth = pp.reduce((s, p) => s + p.depth, 0) / pp.length;
    return { ...f, pp, avgDepth };
  }).sort((a, b) => b.avgDepth - a.avgDepth);

  for (const f of projFaces) {
    ctx.save();
    ctx.globalAlpha = f.alpha;
    ctx.beginPath();
    ctx.moveTo(f.pp[0].sx, f.pp[0].sy);
    for (let i = 1; i < f.pp.length; i++) ctx.lineTo(f.pp[i].sx, f.pp[i].sy);
    ctx.closePath();
    ctx.fillStyle = f.fill;
    ctx.fill();
    ctx.strokeStyle = f.stroke;
    ctx.lineWidth = 1.0;
    ctx.stroke();
    ctx.restore();
    if (f.label) {
      const lp = project3D(f.labelPos[0], f.labelPos[1], f.labelPos[2], W, H);
      ctx.fillStyle = '#f8fafc';
      ctx.font = '800 11px Pretendard, system-ui';
      ctx.textAlign = 'center';
      ctx.fillText(f.label, lp.sx, lp.sy);
    }
  }

  // EAF subtle glow particles
  if (OBS.length > 0) {
    const eaf = OBS[0];
    for (let k = 0; k < 6; k++) {
      const phase = ((nowSec * 0.85 + k * 0.37) % 1.0);
      const ex = eaf.x_min + 0.9 + ((k * 1.7) % Math.max(0.5, eaf.x_max - eaf.x_min - 1.8));
      const ey = eaf.y_min + 1.0 + ((k * 2.3) % Math.max(0.5, eaf.y_max - eaf.y_min - 2.0));
      const ep = project3D(ex + Math.sin(nowSec * 3 + k) * 0.3, ey, eaf.z_top + phase * 3.0, W, H);
      ctx.fillStyle = `rgba(255, 115, 45, ${(1.0 - phase) * 0.5})`;
      ctx.beginPath(); ctx.arc(ep.sx, ep.sy, 2.0 + (1 - phase) * 2.0, 0, Math.PI * 2); ctx.fill();
    }
  }

  // 3D Payload trail
  if (fIdx > 1) {
    ctx.beginPath();
    for (let i = 0; i <= fIdx; i++) {
      const p = project3D(traj.frames[i].px, traj.frames[i].py, traj.frames[i].pz, W, H);
      if (i === 0) ctx.moveTo(p.sx, p.sy); else ctx.lineTo(p.sx, p.sy);
    }
    ctx.strokeStyle = accentHex;
    ctx.lineWidth = 2.8;
    ctx.globalAlpha = 0.90;
    ctx.stroke();
    ctx.globalAlpha = 1.0;
  }

  // Floor shadow & drop line
  const sh = project3D(fr.px, fr.py, 0.08, W, H);
  const coilP = project3D(fr.px, fr.py, fr.pz, W, H);
  ctx.fillStyle = 'rgba(0,0,0,0.55)';
  ctx.beginPath();
  ctx.ellipse(sh.sx, sh.sy, Math.max(7, sh.scale * 1.15), Math.max(4, sh.scale * 0.62), 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.setLineDash([3, 3]);
  ctx.strokeStyle = accentHex + '55';
  ctx.lineWidth = 1.0;
  ctx.beginPath(); ctx.moveTo(sh.sx, sh.sy); ctx.lineTo(coilP.sx, coilP.sy); ctx.stroke();
  ctx.setLineDash([]);

  // Overhead yellow bridge girder + trolley
  const b0a = project3D(fr.x - 0.45, 0.3, HALL.bridge_z, W, H);
  const b1a = project3D(fr.x - 0.45, HALL.y - 0.3, HALL.bridge_z, W, H);
  const b0b = project3D(fr.x + 0.45, 0.3, HALL.bridge_z, W, H);
  const b1b = project3D(fr.x + 0.45, HALL.y - 0.3, HALL.bridge_z, W, H);
  ctx.strokeStyle = '#facc15';
  ctx.lineWidth = 4.0;
  ctx.beginPath(); ctx.moveTo(b0a.sx, b0a.sy); ctx.lineTo(b1a.sx, b1a.sy); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(b0b.sx, b0b.sy); ctx.lineTo(b1b.sx, b1b.sy); ctx.stroke();

  const trP = project3D(fr.x, fr.y, HALL.bridge_z - 0.2, W, H);
  const trW = Math.max(11, trP.scale * 1.9), trH = Math.max(7, trP.scale * 0.9);
  ctx.fillStyle = '#1e293b'; ctx.strokeStyle = '#facc15'; ctx.lineWidth = 2.0;
  ctx.fillRect(trP.sx - trW * 0.5, trP.sy - trH * 0.5, trW, trH);
  ctx.strokeRect(trP.sx - trW * 0.5, trP.sy - trH * 0.5, trW, trH);

  // Twin wire hoist cables
  const trL = project3D(fr.x, fr.y - 0.38, HALL.bridge_z - 0.45, W, H);
  const trR = project3D(fr.x, fr.y + 0.38, HALL.bridge_z - 0.45, W, H);
  const coL = project3D(fr.px, fr.py - 0.45, fr.pz + 0.55, W, H);
  const coR = project3D(fr.px, fr.py + 0.45, fr.pz + 0.55, W, H);
  ctx.strokeStyle = '#cbd5e1'; ctx.lineWidth = 1.6;
  ctx.beginPath(); ctx.moveTo(trL.sx, trL.sy); ctx.lineTo(coL.sx, coL.sy); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(trR.sx, trR.sy); ctx.lineTo(coR.sx, coR.sy); ctx.stroke();

  // Glowing steel coil payload
  const rPx = Math.max(9, coilP.scale * HALL.coil_radius * 1.12);
  const glowCol = fr.collided ? '#ef4444' : (fr.done ? '#22c55e' : '#fb923c');
  const grad = ctx.createRadialGradient(coilP.sx - rPx * 0.3, coilP.sy - rPx * 0.3, rPx * 0.15, coilP.sx, coilP.sy, rPx * 1.25);
  grad.addColorStop(0, '#fff7ed');
  grad.addColorStop(0.45, glowCol);
  grad.addColorStop(1, '#7c2d12');

  ctx.save();
  ctx.shadowColor = glowCol;
  ctx.shadowBlur = fr.collided ? 20 : 14;
  ctx.fillStyle = grad;
  ctx.beginPath(); ctx.arc(coilP.sx, coilP.sy, rPx, 0, Math.PI * 2); ctx.fill();
  ctx.strokeStyle = '#fff7ed'; ctx.lineWidth = 1.6; ctx.stroke();
  ctx.fillStyle = '#1e1b18';
  ctx.beginPath(); ctx.arc(coilP.sx, coilP.sy, rPx * 0.34, 0, Math.PI * 2); ctx.fill();
  ctx.restore();

  ctx.fillStyle = '#fff';
  ctx.font = '800 10.5px Pretendard, system-ui';
  ctx.textAlign = 'center';
  ctx.fillText(`${(scenario.coil_mass_kg / 1000).toFixed(0)}톤`, coilP.sx, coilP.sy - rPx - 6);
}

// ============================================================
// SIMPLE 2-LINE OVERLAY + COMPACT 3-COLUMN LIVE SCOPES
// ============================================================
function updateHud(hudEl, badgeEl, wrapEl, fr, isOurs) {
  const breached = fr.total_kw > PEAK_CAP;
  let statusTxt = '안전 이송 중';
  let col = isOurs ? '#22d3ee' : '#f59e0b';
  if (fr.collided) { statusTxt = '충돌 위험!'; col = '#ef4444'; }
  else if (fr.done) { statusTxt = '착지 완료 ✓'; col = '#22c55e'; }
  else if (breached) { statusTxt = '피크 초과!'; col = '#ef4444'; }

  badgeEl.textContent = statusTxt;
  badgeEl.style.color = col;
  badgeEl.style.borderColor = col;
  badgeEl.style.background = col + '22';

  if (breached || fr.collided) wrapEl.classList.add('breach');
  else wrapEl.classList.remove('breach');

  const pwrColor = breached ? '#f87171' : '#4ade80';
  const swColor = fr.sway_deg > 9.0 ? '#fbbf24' : '#f8fafc';
  hudEl.innerHTML = `
    <div><span class="lbl">공장 전력:</span><span style="color:${pwrColor}">${Math.round(fr.total_kw)} / ${Math.round(PEAK_CAP)} kW</span></div>
    <div><span class="lbl">코일 흔들림:</span><span style="color:${swColor}">${fr.sway_deg.toFixed(1)}°</span></div>
  `;
}

function drawLiveScopes(frameIdx) {
  const sc = getCurScenario();
  const lf = getLeftTraj().frames;
  const rf = getRightTraj().frames;
  const fiL = Math.min(frameIdx, lf.length - 1);
  const fiR = Math.min(frameIdx, rf.length - 1);
  const maxT = Math.max(lf[lf.length - 1].t, rf[rf.length - 1].t, 12.0);

  // Col 1: Plant Total Power vs 500kW Cap
  {
    const { ctx, W, H } = setupHiDPI(document.getElementById('scope-power'), 220, 140);
    ctx.fillStyle = '#070d1b'; ctx.fillRect(0, 0, W, H);
    const pad = { l: 42, r: 10, t: 10, b: 22 };
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;

    const allKw = lf.map(p => p.total_kw).concat(rf.map(p => p.total_kw), [PEAK_CAP + 40]);
    const yMin = Math.max(0, Math.floor((sc.base_power_kw - 50) / 50) * 50);
    const yMax = Math.ceil((Math.max(...allKw) * 1.07) / 50) * 50;
    const xMap = t => pad.l + (t / maxT) * pw;
    const yMap = v => pad.t + ph - ((v - yMin) / Math.max(1, yMax - yMin)) * ph;

    ctx.strokeStyle = '#16233f'; ctx.lineWidth = 1;
    for (let i = 0; i <= 3; i++) {
      const yv = yMin + (i / 3) * (yMax - yMin);
      const yy = yMap(yv);
      ctx.beginPath(); ctx.moveTo(pad.l, yy); ctx.lineTo(W - pad.r, yy); ctx.stroke();
      ctx.fillStyle = '#7c92b8'; ctx.font = '10px Consolas'; ctx.textAlign = 'right';
      ctx.fillText(Math.round(yv), pad.l - 5, yy + 3);
    }

    const capY = yMap(PEAK_CAP);
    if (capY > pad.t) {
      ctx.fillStyle = 'rgba(239, 68, 68, 0.12)';
      ctx.fillRect(pad.l, pad.t, pw, Math.max(0, capY - pad.t));
    }
    ctx.setLineDash([4, 3]); ctx.strokeStyle = '#ef4444'; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(pad.l, capY); ctx.lineTo(W - pad.r, capY); ctx.stroke();
    ctx.setLineDash([]);

    function plotKw(frames, idx, col, lw) {
      ctx.strokeStyle = col + '33'; ctx.lineWidth = 1.1;
      ctx.beginPath();
      frames.forEach((p, i) => { const x = xMap(p.t), y = yMap(p.total_kw); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
      ctx.stroke();
      ctx.strokeStyle = col; ctx.lineWidth = lw;
      ctx.beginPath();
      for (let i = 0; i <= idx; i++) { const x = xMap(frames[i].t), y = yMap(frames[i].total_kw); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
      ctx.stroke();
      const cur = frames[idx];
      ctx.fillStyle = col; ctx.beginPath(); ctx.arc(xMap(cur.t), yMap(cur.total_kw), 3.6, 0, Math.PI * 2); ctx.fill();
    }
    plotKw(lf, fiL, '#f59e0b', 2.0);
    plotKw(rf, fiR, '#22d3ee', 2.4);

    ctx.fillStyle = '#7c92b8'; ctx.font = '10px Pretendard, system-ui'; ctx.textAlign = 'center';
    ctx.fillText(`0초 – ${maxT.toFixed(0)}초`, pad.l + pw * 0.5, H - 5);
  }

  // Col 2: Coil Sway Angle (deg)
  {
    const { ctx, W, H } = setupHiDPI(document.getElementById('scope-sway'), 220, 140);
    ctx.fillStyle = '#070d1b'; ctx.fillRect(0, 0, W, H);
    const pad = { l: 34, r: 10, t: 10, b: 22 };
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;

    const maxSw = Math.max(10, ...lf.map(p => p.sway_deg), ...rf.map(p => p.sway_deg)) * 1.12;
    const xMap = t => pad.l + (t / maxT) * pw;
    const yMap = v => pad.t + ph - (v / maxSw) * ph;

    ctx.strokeStyle = '#16233f'; ctx.lineWidth = 1;
    for (let i = 0; i <= 3; i++) {
      const yv = (i / 3) * maxSw;
      const yy = yMap(yv);
      ctx.beginPath(); ctx.moveTo(pad.l, yy); ctx.lineTo(W - pad.r, yy); ctx.stroke();
      ctx.fillStyle = '#7c92b8'; ctx.font = '10px Consolas'; ctx.textAlign = 'right';
      ctx.fillText(yv.toFixed(0) + '°', pad.l - 4, yy + 3);
    }

    const limY = yMap(1.5);
    ctx.setLineDash([4, 3]); ctx.strokeStyle = '#22c55e'; ctx.lineWidth = 1.3;
    ctx.beginPath(); ctx.moveTo(pad.l, limY); ctx.lineTo(W - pad.r, limY); ctx.stroke();
    ctx.setLineDash([]);

    function plotSw(frames, idx, col, lw) {
      ctx.strokeStyle = col + '33'; ctx.lineWidth = 1.1;
      ctx.beginPath();
      frames.forEach((p, i) => { const x = xMap(p.t), y = yMap(p.sway_deg); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
      ctx.stroke();
      ctx.strokeStyle = col; ctx.lineWidth = lw;
      ctx.beginPath();
      for (let i = 0; i <= idx; i++) { const x = xMap(frames[i].t), y = yMap(frames[i].sway_deg); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
      ctx.stroke();
      const cur = frames[idx];
      ctx.fillStyle = col; ctx.beginPath(); ctx.arc(xMap(cur.t), yMap(cur.sway_deg), 3.6, 0, Math.PI * 2); ctx.fill();
    }
    plotSw(lf, fiL, '#f59e0b', 2.0);
    plotSw(rf, fiR, '#22d3ee', 2.4);

    ctx.fillStyle = '#7c92b8'; ctx.font = '10px Pretendard, system-ui'; ctx.textAlign = 'center';
    ctx.fillText('주황 LQR · 시안 우리 AI', pad.l + pw * 0.5, H - 5);
  }

  // Col 3: Sway Phase Radar (θx, θy)
  {
    const { ctx, W, H } = setupHiDPI(document.getElementById('scope-polar'), 220, 140);
    ctx.fillStyle = '#070d1b'; ctx.fillRect(0, 0, W, H);
    const cx = W * 0.5, cy = H * 0.50;
    const R = Math.min(W, H) * 0.42;
    const maxDeg = 14.0;

    for (const deg of [1.5, 6, 12]) {
      const r = (deg / maxDeg) * R;
      ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.strokeStyle = deg === 1.5 ? 'rgba(34,197,94,0.85)' : '#1e2d4d';
      ctx.lineWidth = deg === 1.5 ? 1.5 : 1;
      ctx.stroke();
      ctx.fillStyle = deg === 1.5 ? '#22c55e' : '#64748b';
      ctx.font = '9.5px Consolas'; ctx.textAlign = 'left';
      ctx.fillText(`${deg}°`, cx + r + 2, cy - 2);
    }
    ctx.strokeStyle = '#1e2d4d';
    ctx.beginPath(); ctx.moveTo(cx - R, cy); ctx.lineTo(cx + R, cy); ctx.moveTo(cx, cy - R); ctx.lineTo(cx, cy + R); ctx.stroke();

    function drawPolar(frames, idx, col) {
      const start = Math.max(0, idx - 32);
      ctx.beginPath();
      for (let i = start; i <= idx; i++) {
        const px = cx + (((frames[i].tx || 0) * 57.2958) / maxDeg) * R;
        const py = cy - (((frames[i].ty || 0) * 57.2958) / maxDeg) * R;
        if (i === start) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = col; ctx.lineWidth = 2.0; ctx.stroke();
      const cur = frames[idx];
      const px = cx + (((cur.tx || 0) * 57.2958) / maxDeg) * R;
      const py = cy - (((cur.ty || 0) * 57.2958) / maxDeg) * R;
      ctx.fillStyle = col; ctx.beginPath(); ctx.arc(px, py, 4.5, 0, Math.PI * 2); ctx.fill();
    }
    drawPolar(lf, fiL, '#f59e0b');
    drawPolar(rf, fiR, '#22d3ee');
  }
}

// ============================================================
// NVIDIA ISAAC SIM 5.0 RTX TAB
// ============================================================
function renderRTXTab() {
  const rtx = APP_DATA.isaac_rtx || {};
  const meta = rtx.meta || APP_DATA.eval.isaac_sim_meta || {};
  const body = document.getElementById('rtx-stage-body');

  const media = [];
  if (rtx.gif_data_uri) media.push({ label: 'RTX 애니메이션', src: rtx.gif_data_uri });
  if (rtx.keyframe_mid_data_uri) media.push({ label: '고해상도 정지 화질', src: rtx.keyframe_mid_data_uri });

  if (!media.length) {
    body.innerHTML = `
      <div class="rtx-empty">
        <strong>학교 서버 RTX 렌더링 대기/미포함</strong>
        <p>NVIDIA Isaac Sim 5.0 실사 RTX 영상이 포함되면 이 탭에 자동 표시됩니다. <b>실시간 3D 좌우 비교</b> 탭에서 즉시 인터랙티브 시뮬레이션을 확인하세요.</p>
      </div>
    `;
    return false;
  }

  const sc = meta.scenario || {};
  const scInfo = sc.date
    ? `광양 대우스틸 ${sc.date} · ${Math.round(sc.base_power_kw || 385)}kW · ${Math.round((sc.coil_mass_kg || 20000) / 1000)}톤 코일`
    : '광양 대우스틸 주간 최대부하 385kW · 20톤 코일';
  const toggleHtml = media.length > 1
    ? `<div class="scenario-pills" id="rtx-media-btns">${media.map((m, i) => `<button class="pill-btn ${i === 0 ? 'active' : ''}" data-mi="${i}">${m.label}</button>`).join('')}</div>`
    : '';

  body.innerHTML = `
    <img id="rtx-main-img" class="rtx-img" src="${media[0].src}" alt="NVIDIA Isaac Sim 5.0 RTX 실사 렌더링" />
    <div class="rtx-caption">
      <span><strong style="color:#bef264;">NVIDIA Isaac Sim 5.0 · RayTracedLighting</strong> · ${scInfo}</span>
      ${toggleHtml}
    </div>
  `;

  if (media.length > 1) {
    const btns = document.querySelectorAll('#rtx-media-btns .pill-btn');
    const img = document.getElementById('rtx-main-img');
    btns.forEach(b => {
      b.onclick = () => {
        const i = Number(b.dataset.mi);
        if (img && media[i]) img.src = media[i].src;
        btns.forEach((el, j) => el.classList.toggle('active', j === i));
      };
    });
  }
  return true;
}

// ============================================================
// INIT MINIMAL UI (3 KPI + STAGE + 3 SCOPES + 5-ROW TABLE ONLY)
// ============================================================
function setTab(mode) {
  activeTab = mode;
  document.getElementById('tab-sim').classList.toggle('active', mode === 'sim');
  document.getElementById('tab-rtx').classList.toggle('active', mode === 'rtx');
  document.getElementById('panel-sim').classList.toggle('hidden', mode !== 'sim');
  document.getElementById('panel-rtx').classList.toggle('hidden', mode !== 'rtx');
  document.getElementById('scenario-pills').classList.toggle('hidden', mode !== 'sim');
}

function syncScenarioMeta() {
  const lt = getLeftTraj(), rt = getRightTraj();
  document.getElementById('left-cycle-pill').textContent = `${lt.summary.cycle_s.toFixed(1)}초`;
  document.getElementById('right-cycle-pill').textContent = `${rt.summary.cycle_s.toFixed(1)}초`;
  document.getElementById('scrubber').max = String(getMaxFrames() - 1);
}

function initUI() {
  const { base, rl } = getBenchPair();
  const ts = APP_DATA.eval.training_summary || {};

  const rawGpu = ts.gpu_name || 'RTX 6000 Ada 48GB';
  document.getElementById('gpu-badge-text').textContent = rawGpu.replace('NVIDIA GeForce ', 'NVIDIA ').replace(' Generation', '');

  const cycleRedPct = ((base.mean_cycle_s - rl.mean_cycle_s) / Math.max(0.01, base.mean_cycle_s)) * 100.0;
  const swayRedPct = ((base.max_sway_deg - rl.max_sway_deg) / Math.max(0.01, base.max_sway_deg)) * 100.0;
  const baseEx = Number(base.high_load_peak_excess_kw || 0);
  const rlEx = Number(rl.high_load_peak_excess_kw || 0);
  const excessDropPct = baseEx > 0.01 ? ((baseEx - rlEx) / baseEx) * 100.0 : 0.0;
  const baseP95 = Number(base.p95_peak_total_kw ?? base.high_load_p95_total_kw ?? 0);
  const rlP95 = Number(rl.p95_peak_total_kw ?? rl.high_load_p95_total_kw ?? 0);
  const p95Drop = Math.max(0, baseP95 - rlP95);
  const breachDropPp = base.high_load_breach_pct - rl.high_load_breach_pct;
  const safeNoCollPct = 100.0 - rl.collision_pct;
  const baseNoCollPct = 100.0 - base.collision_pct;

  // 1) 3 BIG HERO KPI CARDS
  const peakSub = baseEx > 0.1
    ? `피크 초과량 -${excessDropPct.toFixed(1)}% · P95 ${Math.round(baseP95)} → ${Math.round(rlP95)} kW`
    : `P95 공장 피크 ${Math.round(baseP95)} → ${Math.round(rlP95)} kW`;

  document.getElementById('hero-kpis').innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">이송 시간 단축</div>
      <div class="kpi-value" style="color:var(--cyan)">-${cycleRedPct.toFixed(1)}%</div>
      <div class="kpi-sub">${base.mean_cycle_s.toFixed(1)}초 → ${rl.mean_cycle_s.toFixed(1)}초</div>
    </div>
    <div class="kpi-card green">
      <div class="kpi-label">고부하 피크 초과율 감소</div>
      <div class="kpi-value" style="color:var(--green)">${base.high_load_breach_pct.toFixed(1)}% → ${rl.high_load_breach_pct.toFixed(1)}%</div>
      <div class="kpi-sub">${peakSub}</div>
    </div>
    <div class="kpi-card amber">
      <div class="kpi-label">최대 흔들림 억제</div>
      <div class="kpi-value" style="color:var(--amber)">${base.max_sway_deg.toFixed(1)}° → ${rl.max_sway_deg.toFixed(1)}°</div>
      <div class="kpi-sub">흔들림 -${swayRedPct.toFixed(1)}% · 무충돌 ${safeNoCollPct.toFixed(1)}%</div>
    </div>
  `;

  // 2) TABS & SCENARIO PILLS
  const hasRTX = renderRTXTab();
  document.getElementById('tab-sim').onclick = () => setTab('sim');
  document.getElementById('tab-rtx').onclick = () => setTab('rtx');
  setTab(hasRTX ? 'rtx' : 'sim');

  const pillBox = document.getElementById('scenario-pills');
  CLEAN_SCENARIOS.forEach((sc, idx) => {
    const b = document.createElement('button');
    b.className = 'pill-btn' + (idx === 0 ? ' active' : '');
    b.textContent = SCENARIO_KO[sc.id] || sc.short_title;
    b.onclick = () => {
      curScIdx = idx;
      playFrameFloat = 0;
      pillBox.querySelectorAll('.pill-btn').forEach((el, j) => el.classList.toggle('active', j === idx));
      syncScenarioMeta();
    };
    pillBox.appendChild(b);
  });

  // Intuitive Natural Turntable Drag (dx>0 rotates front right with cursor; dy>0 tilts higher toward top-down)
  for (const cid of ['canvas-left', 'canvas-right']) {
    const cv = document.getElementById(cid);
    cv.addEventListener('pointerdown', e => { cam.dragging = true; cam.lastX = e.clientX; cam.lastY = e.clientY; cv.setPointerCapture(e.pointerId); });
    cv.addEventListener('pointermove', e => {
      if (!cam.dragging) return;
      const dx = e.clientX - cam.lastX;
      const dy = e.clientY - cam.lastY;
      cam.yaw += dx * 0.008;
      cam.pitch = Math.max(0.12, Math.min(1.50, cam.pitch + dy * 0.006));
      cam.lastX = e.clientX; cam.lastY = e.clientY;
    });
    cv.addEventListener('pointerup', () => { cam.dragging = false; });
    cv.addEventListener('wheel', e => {
      e.preventDefault();
      cam.zoom = Math.max(0.68, Math.min(1.85, cam.zoom * (e.deltaY > 0 ? 0.93 : 1.07)));
    }, { passive: false });
  }

  document.getElementById('btn-play').onclick = () => {
    playing = !playing;
    document.getElementById('btn-play').textContent = playing ? '⏸ 일시정지' : '▶ 재생';
  };
  document.getElementById('btn-restart').onclick = () => {
    playFrameFloat = 0;
    playing = true;
    document.getElementById('btn-play').textContent = '⏸ 일시정지';
  };
  document.getElementById('btn-reset-cam').onclick = () => {
    cam.yaw = DEFAULT_CAM.yaw;
    cam.pitch = DEFAULT_CAM.pitch;
    cam.zoom = DEFAULT_CAM.zoom;
  };
  document.getElementById('scrubber').oninput = e => {
    playFrameFloat = Number(e.target.value);
    playing = false;
    document.getElementById('btn-play').textContent = '▶ 재생';
  };

  // 3) BOTTOM COMPACT 5-ROW COMPARISON TABLE ONLY
  const succDelta = rl.success_pct - base.success_pct;
  const fmtSigned = (v, d) => `${v >= 0 ? '+' : ''}${v.toFixed(d)}`;

  document.getElementById('summary-table').innerHTML = `
    <thead>
      <tr>
        <th>지표</th>
        <th>기존 LQR</th>
        <th class="ours-col">우리 AI</th>
        <th>개선</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>정밀 착지 성공률</td>
        <td>${base.success_pct.toFixed(1)}%</td>
        <td class="ours-val">${rl.success_pct.toFixed(1)}%</td>
        <td class="neutral">${fmtSigned(succDelta, 1)}%p</td>
      </tr>
      <tr>
        <td>장애물 무충돌 안전율</td>
        <td>${baseNoCollPct.toFixed(1)}%</td>
        <td class="ours-val">${safeNoCollPct.toFixed(1)}%</td>
        <td class="good">무충돌 유지</td>
      </tr>
      <tr>
        <td>평균 1회 이송 시간</td>
        <td>${base.mean_cycle_s.toFixed(1)}초</td>
        <td class="ours-val">${rl.mean_cycle_s.toFixed(1)}초</td>
        <td class="good">-${cycleRedPct.toFixed(1)}%</td>
      </tr>
      <tr>
        <td>최대 코일 흔들림</td>
        <td>${base.max_sway_deg.toFixed(1)}°</td>
        <td class="ours-val">${rl.max_sway_deg.toFixed(1)}°</td>
        <td class="good">-${swayRedPct.toFixed(1)}%</td>
      </tr>
      <tr>
        <td>고부하 피크 초과율 · P95 총전력</td>
        <td>${base.high_load_breach_pct.toFixed(1)}% · ${Math.round(baseP95)} kW</td>
        <td class="ours-val">${rl.high_load_breach_pct.toFixed(1)}% · ${Math.round(rlP95)} kW</td>
        <td class="good">-${breachDropPp.toFixed(1)}%p · -${p95Drop.toFixed(1)} kW</td>
      </tr>
    </tbody>
  `;

  syncScenarioMeta();
  requestAnimationFrame(tick);
}

function tick(ts) {
  if (lastTs === null) lastTs = ts;
  const dt = Math.min(0.08, (ts - lastTs) / 1000.0);
  lastTs = ts;

  const maxF = getMaxFrames();
  if (playing && activeTab === 'sim') {
    playFrameFloat += dt * 12.0;
    if (playFrameFloat >= maxF + 18) playFrameFloat = 0;
  }
  const idx = Math.min(Math.floor(playFrameFloat), maxF - 1);
  document.getElementById('scrubber').value = String(idx);

  const sc = getCurScenario();
  const lt = getLeftTraj(), rt = getRightTraj();
  const lf = lt.frames[Math.min(idx, lt.frames.length - 1)];
  const rf = rt.frames[Math.min(idx, rt.frames.length - 1)];
  const maxT = Math.max(lt.frames[lt.frames.length - 1].t, rt.frames[rt.frames.length - 1].t);
  document.getElementById('time-readout').textContent = `${Math.max(lf.t, rf.t).toFixed(1)}초 / ${maxT.toFixed(1)}초`;

  if (activeTab === 'sim') {
    const nowSec = ts / 1000.0;
    draw3DStage(document.getElementById('canvas-left'), sc, lt, idx, '#f59e0b', nowSec);
    draw3DStage(document.getElementById('canvas-right'), sc, rt, idx, '#22d3ee', nowSec);
    updateHud(document.getElementById('hud-left'), document.getElementById('badge-left'), document.getElementById('wrap-left'), lf, false);
    updateHud(document.getElementById('hud-right'), document.getElementById('badge-right'), document.getElementById('wrap-right'), rf, true);
  }
  // Keep right-column 3-graph stack live & crisp at all times
  drawLiveScopes(idx);

  requestAnimationFrame(tick);
}

initUI();
</script>
</body>
</html>
"""


def _encode_data_uri(path: Path, mime: str) -> tuple[str, float]:
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}", round(len(raw) / 1024.0, 1)


def load_isaac_rtx_media(isaac_dir: Path | None, eval_bundle: dict[str, Any]) -> dict[str, Any]:
    """Search for NVIDIA Isaac Sim 5.0 RTX artifacts and base64-encode them for zero-CDN HTML."""
    search_dirs: list[Path] = []
    if isaac_dir is not None:
        search_dirs.append(isaac_dir)
    for d in (OUTPUTS_DIR / "isaac_rtx", ANIM_DIR, OUTPUTS_DIR):
        if d not in search_dirs:
            search_dirs.append(d)

    def find_first(filename: str) -> Path | None:
        for d in search_dirs:
            p = d / filename
            if p.is_file():
                return p
        return None

    rtx: dict[str, Any] = {
        "gif_data_uri": None,
        "gif_kb": 0.0,
        "keyframe_mid_data_uri": None,
        "keyframe_mid_kb": 0.0,
        "meta": {},
    }

    gif_path = find_first("isaac_sim_rtx_comparison.gif")
    if gif_path is not None:
        rtx["gif_data_uri"], rtx["gif_kb"] = _encode_data_uri(gif_path, "image/gif")
        print(f"  [RTX] Embedded Isaac Sim GIF : {gif_path} ({rtx['gif_kb']:.1f} KB)")

    mid_path = find_first("isaac_sim_keyframe_mid.png")
    if mid_path is not None:
        rtx["keyframe_mid_data_uri"], rtx["keyframe_mid_kb"] = _encode_data_uri(mid_path, "image/png")
        print(f"  [RTX] Embedded Isaac Sim MID : {mid_path} ({rtx['keyframe_mid_kb']:.1f} KB)")

    meta: dict[str, Any] = {}
    meta_path = find_first("isaac_sim_verified.json")
    if meta_path is not None:
        try:
            meta.update(json.loads(meta_path.read_text(encoding="utf-8")))
        except Exception as exc:
            print(f"  [WARN] Failed to parse {meta_path}: {exc}")
    if isinstance(eval_bundle.get("isaac_sim_meta"), dict):
        meta.update(eval_bundle["isaac_sim_meta"])
    rtx["meta"] = meta
    return rtx


def sanitize_eval_bundle(ev: dict[str, Any]) -> dict[str, Any]:
    """Keep strictly the focused 2-controller data (safe_lqr + ppo_eco_safe) needed by the minimal UI."""
    allowed = ("safe_lqr", "ppo_eco_safe")
    out: dict[str, Any] = {
        "peak_cap_kw": ev.get("peak_cap_kw", PLANT_PEAK_CAP_KW),
        "obstacles": ev.get("obstacles", OBSTACLES),
        "isaac_sim_meta": ev.get("isaac_sim_meta", {}),
    }

    if isinstance(ev.get("benchmarks"), list):
        filtered_bm = [b for b in ev["benchmarks"] if b.get("controller") in allowed]
        order = {"safe_lqr": 0, "ppo_eco_safe": 1}
        filtered_bm.sort(key=lambda b: order.get(b.get("controller", ""), 99))
        out["benchmarks"] = filtered_bm
    else:
        out["benchmarks"] = []

    daytime_ids = ("maximum_onpeak", "medium_midpeak")
    clean_sc = []
    for sc in ev.get("scenarios") or []:
        if sc.get("id") not in daytime_ids:
            continue
        trajs = sc.get("trajectories") or {}
        rl_sum = (trajs.get("ppo_eco_safe") or {}).get("summary") or {}
        if rl_sum.get("success") is False:
            continue
        sc_copy = dict(sc)
        sc_copy["trajectories"] = {k: v for k, v in trajs.items() if k in allowed}
        clean_sc.append(sc_copy)
    out["scenarios"] = clean_sc

    ts = ev.get("training_summary")
    out["training_summary"] = {"gpu_name": ts.get("gpu_name")} if isinstance(ts, dict) and ts.get("gpu_name") else {}
    return out


def compile_html(payload: dict[str, Any], out_path: Path) -> tuple[int, str]:
    json_str = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__APP_DATA_JSON__", json_str)
    out_path.write_text(html, encoding="utf-8")
    return out_path.stat().st_size, html


def validate_html(html: str, out_path: Path, expect_rtx_gif: bool = False) -> None:
    """Verify Zero-CDN, naming/tilde hygiene, balanced tags/JS delimiters, JSON validity & Node DOM smoke."""
    size_kb = out_path.stat().st_size / 1024.0
    print(f"  [CHECK] HTML size: {size_kb:.1f} KB ({out_path.name})")

    assert "http://" not in html and "https://" not in html, "Found external HTTP/HTTPS URL in offline HTML!"
    print("  [PASS] Zero-CDN offline rule verified (0 http:// or https:// strings).")

    assert "대우제강" not in html, "Found inaccurate label '대우제강'!"
    assert "야간" not in html and "light_offpeak" not in html, "Found night/off-peak comparison in daytime-only UI!"
    for removed_key in ("aggressive_pid", "ppo_speed", "ppo_nodr"):
        assert removed_key not in html, f"Found removed controller reference '{removed_key}'!"
    assert "__APP_DATA_JSON__" not in html, "Unreplaced __APP_DATA_JSON__ placeholder!"

    ui_only = re.sub(r'<script id="appDataJson" type="application/json">.*?</script>', "", html, flags=re.DOTALL)
    assert "~" not in ui_only, "Found tilde '~' in UI text — use '–' or '에서'!"
    print("  [PASS] Naming ('광양 대우스틸'), daytime-only scenarios, 2-controller hygiene & zero-tilde UI verified.")

    assert html.count("<script") == html.count("</script>"), "Unbalanced <script> tags!"
    m_json = re.search(r'<script id="appDataJson" type="application/json">(.*?)</script>', html, flags=re.DOTALL)
    assert m_json, "Missing embedded appDataJson block!"
    parsed = json.loads(m_json.group(1).replace("<\\/", "</"))
    bm_keys = [b["controller"] for b in parsed["eval"]["benchmarks"]]
    assert bm_keys == ["safe_lqr", "ppo_eco_safe"], f"Unexpected benchmark controllers: {bm_keys}"
    if expect_rtx_gif:
        gif_uri = parsed.get("isaac_rtx", {}).get("gif_data_uri") or ""
        assert gif_uri.startswith("data:image/gif;base64,"), "Expected base64 RTX GIF data URI!"
        print("  [PASS] Embedded NVIDIA Isaac Sim 5.0 RTX base64 GIF verified.")
    print(f"  [PASS] Embedded JSON valid (controllers={bm_keys}, scenarios={len(parsed['eval']['scenarios'])}).")

    scripts = re.findall(r"<script>(.*?)</script>", html, flags=re.DOTALL)
    assert len(scripts) == 1, f"Expected 1 executable inline <script>, found {len(scripts)}"
    js_code = scripts[0]

    scrubbed = re.sub(r"//[^\n]*", "", js_code)
    scrubbed = re.sub(r"/\*.*?\*/", "", scrubbed, flags=re.DOTALL)
    scrubbed = re.sub(r"'(?:\\.|[^'\\])*'", "''", scrubbed)
    scrubbed = re.sub(r'"(?:\\.|[^"\\])*"', '""', scrubbed)
    scrubbed = re.sub(r"`(?:\\.|[^`\\])*`", "``", scrubbed)
    for op, cl in (("{", "}"), ("(", ")"), ("[", "]")):
        assert scrubbed.count(op) == scrubbed.count(cl), (
            f"Unbalanced JS delimiter {op}/{cl}: {scrubbed.count(op)} vs {scrubbed.count(cl)}"
        )
    print("  [PASS] Balanced JS braces, parentheses, and brackets.")

    try:
        proc = subprocess.run(
            ["node", "-e", "const fs=require('fs'); new Function(fs.readFileSync(0,'utf8'));"],
            input=js_code,
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert proc.returncode == 0, f"Node.js JS syntax error:\n{proc.stderr}"
        print("  [PASS] Node.js JS syntax check PASSED!")

        smoke_harness = r"""
const fs = require('fs');
const payloadText = fs.readFileSync(process.argv[1], 'utf8');
const jsCode = fs.readFileSync(process.argv[2], 'utf8');
const mkCtx = () => new Proxy({}, {
  get(_, prop) {
    if (prop === 'createLinearGradient' || prop === 'createRadialGradient') return () => ({ addColorStop() {} });
    return () => {};
  }
});
const makeEl = (id) => ({
  id, value: '0', innerHTML: '', textContent: '', dataset: { mi: '0' },
  style: {}, width: 640, height: 320,
  classList: { add() {}, remove() {}, toggle() {} },
  getBoundingClientRect: () => ({ width: 640, height: 320 }),
  getContext: mkCtx,
  appendChild() {},
  addEventListener() {},
  setPointerCapture() {},
  querySelectorAll: () => [],
});
const els = new Map();
const getEl = (id) => {
  if (!els.has(id)) {
    const e = makeEl(id);
    if (id === 'appDataJson') e.textContent = payloadText;
    els.set(id, e);
  }
  return els.get(id);
};
global.document = {
  getElementById: getEl,
  createElement: (tag) => makeEl(tag),
  querySelectorAll: () => [],
};
global.window = { devicePixelRatio: 1, addEventListener() {} };
let rafCb = null;
global.requestAnimationFrame = (cb) => { rafCb = cb; return 1; };
new Function(jsCode)();
if (typeof getEl('tab-sim').onclick === 'function') getEl('tab-sim').onclick();
if (typeof getEl('btn-reset-cam').onclick === 'function') getEl('btn-reset-cam').onclick();
if (typeof rafCb === 'function') rafCb(120);
for (const cid of ['hero-kpis', 'summary-table', 'hud-left', 'hud-right', 'rtx-stage-body']) {
  const txt = getEl(cid).innerHTML;
  if (!txt || txt.includes('NaN') || txt.includes('undefined') || txt.includes('~')) {
    throw new Error(`Invalid rendered DOM in #${cid}: ${txt}`);
  }
}
console.log('NODE_DOM_SMOKE_OK');
"""
        with tempfile.TemporaryDirectory() as td:
            p_json = Path(td) / "data.json"
            p_js = Path(td) / "app.js"
            p_json.write_text(m_json.group(1).replace("<\\/", "</"), encoding="utf-8")
            p_js.write_text(js_code, encoding="utf-8")
            run_proc = subprocess.run(
                ["node", "-e", smoke_harness, str(p_json), str(p_js)],
                capture_output=True,
                text=True,
                timeout=15,
            )
            assert run_proc.returncode == 0 and "NODE_DOM_SMOKE_OK" in run_proc.stdout, (
                f"Node.js runtime DOM smoke failed!\nSTDOUT: {run_proc.stdout}\nSTDERR: {run_proc.stderr}"
            )
            print("  [PASS] Node.js runtime DOM smoke test PASSED (0 NaN, 0 undefined, 0 '~')!")
    except FileNotFoundError:
        print("  [INFO] Node.js not installed; Python static JS verification passed.")


def build_mock_payload(isaac_dir: Path | None = None) -> dict[str, Any]:
    """Generate realistic 2-controller mock payload for `--mock-test` verification."""

    def synth_traj(start_xyz: list[float], goal_xyz: list[float], base_kw: float, is_rl: bool) -> dict[str, Any]:
        dur = 21.5 if is_rl else 29.5
        n_frames = int(dur * 10) + 10
        frames = []
        max_sway = 0.0
        max_tot = base_kw
        for i in range(n_frames):
            t = round(i * 0.1, 2)
            u = min(1.0, t / dur)
            s = u * u * (3.0 - 2.0 * u)
            x = start_xyz[0] + (goal_xyz[0] - start_xyz[0]) * s
            y = start_xyz[1] + (goal_xyz[1] - start_xyz[1]) * s
            pz = start_xyz[2] + (goal_xyz[2] - start_xyz[2]) * s + math.sin(math.pi * u) * (5.6 if is_rl else 6.4)
            L = max(2.6, BRIDGE_Z - pz)
            sway_amp = (0.06 if is_rl else 0.12) * math.sin(math.pi * u)
            tx = sway_amp * math.sin(t * 1.45)
            ty = sway_amp * 0.55 * math.cos(t * 1.35)
            sway_deg = math.degrees(math.hypot(tx, ty))
            px = x + L * math.sin(tx)
            py = y + L * math.sin(ty)
            crane_kw = (96.0 if is_rl else 160.0) * math.sin(math.pi * min(1.0, u * 1.35)) - (20.0 if u > 0.72 else 0.0)
            total_kw = base_kw + crane_kw
            max_sway = max(max_sway, sway_deg)
            max_tot = max(max_tot, total_kw)
            frames.append(
                {
                    "t": t,
                    "x": round(x, 3),
                    "y": round(y, 3),
                    "L": round(L, 3),
                    "px": round(px, 3),
                    "py": round(py, 3),
                    "pz": round(pz, 3),
                    "tx": round(tx, 4),
                    "ty": round(ty, 4),
                    "sway_deg": round(sway_deg, 2),
                    "crane_kw": round(crane_kw, 1),
                    "total_kw": round(total_kw, 1),
                    "collided": False,
                    "done": u >= 1.0,
                }
            )
        return {
            "summary": {
                "success": True,
                "collided": False,
                "cycle_s": dur,
                "max_sway_deg": round(max_sway, 2),
                "peak_total_kw": round(max_tot, 1),
                "cost_krw": 112.8 if is_rl else 130.6,
            },
            "frames": frames,
        }

    scenarios = [
        {
            "id": "maximum_onpeak",
            "short_title": "주간 최대부하 385kW · 20톤",
            "base_power_kw": 385.0,
            "coil_mass_kg": 20_000.0,
            "start_xyz": [5.5, 6.8, 3.8],
            "goal_xyz": [30.5, 14.8, 3.8],
            "trajectories": {
                "safe_lqr": synth_traj([5.5, 6.8, 3.8], [30.5, 14.8, 3.8], 385.0, False),
                "ppo_eco_safe": synth_traj([5.5, 6.8, 3.8], [30.5, 14.8, 3.8], 385.0, True),
            },
        },
        {
            "id": "medium_midpeak",
            "short_title": "주간 중간부하 199kW · 15톤",
            "base_power_kw": 199.3,
            "coil_mass_kg": 15_000.0,
            "start_xyz": [5.2, 16.5, 3.8],
            "goal_xyz": [30.8, 13.5, 3.8],
            "trajectories": {
                "safe_lqr": synth_traj([5.2, 16.5, 3.8], [30.8, 13.5, 3.8], 199.3, False),
                "ppo_eco_safe": synth_traj([5.2, 16.5, 3.8], [30.8, 13.5, 3.8], 199.3, True),
            },
        },
    ]

    ev_mock = {
        "peak_cap_kw": PLANT_PEAK_CAP_KW,
        "obstacles": OBSTACLES,
        "benchmarks": [
            {
                "controller": "safe_lqr",
                "success_pct": 100.0,
                "collision_pct": 0.0,
                "mean_cycle_s": 29.69,
                "max_sway_deg": 10.69,
                "p95_peak_total_kw": 525.3,
                "high_load_breach_pct": 91.07,
                "high_load_peak_excess_kw": 94.7,
                "high_load_p95_total_kw": 716.2,
            },
            {
                "controller": "ppo_eco_safe",
                "success_pct": 94.97,
                "collision_pct": 0.15,
                "mean_cycle_s": 23.50,
                "max_sway_deg": 8.15,
                "p95_peak_total_kw": 476.1,
                "high_load_breach_pct": 30.36,
                "high_load_peak_excess_kw": 19.1,
                "high_load_p95_total_kw": 697.2,
            },
        ],
        "training_summary": {"gpu_name": "NVIDIA RTX 6000 Ada 48GB"},
        "isaac_sim_meta": {
            "scenario": {"date": "21/11/2018 11:30", "base_power_kw": 385.0, "coil_mass_kg": 20_000.0},
        },
        "scenarios": scenarios,
    }

    rtx_media = (
        load_isaac_rtx_media(isaac_dir, ev_mock)
        if isaac_dir is not None
        else {"gif_data_uri": None, "gif_kb": 0.0, "keyframe_mid_data_uri": None, "keyframe_mid_kb": 0.0, "meta": ev_mock["isaac_sim_meta"]}
    )

    return {
        "hall": {
            "x": HALL_X,
            "y": HALL_Y,
            "bridge_z": BRIDGE_Z,
            "coil_radius": COIL_RADIUS,
            "coil_length": COIL_LENGTH,
        },
        "eval": sanitize_eval_bundle(ev_mock),
        "isaac_rtx": rtx_media,
    }


def run_mock_test() -> None:
    print("=== Running Ultra-Clean SteelCrane-IsaacRL Dashboard --mock-test ===")
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)

        print("\n[Case 1/2] Testing default overhead 3D comparison mode (no RTX GIF yet)...")
        payload_no_rtx = build_mock_payload(isaac_dir=None)
        html_no_rtx_path = td_path / "_mock_no_rtx.html"
        _, html_no_rtx = compile_html(payload_no_rtx, html_no_rtx_path)
        validate_html(html_no_rtx, html_no_rtx_path, expect_rtx_gif=False)

        print("\n[Case 2/2] Testing NVIDIA Isaac Sim 5.0 RTX base64 GIF & PNG tab...")
        fake_rtx_dir = td_path / "isaac_rtx"
        fake_rtx_dir.mkdir(parents=True, exist_ok=True)
        (fake_rtx_dir / "isaac_sim_rtx_comparison.gif").write_bytes(_TINY_GIF_BYTES)
        (fake_rtx_dir / "isaac_sim_keyframe_mid.png").write_bytes(_TINY_PNG_BYTES)
        payload_with_rtx = build_mock_payload(isaac_dir=fake_rtx_dir)
        html_rtx_path = td_path / "_mock_with_rtx.html"
        _, html_rtx = compile_html(payload_with_rtx, html_rtx_path)
        validate_html(html_rtx, html_rtx_path, expect_rtx_gif=True)

    print("\n[OK] All --mock-test checks PASSED cleanly!")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compile minimal zero-CDN offline 3D Steelworks Digital Twin dashboard (index.html)."
    )
    parser.add_argument(
        "--isaac-dir",
        type=Path,
        default=None,
        help="Optional directory containing isaac_sim_rtx_comparison.gif / isaac_sim_keyframe_mid.png.",
    )
    parser.add_argument(
        "--eval-bundle",
        type=Path,
        default=OUTPUTS_DIR / "eval_bundle.json",
        help="Path to eval_bundle.json (defaults to outputs/eval_bundle.json).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_DIR / "index.html",
        help="Output HTML path (defaults to index.html).",
    )
    parser.add_argument(
        "--mock-test",
        action="store_true",
        help="Run end-to-end build, Zero-CDN, JS syntax & Node DOM smoke tests without requiring real outputs.",
    )
    args = parser.parse_args()

    if args.mock_test:
        run_mock_test()
        return

    ev_raw = json.loads(args.eval_bundle.read_text(encoding="utf-8"))
    ev = sanitize_eval_bundle(ev_raw)
    isaac_rtx = load_isaac_rtx_media(args.isaac_dir, ev)

    payload = {
        "hall": {
            "x": HALL_X,
            "y": HALL_Y,
            "bridge_z": BRIDGE_Z,
            "coil_radius": COIL_RADIUS,
            "coil_length": COIL_LENGTH,
        },
        "eval": ev,
        "isaac_rtx": isaac_rtx,
    }

    size_bytes, html = compile_html(payload, args.output)
    validate_html(html, args.output, expect_rtx_gif=bool(isaac_rtx.get("gif_data_uri")))
    print(f"Built minimal zero-CDN 3D digital twin: {args.output} ({size_bytes / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
