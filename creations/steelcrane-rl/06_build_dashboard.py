"""Step 6: Compile ultra-clean, zero-CDN offline 3D Steelworks Digital Twin web app (index.html).

Minimal 3-part layout:
  1. Slim Top Bar + 3 Big Hero KPI Cards
  2. Center Hero: Side-by-Side 3D Simulation (Overhead Top-Down Default View + Intuitive Turntable Drag
     + NVIDIA Isaac Sim video tab) + Compact 3-Column Live Telemetry Strip (Power, Sway, Polar Radar)
  3. Bottom Compact Comparison Table ONLY (Zero ROI simulator, zero EDA/prose clutter)

Usage:
  python -X utf8 06_build_dashboard.py [--eval-bundle <eval_bundle.json>] [--isaac-dir <folder>] [--output <html>]
  python -X utf8 06_build_dashboard.py --mock-test

The page itself needs no other file. Only the Isaac Sim videos stay separate, in isaac_video/ next to
index.html, and the browser loads them when their tab is opened.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from config import (
    BRIDGE_Z,
    COIL_LENGTH,
    COIL_RADIUS,
    HALL_X,
    HALL_Y,
    MAX_STEPS,
    OBSTACLES,
    OUTPUTS_DIR,
    PLANT_PEAK_CAP_KW,
    PROJECT_DIR,
    SIM_DT,
)

ISAAC_MEDIA = "isaac_video"  # folder next to the page, from which the browser loads the videos
ISAAC_FILES = ("isaac_lqr.mp4", "isaac_ppo.mp4", "isaac_lqr.jpg", "isaac_ppo.jpg", "render_meta.json")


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
    --accent: var(--cyan);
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
    background: var(--accent);
  }
  .kpi-card.green { --accent: var(--green); }
  .kpi-card.amber { --accent: var(--amber); }
  .kpi-card.red { --accent: #f87171; }
  .kpi-card.flat { --accent: var(--muted); }
  .kpi-label {
    font-size: 12.5px;
    font-weight: 700;
    color: var(--muted);
  }
  .kpi-value {
    color: var(--accent);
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
    /* Both columns share one height: what the window leaves below the KPI cards, within limits.
       The 3D views and the graphs stretch to it, so the playback bar stays on a 1080p screen. */
    min-height: clamp(700px, calc(100vh - 240px), 806px);
    margin-bottom: 16px;
  }
  @media (max-width: 1120px) {
    .cockpit-grid { grid-template-columns: 1fr; min-height: 0; }
  }
  .stage-panel {
    flex: 1;
    display: flex;
    flex-direction: column;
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
  .scenario-pills.single .pill-btn:not(.active) { display: none; }
  .hidden { display: none !important; }

  /* Side-by-Side 3D Viewports */
  .sim-grid {
    flex: 1;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
  }
  @media (max-width: 900px) { .sim-grid { grid-template-columns: 1fr; } }
  .viewport {
    position: relative;
    display: flex;
    flex-direction: column;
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
    flex: 1 1 440px;
    min-height: 440px;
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

  /* Isaac Sim videos: the same two panels, with a square video in place of the canvas */
  .vp-video, .vp-note, .isaac-caption { display: none; }
  .isaac .vp-canvas, .isaac .vp-hint, .isaac #btn-reset-cam { display: none; }
  .isaac .vp-video {
    display: block;
    width: 100%;
    flex: 1 1 auto;
    aspect-ratio: 1;
    object-fit: contain;
    object-position: bottom;
    margin-top: 72px;  /* room for the labels, so that they never cover the crane */
  }
  .isaac .vp-status { background-color: rgba(6, 11, 22, 0.82); }
  .isaac .vp-note.show {
    display: block;
    position: absolute;
    left: 12px;
    right: 12px;
    bottom: 16px;
    padding: 9px 12px;
    border-radius: 10px;
    background: rgba(6, 11, 22, 0.86);
    border: 1px solid rgba(148, 163, 184, 0.4);
    font-size: 15px;
    font-weight: 800;
    text-align: center;
  }
  .isaac .vp-note.failed { background: rgba(127, 29, 29, 0.92); border-color: #ef4444; }
  .isaac .isaac-caption {
    display: block;
    margin-top: 10px;
    font-size: 12.5px;
    color: var(--muted);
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
    flex: 1 1 156px;
    min-height: 148px;
    display: block;
    border-radius: 10px;
    background: #070d1b;
  }

  /* Isaac Sim tab while there is no video */
  .rtx-panel {
    flex: 1;
    display: flex;
    flex-direction: column;
    justify-content: center;
    background: #060b16;
    border: 1px solid rgba(118, 185, 0, 0.36);
    border-radius: 14px;
    padding: 14px;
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

  /* 3. Bottom Compact Comparison Table ONLY */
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
  td.bad { font-weight: 800; color: #f87171; }
  td.neutral { font-weight: 700; color: var(--muted); }
  td .note { margin-left: 8px; font-size: 12.5px; color: var(--muted); }
  @media (max-width: 600px) {
    .table-card { padding: 16px 12px; }
    table { font-size: 13px; }
    th, td { padding: 10px 5px; }
    th:not(:first-child), td:not(:first-child) { white-space: nowrap; }
    td .note { display: block; margin-left: 0; }
  }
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
    <div class="gpu-badge hidden" id="gpu-badge">
      <span class="gpu-dot"></span>
      <span id="gpu-badge-text"></span>
    </div>
  </header>

  <section class="hero-grid" id="hero-kpis"></section>

  <!-- 2. COCKPIT HERO — LEFT: 3D STAGE + PLAYBAR | RIGHT: 3 LIVE GRAPHS STACKED -->
  <section class="cockpit-grid">
    <div class="stage-shell">
      <div class="stage-topbar">
        <div class="seg-tabs">
          <button class="seg-btn active" id="tab-sim">실시간 3D 좌우 비교</button>
          <button class="seg-btn rtx" id="tab-rtx">NVIDIA Isaac Sim 영상</button>
        </div>
        <div class="scenario-pills" id="scenario-pills"></div>
      </div>

      <!-- BOTH TABS: the same two panels show the interactive 3D scene or the Isaac Sim videos -->
      <div id="panel-sim" class="stage-panel">
        <div class="sim-grid">
          <div class="viewport" id="wrap-left">
            <div class="vp-head">
              <span style="color:var(--amber)">기존 표준 LQR</span>
              <span class="vp-cycle base" id="left-cycle-pill">--초</span>
            </div>
            <canvas id="canvas-left" class="vp-canvas"></canvas>
            <video id="video-left" class="vp-video" muted playsinline preload="auto" aria-label="Isaac Sim으로 그린 기존 표준 LQR의 이송"></video>
            <div class="vp-overlay" id="hud-left"></div>
            <div class="vp-status" id="badge-left">안전 이송 중</div>
            <div class="vp-note" id="note-left"></div>
            <div class="vp-hint">드래그 회전 · 휠 확대</div>
          </div>

          <div class="viewport ours" id="wrap-right">
            <div class="vp-head">
              <span style="color:var(--cyan)">우리 강화학습 AI</span>
              <span class="vp-cycle ours" id="right-cycle-pill">--초</span>
            </div>
            <canvas id="canvas-right" class="vp-canvas"></canvas>
            <video id="video-right" class="vp-video" muted playsinline preload="auto" aria-label="Isaac Sim으로 그린 강화학습 AI의 이송"></video>
            <div class="vp-overlay" id="hud-right"></div>
            <div class="vp-status" id="badge-right">안전 이송 중</div>
            <div class="vp-note" id="note-right"></div>
            <div class="vp-hint">좌우 동시 시점 회전</div>
          </div>
        </div>

        <p class="isaac-caption" id="isaac-caption"></p>

        <div class="playbar">
          <button id="btn-play" class="ctrl-btn primary">⏸ 일시정지</button>
          <button id="btn-restart" class="ctrl-btn">↺ 처음부터</button>
          <button id="btn-reset-cam" class="ctrl-btn">⌖ 시점 초기화</button>
          <input type="range" id="scrubber" min="0" max="100" value="0" step="1" />
          <div class="time-lbl" id="time-readout">0.0초 / 0.0초</div>
        </div>
      </div>

      <!-- ISAAC SIM TAB while there is no video -->
      <div id="panel-rtx" class="stage-panel hidden">
        <div class="rtx-panel">
          <div class="rtx-empty"><strong>Isaac Sim 영상 준비 중</strong></div>
        </div>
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

  <!-- 3. BOTTOM COMPACT COMPARISON TABLE ONLY -->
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
const LIMIT_S = Math.round(APP_DATA.eval.time_limit_s);

const SCENARIO_KO = {
  maximum_onpeak: '주간 최대부하 385kW · 20톤',
  medium_midpeak: '중간부하 199kW · 15톤',
};

const CLEAN_SCENARIOS = APP_DATA.eval.scenarios || [];
const CLIP = APP_DATA.isaac_clip;  // the two Isaac Sim videos, or null while there is no render
const SIM_FPS = 10;                // trajectory frames per second of simulation time
const PLAY_SPEED = 1.2;            // both tabs play 1.2 times faster than simulation time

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
function updateHud(hudEl, badgeEl, wrapEl, traj, frameIdx, isOurs) {
  const last = traj.frames.length - 1;
  const fr = traj.frames[Math.min(frameIdx, last)];
  const breached = fr.total_kw > PEAK_CAP;
  let statusTxt = '안전 이송 중';
  let col = isOurs ? '#22d3ee' : '#f59e0b';
  if (fr.collided) { statusTxt = '충돌 위험!'; col = '#ef4444'; }
  else if (fr.done) { statusTxt = '착지 완료 ✓'; col = '#22c55e'; }
  else if (!traj.summary.success && frameIdx >= last) { statusTxt = `${LIMIT_S}초 안에 미완료`; col = '#ef4444'; }
  else if (breached) { statusTxt = '피크 초과!'; col = '#ef4444'; }

  badgeEl.textContent = statusTxt;
  badgeEl.style.color = col;
  badgeEl.style.borderColor = col;
  badgeEl.style.backgroundImage = `linear-gradient(${col}22, ${col}22)`;

  if (breached || fr.collided) wrapEl.classList.add('breach');
  else wrapEl.classList.remove('breach');

  const pwrColor = breached ? '#f87171' : '#4ade80';
  const swColor = fr.sway_deg > 9.0 ? '#fbbf24' : '#f8fafc';
  const power = `<div><span class="lbl">공장 전력:</span><span style="color:${pwrColor}">${Math.round(fr.total_kw)} / ${Math.round(PEAK_CAP)} kW</span></div>`;
  hudEl.innerHTML = activeTab === 'rtx'
    ? `<div><span class="lbl">시간:</span>${fr.t.toFixed(1)}초</div>${power}`
    : `${power}<div><span class="lbl">코일 흔들림:</span><span style="color:${swColor}">${fr.sway_deg.toFixed(1)}°</span></div>`;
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
// ISAAC SIM TAB: two videos on the same clock as the labels and the graphs (video time is simulation time)
// ============================================================
const VIDEOS = ['video-left', 'video-right'].map(id => document.getElementById(id));
const HALF_VIDEO_FRAME = 0.025;  // aim at the middle of a video frame (20 per second), not at its edge

function openClip() {
  setScene(CLEAN_SCENARIOS.findIndex(sc => sc.id === CLIP.scene));
  CLIP.videos.forEach((file, i) => {
    if (VIDEOS[i].src) return;
    VIDEOS[i].poster = file.still;
    VIDEOS[i].defaultPlaybackRate = PLAY_SPEED;
    VIDEOS[i].src = file.video;
  });
  setPlaying(true);
  runVideos(0, true, 0);  // still inside the click, because a phone only starts a video on a touch
}

// Moves both videos and returns the new time of the page. While they run, the page takes its time from the first one,
// so labels and graphs always fit the picture, and the other one catches up by running a little faster or slower.
// After a jump (bar, restart, replay) the videos go to the time of the page.
function runVideos(t, run, dt) {
  const usable = VIDEOS.filter(v => !v.error);
  const running = usable.filter(v => !(v.ended || t >= v.duration));  // a shorter video holds its last frame
  const waiting = running.filter(v => v.seeking || v.readyState < 3);
  const first = run && !waiting.length ? running[0] : undefined;
  if (first && Math.abs(first.currentTime - t) < 0.5) t = first.currentTime;
  for (const v of usable) {
    const moving = run && running.includes(v);
    const goal = moving ? t : Math.min(t + HALF_VIDEO_FRAME, v.duration - HALF_VIDEO_FRAME);
    const off = v.currentTime - goal;
    if (Math.abs(off) <= (moving ? 0.5 : 0.03)) {
      v.asked = null;
      v.playbackRate = PLAY_SPEED * (off > 0.04 ? 0.9 : off < -0.04 ? 1.1 : 1);
    } else if (!v.seeking && goal >= 0) {  // not while the length is unknown
      if (v.asked === goal) return v.currentTime;  // cannot jump (server without byte ranges): stay with the picture
      v.asked = v.currentTime = goal;
    }
    if (moving && (!waiting.length || waiting.includes(v))) {
      if (v.paused) v.play().catch(e => { if (e.name === 'NotAllowedError') setPlaying(false); });
    } else if (!v.paused) v.pause();
  }
  return run && !running.length ? t + dt * PLAY_SPEED : t;
}

function updateNote(noteEl, video, traj, frameIdx) {
  const missed = !traj.summary.success && frameIdx >= traj.frames.length - 1;
  noteEl.textContent = video.error ? '영상을 불러오지 못했습니다'
    : !(video.duration > 0) ? '영상 불러오는 중'
    : missed ? `${LIMIT_S}초 안에 도착하지 못했습니다` : '';
  noteEl.classList.toggle('show', noteEl.textContent !== '');
  noteEl.classList.toggle('failed', missed && !video.error);
}

// ============================================================
// BETTER OR WORSE: every sign and colour in the cards and the table comes from here
// ============================================================
const UNITS = {
  percent: { digits: 1, unit: '%', diffUnit: '%p' },
  seconds: { digits: 1, unit: '초', diffUnit: '%', relative: true },
  degrees: { digits: 1, unit: '°', diffUnit: '%', relative: true },
  count: { digits: 0, unit: '회', diffUnit: '회' },
  power: { digits: 0, unit: ' kW', diffUnit: ' kW' },
};

function compare(base, ours, better, unitKey) {
  const u = UNITS[unitKey];
  const show = v => v.toFixed(u.digits) + u.unit;
  const diff = u.relative ? ((ours - base) / base) * 100.0 : ours - base;
  if (show(base) === show(ours)) return { base: show(base), ours: show(ours), diff: '차이 없음', cls: 'neutral' };
  const improved = better === 'higher' ? ours > base : ours < base;
  return {
    base: show(base),
    ours: show(ours),
    diff: `${diff > 0 ? '+' : ''}${diff.toFixed(u.digits)}${u.diffUnit}`,
    cls: improved ? 'good' : 'bad',
  };
}

function kpiCard(c, accent, label, value, sub) {
  const tone = { good: accent, bad: 'red', neutral: 'flat' }[c.cls];
  return `
    <div class="kpi-card ${tone}">
      <div class="kpi-label">${label}</div>
      <div class="kpi-value">${value}</div>
      <div class="kpi-sub">${sub}</div>
    </div>`;
}

// ============================================================
// INIT MINIMAL UI (3 KPI + STAGE + 3 SCOPES + COMPACT TABLE ONLY)
// ============================================================
function setTab(mode) {
  activeTab = mode;
  const showVideos = mode === 'rtx' && CLIP !== null;
  const showEmpty = mode === 'rtx' && CLIP === null;
  document.getElementById('tab-sim').classList.toggle('active', mode === 'sim');
  document.getElementById('tab-rtx').classList.toggle('active', mode === 'rtx');
  document.getElementById('panel-sim').classList.toggle('hidden', showEmpty);
  document.getElementById('panel-sim').classList.toggle('isaac', showVideos);
  document.getElementById('panel-rtx').classList.toggle('hidden', !showEmpty);
  document.getElementById('scenario-pills').classList.toggle('hidden', showEmpty);
  document.getElementById('scenario-pills').classList.toggle('single', showVideos);  // the videos show one scene
  if (showVideos) openClip();
  else VIDEOS.forEach(v => v.pause());
}

function setScene(idx) {
  curScIdx = idx;
  playFrameFloat = 0;
  document.getElementById('scenario-pills').querySelectorAll('.pill-btn').forEach((el, j) => el.classList.toggle('active', j === idx));
  syncScenarioMeta();
}

function setPlaying(on) {
  playing = on;
  document.getElementById('btn-play').textContent = on ? '⏸ 일시정지' : '▶ 재생';
}

function cycleText(summary) {
  return summary.success ? `${summary.cycle_s.toFixed(1)}초` : `${LIMIT_S}초 안에 미완료`;
}

function syncScenarioMeta() {
  document.getElementById('left-cycle-pill').textContent = cycleText(getLeftTraj().summary);
  document.getElementById('right-cycle-pill').textContent = cycleText(getRightTraj().summary);
  document.getElementById('scrubber').max = String(getMaxFrames() - 1);
}

function initUI() {
  const { base, rl } = getBenchPair();
  const ts = APP_DATA.eval.training_summary || {};

  // The training GPU comes from the evaluation data; without it there is no badge
  if (ts.gpu_name) {
    document.getElementById('gpu-badge-text').textContent = ts.gpu_name.replace('NVIDIA GeForce ', 'NVIDIA ').replace(' Generation', '');
    document.getElementById('gpu-badge').classList.remove('hidden');
  }

  const cmp = (key, better, unitKey) => compare(base[key], rl[key], better, unitKey);
  const time = cmp('mean_cycle_s', 'lower', 'seconds');
  const sway = cmp('max_sway_deg', 'lower', 'degrees');
  const collisions = cmp('collision_count', 'lower', 'count');
  const highDone = cmp('high_load_delivered_pct', 'higher', 'percent');
  const highBreach = cmp('high_load_breach_pct', 'lower', 'percent');
  const highBoth = cmp('high_load_delivered_within_cap_pct', 'higher', 'percent');
  const arrow = c => `${c.base} → ${c.ours}`.replaceAll('100.0%', '100%');
  const word = (c, good, bad, same) => ({ good, bad, neutral: same })[c.cls];

  // 1) 3 BIG HERO KPI CARDS
  document.getElementById('hero-kpis').innerHTML = [
    kpiCard(time, 'cyan', word(time, '이송 시간 단축', '이송 시간 증가', '이송 시간'), time.diff, arrow(time)),
    kpiCard(highBoth, 'green', `고부하에서 제시간에 ${PEAK_CAP}kW 안 넘기고 이송 완료`, arrow(highBoth),
      `피크 초과율 ${arrow(highBreach)} · ${LIMIT_S}초 안 이송 완료 ${arrow(highDone)}`),
    kpiCard(sway, 'amber', word(sway, '최대 흔들림 억제', '최대 흔들림 증가', '최대 흔들림'), arrow(sway),
      `흔들림 ${sway.diff} · 충돌 ${arrow(collisions)}`),
  ].join('');

  // 2) TABS & SCENARIO PILLS
  if (CLIP) {
    document.getElementById('isaac-caption').textContent =
      `움직임은 자체 PyTorch 시뮬레이터로 계산했고, 화면은 NVIDIA Isaac Sim ${CLIP.version}으로 그렸습니다. `
      + '설비 모양과 배경은 이해를 돕기 위해 꾸민 것입니다.';
  }
  for (const mode of ['sim', 'rtx']) {
    document.getElementById(`tab-${mode}`).onclick = () => { if (activeTab !== mode) setTab(mode); };
  }
  setTab('sim');  // the page always opens on the 3D comparison; the videos load when their tab is opened

  const pillBox = document.getElementById('scenario-pills');
  CLEAN_SCENARIOS.forEach((sc, idx) => {
    const b = document.createElement('button');
    b.className = 'pill-btn' + (idx === 0 ? ' active' : '');
    b.textContent = SCENARIO_KO[sc.id] || sc.short_title;
    b.onclick = () => setScene(idx);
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

  document.getElementById('btn-play').onclick = () => setPlaying(!playing);
  document.getElementById('btn-restart').onclick = () => {
    playFrameFloat = 0;
    setPlaying(true);
  };
  document.getElementById('btn-reset-cam').onclick = () => {
    cam.yaw = DEFAULT_CAM.yaw;
    cam.pitch = DEFAULT_CAM.pitch;
    cam.zoom = DEFAULT_CAM.zoom;
  };
  document.getElementById('scrubber').oninput = e => {
    playFrameFloat = Number(e.target.value);
    setPlaying(false);
  };

  // 3) BOTTOM COMPACT COMPARISON TABLE ONLY
  const rows = [
    [`이송 완료율 (${LIMIT_S}초 안 정밀 착지)`, cmp('success_pct', 'higher', 'percent')],
    ['장애물 충돌', collisions],
    [`평균 1회 이송 시간<span class="note">못 끝낸 이송은 ${LIMIT_S}초로 계산</span>`, time],
    ['최대 코일 흔들림<span class="note">이송마다 잰 최댓값의 평균</span>', sway],
    [`고부하 이송 완료율<span class="note">공장 전력 320kW 이상 ${base.high_load_episodes}회</span>`, highDone],
    [`고부하 ${PEAK_CAP}kW 초과율`, highBreach],
    [`제시간에 ${PEAK_CAP}kW 안 넘기고 이송 완료 (고부하)`, highBoth],
    [`제시간에 ${PEAK_CAP}kW 안 넘기고 이송 완료 (전체)`, cmp('delivered_within_cap_pct', 'higher', 'percent')],
    ['공장 총전력 P95 (전체)<span class="note">이송마다 잰 최댓값 기준</span>', cmp('p95_peak_total_kw', 'lower', 'power')],
  ];
  document.getElementById('summary-table').innerHTML = `
    <thead>
      <tr>
        <th>지표</th>
        <th>기존 LQR</th>
        <th class="ours-col">우리 AI</th>
        <th>차이</th>
      </tr>
    </thead>
    <tbody>${rows.map(([label, c]) => `
      <tr>
        <td>${label}</td>
        <td>${c.base}</td>
        <td class="ours-val">${c.ours}</td>
        <td class="${c.cls}">${c.diff}</td>
      </tr>`).join('')}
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
  const showVideos = activeTab === 'rtx' && CLIP !== null;
  if (showVideos) playFrameFloat = runVideos(playFrameFloat / SIM_FPS, playing, dt) * SIM_FPS;
  else if (playing && activeTab === 'sim') playFrameFloat += dt * SIM_FPS * PLAY_SPEED;
  if (playing && playFrameFloat >= maxF + (showVideos ? 36 : 18)) playFrameFloat = 0;  // short stop, then replay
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
  }
  if (showVideos) {
    updateNote(document.getElementById('note-left'), VIDEOS[0], lt, idx);
    updateNote(document.getElementById('note-right'), VIDEOS[1], rt, idx);
  }
  if (showVideos || activeTab === 'sim') {
    updateHud(document.getElementById('hud-left'), document.getElementById('badge-left'), document.getElementById('wrap-left'), lt, idx, false);
    updateHud(document.getElementById('hud-right'), document.getElementById('badge-right'), document.getElementById('wrap-right'), rt, idx, true);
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


def mp4_seconds(path: Path) -> float:
    """Length of an MP4 video, read from its movie header."""
    data, pos = path.read_bytes(), 0
    while pos + 8 <= len(data):
        size, kind = struct.unpack_from(">I4s", data, pos)
        header = 8
        if size == 1:
            if pos + 16 > len(data):
                break
            size = struct.unpack_from(">Q", data, pos + 8)[0]
            header = 16
        elif size == 0:
            size = len(data) - pos
        if size < header or pos + size > len(data):
            break
        if kind == b"moov":
            end = pos + size
            idx = data.find(b"mvhd", pos + header, end)
            if idx != -1:
                at = idx + 4  # version and flags, two dates, time scale, length
                if at < end:
                    need = at + 32 if data[at] else at + 20
                    if need <= end:
                        scale, length = struct.unpack_from(">IQ", data, at + 20) if data[at] else struct.unpack_from(">II", data, at + 12)
                        if scale > 0:
                            return length / scale
        pos += size
    raise SystemExit(f"{path} is not an MP4 video.")


def load_isaac_clip(folder: Path, ev: dict[str, Any], media: Path) -> dict[str, Any]:
    """Check the two Isaac Sim videos against the evaluation, copy them next to the page and describe them.

    The labels over the videos and the graphs come from the evaluation, so the build stops unless the
    videos show the same checkpoint and the same runs in the same time.
    """
    missing = [n for n in ISAAC_FILES if not (folder / n).is_file()]
    if missing:
        raise SystemExit(f"{folder}: {', '.join(missing)} missing.")
    meta = json.loads((folder / "render_meta.json").read_text(encoding="utf-8"))
    missing = [k for k in ("isaac_sim_version", "complete", "model", "scenario", "runs") if not meta.get(k)]
    if missing:
        raise SystemExit(f"{folder / 'render_meta.json'}: {', '.join(missing)} missing or false.")
    if meta["model"] != ev.get("model"):
        brief = lambda m: {k: (m or {}).get(k) for k in ("iter", "total_steps", "width", "depth")}
        raise SystemExit(
            f"The Isaac Sim videos show another checkpoint: videos {brief(meta['model'])}, evaluation {brief(ev.get('model'))}. "
            f"Pass the matching ones with --isaac-dir, or delete {folder} to build without videos."
        )
    scene = next((sc for sc in ev["scenarios"] if sc["id"] == meta["scenario"]["id"] and sc["id"] in PAGE_SCENARIOS), None)
    if scene is None:
        raise SystemExit(f"The Isaac Sim videos show {meta['scenario']['id']}, which is not on the page.")
    lengths = []
    for name, controller in (("lqr", "safe_lqr"), ("ppo", "ppo_eco_safe")):
        run, clip = scene["trajectories"][controller], meta["runs"][name]["summary"]
        page = run["summary"]
        if (
            clip["success"] != page["success"]
            or abs(clip["cycle_s"] - page["cycle_s"]) > 0.1
            or abs(clip["peak_total_kw"] - page["peak_total_kw"]) > 1.0
        ):
            raise SystemExit(f"isaac_{name}.mp4 shows another run than the page: video {clip}, page {page}.")
        lengths.append(mp4_seconds(folder / f"isaac_{name}.mp4"))
        end = run["frames"][-1]["t"]  # the page shows up to 1.5 s after the landing, a video may stop earlier
        if not end - 1.7 <= lengths[-1] <= end + 0.5:
            raise SystemExit(f"isaac_{name}.mp4 is {lengths[-1]:.2f} s long, but its run ends at {end:.2f} s. Wrong frame rate?")

    if folder.resolve() != media.resolve():
        media.mkdir(parents=True, exist_ok=True)
        for n in ISAAC_FILES:
            shutil.copyfile(folder / n, media / n)
    # The hash in the address makes the browser fetch a new video when the file behind it changes
    url = lambda n: f"{ISAAC_MEDIA}/{n}?v={hashlib.sha256((media / n).read_bytes()).hexdigest()[:8]}"
    print(
        f"  [PASS] Isaac Sim {meta['isaac_sim_version']} videos show the evaluated checkpoint and the page's runs "
        f"(LQR {lengths[0]:.2f} s, AI {lengths[1]:.2f} s)."
    )
    return {
        "version": meta["isaac_sim_version"],
        "scene": scene["id"],
        "videos": [{"video": url(f"isaac_{n}.mp4"), "still": url(f"isaac_{n}.jpg")} for n in ("lqr", "ppo")],
    }


PAGE_SCENARIOS = ("maximum_onpeak", "medium_midpeak")
REQUIRED_METRICS = (
    "high_load_episodes",
    "delivered_within_cap_pct",
    "high_load_delivered_pct",
    "high_load_delivered_within_cap_pct",
    "collision_count",
)


def sanitize_eval_bundle(ev: dict[str, Any]) -> dict[str, Any]:
    """Keep strictly the focused 2-controller data (safe_lqr + ppo_eco_safe) needed by the minimal UI."""
    allowed = ("safe_lqr", "ppo_eco_safe")
    out: dict[str, Any] = {
        "peak_cap_kw": ev.get("peak_cap_kw", PLANT_PEAK_CAP_KW),
        "time_limit_s": MAX_STEPS * SIM_DT,
        "obstacles": ev.get("obstacles", OBSTACLES),
    }

    if isinstance(ev.get("benchmarks"), list):
        filtered_bm = [b for b in ev["benchmarks"] if b.get("controller") in allowed]
        order = {"safe_lqr": 0, "ppo_eco_safe": 1}
        filtered_bm.sort(key=lambda b: order.get(b.get("controller", ""), 99))
        out["benchmarks"] = filtered_bm
    else:
        out["benchmarks"] = []
    for b in out["benchmarks"]:
        missing = [k for k in REQUIRED_METRICS if k not in b]
        if missing:
            raise SystemExit(f"{b['controller']}: {', '.join(missing)} missing. Re-run 03_evaluate_and_roi.py first.")

    # A page scenario stays even when the AI fails it: the page then says that it did not finish.
    clean_sc = []
    for sc in ev.get("scenarios") or []:
        trajs = sc.get("trajectories") or {}
        landed = ((trajs.get("ppo_eco_safe") or {}).get("summary") or {}).get("success")
        shown = sc.get("id") in PAGE_SCENARIOS
        print(f"  [SCENARIO] {sc.get('id')}: {'on the page' if shown else 'NOT on the page'}, AI landed in time: {'yes' if landed else 'NO'}")
        if not shown:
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


def build_page(ev_raw: dict[str, Any], out_path: Path, isaac_dir: Path | None = None) -> dict[str, Any] | None:
    """Write the page, with the Isaac Sim videos next to it when there are any, and test it."""
    media = out_path.parent / ISAAC_MEDIA
    clip = load_isaac_clip(isaac_dir or media, ev_raw, media) if isaac_dir or media.is_dir() else None
    payload = {
        "hall": {
            "x": HALL_X,
            "y": HALL_Y,
            "bridge_z": BRIDGE_Z,
            "coil_radius": COIL_RADIUS,
            "coil_length": COIL_LENGTH,
        },
        "eval": sanitize_eval_bundle(ev_raw),
        "isaac_clip": clip,
    }
    _, html = compile_html(payload, out_path)
    return validate_html(html, out_path)


def validate_html(html: str, out_path: Path) -> dict[str, Any] | None:
    """Verify Zero-CDN, naming/tilde hygiene, balanced tags/JS delimiters, JSON validity & Node DOM smoke.

    Returns what the page shows (cards, table, labels, Isaac Sim tab), or None when Node.js is not installed.
    """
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
    assert not re.search(r"Isaac Sim \d", ui_only, flags=re.IGNORECASE), "Isaac Sim version hard-coded in the page: read it from the render metadata!"
    print("  [PASS] Naming ('광양 대우스틸'), no night-time scenario, 2-controller hygiene & zero-tilde UI verified.")

    assert html.count("<script") == html.count("</script>"), "Unbalanced <script> tags!"
    m_json = re.search(r'<script id="appDataJson" type="application/json">(.*?)</script>', html, flags=re.DOTALL)
    assert m_json, "Missing embedded appDataJson block!"
    parsed = json.loads(m_json.group(1).replace("<\\/", "</"))
    bm_keys = [b["controller"] for b in parsed["eval"]["benchmarks"]]
    assert bm_keys == ["safe_lqr", "ppo_eco_safe"], f"Unexpected benchmark controllers: {bm_keys}"
    clip = parsed["isaac_clip"]
    for path in [p for v in clip["videos"] for p in v.values()] if clip else []:
        assert (out_path.parent / path.split("?")[0]).is_file(), f"The page refers to a file that is not there: {path}"
    print(f"  [PASS] Embedded JSON valid (controllers={bm_keys}, scenarios={len(parsed['eval']['scenarios'])}, Isaac Sim videos={'yes' if clip else 'no'}).")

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
            encoding="utf-8",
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
  classList: { flags: {}, add(name) { this.flags[name] = true; }, remove(name) { this.flags[name] = false; }, toggle(name, on) { this.flags[name] = on; } },
  getBoundingClientRect: () => ({ width: 640, height: 320 }),
  getContext: mkCtx,
  appendChild() {},
  addEventListener() {},
  setPointerCapture() {},
  querySelectorAll: () => [],
});
const makeVideo = (id) => {
  let at = 0;
  const v = Object.assign(makeEl(id), {
    src: '', poster: '', paused: true, seeking: false, ended: false, error: null, readyState: 0, duration: NaN, defaultPlaybackRate: 1,
    play() { v.paused = false; return Promise.resolve(); },
    pause() { v.paused = true; },
  });
  Object.defineProperty(v, 'currentTime', { get: () => at, set: x => { at = v.cannotJump ? 0 : x; v.ended = false; } });
  v.advance = seconds => {
    const end = v.duration - 0.001;  // some browsers stop a little before the stated length
    at = Math.min(at + seconds * v.playbackRate, end);
    if (at === end) v.ended = v.paused = true;
  };
  return v;
};
const els = new Map();
const getEl = (id) => {
  if (!els.has(id)) {
    const e = id.startsWith('video-') ? makeVideo(id) : makeEl(id);
    if (id === 'appDataJson') e.textContent = payloadText;
    els.set(id, e);
  }
  return els.get(id);
};
const pills = [];
global.document = {
  getElementById: getEl,
  createElement: (tag) => { pills.push(makeEl(tag)); return pills.at(-1); },
  querySelectorAll: () => [],
};
global.window = { devicePixelRatio: 1, addEventListener() {} };
let rafCb = null;
global.requestAnimationFrame = (cb) => { rafCb = cb; return 1; };
new Function(jsCode)();
const flags = id => getEl(id).classList.flags;
const opensOn3D = flags('panel-sim').hidden === false && flags('panel-sim').isaac === false;
if (typeof getEl('btn-reset-cam').onclick === 'function') getEl('btn-reset-cam').onclick();
if (typeof rafCb === 'function') rafCb(120);
const checkText = ids => {
  for (const id of ids) {
    const txt = getEl(id).innerHTML;
    if (!txt || txt.includes('NaN') || txt.includes('undefined') || txt.includes('~')) {
      throw new Error(`Invalid rendered DOM in #${id}: ${txt}`);
    }
  }
};
checkText(['hero-kpis', 'summary-table', 'hud-left', 'hud-right']);

// ISAAC SIM TAB: open it, play, pause, move the bar, restart, watch the end and the replay
const data = JSON.parse(payloadText);
const clip = data.isaac_clip;
const videos = [getEl('video-left'), getEl('video-right')];
const must = (ok, what) => {
  if (!ok) throw new Error(`Isaac tab: ${what} (page ${clock()} s, videos ${videos.map(v => v.currentTime.toFixed(2)).join(' / ')} s)`);
};
const clock = () => Number(getEl('scrubber').value) / 10;
const near = (a, b) => Math.abs(a - b) < 0.16;
let now = 120, ends = [], notes = [];
const run = seconds => {
  for (let i = 0; i < seconds * 50; i++) {
    now += 20;
    videos.forEach((v, k) => {
      if (!v.src) return;
      if (!v.readyState) { v.readyState = 4; v.duration = ends[k]; v.playbackRate = v.defaultPlaybackRate; }
      if (!v.paused) v.advance(0.02);
    });
    rafCb(now);
  }
};
const scene = () => ['left-cycle-pill', 'right-cycle-pill'].map(id => getEl(id).textContent).join();
const clipScene = scene();  // the page starts with the first scene, which is the one in the videos
if (pills.length > 1) pills[1].onclick();
must(videos.every(v => !v.src && !v.poster), 'a video is loaded before its tab is opened');
getEl('tab-rtx').onclick();
if (clip) {
  must(flags('panel-sim').isaac === true && flags('panel-sim').hidden === false && flags('panel-rtx').hidden === true, 'the videos are not shown');
  must(videos.every((v, k) => v.src === clip.videos[k].video && v.poster === clip.videos[k].still), 'the videos are not loaded');
  must(data.eval.scenarios[0].id !== clip.scene || scene() === clipScene, 'the graphs do not switch to the scene of the videos');
  const runs = Object.values(data.eval.scenarios.find(sc => sc.id === clip.scene).trajectories);
  ends = runs.map(r => r.frames.length / 10 - 0.3);
  run(5);
  must(near(clock(), 6) && videos.every(v => near(v.currentTime, clock())), 'page and videos do not run together');
  checkText(['hud-left', 'hud-right']);
  must(getEl('hud-left').innerHTML.includes(`${clock().toFixed(1)}초`), 'the time label does not fit');
  videos[1].currentTime -= 0.3;
  run(3);
  must(Math.abs(videos[0].currentTime - videos[1].currentTime) < 0.06, 'a video that is late does not catch up');
  getEl('btn-play').onclick();
  const stopped = clock();
  run(1);
  must(clock() === stopped && videos.every(v => v.paused && near(v.currentTime, stopped)), 'pause does not stop everything');
  getEl('scrubber').oninput({ target: { value: '123' } });
  run(0.1);
  must(clock() === 12.3 && videos.every(v => near(v.currentTime, 12.3)), 'the bar does not move everything');
  videos.forEach(v => { v.cannotJump = true; });
  getEl('scrubber').oninput({ target: { value: '200' } });
  run(0.2);
  must(videos.every(v => near(v.currentTime, clock())), 'the page shows another time than videos that cannot jump');
  videos.forEach(v => { v.cannotJump = false; });
  getEl('btn-restart').onclick();
  run(1);
  must(near(clock(), 1.2) && videos.every(v => !v.paused && near(v.currentTime, clock())), 'restart does not start everything again');
  const last = Math.max(...runs.map(r => r.frames.length)) / 10;
  run((last + 1.5) / 1.2 - 1);
  must(near(clock(), last - 0.1) && videos.every((v, k) => near(v.currentTime, ends[k])), 'the videos do not hold their last frame');
  notes = ['note-left', 'note-right'].map(id => getEl(id).textContent);
  run(4);
  must(clock() < 5 && videos.every(v => !v.paused && near(v.currentTime, clock())), 'the replay does not start');
  getEl('tab-sim').onclick();
  must(videos.every(v => v.paused) && flags('panel-sim').isaac === false, 'the videos go on behind the 3D comparison');
} else {
  must(flags('panel-rtx').hidden === false && flags('panel-sim').hidden === true, 'the empty tab is not shown');
}
console.log('NODE_DOM_SMOKE_OK');
console.log(JSON.stringify({
  cards: getEl('hero-kpis').innerHTML,
  table: getEl('summary-table').innerHTML,
  aiCycle: getEl('right-cycle-pill').textContent,
  caption: getEl('isaac-caption').textContent,
  notes,
  opensOn3D,
}));
"""
        with tempfile.TemporaryDirectory() as td:
            p_json = Path(td) / "data.json"
            p_js = Path(td) / "app.js"
            p_json.write_text(m_json.group(1).replace("<\\/", "</"), encoding="utf-8")
            p_js.write_text(js_code, encoding="utf-8")
            run_proc = subprocess.run(
                ["node", "-e", smoke_harness, str(p_json), str(p_js)],
                capture_output=True,
                encoding="utf-8",
                timeout=15,
            )
            assert run_proc.returncode == 0 and "NODE_DOM_SMOKE_OK" in run_proc.stdout, (
                f"Node.js runtime DOM smoke failed!\nSTDOUT: {run_proc.stdout}\nSTDERR: {run_proc.stderr}"
            )
            print("  [PASS] Node.js runtime DOM smoke test PASSED (0 NaN, 0 undefined, 0 '~')!")
            if clip:
                print("  [PASS] Isaac Sim tab: videos, labels and graphs run, pause, jump and replay together.")
            page = json.loads(run_proc.stdout.strip().splitlines()[-1])
            assert page["opensOn3D"], "The page must open on the 3D comparison, also when there are videos!"
            return page
    except FileNotFoundError:
        print("  [INFO] Node.js not installed; Python static JS verification passed.")
        return None


def mock_evaluation(ai_worse: bool = False) -> dict[str, Any]:
    """Generate a realistic 2-controller evaluation for `--mock-test` verification.

    ai_worse makes the AI lose on every measure and fail the first scenario.
    """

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
            "short_title": "중간부하 199kW · 15톤",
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
        "model": {"iter": 7, "total_steps": 1000, "width": 8, "depth": 1, "val_metrics": {"success_pct": 90.0}},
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
                "high_load_episodes": 112,
                "delivered_within_cap_pct": 93.41,
                "high_load_delivered_pct": 100.0,
                "high_load_delivered_within_cap_pct": 8.93,
                "collision_count": 0,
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
                "high_load_episodes": 112,
                "delivered_within_cap_pct": 94.34,
                "high_load_delivered_pct": 61.61,
                "high_load_delivered_within_cap_pct": 50.0,
                "collision_count": 3,
            },
        ],
        "training_summary": {"gpu_name": "NVIDIA MOCK GPU"},
        "scenarios": scenarios,
    }
    if ai_worse:
        lqr, ai = ev_mock["benchmarks"]
        for k in ("success_pct", "delivered_within_cap_pct", "high_load_delivered_pct", "high_load_delivered_within_cap_pct"):
            ai[k] = lqr[k] * 0.8
        for k in ("mean_cycle_s", "max_sway_deg", "p95_peak_total_kw", "high_load_breach_pct"):
            ai[k] = lqr[k] * 1.05
        ai["collision_count"] = 7
        scenarios[0]["trajectories"]["ppo_eco_safe"]["summary"].update(success=False, cycle_s=34.0)

    return ev_mock


def write_mock_clip(folder: Path, ev: dict[str, Any], **changes: Any) -> None:
    """Five files as the render job delivers them. The videos hold only the header that carries their length."""
    folder.mkdir(exist_ok=True)
    scene = ev["scenarios"][0]
    meta: dict[str, Any] = {"isaac_sim_version": "9.9.0", "complete": True, "model": ev["model"], "scenario": {"id": scene["id"]}, "runs": {}}
    box = lambda kind, body: struct.pack(">I4s", len(body) + 8, kind) + body
    for name, controller in (("lqr", "safe_lqr"), ("ppo", "ppo_eco_safe")):
        run = scene["trajectories"][controller]
        meta["runs"][name] = {"summary": {**run["summary"], **changes.get(name, {})}}
        length = run["frames"][-1]["t"] * changes.get("speed", 1.0)
        header = box(b"mvhd", struct.pack(">5I", 0, 0, 0, 1000, round(length * 1000)))
        (folder / f"isaac_{name}.mp4").write_bytes(box(b"ftyp", b"isom") + box(b"moov", header))
        (folder / f"isaac_{name}.jpg").write_bytes(b"still")
    meta.update(changes.get("meta", {}))
    (folder / "render_meta.json").write_text(json.dumps(meta), encoding="utf-8")


def run_mock_test() -> None:
    print("=== Running Ultra-Clean SteelCrane-IsaacRL Dashboard --mock-test ===")
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        good, worse = mock_evaluation(), mock_evaluation(ai_worse=True)

        print("\n[Case 1/4] A page without Isaac Sim videos...")
        (td_path / "plain").mkdir()
        build_page(good, td_path / "plain" / "index.html")

        print("\n[Case 2/4] A page with the two Isaac Sim videos...")
        write_mock_clip(td_path / "clip", good)
        (td_path / "with_clip").mkdir()
        page = build_page(good, td_path / "with_clip" / "index.html", td_path / "clip")
        if page:
            assert "NVIDIA Isaac Sim 9.9.0으로 그렸습니다." in page["caption"], f"The render's version is not shown: {page['caption']}"
            assert "꾸민 것입니다" in page["caption"], "The caption must say that the look of the machines is decoration"
            assert page["notes"] == ["", ""], f"A run that arrived has a note: {page['notes']}"
        build_page(good, td_path / "with_clip" / "index.html")  # again without --isaac-dir: the videos are already there

        print("\n[Case 3/4] An AI that is worse at everything and does not arrive: nothing may look like an improvement...")
        write_mock_clip(td_path / "clip_worse", worse)
        (td_path / "worse").mkdir()
        page = build_page(worse, td_path / "worse" / "index.html", td_path / "clip_worse")
        if page:
            assert 'class="good"' not in page["table"], f"A worse number is shown as good:\n{page['table']}"
            assert page["table"].count('class="bad"') == page["table"].count("<tr>") - 1, "A worse row is not marked"
            assert page["cards"].count('class="kpi-card red"') == 3, f"A worse card is not marked:\n{page['cards']}"
            assert "미완료" in page["aiCycle"], f"A failed run is shown with a cycle time: {page['aiCycle']}"
            assert page["notes"][0] == "" and "도착하지 못했습니다" in page["notes"][1], f"The failed run has no note: {page['notes']}"
            print("  [PASS] All worse numbers are marked as worse, and the failed run says so, also over its video.")

        print("\n[Case 4/4] Videos that do not fit the page must stop the build...")
        done = good["scenarios"][0]["trajectories"]["ppo_eco_safe"]["summary"]
        wrong = {
            "another checkpoint": {"meta": {"model": {**good["model"], "iter": 8}}},
            "a run that did not arrive": {"ppo": {"success": False}},
            "another arrival time": {"ppo": {"cycle_s": done["cycle_s"] + 1.0}},
            "another power peak": {"ppo": {"peak_total_kw": done["peak_total_kw"] + 10.0}},
            "a wrong frame rate": {"speed": 20 / 24},
            "an unfinished render": {"meta": {"complete": False}},
            "a scene that is not on the page": {"meta": {"scenario": {"id": "extreme_surge_updraft"}}},
        }
        for i, (what, changes) in enumerate(wrong.items()):
            write_mock_clip(td_path / f"wrong{i}", good, **changes)
            try:
                load_isaac_clip(td_path / f"wrong{i}", good, td_path / "unused")
            except SystemExit as stop:
                print(f"  [PASS] {what}: {str(stop)[:110]}")
            else:
                raise AssertionError(f"The build accepts videos with {what}")
        assert not (td_path / "unused").exists(), "Rejected videos were copied"

    print("\n[OK] All --mock-test checks PASSED cleanly!")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compile minimal zero-CDN offline 3D Steelworks Digital Twin dashboard (index.html)."
    )
    parser.add_argument(
        "--isaac-dir",
        type=Path,
        default=None,
        help=f"Folder with {', '.join(ISAAC_FILES)}. They are copied to {ISAAC_MEDIA}/ next to the page, where later builds find them.",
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

    build_page(json.loads(args.eval_bundle.read_text(encoding="utf-8")), args.output, args.isaac_dir)
    print(f"Built minimal zero-CDN 3D digital twin: {args.output} ({args.output.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
