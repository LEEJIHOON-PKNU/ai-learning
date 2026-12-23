(() => {
  "use strict";

  // ---------------------------------------------------------------------------
  // Global Summary & State
  // ---------------------------------------------------------------------------
  const SUMMARY = window.TYPHOON_FUEL_SUMMARY;
  if (!SUMMARY) {
    document.body.innerHTML =
      '<div style="padding:40px;color:#fca5a5;font-family:sans-serif;">' +
      '<h2>web_data/summary_data.js 를 불러올 수 없습니다.</h2>' +
      '<p>먼저 <code>scripts/02_gpu_analytics_and_ai.py</code>를 실행해 web_data 번들을 생성하세요.</p></div>';
    return;
  }

  const SST_META = SUMMARY.grids.sst; // shape [100, 140], lat 0.25..49.75, lon 105.25..174.75
  const AI_META = SUMMARY.grids.ai;   // shape [50, 70]
  const LAND_VAL = SST_META.land_val;
  const LAT_MIN = 0.0, LAT_MAX = 50.0, LON_MIN = 105.0, LON_MAX = 175.0;
  const YEARS = [2023, 2024, 2025];

  const YEAR_COLORS = {
    2023: "#3b82f6",
    2024: "#ef4444",
    2025: "#10b981",
  };

  const CAT_COLORS = {
    STY: "#ef4444",
    TY: "#f97316",
    STS: "#f59e0b",
    TS: "#38bdf8",
    TD: "#94a3b8",
    UNKNOWN: "#64748b",
  };

  const REF_LABELS = [
    { name: "서울", lat: 37.56, lon: 126.98, dot: true },
    { name: "부산", lat: 35.18, lon: 129.07, dot: true },
    { name: "제주", lat: 33.50, lon: 126.53, dot: true },
    { name: "도쿄", lat: 35.68, lon: 139.69, dot: true },
    { name: "오키나와", lat: 26.21, lon: 127.68, dot: true },
    { name: "타이베이", lat: 25.03, lon: 121.56, dot: true },
    { name: "마닐라", lat: 14.60, lon: 120.98, dot: true },
    { name: "필리핀해", lat: 18.0, lon: 135.0, dot: false, sea: true },
    { name: "동해", lat: 38.6, lon: 132.5, dot: false, sea: true },
    { name: "서해", lat: 35.6, lon: 124.2, dot: false, sea: true },
  ];

  // Build daily lookup map & storm lookup map
  const DAILY_BY_DATE = new Map();
  const DAILY_BY_YEAR = { 2023: [], 2024: [], 2025: [] };
  for (const d of SUMMARY.daily) {
    DAILY_BY_DATE.set(d.date, d);
    if (DAILY_BY_YEAR[d.year]) DAILY_BY_YEAR[d.year].push(d);
  }
  const STORM_BY_SID = new Map();
  for (const s of SUMMARY.storms) STORM_BY_SID.set(s.sid, s);

  const STATE = {
    activeTab: "map",
    year: 2024,
    dayIdx: 230, // ~2024-08-18
    layer: "sst",
    showActiveStorms: true,
    showYearKrPaths: false,
    playing: false,
    playTimer: null,
    playSpeed: 1,
    selectedStormSid: null,
    activeMarkerHits: [],
    grids: {},         // { 2024: { sst: Uint8Array, ai: Uint8Array, dates, sstH, sstW, aiH, aiW } }
    loadingPromises: {},
    // Simulator state
    simBgYear: 2024,
    simWaypoints: [],  // [{lat, lon}]
    simStartMMDD: "08-05",
    simDuration: 5,
    simInitWind: 50,
    simProfileMode: "sst",
    simLastResults: null,
    // Lab state
    monthlyMetric: "sst",
  };

  // Map drawing padding inside 980x700 logical canvas
  const MAP_PAD = { left: 48, right: 16, top: 18, bottom: 32 };

  // ---------------------------------------------------------------------------
  // Utilities
  // ---------------------------------------------------------------------------
  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function decodeBase64ToU8(b64) {
    const bin = atob(b64);
    const len = bin.length;
    const bytes = new Uint8Array(len);
    for (let i = 0; i < len; i++) bytes[i] = bin.charCodeAt(i);
    return bytes;
  }

  function setLoadIndicator(text, busy = false) {
    const el = $("load-indicator");
    if (!el) return;
    el.textContent = text;
    el.style.borderColor = busy ? "rgba(245, 158, 11, 0.55)" : "rgba(56, 189, 248, 0.28)";
    el.style.color = busy ? "#fde68a" : "#94a9c9";
  }

  function ensureYearGrid(year) {
    const yStr = String(year);
    if (STATE.grids[year]) return Promise.resolve(STATE.grids[year]);
    if (STATE.loadingPromises[year]) return STATE.loadingPromises[year];

    setLoadIndicator(`${year}년 격자 데이터 로딩 중…`, true);
    const p = new Promise((resolve, reject) => {
      const finish = () => {
        const raw = window.TYPHOON_FUEL_GRIDS && window.TYPHOON_FUEL_GRIDS[yStr];
        if (!raw) {
          delete STATE.loadingPromises[year];
          reject(new Error(`grid_${yStr}.js loaded but TYPHOON_FUEL_GRIDS["${yStr}"] missing`));
          return;
        }
        const entry = {
          year: Number(year),
          dates: raw.dates,
          sstShape: raw.sst_shape,
          aiShape: raw.ai_shape,
          sst: decodeBase64ToU8(raw.sst_b64),
          ai: decodeBase64ToU8(raw.ai_b64),
        };
        STATE.grids[year] = entry;
        delete STATE.loadingPromises[year];
        // Free base64 strings to keep memory lean
        raw.sst_b64 = "";
        raw.ai_b64 = "";
        const loadedYears = Object.keys(STATE.grids).sort().join(", ");
        setLoadIndicator(`로드됨: ${loadedYears}`);
        resolve(entry);
      };

      if (window.TYPHOON_FUEL_GRIDS && window.TYPHOON_FUEL_GRIDS[yStr]) {
        finish();
        return;
      }
      const script = document.createElement("script");
      script.src = `web_data/grid_${yStr}.js`;
      script.async = true;
      script.onload = finish;
      script.onerror = () => {
        delete STATE.loadingPromises[year];
        setLoadIndicator(`${year}년 로드 실패`, true);
        reject(new Error(`Failed to load web_data/grid_${yStr}.js`));
      };
      document.head.appendChild(script);
    });
    STATE.loadingPromises[year] = p;
    return p;
  }

  function decodeSstByte(b) {
    if (b === LAND_VAL) return NaN;
    return SST_META.min + (b / 254.0) * (SST_META.max - SST_META.min);
  }

  function decodeAiByte(b) {
    if (b === LAND_VAL) return NaN;
    return AI_META.min + (b / 254.0) * (AI_META.max - AI_META.min);
  }

  function getSstDaySlice(gridEntry, dayIdx) {
    const [T, H, W] = gridEntry.sstShape;
    const t = Math.max(0, Math.min(T - 1, dayIdx));
    const offset = t * H * W;
    return gridEntry.sst.subarray(offset, offset + H * W);
  }

  function getAiDaySlice(gridEntry, dayIdx) {
    const [T, H, W] = gridEntry.aiShape;
    const t = Math.max(0, Math.min(T - 1, dayIdx));
    const offset = t * H * W;
    return gridEntry.ai.subarray(offset, offset + H * W);
  }

  function sampleBilinearMasked(slice, H, W, latArr, lonArr, lat, lon, decodeFn) {
    const lat0 = latArr[0], lat1 = latArr[H - 1];
    const lon0 = lonArr[0], lon1 = lonArr[W - 1];
    if (lat < lat0 - 0.5 || lat > lat1 + 0.5 || lon < lon0 - 0.5 || lon > lon1 + 0.5) return NaN;
    const fy = Math.max(0, Math.min(H - 1, ((lat - lat0) / (lat1 - lat0)) * (H - 1)));
    const fx = Math.max(0, Math.min(W - 1, ((lon - lon0) / (lon1 - lon0)) * (W - 1)));
    const y0 = Math.floor(fy), x0 = Math.floor(fx);
    const y1 = Math.min(H - 1, y0 + 1), x1 = Math.min(W - 1, x0 + 1);
    const wy = fy - y0, wx = fx - x0;

    const idxs = [y0 * W + x0, y0 * W + x1, y1 * W + x0, y1 * W + x1];
    const wts = [(1 - wy) * (1 - wx), (1 - wy) * wx, wy * (1 - wx), wy * wx];
    let num = 0, den = 0;
    for (let i = 0; i < 4; i++) {
      const v = decodeFn(slice[idxs[i]]);
      if (Number.isFinite(v)) {
        num += v * wts[i];
        den += wts[i];
      }
    }
    return den >= 0.2 ? num / den : NaN;
  }

  function haversineKm(lat1, lon1, lat2, lon2) {
    const R = 6371.0;
    const r = Math.PI / 180;
    const p1 = lat1 * r, p2 = lat2 * r;
    const dp = (lat2 - lat1) * r, dl = (lon2 - lon1) * r;
    const a = Math.sin(dp / 2) ** 2 + Math.cos(p1) * Math.cos(p2) * Math.sin(dl / 2) ** 2;
    return 2 * R * Math.asin(Math.sqrt(Math.min(1, a)));
  }

  function parseMMDD(str) {
    const m = String(str || "").trim().match(/^(\d{1,2})[-/](\d{1,2})$/);
    if (!m) return null;
    const mo = Math.max(1, Math.min(12, Number(m[1])));
    const da = Math.max(1, Math.min(31, Number(m[2])));
    return { mo, da };
  }

  function dateIndexForYearMMDD(year, mo, da) {
    const grid = STATE.grids[year];
    if (!grid) return 0;
    let m = mo, d = da;
    if (m === 2 && d === 29 && year !== 2024) d = 28;
    const target = `${year}-${String(m).padStart(2, "0")}-${String(d).padStart(2, "0")}`;
    const idx = grid.dates.indexOf(target);
    if (idx >= 0) return idx;
    // Fallback to nearest date in same month
    const prefix = `${year}-${String(m).padStart(2, "0")}-`;
    for (let i = grid.dates.length - 1; i >= 0; i--) {
      if (grid.dates[i].startsWith(prefix)) return i;
    }
    return 0;
  }

  function dayOfYear(year, mo, da) {
    const d = new Date(Date.UTC(year, mo - 1, da));
    const start = new Date(Date.UTC(year, 0, 1));
    return Math.floor((d - start) / 86400000) + 1;
  }

  function interpolatePolyline(waypoints, nPoints) {
    const cum = [0];
    let total = 0;
    for (let i = 1; i < waypoints.length; i++) {
      const d = Math.hypot(waypoints[i].lat - waypoints[i - 1].lat, waypoints[i].lon - waypoints[i - 1].lon);
      total += d;
      cum.push(total);
    }
    if (total === 0) return Array.from({ length: nPoints }, () => ({ ...waypoints[0] }));
    const out = [];
    for (let k = 0; k < nPoints; k++) {
      const tgt = (k / (nPoints - 1)) * total;
      let seg = 0;
      while (seg < cum.length - 2 && cum[seg + 1] < tgt) seg++;
      const span = Math.max(1e-9, cum[seg + 1] - cum[seg]);
      const frac = (tgt - cum[seg]) / span;
      out.push({
        lat: waypoints[seg].lat + (waypoints[seg + 1].lat - waypoints[seg].lat) * frac,
        lon: waypoints[seg].lon + (waypoints[seg + 1].lon - waypoints[seg].lon) * frac,
      });
    }
    return out;
  }

  // ---------------------------------------------------------------------------
  // Colormaps
  // ---------------------------------------------------------------------------
  function lerpStops(t, stops) {
    const v = Math.max(0, Math.min(1, t));
    for (let i = 0; i < stops.length - 1; i++) {
      const a = stops[i], b = stops[i + 1];
      if (v >= a[0] && v <= b[0]) {
        const f = (v - a[0]) / Math.max(1e-9, b[0] - a[0]);
        return [
          Math.round(a[1] + (b[1] - a[1]) * f),
          Math.round(a[2] + (b[2] - a[2]) * f),
          Math.round(a[3] + (b[3] - a[3]) * f),
        ];
      }
    }
    const last = stops[stops.length - 1];
    return [last[1], last[2], last[3]];
  }

  const SST_STOPS = [
    [0.00, 10, 32, 82],    // 12C deep navy
    [0.25, 14, 116, 178],  // 17C ocean blue
    [0.48, 34, 197, 212],  // 21.6C cyan
    [0.65, 134, 218, 132], // 25.0C pale green
    [0.725, 251, 191, 36], // 26.5C amber fuel start
    [0.80, 249, 115, 22],  // 28.0C orange high fuel
    [0.88, 220, 38, 38],   // 29.6C crimson
    [1.00, 127, 29, 29],   // 32C deep crimson
  ];

  const AI_STOPS = [
    [0.00, 12, 22, 42],
    [0.25, 17, 75, 138],
    [0.50, 16, 185, 129],
    [0.75, 245, 158, 11],
    [1.00, 239, 68, 68],
  ];

  const WAKE_STOPS = [
    [0.00, 0, 229, 255],   // -4.0C vivid cyan cooling
    [0.25, 29, 115, 212],  // -2.5C blue
    [0.50, 56, 189, 248],  // -1.0C light cyan
    [0.667, 28, 42, 66],   //  0.0C neutral dark slate
    [0.833, 249, 115, 22], // +1.0C warm orange
    [1.00, 220, 38, 38],   // +2.0C warm red
  ];

  function sstColor(c) {
    return lerpStops((c - 12.0) / 20.0, SST_STOPS);
  }
  function aiColor(p) {
    return lerpStops(p, AI_STOPS);
  }
  function wakeColor(dv) {
    return lerpStops((dv + 4.0) / 6.0, WAKE_STOPS);
  }

  // Coordinate transforms inside canvas
  function getPlotBox(canvas) {
    return {
      x: MAP_PAD.left,
      y: MAP_PAD.top,
      w: canvas.width - MAP_PAD.left - MAP_PAD.right,
      h: canvas.height - MAP_PAD.top - MAP_PAD.bottom,
    };
  }

  function lonToX(lon, box) {
    return box.x + ((lon - LON_MIN) / (LON_MAX - LON_MIN)) * box.w;
  }
  function latToY(lat, box) {
    return box.y + ((LAT_MAX - lat) / (LAT_MAX - LAT_MIN)) * box.h;
  }
  function xyToLatLon(cx, cy, box) {
    if (cx < box.x || cx > box.x + box.w || cy < box.y || cy > box.y + box.h) return null;
    const lon = LON_MIN + ((cx - box.x) / box.w) * (LON_MAX - LON_MIN);
    const lat = LAT_MAX - ((cy - box.y) / box.h) * (LAT_MAX - LAT_MIN);
    return { lat, lon };
  }

  // ---------------------------------------------------------------------------
  // Marching Squares Contours for 26.5 / 28.0 / 29.0 °C
  // ---------------------------------------------------------------------------
  function drawContourLevel(ctx, sstSlice, H, W, level, strokeStyle, lineWidth, dashed, box) {
    const latArr = SST_META.lat;
    const lonArr = SST_META.lon;
    ctx.save();
    ctx.strokeStyle = strokeStyle;
    ctx.lineWidth = lineWidth;
    ctx.setLineDash(dashed ? [6, 4] : []);
    ctx.beginPath();

    const interp = (v1, v2) => {
      const denom = v2 - v1;
      if (Math.abs(denom) < 1e-6) return 0.5;
      return Math.max(0, Math.min(1, (level - v1) / denom));
    };

    for (let r = 0; r < H - 1; r++) {
      const y0 = latToY(latArr[r], box);
      const y1 = latToY(latArr[r + 1], box);
      for (let c = 0; c < W - 1; c++) {
        const b00 = sstSlice[r * W + c];
        const b10 = sstSlice[r * W + (c + 1)];
        const b11 = sstSlice[(r + 1) * W + (c + 1)];
        const b01 = sstSlice[(r + 1) * W + c];
        if (b00 === LAND_VAL || b10 === LAND_VAL || b11 === LAND_VAL || b01 === LAND_VAL) continue;
        const v0 = decodeSstByte(b00);
        const v1 = decodeSstByte(b10);
        const v2 = decodeSstByte(b11);
        const v3 = decodeSstByte(b01);
        const mask =
          (v0 >= level ? 1 : 0) |
          (v1 >= level ? 2 : 0) |
          (v2 >= level ? 4 : 0) |
          (v3 >= level ? 8 : 0);
        if (mask === 0 || mask === 15) continue;

        const x0 = lonToX(lonArr[c], box);
        const x1 = lonToX(lonArr[c + 1], box);
        const pBottom = [x0 + interp(v0, v1) * (x1 - x0), y0];
        const pRight = [x1, y0 + interp(v1, v2) * (y1 - y0)];
        const pTop = [x0 + interp(v3, v2) * (x1 - x0), y1];
        const pLeft = [x0, y0 + interp(v0, v3) * (y1 - y0)];

        const seg = (a, b) => {
          ctx.moveTo(a[0], a[1]);
          ctx.lineTo(b[0], b[1]);
        };
        switch (mask) {
          case 1: case 14: seg(pLeft, pBottom); break;
          case 2: case 13: seg(pBottom, pRight); break;
          case 3: case 12: seg(pLeft, pRight); break;
          case 4: case 11: seg(pRight, pTop); break;
          case 5: seg(pLeft, pTop); seg(pBottom, pRight); break;
          case 6: case 9: seg(pBottom, pTop); break;
          case 7: case 8: seg(pLeft, pTop); break;
          case 10: seg(pLeft, pBottom); seg(pRight, pTop); break;
        }
      }
    }
    ctx.stroke();
    ctx.restore();
  }

  // Offscreen raster helper for fast field drawing
  const OFF_CANVAS = document.createElement("canvas");
  function drawRasterField(ctx, box, gridEntry, dayIdx, layer) {
    const pw = Math.round(box.w);
    const ph = Math.round(box.h);
    if (OFF_CANVAS.width !== pw || OFF_CANVAS.height !== ph) {
      OFF_CANVAS.width = pw;
      OFF_CANVAS.height = ph;
    }
    const octx = OFF_CANVAS.getContext("2d");
    const img = octx.createImageData(pw, ph);
    const data = img.data;

    const [T, sH, sW] = gridEntry.sstShape;
    const sstCur = getSstDaySlice(gridEntry, dayIdx);
    const sstPrev = layer === "wake" ? getSstDaySlice(gridEntry, Math.max(0, dayIdx - 3)) : null;
    const [, aH, aW] = gridEntry.aiShape;
    const aiCur = layer === "ai" ? getAiDaySlice(gridEntry, dayIdx) : null;

    for (let py = 0; py < ph; py++) {
      const lat = LAT_MAX - (py / (ph - 1)) * (LAT_MAX - LAT_MIN);
      const sy = Math.max(0, Math.min(sH - 1, Math.round(((lat - SST_META.lat[0]) / (SST_META.lat[sH - 1] - SST_META.lat[0])) * (sH - 1))));
      const ayF = Math.max(0, Math.min(aH - 1, ((lat - AI_META.lat[0]) / (AI_META.lat[aH - 1] - AI_META.lat[0])) * (aH - 1)));
      const ay0 = Math.floor(ayF), ay1 = Math.min(aH - 1, ay0 + 1), wy = ayF - ay0;

      for (let px = 0; px < pw; px++) {
        const lon = LON_MIN + (px / (pw - 1)) * (LON_MAX - LON_MIN);
        const sx = Math.max(0, Math.min(sW - 1, Math.round(((lon - SST_META.lon[0]) / (SST_META.lon[sW - 1] - SST_META.lon[0])) * (sW - 1))));
        const off = (py * pw + px) * 4;
        const sb = sstCur[sy * sW + sx];

        if (sb === LAND_VAL) {
          // Crisp dark slate land mask
          data[off] = 24;
          data[off + 1] = 35;
          data[off + 2] = 52;
          data[off + 3] = 255;
          continue;
        }

        let rgb;
        if (layer === "sst") {
          rgb = sstColor(decodeSstByte(sb));
        } else if (layer === "wake") {
          const pb = sstPrev[sy * sW + sx];
          const dv = pb === LAND_VAL ? 0 : decodeSstByte(sb) - decodeSstByte(pb);
          rgb = wakeColor(dv);
        } else {
          // Bilinear smooth AI probability
          const axF = Math.max(0, Math.min(aW - 1, ((lon - AI_META.lon[0]) / (AI_META.lon[aW - 1] - AI_META.lon[0])) * (aW - 1)));
          const ax0 = Math.floor(axF), ax1 = Math.min(aW - 1, ax0 + 1), wx = axF - ax0;
          const idxs = [ay0 * aW + ax0, ay0 * aW + ax1, ay1 * aW + ax0, ay1 * aW + ax1];
          const wts = [(1 - wy) * (1 - wx), (1 - wy) * wx, wy * (1 - wx), wy * wx];
          let num = 0, den = 0;
          for (let k = 0; k < 4; k++) {
            const v = decodeAiByte(aiCur[idxs[k]]);
            if (Number.isFinite(v)) { num += v * wts[k]; den += wts[k]; }
          }
          rgb = den > 0.05 ? aiColor(num / den) : [24, 35, 52];
        }
        data[off] = rgb[0];
        data[off + 1] = rgb[1];
        data[off + 2] = rgb[2];
        data[off + 3] = 255;
      }
    }
    octx.putImageData(img, 0, 0);
    ctx.drawImage(OFF_CANVAS, box.x, box.y);
  }

  function drawGridlinesAndLabels(ctx, box) {
    ctx.save();
    ctx.strokeStyle = "rgba(186, 230, 253, 0.16)";
    ctx.lineWidth = 1;
    ctx.font = '11px "Malgun Gothic", sans-serif';
    ctx.fillStyle = "#94a9c9";

    for (let lon = 110; lon <= 170; lon += 10) {
      const x = lonToX(lon, box);
      ctx.beginPath();
      ctx.moveTo(x, box.y);
      ctx.lineTo(x, box.y + box.h);
      ctx.stroke();
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(`${lon}°E`, x, box.y + box.h + 7);
    }
    for (let lat = 0; lat <= 50; lat += 10) {
      const y = latToY(lat, box);
      ctx.beginPath();
      ctx.moveTo(box.x, y);
      ctx.lineTo(box.x + box.w, y);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(`${lat}°N`, box.x - 7, y);
    }

    // Reference cities & seas
    for (const ref of REF_LABELS) {
      const x = lonToX(ref.lon, box);
      const y = latToY(ref.lat, box);
      if (ref.dot) {
        ctx.fillStyle = "#ffffff";
        ctx.beginPath();
        ctx.arc(x, y, 2.7, 0, Math.PI * 2);
        ctx.fill();
        ctx.font = 'bold 11px "Malgun Gothic", sans-serif';
        ctx.textAlign = "left";
        ctx.textBaseline = "bottom";
        ctx.strokeStyle = "rgba(4, 10, 20, 0.9)";
        ctx.lineWidth = 3;
        ctx.strokeText(ref.name, x + 5, y - 2);
        ctx.fillText(ref.name, x + 5, y - 2);
      } else {
        ctx.font = 'italic 11.5px "Malgun Gothic", sans-serif';
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillStyle = "rgba(226, 232, 240, 0.55)";
        ctx.fillText(ref.name, x, y);
      }
    }

    ctx.strokeStyle = "rgba(56, 189, 248, 0.4)";
    ctx.lineWidth = 1.2;
    ctx.strokeRect(box.x, box.y, box.w, box.h);
    ctx.restore();
  }

  function drawLegend() {
    const title = $("legend-title");
    const grad = $("legend-gradient");
    const ticks = $("legend-ticks");
    const notes = $("contour-notes");

    if (STATE.layer === "sst") {
      title.textContent = "SST (°C)";
      grad.style.background =
        "linear-gradient(90deg, #0a2052 0%, #0e74b2 25%, #22c5d4 48%, #86da84 65%, #fbbf24 72.5%, #f97316 80%, #dc2626 88%, #7f1d1d 100%)";
      ticks.innerHTML = "<span>12°C</span><span>20°C</span><span>26.5°C</span><span>28°C</span><span>30°C</span><span>32°C</span>";
      notes.style.display = "flex";
    } else if (STATE.layer === "ai") {
      title.textContent = "FuelNet AI 잠재력 (%)";
      grad.style.background =
        "linear-gradient(90deg, #0c162a 0%, #114b8a 25%, #10b981 50%, #f59e0b 75%, #ef4444 100%)";
      ticks.innerHTML = "<span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span>";
      notes.style.display = "none";
    } else {
      title.textContent = "3일 ΔSST (°C)";
      grad.style.background =
        "linear-gradient(90deg, #00e5ff 0%, #1d73d4 25%, #38bdf8 50%, #1c2a42 66.7%, #f97316 83.3%, #dc2626 100%)";
      ticks.innerHTML = "<span>-4°C (강한 냉각)</span><span>-2°C</span><span>0°C</span><span>+1°C</span><span>+2°C</span>";
      notes.style.display = "none";
    }
  }

  // ---------------------------------------------------------------------------
  // Tab 1: Live Fuel Map Rendering & Controls
  // ---------------------------------------------------------------------------
  function renderLiveMap() {
    const grid = STATE.grids[STATE.year];
    if (!grid) return;
    const canvas = $("live-map-canvas");
    const ctx = canvas.getContext("2d");
    const box = getPlotBox(canvas);

    ctx.fillStyle = "#040913";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    drawRasterField(ctx, box, grid, STATE.dayIdx, STATE.layer);

    if (STATE.layer === "sst") {
      const sstCur = getSstDaySlice(grid, STATE.dayIdx);
      const [, H, W] = grid.sstShape;
      drawContourLevel(ctx, sstCur, H, W, 26.5, "rgba(255,255,255,0.88)", 1.35, true, box);
      drawContourLevel(ctx, sstCur, H, W, 28.0, "#fbbf24", 1.9, false, box);
      drawContourLevel(ctx, sstCur, H, W, 29.0, "#ef4444", 1.8, false, box);
    }

    drawGridlinesAndLabels(ctx, box);

    // Optional faint Korea-impact tracks for selected year
    if (STATE.showYearKrPaths) {
      ctx.save();
      for (const s of SUMMARY.storms) {
        if (s.season !== STATE.year || !s.korea_impact) continue;
        ctx.strokeStyle = "rgba(254, 240, 138, 0.36)";
        ctx.lineWidth = 1.6;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        let started = false;
        for (const p of s.track) {
          if (p.lat < LAT_MIN || p.lat > LAT_MAX || p.lon < LON_MIN || p.lon > LON_MAX) { started = false; continue; }
          const x = lonToX(p.lon, box), y = latToY(p.lat, box);
          if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }
      ctx.restore();
    }

    // Active real storms overlay
    STATE.activeMarkerHits = [];
    const dStr = grid.dates[STATE.dayIdx];
    const dailyRec = DAILY_BY_DATE.get(dStr);
    if (STATE.showActiveStorms && dailyRec) {
      for (const sid of dailyRec.active_storm_sids) {
        const s = STORM_BY_SID.get(sid);
        if (!s) continue;
        const isSel = sid === STATE.selectedStormSid;

        // Past track (solid)
        ctx.save();
        ctx.strokeStyle = CAT_COLORS[s.category] || "#fff";
        ctx.lineWidth = isSel ? 3.2 : 2.1;
        ctx.setLineDash([]);
        ctx.beginPath();
        let started = false;
        for (const p of s.track) {
          if (p.date > dStr) break;
          if (p.lat < LAT_MIN || p.lat > LAT_MAX || p.lon < LON_MIN || p.lon > LON_MAX) { started = false; continue; }
          const x = lonToX(p.lon, box), y = latToY(p.lat, box);
          if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
        }
        ctx.stroke();

        // Future track (dashed)
        ctx.strokeStyle = isSel ? "rgba(255,255,255,0.85)" : "rgba(226,232,240,0.48)";
        ctx.lineWidth = isSel ? 2.0 : 1.4;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        started = false;
        for (const p of s.track) {
          if (p.date < dStr) continue;
          if (p.lat < LAT_MIN || p.lat > LAT_MAX || p.lon < LON_MIN || p.lon > LON_MAX) { started = false; continue; }
          const x = lonToX(p.lon, box), y = latToY(p.lat, box);
          if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
        }
        ctx.stroke();
        ctx.restore();

        // Current daily marker
        const dp = s.daily_positions[dStr];
        if (dp && dp.lat >= LAT_MIN && dp.lat <= LAT_MAX && dp.lon >= LON_MIN && dp.lon <= LON_MAX) {
          const x = lonToX(dp.lon, box), y = latToY(dp.lat, box);
          const col = CAT_COLORS[s.category] || "#fff";
          ctx.save();
          ctx.shadowColor = col;
          ctx.shadowBlur = isSel ? 18 : 11;
          ctx.fillStyle = col;
          ctx.beginPath();
          ctx.arc(x, y, isSel ? 9 : 7, 0, Math.PI * 2);
          ctx.fill();
          ctx.shadowBlur = 0;
          ctx.lineWidth = 2;
          ctx.strokeStyle = "#fff";
          ctx.stroke();

          const windTxt = dp.wind_kt != null ? ` ${dp.wind_kt}kt` : "";
          const label = `${s.name}${windTxt}`;
          ctx.font = 'bold 11.5px "Malgun Gothic", sans-serif';
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.strokeStyle = "rgba(4, 10, 20, 0.94)";
          ctx.lineWidth = 3.5;
          ctx.strokeText(label, x + 11, y - 1);
          ctx.fillStyle = "#ffffff";
          ctx.fillText(label, x + 11, y - 1);
          ctx.restore();

          STATE.activeMarkerHits.push({ sid: s.sid, x, y, r: 16 });
        }
      }
    }

    updateLiveTelemetryUI(dStr, dailyRec);
    drawLegend();
  }

  function renderZoneGrid(elId, z) {
    const el = $(elId);
    if (!el || !z) return;
    el.innerHTML = `
      <div class="zm-cell"><span class="lbl">평균 SST</span><span class="val">${z.mean_sst.toFixed(1)}°C</span></div>
      <div class="zm-cell"><span class="lbl">26.5°C↑</span><span class="val accent-amber">${z.pct_ge265.toFixed(0)}%</span></div>
      <div class="zm-cell"><span class="lbl">28.0°C↑</span><span class="val accent-rose">${z.pct_ge280.toFixed(0)}%</span></div>
    `;
  }

  function updateLiveTelemetryUI(dStr, rec) {
    if (!rec) return;
    $("kpi-date").textContent = dStr;
    $("kpi-year-info").textContent = `${rec.year}년 ${rec.month}월 · 연중 ${STATE.dayIdx + 1}일째`;
    $("kpi-ka-sst").textContent = `${rec.korea_approach.mean_sst.toFixed(2)}°C`;
    $("kpi-ka-pct").textContent = `26.5°C↑ ${rec.korea_approach.pct_ge265.toFixed(1)}% · 28°C↑ ${rec.korea_approach.pct_ge280.toFixed(1)}%`;
    $("kpi-north28").textContent = rec.north_lat_280 != null ? `${rec.north_lat_280.toFixed(2)}°N` : "없음";
    $("kpi-north265").textContent = rec.north_lat_265 != null ? `26.5°C 최북단 ${rec.north_lat_265.toFixed(2)}°N` : "26.5°C 최북단 없음";
    $("kpi-active-storms").textContent = `${rec.active_storm_count}개`;
    $("kpi-active-sub").textContent = rec.active_max_wind_kt != null
      ? `최대 풍속 ${rec.active_max_wind_kt} kt${rec.korea_impact_active ? " · 한반도 영향권" : ""}`
      : "대기 조건(시어 등) 별도";

    const kaMean = rec.korea_approach.mean_sst;
    const badge = $("highway-badge");
    const kpiStat = $("kpi-highway-status");
    if (kaMean >= 28.0) {
      badge.textContent = "28°C 고에너지 개방";
      badge.className = "status-badge hot";
      kpiStat.textContent = "고에너지 개방";
      kpiStat.className = "kpi-value accent-rose";
    } else if (kaMean >= 26.5) {
      badge.textContent = "26.5°C 연료 개방";
      badge.className = "status-badge warm";
      kpiStat.textContent = "연료 개방";
      kpiStat.className = "kpi-value accent-amber";
    } else {
      badge.textContent = "비활성 / 냉수";
      badge.className = "status-badge cool";
      kpiStat.textContent = "비활성";
      kpiStat.className = "kpi-value accent-cyan";
    }

    const grid = STATE.grids[STATE.year];
    $("slider-start-label").textContent = grid.dates[0];
    $("slider-current-label").textContent = dStr;
    $("slider-end-label").textContent = grid.dates[grid.dates.length - 1];
    $("date-slider").max = String(grid.dates.length - 1);
    $("date-slider").value = String(STATE.dayIdx);

    renderZoneGrid("zone-ka-stats", rec.korea_approach);
    renderZoneGrid("zone-kc-stats", rec.korea_coastal);
    renderZoneGrid("zone-mdr-stats", rec.wnp_mdr);

    // Reality Check Box
    $("today-storm-count").textContent = String(rec.active_storm_count);
    const box = $("today-reality-box");
    if (rec.active_storm_count === 0) {
      const highFuel = rec.korea_approach.mean_sst >= 26.5 || rec.wnp_mdr.pct_ge280 >= 60;
      box.innerHTML = `<div class="empty-note">${
        highFuel
          ? "<strong>높은 해양 연료에도 오늘 활동 태풍이 없습니다.</strong> SST는 태풍의 <em>필요 조건</em>일 뿐, 연직 바람시어·상층 발산 등 대기 조건이 맞지 않으면 태풍은 발생하지 않습니다."
          : "오늘 서태평양(IBTrACS v04r01)에서 활동 중인 태풍이 없습니다."
      }</div>`;
    } else {
      box.innerHTML = rec.active_storm_sids.map((sid) => {
        const s = STORM_BY_SID.get(sid);
        if (!s) return "";
        const dp = s.daily_positions[dStr] || {};
        const isGen = rec.genesis_sids.includes(sid);
        return `
          <div class="reality-item">
            <div>
              <strong>${escapeHtml(s.name)}</strong>
              <span class="cat-badge cat-${s.category}">${s.category}</span>
              ${isGen ? '<span class="mini-pill">오늘 발생</span>' : ""}
              <div class="meta">${dp.lat != null ? `${dp.lat.toFixed(1)}°N ${dp.lon.toFixed(1)}°E` : "-"} · ${dp.wind_kt != null ? `${dp.wind_kt} kt` : "풍속 미제공"}${s.korea_impact ? " · 한반도 영향" : ""}</div>
            </div>
            <button class="row-btn" data-inspect-sid="${escapeHtml(s.sid)}">보기</button>
          </div>
        `;
      }).join("");
      box.querySelectorAll("[data-inspect-sid]").forEach((btn) => {
        btn.addEventListener("click", () => selectStorm(btn.dataset.inspectSid));
      });
    }
  }

  function selectStorm(sid) {
    const s = STORM_BY_SID.get(sid);
    if (!s) return;
    STATE.selectedStormSid = sid;
    $("inspector-cat").textContent = `${s.season} · ${s.category}`;
    const cf = s.counterfactual || {};
    const c23 = cf["2023"] ? cf["2023"].total_fuel265 : 0;
    const c24 = cf["2024"] ? cf["2024"].total_fuel265 : 0;
    const c25 = cf["2025"] ? cf["2025"].total_fuel265 : 0;
    const mx = Math.max(1, c23, c24, c25);

    const body = $("storm-inspector-body");
    body.className = "";
    body.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
        <strong style="font-size:15px;">${escapeHtml(s.name)} <span class="muted" style="font-weight:400;">(${escapeHtml(s.sid)})</span></strong>
        ${s.korea_impact ? '<span class="status-badge hot">한반도 영향</span>' : ""}
      </div>
      <div class="muted" style="margin-bottom:6px;">${s.start_date} ~ ${s.end_date} (${s.duration_days}일) · 부산 최소 ${s.min_dist_busan_km.toFixed(0)}km / 제주 ${s.min_dist_jeju_km.toFixed(0)}km</div>
      <div class="insp-grid">
        <div class="insp-stat"><span class="lbl">최대풍속 / 최저기압</span><span class="val">${s.max_wind_kt ?? "-"} kt / ${s.min_pres_hpa ?? "-"} hPa</span></div>
        <div class="insp-stat"><span class="lbl">경로 평균 / 최고 SST</span><span class="val">${s.mean_track_sst_c ?? "-"}°C / ${s.max_track_sst_c ?? "-"}°C</span></div>
        <div class="insp-stat"><span class="lbl">실제 누적연료 (≥26.5)</span><span class="val accent-amber">${s.total_fuel265_deg_days.toFixed(1)} °C·d</span></div>
        <div class="insp-stat"><span class="lbl">최대 냉각 (Cold Wake)</span><span class="val accent-cyan">${s.max_cold_wake_c != null ? s.max_cold_wake_c.toFixed(2) + "°C" : "-"}</span></div>
      </div>
      <div style="font-size:11.5px;color:#94a9c9;margin-top:6px;">평행우주 연료 비교 (동일 경로·동일 날짜, °C·day)</div>
      <div class="bar-row"><span>2023</span><div class="bar-track"><div class="bar-fill" style="width:${(c23 / mx * 100).toFixed(1)}%;background:#3b82f6;"></div></div><strong>${c23.toFixed(1)} °C·d</strong></div>
      <div class="bar-row"><span>2024</span><div class="bar-track"><div class="bar-fill" style="width:${(c24 / mx * 100).toFixed(1)}%;background:#ef4444;"></div></div><strong>${c24.toFixed(1)} °C·d</strong></div>
      <div class="bar-row"><span>2025</span><div class="bar-track"><div class="bar-fill" style="width:${(c25 / mx * 100).toFixed(1)}%;background:#10b981;"></div></div><strong>${c25.toFixed(1)} °C·d</strong></div>
      <button class="primary-action" id="btn-send-to-sim">이 경로를 시뮬레이터로 보내기 →</button>
    `;
    $("btn-send-to-sim").addEventListener("click", () => sendStormToSimulator(s.sid));
    renderLiveMap();
  }

  async function jumpToDate(year, dateStr, selectSid = null) {
    STATE.year = year;
    document.querySelectorAll("#map-year-buttons .yr-btn").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.year) === year);
    });
    const grid = await ensureYearGrid(year);
    const idx = grid.dates.indexOf(dateStr);
    STATE.dayIdx = idx >= 0 ? idx : Math.min(grid.dates.length - 1, 220);
    if (selectSid) {
      STATE.selectedStormSid = selectSid;
      selectStorm(selectSid);
    } else {
      renderLiveMap();
    }
  }

  function buildNotableStormChips() {
    const preferred = ["KHANUN", "MAWAR", "JONGDARI", "SHANSHAN", "YAGI", "KONG-REY", "PULASAN", "CO-MAY", "LINGLING", "RAGASA"];
    const chosen = [];
    for (const nm of preferred) {
      const hit = SUMMARY.storms.find((s) => s.name === nm);
      if (hit) chosen.push(hit);
    }
    // Fill with top Korea-impact storms if any name differs
    for (const s of SUMMARY.storms) {
      if (chosen.length >= 10) break;
      if (s.korea_impact && s.named && !chosen.includes(s)) chosen.push(s);
    }
    const wrap = $("notable-chips");
    wrap.innerHTML = chosen.map((s) =>
      `<button class="storm-chip" data-sid="${escapeHtml(s.sid)}">${s.season} ${escapeHtml(s.name)} (${s.category})</button>`
    ).join("");
    wrap.querySelectorAll(".storm-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        const s = STORM_BY_SID.get(btn.dataset.sid);
        if (!s) return;
        const jumpDate = s.korea_impact ? s.end_date.slice(0, 10) : s.peak_time.slice(0, 10);
        // Use peak date if inside season year
        const targetDate = s.peak_time.slice(0, 10).startsWith(String(s.season)) ? s.peak_time.slice(0, 10) : jumpDate;
        switchTab("map");
        jumpToDate(s.season, targetDate, s.sid);
      });
    });
  }

  function togglePlay() {
    STATE.playing = !STATE.playing;
    const btn = $("btn-play");
    if (STATE.playing) {
      btn.textContent = "❚❚ 정지";
      STATE.playTimer = setInterval(() => {
        const grid = STATE.grids[STATE.year];
        if (!grid) return;
        STATE.dayIdx = (STATE.dayIdx + STATE.playSpeed) % grid.dates.length;
        renderLiveMap();
      }, 160);
    } else {
      btn.textContent = "▶ 재생";
      if (STATE.playTimer) clearInterval(STATE.playTimer);
      STATE.playTimer = null;
    }
  }

  // ---------------------------------------------------------------------------
  // Tab 2: Virtual Track & 3-Year Counterfactual Simulator
  // ---------------------------------------------------------------------------
  function initSimulatorControls() {
    // Preset corridor buttons (concise Korean label with full label_ko tooltip)
    const pWrap = $("preset-corridor-buttons");
    const shortKo = (s) => String(s || "").split(" (")[0].trim();
    pWrap.innerHTML = Object.entries(SUMMARY.preset_corridors).map(([key, c]) =>
      `<button class="chip-btn" data-corridor="${escapeHtml(key)}" title="${escapeHtml(c.label_ko)}">${escapeHtml(shortKo(c.label_ko))}</button>`
    ).join("");
    pWrap.querySelectorAll("[data-corridor]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const c = SUMMARY.preset_corridors[btn.dataset.corridor];
        if (!c) return;
        STATE.simWaypoints = c.waypoints.map(([lat, lon]) => ({ lat, lon }));
        runSimulator();
      });
    });

    // Real 83-storm importer dropdown (Korea-impact & major first)
    const sel = $("sim-real-storm-select");
    const sorted = [...SUMMARY.storms].sort((a, b) => {
      if (b.korea_impact !== a.korea_impact) return b.korea_impact - a.korea_impact;
      return (b.max_wind_kt || 0) - (a.max_wind_kt || 0);
    });
    sel.innerHTML =
      `<option value="">— 실제 태풍 선택하여 경로 불러오기 —</option>` +
      sorted.map((s) =>
        `<option value="${escapeHtml(s.sid)}">${s.season} ${escapeHtml(s.name)} [${s.category}${s.korea_impact ? " · 한반도" : ""}] ${s.max_wind_kt ?? "-"}kt</option>`
      ).join("");
    sel.addEventListener("change", () => {
      if (sel.value) sendStormToSimulator(sel.value, false);
    });

    $("btn-undo-wp").addEventListener("click", () => {
      STATE.simWaypoints.pop();
      runSimulator();
    });
    $("btn-clear-wp").addEventListener("click", () => {
      STATE.simWaypoints = [];
      STATE.simLastResults = null;
      renderSimMap();
      renderWpTags();
      $("sim-cf-cards").innerHTML = "";
      $("sim-reality-matches").innerHTML = "";
      $("sim-match-count").textContent = "0건";
      $("sim-verdict-banner").textContent = "지도 위에 2개 이상의 경유지를 클릭하거나 프리셋 회랑을 선택하세요.";
      $("sim-status-pill").textContent = "대기";
      clearCanvas("sim-profile-canvas");
    });

    $("sim-start-date").addEventListener("change", (e) => {
      STATE.simStartMMDD = e.target.value;
      runSimulator();
    });
    $("sim-duration").addEventListener("input", (e) => {
      STATE.simDuration = Number(e.target.value);
      $("sim-duration-val").textContent = String(STATE.simDuration);
    });
    $("sim-duration").addEventListener("change", () => runSimulator());
    $("sim-init-wind").addEventListener("input", (e) => {
      STATE.simInitWind = Number(e.target.value);
      $("sim-init-wind-val").textContent = String(STATE.simInitWind);
    });
    $("sim-init-wind").addEventListener("change", () => runSimulator());

    document.querySelectorAll("#sim-bg-year-buttons .yr-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        STATE.simBgYear = Number(btn.dataset.syear);
        document.querySelectorAll("#sim-bg-year-buttons .yr-btn").forEach((b) => b.classList.toggle("active", b === btn));
        await ensureYearGrid(STATE.simBgYear);
        renderSimMap();
      });
    });

    document.querySelectorAll("#sim-profile-toggle .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.simProfileMode = btn.dataset.prof;
        document.querySelectorAll("#sim-profile-toggle .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        if (STATE.simLastResults) renderSimProfileChart(STATE.simLastResults);
      });
    });

    $("sim-map-canvas").addEventListener("click", (e) => {
      const canvas = $("sim-map-canvas");
      const rect = canvas.getBoundingClientRect();
      const cx = (e.clientX - rect.left) * (canvas.width / rect.width);
      const cy = (e.clientY - rect.top) * (canvas.height / rect.height);
      const ll = xyToLatLon(cx, cy, getPlotBox(canvas));
      if (!ll) return;
      STATE.simWaypoints.push({
        lat: Math.round(ll.lat * 10) / 10,
        lon: Math.round(ll.lon * 10) / 10,
      });
      runSimulator();
    });

    // Default preset for immediate rich visual
    STATE.simWaypoints = SUMMARY.preset_corridors.korea_strait.waypoints.map(([lat, lon]) => ({ lat, lon }));
  }

  function sendStormToSimulator(sid, switchToTab = true) {
    const s = STORM_BY_SID.get(sid);
    if (!s) return;
    const inDom = s.track.filter((p) => p.lat >= LAT_MIN && p.lat <= LAT_MAX && p.lon >= LON_MIN && p.lon <= LON_MAX);
    const src = inDom.length >= 2 ? inDom : s.track;
    // Downsample to <= 8 clean waypoints
    const nWp = Math.min(8, Math.max(2, src.length));
    const wps = [];
    for (let i = 0; i < nWp; i++) {
      const idx = Math.round((i / (nWp - 1)) * (src.length - 1));
      wps.push({ lat: src[idx].lat, lon: src[idx].lon });
    }
    STATE.simWaypoints = wps;
    STATE.simStartMMDD = s.start_date.slice(5, 10);
    $("sim-start-date").value = STATE.simStartMMDD;
    STATE.simDuration = Math.max(3, Math.min(10, Math.round(s.duration_days * 2) / 2));
    $("sim-duration").value = String(STATE.simDuration);
    $("sim-duration-val").textContent = String(STATE.simDuration);
    const initW = src[0].wind_kt != null ? Math.max(35, Math.min(110, Math.round(src[0].wind_kt / 5) * 5)) : 45;
    STATE.simInitWind = initW;
    $("sim-init-wind").value = String(initW);
    $("sim-init-wind-val").textContent = String(initW);
    $("sim-real-storm-select").value = s.sid;
    if (switchToTab) switchTab("sim");
    runSimulator();
  }

  function renderWpTags() {
    const wrap = $("sim-wp-list");
    if (STATE.simWaypoints.length === 0) {
      wrap.innerHTML = '<span class="muted">경유지가 없습니다. 지도를 클릭해 추가하세요.</span>';
      return;
    }
    wrap.innerHTML = STATE.simWaypoints.map((w, i) =>
      `<span class="wp-tag">P${i + 1}: ${w.lat.toFixed(1)}°N, ${w.lon.toFixed(1)}°E</span>`
    ).join("");
  }

  function renderSimMap() {
    const grid = STATE.grids[STATE.simBgYear];
    if (!grid) return;
    const canvas = $("sim-map-canvas");
    const ctx = canvas.getContext("2d");
    const box = getPlotBox(canvas);
    const mmdd = parseMMDD(STATE.simStartMMDD) || { mo: 8, da: 5 };
    const t0 = dateIndexForYearMMDD(STATE.simBgYear, mmdd.mo, mmdd.da);

    ctx.fillStyle = "#040913";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    drawRasterField(ctx, box, grid, t0, "sst");
    const sstCur = getSstDaySlice(grid, t0);
    const [, H, W] = grid.sstShape;
    drawContourLevel(ctx, sstCur, H, W, 26.5, "rgba(255,255,255,0.8)", 1.2, true, box);
    drawContourLevel(ctx, sstCur, H, W, 28.0, "#fbbf24", 1.7, false, box);
    drawContourLevel(ctx, sstCur, H, W, 29.0, "#ef4444", 1.6, false, box);
    drawGridlinesAndLabels(ctx, box);

    if (STATE.simWaypoints.length >= 2) {
      const pts = interpolatePolyline(STATE.simWaypoints, 40);
      ctx.save();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 4.2;
      ctx.beginPath();
      pts.forEach((p, i) => {
        const x = lonToX(p.lon, box), y = latToY(p.lat, box);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();

      ctx.strokeStyle = "#f43f5e";
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      pts.forEach((p, i) => {
        const x = lonToX(p.lon, box), y = latToY(p.lat, box);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    }

    STATE.simWaypoints.forEach((wp, i) => {
      const x = lonToX(wp.lon, box), y = latToY(wp.lat, box);
      ctx.save();
      ctx.fillStyle = i === 0 ? "#10b981" : i === STATE.simWaypoints.length - 1 ? "#ef4444" : "#38bdf8";
      ctx.beginPath();
      ctx.arc(x, y, 7, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.font = 'bold 11px "Malgun Gothic", sans-serif';
      ctx.fillStyle = "#fff";
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";
      ctx.strokeStyle = "rgba(0,0,0,0.9)";
      ctx.lineWidth = 3;
      ctx.strokeText(`P${i + 1}`, x, y - 9);
      ctx.fillText(`P${i + 1}`, x, y - 9);
      ctx.restore();
    });
  }

  function evalSurrogateDeltaV24(featObj) {
    const surr = SUMMARY.virtual_track_surrogate;
    if (!surr || !surr.features) return 0;
    let dv = surr.intercept;
    for (let i = 0; i < surr.features.length; i++) {
      const k = surr.features[i];
      const val = featObj[k] ?? surr.mean[i];
      dv += ((val - surr.mean[i]) / surr.std[i]) * surr.weights[i];
    }
    return Math.max(-45, Math.min(45, dv));
  }

  async function runSimulator() {
    renderWpTags();
    $("sim-status-pill").textContent = "계산 중…";
    await Promise.all(YEARS.map((y) => ensureYearGrid(y)));
    renderSimMap();

    if (STATE.simWaypoints.length < 2) {
      $("sim-status-pill").textContent = "경유지 필요";
      return;
    }

    const mmdd = parseMMDD(STATE.simStartMMDD) || { mo: 8, da: 5 };
    const nSteps = Math.max(13, Math.round(STATE.simDuration * 4) + 1);
    const pts = interpolatePolyline(STATE.simWaypoints, nSteps);
    const results = {};

    for (const yr of YEARS) {
      const grid = STATE.grids[yr];
      const tStart = dateIndexForYearMMDD(yr, mmdd.mo, mmdd.da);
      const [T, sH, sW] = grid.sstShape;
      const [, aH, aW] = grid.aiShape;

      const sstArr = [];
      const windArr = [];
      const aiArr = [];
      const d3dArr = [];
      const stepsDays = [];
      let curWind = STATE.simInitWind;
      let f265Sum = 0, f280Sum = 0, validOcean = 0, peakDv24 = -999;

      for (let i = 0; i < nSteps; i++) {
        const dtDay = i * 0.25;
        stepsDays.push(dtDay);
        const ti = Math.min(T - 1, tStart + Math.floor(i / 4));
        const tiPrev = Math.max(0, ti - 3);
        const p = pts[i];
        const sst = sampleBilinearMasked(getSstDaySlice(grid, ti), sH, sW, SST_META.lat, SST_META.lon, p.lat, p.lon, decodeSstByte);
        const sstP = sampleBilinearMasked(getSstDaySlice(grid, tiPrev), sH, sW, SST_META.lat, SST_META.lon, p.lat, p.lon, decodeSstByte);
        const aiP = sampleBilinearMasked(getAiDaySlice(grid, ti), aH, aW, AI_META.lat, AI_META.lon, p.lat, p.lon, decodeAiByte);
        const d3d = Number.isFinite(sst) && Number.isFinite(sstP) ? sst - sstP : 0;

        let transKmh = 18.0;
        if (i > 0) transKmh = haversineKm(pts[i - 1].lat, pts[i - 1].lon, p.lat, p.lon) / 6.0;
        const doy = dayOfYear(yr, mmdd.mo, mmdd.da) + Math.floor(i / 4);

        sstArr.push(Number.isFinite(sst) ? sst : null);
        aiArr.push(Number.isFinite(aiP) ? aiP : null);
        d3dArr.push(d3d);
        windArr.push(curWind);

        if (Number.isFinite(sst)) {
          validOcean++;
          const f265 = Math.max(0, sst - 26.5);
          const f280 = Math.max(0, sst - 28.0);
          f265Sum += f265 * 0.25;
          f280Sum += f280 * 0.25;
          const dv24 = evalSurrogateDeltaV24({
            wind_kt: curWind,
            sst_c: sst,
            fuel265: f265,
            fuel280: f280,
            delta_sst_3d: d3d,
            lat: p.lat,
            lon: p.lon,
            trans_kmh: transKmh,
            sin_doy: Math.sin((2 * Math.PI * doy) / 365.25),
            cos_doy: Math.cos((2 * Math.PI * doy) / 365.25),
          });
          if (dv24 > peakDv24) peakDv24 = dv24;
          curWind = Math.max(20, Math.min(170, curWind + dv24 * 0.25));
        } else {
          // Gentle land friction decay
          curWind = Math.max(20, curWind - 3.5);
        }
      }

      const validSsts = sstArr.filter((v) => v != null);
      results[yr] = {
        year: yr,
        stepsDays,
        sstArr,
        windArr,
        aiArr,
        meanSst: validSsts.length ? validSsts.reduce((a, b) => a + b, 0) / validSsts.length : null,
        maxSst: validSsts.length ? Math.max(...validSsts) : null,
        totalFuel265: f265Sum,
        totalFuel280: f280Sum,
        pctGe28: validSsts.length ? (validSsts.filter((v) => v >= 28.0).length / validSsts.length) * 100 : 0,
        peakWind: Math.max(...windArr),
        peakDv24: peakDv24 > -900 ? peakDv24 : 0,
        meanAiProb: aiArr.filter((v) => v != null).reduce((a, b) => a + b, 0) / Math.max(1, aiArr.filter((v) => v != null).length),
      };
    }

    STATE.simLastResults = results;
    renderSimResults(results, pts, mmdd);
    $("sim-status-pill").textContent = "완료 (3개년)";
  }

  function renderSimResults(results, pts, mmdd) {
    const arr = YEARS.map((y) => results[y]);
    const topFuel = [...arr].sort((a, b) => b.totalFuel265 - a.totalFuel265)[0];
    const minFuel = [...arr].sort((a, b) => a.totalFuel265 - b.totalFuel265)[0];
    const diffPct = minFuel.totalFuel265 > 0.2 ? ((topFuel.totalFuel265 - minFuel.totalFuel265) / minFuel.totalFuel265) * 100 : 0;

    $("sim-verdict-banner").innerHTML =
      `동일 경로·동일 날짜(<strong>${String(mmdd.mo).padStart(2, "0")}-${String(mmdd.da).padStart(2, "0")}</strong> 출발, ${STATE.simDuration}일) 기준 ` +
      `<strong>${topFuel.year}년</strong>이 가장 높은 누적 연료(<strong>${topFuel.totalFuel265.toFixed(1)} °C·day</strong>)를 공급했습니다` +
      (diffPct > 1 ? ` (최저 연도 ${minFuel.year}년 대비 <strong>+${diffPct.toFixed(0)}%</strong>)` : "") +
      `. 예상 최대풍속 최고치는 <strong>${[...arr].sort((a, b) => b.peakWind - a.peakWind)[0].year}년</strong>입니다.`;

    const mxFuel = Math.max(1, ...arr.map((r) => r.totalFuel265));
    $("sim-cf-cards").innerHTML = arr.map((r) => `
      <div class="cf-card y${r.year}">
        <h4 style="color:${YEAR_COLORS[r.year]};">${r.year}년 바다</h4>
        <div class="bar-track" style="margin-bottom:7px;">
          <div class="bar-fill" style="width:${(r.totalFuel265 / mxFuel * 100).toFixed(1)}%;background:${YEAR_COLORS[r.year]};"></div>
        </div>
        <div class="cf-line"><span>평균 SST</span><strong>${r.meanSst != null ? r.meanSst.toFixed(2) + "°C" : "-"}</strong></div>
        <div class="cf-line"><span>누적연료 ≥26.5</span><strong>${r.totalFuel265.toFixed(1)} °C·d</strong></div>
        <div class="cf-line"><span>누적연료 ≥28.0</span><strong>${r.totalFuel280.toFixed(1)} °C·d</strong></div>
        <div class="cf-line"><span>28°C↑ 구간</span><strong>${r.pctGe28.toFixed(0)}%</strong></div>
        <div class="cf-line"><span>예상 최대풍속</span><strong>${r.peakWind.toFixed(0)} kt</strong></div>
        <div class="cf-line"><span>최대 24h ΔV</span><strong>${r.peakDv24 >= 0 ? "+" : ""}${r.peakDv24.toFixed(1)} kt</strong></div>
        <div class="cf-line"><span>평균 AI 잠재력</span><strong>${(r.meanAiProb * 100).toFixed(0)}%</strong></div>
      </div>
    `).join("");

    renderSimProfileChart(results);
    renderSimRealityMatches(pts, mmdd);
  }

  function clearCanvas(id) {
    const c = $(id);
    if (!c) return;
    const ctx = c.getContext("2d");
    ctx.clearRect(0, 0, c.width, c.height);
  }

  function renderSimProfileChart(results) {
    const canvas = $("sim-profile-canvas");
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    const pad = { l: 46, r: 18, t: 22, b: 30 };
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    ctx.fillStyle = "#060e1b";
    ctx.fillRect(0, 0, W, H);

    const mode = STATE.simProfileMode;
    const allDays = results[2024].stepsDays;
    const maxDay = Math.max(1, allDays[allDays.length - 1]);
    let yMin, yMax, unit;
    if (mode === "sst") {
      yMin = 18; yMax = 32; unit = "°C";
    } else {
      const ws = YEARS.flatMap((y) => results[y].windArr);
      yMin = Math.max(20, Math.floor((Math.min(...ws) - 10) / 10) * 10);
      yMax = Math.min(175, Math.ceil((Math.max(...ws) + 12) / 10) * 10);
      unit = "kt";
    }

    const xOf = (d) => pad.l + (d / maxDay) * pw;
    const yOf = (v) => pad.t + ((yMax - v) / Math.max(1e-6, yMax - yMin)) * ph;

    // Grid
    ctx.strokeStyle = "rgba(148,163,184,0.16)";
    ctx.lineWidth = 1;
    ctx.font = '11px "Malgun Gothic", sans-serif';
    ctx.fillStyle = "#94a9c9";
    for (let i = 0; i <= 4; i++) {
      const val = yMin + (i / 4) * (yMax - yMin);
      const y = yOf(val);
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke();
      ctx.textAlign = "right"; ctx.textBaseline = "middle";
      ctx.fillText(`${val.toFixed(0)}${unit}`, pad.l - 6, y);
    }
    for (let d = 0; d <= Math.ceil(maxDay); d++) {
      const x = xOf(Math.min(d, maxDay));
      ctx.textAlign = "center"; ctx.textBaseline = "top";
      ctx.fillText(`D+${d}`, x, pad.t + ph + 7);
    }

    // Threshold dashed lines for SST (right inside edge to avoid overlapping left y-axis ticks)
    if (mode === "sst") {
      for (const [lv, col, txt] of [[26.5, "rgba(255,255,255,0.75)", "26.5°C"], [28.0, "#f59e0b", "28.0°C"]]) {
        const y = yOf(lv);
        ctx.save();
        ctx.strokeStyle = col;
        ctx.setLineDash([5, 4]);
        ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke();
        ctx.setLineDash([]);
        ctx.font = 'bold 10.5px "Malgun Gothic", sans-serif';
        const tw = ctx.measureText(txt).width;
        const rx = pad.l + pw - 6;
        ctx.fillStyle = "rgba(6, 14, 27, 0.85)";
        ctx.fillRect(rx - tw - 6, y - 16, tw + 8, 14);
        ctx.fillStyle = col;
        ctx.textAlign = "right";
        ctx.textBaseline = "bottom";
        ctx.fillText(txt, rx - 2, y - 3);
        ctx.restore();
      }
    }

    // Series for 2023/2024/2025
    for (const yr of YEARS) {
      const r = results[yr];
      const vals = mode === "sst" ? r.sstArr : r.windArr;
      ctx.save();
      ctx.strokeStyle = YEAR_COLORS[yr];
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      let started = false;
      vals.forEach((v, i) => {
        if (v == null) { started = false; return; }
        const x = xOf(r.stepsDays[i]), y = yOf(v);
        if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    }

    // Legend
    let lx = pad.l + pw - 175;
    for (const yr of YEARS) {
      ctx.fillStyle = YEAR_COLORS[yr];
      ctx.fillRect(lx, 7, 14, 4);
      ctx.fillStyle = "#e2e8f0";
      ctx.textAlign = "left"; ctx.textBaseline = "middle";
      ctx.fillText(String(yr), lx + 18, 9);
      lx += 58;
    }
  }

  function renderSimRealityMatches(pts, mmdd) {
    const targetDoy = dayOfYear(2024, mmdd.mo, mmdd.da);
    const matches = [];
    for (const s of SUMMARY.storms) {
      const sDoy = dayOfYear(2024, Number(s.start_date.slice(5, 7)), Number(s.start_date.slice(8, 10)));
      let dDiff = Math.abs(sDoy - targetDoy);
      dDiff = Math.min(dDiff, 366 - dDiff);
      if (dDiff > 10) continue;
      let minDist = 1e9;
      for (const sp of s.track) {
        for (let i = 0; i < pts.length; i += 2) {
          const dk = haversineKm(sp.lat, sp.lon, pts[i].lat, pts[i].lon);
          if (dk < minDist) minDist = dk;
        }
      }
      if (minDist <= 450) {
        matches.push({ storm: s, minDist, dDiff });
      }
    }
    matches.sort((a, b) => a.minDist - b.minDist);
    $("sim-match-count").textContent = `${matches.length}건`;
    const wrap = $("sim-reality-matches");
    if (matches.length === 0) {
      wrap.innerHTML = `<div class="empty-note">동일 시기(±10일) 반경 450 km 이내를 통과한 실제 태풍(2023–2025)이 없습니다.</div>`;
      return;
    }
    wrap.innerHTML = matches.slice(0, 10).map(({ storm: s, minDist, dDiff }) => `
      <div class="reality-item">
        <div>
          <strong>${s.season} ${escapeHtml(s.name)}</strong>
          <span class="cat-badge cat-${s.category}">${s.category}</span>
          <div class="meta">최대 ${s.max_wind_kt ?? "-"}kt · 최소거리 ${minDist.toFixed(0)}km · 시기차 ${dDiff}일</div>
        </div>
        <button class="row-btn" data-load-sid="${escapeHtml(s.sid)}">실제 경로 불러오기</button>
      </div>
    `).join("");
    wrap.querySelectorAll("[data-load-sid]").forEach((btn) => {
      btn.addEventListener("click", () => sendStormToSimulator(btn.dataset.loadSid, false));
    });
  }

  // ---------------------------------------------------------------------------
  // Tab 3: 3-Year Lab, Charts, GPU AI & 83-Storm Catalog
  // ---------------------------------------------------------------------------
  function initLabTab() {
    // Annual summary cards
    $("lab-annual-cards").innerHTML = YEARS.map((yr) => {
      const y = SUMMARY.yearly_summary[String(yr)];
      return `
        <div class="annual-card y${yr}">
          <h3 style="color:${YEAR_COLORS[yr]};">${yr}년</h3>
          <div class="annual-kv">
            <span>한반도 접근 ≥26.5°C 개방일</span><strong>${y.korea_approach_days_mean_ge265}일</strong>
            <span>한반도 접근 ≥28.0°C 개방일</span><strong>${y.korea_approach_days_mean_ge280}일</strong>
            <span>8월 연안해역 평균 SST</span><strong>${y.korea_coastal_aug_mean_sst.toFixed(2)}°C</strong>
            <span>8월 접근해역 평균 SST</span><strong>${y.korea_approach_aug_mean_sst.toFixed(2)}°C</strong>
            <span>28°C 최북단 위도 (최고)</span><strong>${y.peak_north_lat_280?.toFixed(2) ?? "-"}°N</strong>
            <span>실제 WNP 태풍 (명명)</span><strong>${y.total_storms}개 (${y.named_storms})</strong>
            <span>TY + STY (슈퍼태풍)</span><strong>${y.ty_sty_count}개 (${y.sty_count})</strong>
            <span>한반도 영향 태풍</span><strong>${y.korea_impact_count}개</strong>
          </div>
        </div>
      `;
    }).join("");

    // Monthly chart toggle
    document.querySelectorAll("#monthly-metric-toggle .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.monthlyMetric = btn.dataset.mm;
        document.querySelectorAll("#monthly-metric-toggle .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderMonthlyLabChart();
      });
    });
    renderMonthlyLabChart();

    // Monte Carlo table (concise Korean label with full label_ko tooltip)
    const mc = SUMMARY.monte_carlo.by_corridor_year;
    const shortKoLab = (s) => String(s || "").split(" (")[0].trim();
    const mcRows = [];
    for (const [ck, cinfo] of Object.entries(SUMMARY.preset_corridors)) {
      for (const yr of YEARS) {
        const m = mc[ck][String(yr)];
        mcRows.push(`
          <tr>
            <td title="${escapeHtml(cinfo.label_ko)}">${escapeHtml(shortKoLab(cinfo.label_ko))}</td>
            <td style="color:${YEAR_COLORS[yr]};font-weight:700;">${yr}</td>
            <td>${m.fuel265_mean.toFixed(2)}</td>
            <td>${m.fuel265_p90.toFixed(2)}</td>
            <td>${m.retain_265_pct.toFixed(1)}%</td>
            <td><strong>${m.retain_280_pct.toFixed(1)}%</strong></td>
          </tr>
        `);
      }
    }
    $("lab-mc-table-wrap").innerHTML = `
      <table class="data-table">
        <thead><tr><th>회랑</th><th>연도</th><th>평균연료</th><th>P90연료</th><th>≥26.5°C 유지</th><th>≥28°C 유지</th></tr></thead>
        <tbody>${mcRows.join("")}</tbody>
      </table>
    `;

    // GPU Benchmark Cards
    const b = SUMMARY.benchmark;
    $("gpu-badge-text").textContent =
      `물리 ${b.physics_kernel.speedup_x.toFixed(1)}x · 3만 트랙 ${b.monte_carlo_30k.speedup_x.toFixed(1)}x · Activity AUC ${SUMMARY.ai_evaluation.fuelnet_activity.model.roc_auc.toFixed(3)}`;
    $("kpi-delta-sub").textContent = `RTX 5060 Peak ${(b.peak_vram_mb_total / 1024).toFixed(2)} GB`;

    $("lab-bench-bars").innerHTML = `
      <div class="bench-card">
        <div class="big">${b.physics_kernel.speedup_x.toFixed(2)}x</div>
        <div class="desc">물리 커널 가속 (1096×200×280)<br/>CPU ${b.physics_kernel.cpu_ms} ms → GPU ${b.physics_kernel.gpu_ms} ms</div>
      </div>
      <div class="bench-card">
        <div class="big">${b.monte_carlo_30k.speedup_x.toFixed(2)}x</div>
        <div class="desc">30,000-트랙 몬테카를로 (마스크 정규화)<br/>CPU ${b.monte_carlo_30k.cpu_ms} ms → GPU ${b.monte_carlo_30k.gpu_ms} ms</div>
      </div>
      <div class="bench-card">
        <div class="big">${(b.peak_vram_mb_total / 1024).toFixed(2)} GB</div>
        <div class="desc">${escapeHtml(b.device_name)} Peak VRAM<br/>PyTorch ${escapeHtml(b.torch_version)} · CPU ${b.cpu_cores}코어</div>
      </div>
    `;

    // AI Evaluation tables
    const act = SUMMARY.ai_evaluation.fuelnet_activity;
    $("lab-act-table").innerHTML = `
      <table class="data-table">
        <thead><tr><th>모델</th><th>ROC-AUC</th><th>PR-AUC</th><th>F1</th><th>Brier</th></tr></thead>
        <tbody>
          <tr class="highlight-row"><td>FuelNet-Activity (GPU CNN)</td><td>${act.model.roc_auc.toFixed(4)}</td><td>${act.model.pr_auc.toFixed(4)}</td><td>${act.model.f1.toFixed(4)}</td><td>${act.model.brier.toFixed(4)}</td></tr>
          <tr><td>SST-only LogReg (Baseline)</td><td>${act.baseline_sst_logreg.roc_auc.toFixed(4)}</td><td>${act.baseline_sst_logreg.pr_auc.toFixed(4)}</td><td>${act.baseline_sst_logreg.f1.toFixed(4)}</td><td>${act.baseline_sst_logreg.brier.toFixed(4)}</td></tr>
        </tbody>
      </table>
      <div class="muted" style="margin-top:5px;">양성: 해역 태풍 중심(육상 제외) · 음성: ≥5°N 연중 무작위 해역 · SST 기울기 bw=+${act.baseline_sst_logreg.slope_bw}</div>
    `;

    const dv = SUMMARY.ai_evaluation.fuelnet_deltav;
    $("lab-dv-table").innerHTML = `
      <table class="data-table">
        <thead><tr><th>모델</th><th>MAE (kt)</th><th>RMSE (kt)</th><th>R²</th><th>부호정확도</th></tr></thead>
        <tbody>
          <tr class="highlight-row"><td>FuelNet-DeltaV (GPU CNN+Track)</td><td>${dv.model.mae_kt.toFixed(2)}</td><td>${dv.model.rmse_kt.toFixed(2)}</td><td>${dv.model.r2.toFixed(4)}</td><td>${(dv.model.sign_acc * 100).toFixed(1)}%</td></tr>
          <tr><td>Full Tabular Ridge (9피처, CNN 제외)</td><td>${dv.baseline_full_tabular.mae_kt.toFixed(2)}</td><td>${dv.baseline_full_tabular.rmse_kt.toFixed(2)}</td><td>${dv.baseline_full_tabular.r2.toFixed(4)}</td><td>${(dv.baseline_full_tabular.sign_acc * 100).toFixed(1)}%</td></tr>
          <tr><td>Simple Linear (풍속+SST+위도)</td><td>${dv.baseline_linear.mae_kt.toFixed(2)}</td><td>${dv.baseline_linear.rmse_kt.toFixed(2)}</td><td>${dv.baseline_linear.r2.toFixed(4)}</td><td>${(dv.baseline_linear.sign_acc * 100).toFixed(1)}%</td></tr>
          <tr><td>Persistence (ΔV = 0)</td><td>${dv.baseline_persistence.mae_kt.toFixed(2)}</td><td>${dv.baseline_persistence.rmse_kt.toFixed(2)}</td><td>${dv.baseline_persistence.r2.toFixed(4)}</td><td>${(dv.baseline_persistence.sign_acc * 100).toFixed(1)}%</td></tr>
        </tbody>
      </table>
    `;

    // 2025 Holdout Per-Storm table
    $("lab-2025-preds-wrap").innerHTML = `
      <table class="data-table">
        <thead><tr><th>이름 (SID)</th><th>쌍 수</th><th>MAE (kt)</th><th>관측 평균 ΔV</th><th>예측 평균 ΔV</th><th>관측 최대 ΔV</th><th>예측 최대 ΔV</th></tr></thead>
        <tbody>
          ${dv.storm_predictions_2025.map((r) => `
            <tr>
              <td><strong>${escapeHtml(r.name)}</strong> <span class="muted">(${escapeHtml(r.sid)})</span></td>
              <td>${r.n_pairs}</td>
              <td>${r.mae_kt.toFixed(2)}</td>
              <td>${r.actual_mean_dv.toFixed(1)}</td>
              <td>${r.pred_mean_dv.toFixed(1)}</td>
              <td>${r.actual_max_dv.toFixed(1)}</td>
              <td>${r.pred_max_dv.toFixed(1)}</td>
            </tr>
          `).join("")}
        </tbody>
      </table>
    `;

    // Gallery
    const gallery = [
      { src: "outputs/01_fuel_highway_2023_2025.png", cap: "01. 서태평양 태풍 연료 고속도로 (2023–2025 8월 평균 SST & 한반도 영향 태풍 경로)" },
      { src: "outputs/02_fuel_vs_typhoons_timeline.png", cap: "02. 일별 한반도 접근해역 SST·28°C 최북단 위도 vs 실제 태풍 활동" },
      { src: "outputs/03_monte_carlo_corridors.png", cap: "03. RTX 5060 GPU 30,000-트랙 몬테카를로 회랑별 누적 연료 분포" },
      { src: "outputs/04_gpu_ai_evaluation.png", cap: "04. PyTorch AI 모델 2025 홀드아웃 검증 & RTX 5060 CPU/GPU 가속 성능" },
    ];
    $("lab-gallery").innerHTML = gallery.map((g) => `
      <div class="gallery-card" data-img="${g.src}" data-cap="${escapeHtml(g.cap)}">
        <img src="${g.src}" alt="${escapeHtml(g.cap)}" />
        <div class="cap">${escapeHtml(g.cap)}</div>
      </div>
    `).join("");
    $("lab-gallery").querySelectorAll(".gallery-card").forEach((card) => {
      card.addEventListener("click", () => openLightbox(card.dataset.img, card.dataset.cap));
    });

    // Catalog filters
    ["cat-year", "cat-grade", "cat-kr-only", "cat-search", "cat-sort"].forEach((id) => {
      $(id).addEventListener("input", renderCatalogTable);
      $(id).addEventListener("change", renderCatalogTable);
    });
    renderCatalogTable();
  }

  function renderMonthlyLabChart() {
    const canvas = $("lab-monthly-canvas");
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    const pad = { l: 48, r: 44, t: 26, b: 32 };
    const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    ctx.fillStyle = "#060e1b";
    ctx.fillRect(0, 0, W, H);

    const isSst = STATE.monthlyMetric === "sst";
    const yMin = isSst ? 16 : 0;
    const yMax = isSst ? 31.5 : 100;
    const xOf = (mo) => pad.l + ((mo - 0.5) / 12) * pw;
    const yOf = (v) => pad.t + ((yMax - v) / (yMax - yMin)) * ph;

    // Monthly total genesis bars (right axis)
    const genByMo = Array.from({ length: 12 }, (_, idx) =>
      SUMMARY.monthly_summary.filter((m) => m.month === idx + 1).reduce((a, b) => a + b.genesis_count, 0)
    );
    const maxGen = Math.max(10, ...genByMo);
    ctx.fillStyle = "rgba(148, 163, 184, 0.2)";
    for (let mo = 1; mo <= 12; mo++) {
      const h = (genByMo[mo - 1] / maxGen) * ph;
      ctx.fillRect(xOf(mo) - 16, pad.t + ph - h, 32, h);
    }

    // Grid & axes
    ctx.strokeStyle = "rgba(148,163,184,0.16)";
    ctx.font = '11px "Malgun Gothic", sans-serif';
    ctx.fillStyle = "#94a9c9";
    for (let i = 0; i <= 4; i++) {
      const val = yMin + (i / 4) * (yMax - yMin);
      const y = yOf(val);
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke();
      ctx.textAlign = "right"; ctx.textBaseline = "middle";
      ctx.fillText(isSst ? `${val.toFixed(0)}°C` : `${val.toFixed(0)}%`, pad.l - 6, y);
    }
    for (let mo = 1; mo <= 12; mo++) {
      ctx.textAlign = "center"; ctx.textBaseline = "top";
      ctx.fillText(`${mo}월`, xOf(mo), pad.t + ph + 8);
    }
    ctx.textAlign = "left";
    ctx.fillStyle = "rgba(148,163,184,0.7)";
    ctx.fillText(`${maxGen}개`, pad.l + pw + 6, pad.t + 6);
    ctx.fillText("발생수", pad.l + pw + 4, pad.t + 20);

    // Year lines
    for (const yr of YEARS) {
      const rows = SUMMARY.monthly_summary.filter((m) => m.year === yr).sort((a, b) => a.month - b.month);
      ctx.save();
      ctx.strokeStyle = YEAR_COLORS[yr];
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      rows.forEach((r, i) => {
        const val = isSst ? r.korea_approach_mean_sst : r.korea_approach_pct_ge280;
        const x = xOf(r.month), y = yOf(val);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    }

    // Legend
    let lx = pad.l + 8;
    for (const yr of YEARS) {
      ctx.fillStyle = YEAR_COLORS[yr];
      ctx.fillRect(lx, 10, 14, 4);
      ctx.fillStyle = "#e2e8f0";
      ctx.textAlign = "left"; ctx.textBaseline = "middle";
      ctx.fillText(String(yr), lx + 18, 12);
      lx += 58;
    }
    ctx.fillStyle = "rgba(148,163,184,0.45)";
    ctx.fillRect(lx, 7, 10, 10);
    ctx.fillStyle = "#94a9c9";
    ctx.fillText("월별 3년 합산 발생 태풍 수", lx + 14, 12);
  }

  function renderCatalogTable() {
    const yrVal = $("cat-year").value;
    const grVal = $("cat-grade").value;
    const krOnly = $("cat-kr-only").checked;
    const q = $("cat-search").value.trim().toUpperCase();
    const sortBy = $("cat-sort").value;

    let rows = SUMMARY.storms.filter((s) => {
      if (yrVal !== "all" && String(s.season) !== yrVal) return false;
      if (grVal !== "all" && s.category !== grVal) return false;
      if (krOnly && !s.korea_impact) return false;
      if (q && !s.name.toUpperCase().includes(q) && !s.sid.toUpperCase().includes(q)) return false;
      return true;
    });

    rows.sort((a, b) => {
      if (sortBy === "wind_desc") return (b.max_wind_kt || 0) - (a.max_wind_kt || 0);
      if (sortBy === "date_asc") return a.start_date.localeCompare(b.start_date);
      if (sortBy === "fuel_desc") return (b.total_fuel265_deg_days || 0) - (a.total_fuel265_deg_days || 0);
      if (sortBy === "wake_asc") return (a.max_cold_wake_c ?? 99) - (b.max_cold_wake_c ?? 99);
      if (sortBy === "cf24_23_desc") {
        const da = (a.counterfactual?.["2024"]?.total_fuel265 ?? 0) - (a.counterfactual?.["2023"]?.total_fuel265 ?? 0);
        const db = (b.counterfactual?.["2024"]?.total_fuel265 ?? 0) - (b.counterfactual?.["2023"]?.total_fuel265 ?? 0);
        return db - da;
      }
      return 0;
    });

    $("catalog-count").textContent = `${rows.length}건`;
    $("catalog-tbody").innerHTML = rows.map((s) => {
      const cf = s.counterfactual || {};
      const cfStr = `${cf["2023"] ? cf["2023"].total_fuel265.toFixed(1) : "-"} / ${cf["2024"] ? cf["2024"].total_fuel265.toFixed(1) : "-"} / ${cf["2025"] ? cf["2025"].total_fuel265.toFixed(1) : "-"}`;
      return `
        <tr>
          <td>${s.season}</td>
          <td><strong>${escapeHtml(s.name)}</strong><br/><span class="muted">${escapeHtml(s.sid)}</span></td>
          <td><span class="cat-badge cat-${s.category}">${s.category}</span></td>
          <td>${s.start_date}<br/><span class="muted">~ ${s.end_date}</span></td>
          <td>${s.max_wind_kt ?? "-"} kt / ${s.min_pres_hpa ?? "-"} hPa</td>
          <td>${s.mean_track_sst_c != null ? s.mean_track_sst_c.toFixed(2) + "°C" : "-"}</td>
          <td>${s.total_fuel265_deg_days.toFixed(1)} °C·d</td>
          <td style="color:#38bdf8;">${s.max_cold_wake_c != null ? s.max_cold_wake_c.toFixed(2) + "°C" : "-"}</td>
          <td class="muted">${cfStr}</td>
          <td>${s.korea_impact ? '<span class="status-badge hot">영향</span>' : "-"}</td>
          <td>
            <button class="row-btn" data-go-map="${escapeHtml(s.sid)}">지도</button>
            <button class="row-btn" data-go-sim="${escapeHtml(s.sid)}">시뮬레이터</button>
          </td>
        </tr>
      `;
    }).join("");

    $("catalog-tbody").querySelectorAll("[data-go-map]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const s = STORM_BY_SID.get(btn.dataset.goMap);
        if (!s) return;
        const target = s.peak_time.slice(0, 10).startsWith(String(s.season)) ? s.peak_time.slice(0, 10) : s.start_date;
        switchTab("map");
        jumpToDate(s.season, target, s.sid);
      });
    });
    $("catalog-tbody").querySelectorAll("[data-go-sim]").forEach((btn) => {
      btn.addEventListener("click", () => sendStormToSimulator(btn.dataset.goSim, true));
    });
  }

  // ---------------------------------------------------------------------------
  // Lightbox & Tab Switching
  // ---------------------------------------------------------------------------
  function openLightbox(src, cap) {
    $("lightbox-img").src = src;
    $("lightbox-caption").textContent = cap;
    $("lightbox").hidden = false;
  }

  function closeLightbox() {
    $("lightbox").hidden = true;
    $("lightbox-img").src = "";
  }

  function switchTab(name) {
    STATE.activeTab = name;
    document.querySelectorAll(".tab-btn").forEach((b) => {
      const active = b.dataset.tab === name;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll(".tab-panel").forEach((p) => {
      p.classList.toggle("active", p.id === `tab-${name}`);
    });
    if (name === "sim") {
      ensureYearGrid(STATE.simBgYear).then(() => {
        renderSimMap();
        if (!STATE.simLastResults && STATE.simWaypoints.length >= 2) runSimulator();
      });
    } else if (name === "map") {
      ensureYearGrid(STATE.year).then(() => renderLiveMap());
    }
  }

  // ---------------------------------------------------------------------------
  // Wire Events & Bootstrap
  // ---------------------------------------------------------------------------
  function bindEvents() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    document.querySelectorAll("#layer-switcher .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        STATE.layer = btn.dataset.layer;
        document.querySelectorAll("#layer-switcher .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderLiveMap();
      });
    });

    $("chk-active-storms").addEventListener("change", (e) => {
      STATE.showActiveStorms = e.target.checked;
      renderLiveMap();
    });
    $("chk-year-kr-paths").addEventListener("change", (e) => {
      STATE.showYearKrPaths = e.target.checked;
      renderLiveMap();
    });

    document.querySelectorAll("#map-year-buttons .yr-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const nextYr = Number(btn.dataset.year);
        if (nextYr === STATE.year) return;
        const curDate = STATE.grids[STATE.year]?.dates[STATE.dayIdx] || "2024-08-18";
        const mmdd = parseMMDD(curDate.slice(5, 10)) || { mo: 8, da: 18 };
        STATE.year = nextYr;
        document.querySelectorAll("#map-year-buttons .yr-btn").forEach((b) => b.classList.toggle("active", Number(b.dataset.year) === nextYr));
        await ensureYearGrid(nextYr);
        STATE.dayIdx = dateIndexForYearMMDD(nextYr, mmdd.mo, mmdd.da);
        renderLiveMap();
      });
    });

    $("date-slider").addEventListener("input", (e) => {
      STATE.dayIdx = Number(e.target.value);
      renderLiveMap();
    });

    $("btn-play").addEventListener("click", togglePlay);
    $("play-speed").addEventListener("change", (e) => {
      STATE.playSpeed = Number(e.target.value);
    });

    document.querySelectorAll("#month-jumps .chip-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mo = Number(btn.dataset.month);
        STATE.dayIdx = dateIndexForYearMMDD(STATE.year, mo, 15);
        renderLiveMap();
      });
    });

    // Live map hover tooltip & storm click
    const canvas = $("live-map-canvas");
    const tooltip = $("map-tooltip");
    canvas.addEventListener("mousemove", (e) => {
      const grid = STATE.grids[STATE.year];
      if (!grid) return;
      const rect = canvas.getBoundingClientRect();
      const cx = (e.clientX - rect.left) * (canvas.width / rect.width);
      const cy = (e.clientY - rect.top) * (canvas.height / rect.height);
      const ll = xyToLatLon(cx, cy, getPlotBox(canvas));
      if (!ll) { tooltip.hidden = true; return; }

      const [T, sH, sW] = grid.sstShape;
      const [, aH, aW] = grid.aiShape;
      const sstCur = getSstDaySlice(grid, STATE.dayIdx);
      const sstPrev = getSstDaySlice(grid, Math.max(0, STATE.dayIdx - 3));
      const sst = sampleBilinearMasked(sstCur, sH, sW, SST_META.lat, SST_META.lon, ll.lat, ll.lon, decodeSstByte);
      const sstP = sampleBilinearMasked(sstPrev, sH, sW, SST_META.lat, SST_META.lon, ll.lat, ll.lon, decodeSstByte);
      const aiP = sampleBilinearMasked(getAiDaySlice(grid, STATE.dayIdx), aH, aW, AI_META.lat, AI_META.lon, ll.lat, ll.lon, decodeAiByte);

      const left = Math.min(rect.width - 210, Math.max(8, e.clientX - rect.left + 14));
      const top = Math.min(rect.height - 110, Math.max(8, e.clientY - rect.top + 14));
      tooltip.style.left = `${left}px`;
      tooltip.style.top = `${top}px`;
      tooltip.hidden = false;

      if (!Number.isFinite(sst)) {
        tooltip.innerHTML = `<strong>${ll.lat.toFixed(2)}°N, ${ll.lon.toFixed(2)}°E</strong><br/>육지 (Land Mask)`;
      } else {
        const d3 = Number.isFinite(sstP) ? sst - sstP : 0;
        tooltip.innerHTML =
          `<strong>${ll.lat.toFixed(2)}°N, ${ll.lon.toFixed(2)}°E</strong><br/>` +
          `SST: <b style="color:#fbbf24;">${sst.toFixed(2)}°C</b><br/>` +
          `초과연료: ≥26.5 <b>${Math.max(0, sst - 26.5).toFixed(2)}</b> / ≥28 <b>${Math.max(0, sst - 28).toFixed(2)}</b><br/>` +
          `3일 ΔSST: <b style="color:${d3 < 0 ? "#38bdf8" : "#f97316"};">${d3 >= 0 ? "+" : ""}${d3.toFixed(2)}°C</b><br/>` +
          `GPU AI 잠재력: <b style="color:#34d399;">${Number.isFinite(aiP) ? (aiP * 100).toFixed(1) + "%" : "-"}</b>`;
      }
    });
    canvas.addEventListener("mouseleave", () => { tooltip.hidden = true; });
    canvas.addEventListener("click", (e) => {
      const rect = canvas.getBoundingClientRect();
      const cx = (e.clientX - rect.left) * (canvas.width / rect.width);
      const cy = (e.clientY - rect.top) * (canvas.height / rect.height);
      for (const hit of STATE.activeMarkerHits) {
        if (Math.hypot(cx - hit.x, cy - hit.y) <= hit.r) {
          selectStorm(hit.sid);
          return;
        }
      }
    });

    $("lightbox-close").addEventListener("click", closeLightbox);
    $("lightbox-backdrop").addEventListener("click", closeLightbox);
  }

  async function bootstrap() {
    buildNotableStormChips();
    initSimulatorControls();
    initLabTab();
    bindEvents();

    // Load 2024 default starting at peak August (2024-08-26, SHANSHAN)
    await ensureYearGrid(2024);
    STATE.dayIdx = dateIndexForYearMMDD(2024, 8, 26);
    const shanshan = SUMMARY.storms.find((s) => s.season === 2024 && s.name === "SHANSHAN");
    if (shanshan) {
      STATE.selectedStormSid = shanshan.sid;
      selectStorm(shanshan.sid);
    } else {
      renderLiveMap();
    }
  }

  bootstrap().catch((err) => {
    console.error(err);
    setLoadIndicator("초기화 오류 발생", true);
  });
})();
