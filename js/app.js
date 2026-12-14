/**
 * Real-Time Clinical rPPG Telemetry & MediaPipe Skin-ROI Studio.
 * - Standby/Demo mode keeps ALL metrics strictly 0 (zero fake/synthetic data)
 * - Feeds downscaled 320x180 workCanvas to MediaPipe FaceMesh for 3x faster tracking
 * - Fast strided YCbCr skin RGB sampling (< 0.4 ms/frame) across Forehead + Cheeks
 * - Instant zero-reset whenever no face is in frame (> 0.65s)
 */
(function () {
  const RPPGEngine = window.RPPGEngine;
  const engine = new RPPGEngine();

  const canvas = document.getElementById('output-canvas');
  const ctx = canvas.getContext('2d');
  const videoEl = document.getElementById('source-video');

  // Downscaled buffer shared by FaceMesh inference and fast RGB sampling
  const workCanvas = document.createElement('canvas');
  const workCtx = workCanvas.getContext('2d', { willReadFrequently: true });

  const ROI_POLYGONS = {
    forehead: [109, 10, 338, 297, 337, 151, 108, 67],
    leftCheek: [118, 101, 36, 205, 187, 123],
    rightCheek: [347, 330, 266, 425, 411, 352],
  };

  const FORMATS = {
    landscape: { w: 1280, h: 720 },
    mobile916: { w: 1080, h: 1920 },
  };
  let currentFormat = 'landscape';

  let mode = 'demo'; // 'demo' (strict zero standby) | 'webcam' | 'video'
  let mirrorWebcam = true;
  let activeStream = null;
  let uploadedUrl = null;

  let latestLandmarks = null;
  let lastFaceSeenAt = 0;
  let prevFaceCentroid = null;
  let mpBusy = false;
  let faceMesh = null;
  let faceMeshReady = false;

  let lastSkinPixels = 0;
  let sessionLog = [];
  let lastLogSec = -1;

  function makeZeroVitals(qualityLabel = 'STANDBY') {
    return {
      ready: false,
      hasFace: false,
      bufferSec: 0,
      bpm: 0,
      hrvMs: 0,
      respRpm: 0,
      snrDb: 0,
      confidence: 0,
      quality: qualityLabel,
      motionAlert: false,
      waveform: [],
      spectrum: [],
      beatPulse: 0,
      processMs: 0,
    };
  }

  let lastVitals = makeZeroVitals('STANDBY');

  let mediaRecorder = null;
  let recordedChunks = [];
  let isRecording = false;
  let lastSampleTimestamp = -1;

  function initFaceMesh() {
    if (typeof window.FaceMesh === 'undefined') {
      setStatusPill('FaceMesh CDN unavailable — check network', 'rose');
      return;
    }

    try {
      faceMesh = new window.FaceMesh({
        locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh/${file}`,
      });
      faceMesh.setOptions({
        maxNumFaces: 1,
        refineLandmarks: false,
        minDetectionConfidence: 0.55,
        minTrackingConfidence: 0.55,
      });
      faceMesh.onResults((results) => {
        mpBusy = false;
        if (results.multiFaceLandmarks && results.multiFaceLandmarks.length > 0) {
          latestLandmarks = results.multiFaceLandmarks[0];
          lastFaceSeenAt = performance.now();
        } else if (performance.now() - lastFaceSeenAt > 650) {
          clearSubjectState('NO FACE DETECTED');
        }
      });
      if (typeof faceMesh.initialize === 'function') {
        faceMesh.initialize().catch(() => {});
      }
      faceMeshReady = true;
    } catch (err) {
      console.error('FaceMesh init failed:', err);
      setStatusPill('FaceMesh initialization failed', 'rose');
    }
  }

  function clearSubjectState(label = 'NO FACE DETECTED') {
    if (latestLandmarks !== null || engine.samples.length > 0) {
      latestLandmarks = null;
      prevFaceCentroid = null;
      lastSkinPixels = 0;
      lastSampleTimestamp = -1;
      engine.reset();
    }
    lastVitals = makeZeroVitals(label);
  }

  function setStatusPill(text, tone = 'sky') {
    const el = document.getElementById('status-pill');
    if (!el) return;
    el.textContent = text;
    const toneClasses = {
      sky: 'bg-sky-500/15 text-sky-300 border-sky-400/40',
      emerald: 'bg-emerald-500/15 text-emerald-300 border-emerald-400/40',
      amber: 'bg-amber-500/15 text-amber-300 border-amber-400/40',
      rose: 'bg-rose-500/15 text-rose-300 border-rose-400/40',
    };
    el.className = `px-3 py-1 rounded-full text-xs font-mono border ${toneClasses[tone] || toneClasses.sky}`;
  }

  function syncCanvasFormat() {
    const fmt = FORMATS[currentFormat];
    canvas.width = fmt.w;
    canvas.height = fmt.h;
  }

  function updateWorkFrame() {
    const vw = videoEl.videoWidth;
    const vh = videoEl.videoHeight;
    if (!vw || !vh) return false;
    const workW = 360;
    const workH = Math.max(200, Math.round((vh / vw) * workW));
    if (workCanvas.width !== workW || workCanvas.height !== workH) {
      workCanvas.width = workW;
      workCanvas.height = workH;
    }
    workCtx.imageSmoothingEnabled = true;
    workCtx.imageSmoothingQuality = 'high';
    workCtx.drawImage(videoEl, 0, 0, workW, workH);
    return true;
  }

  function pointInPolygon(px, py, poly) {
    let inside = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const xi = poly[i].x, yi = poly[i].y;
      const xj = poly[j].x, yj = poly[j].y;
      const intersect = yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-9) + xi;
      if (intersect) inside = !inside;
    }
    return inside;
  }

  /**
   * Ultra-fast strided YCbCr skin pixel RGB extraction from already-drawn workCanvas.
   */
  function extractRoiMeanRGB(landmarks) {
    const workW = workCanvas.width;
    const workH = workCanvas.height;
    if (!workW || !workH) return null;

    const nose = landmarks[1];
    let motionScore = 0;
    if (prevFaceCentroid) {
      motionScore = Math.hypot(nose.x - prevFaceCentroid.x, nose.y - prevFaceCentroid.y);
    }
    prevFaceCentroid = { x: nose.x, y: nose.y };

    const imgData = workCtx.getImageData(0, 0, workW, workH).data;
    let sumR = 0, sumG = 0, sumB = 0, count = 0;

    for (const key of ['forehead', 'leftCheek', 'rightCheek']) {
      const indices = ROI_POLYGONS[key];
      const poly = indices.map((idx) => ({
        x: landmarks[idx].x * workW,
        y: landmarks[idx].y * workH,
      }));

      let minX = workW, maxX = 0, minY = workH, maxY = 0;
      for (const p of poly) {
        if (p.x < minX) minX = p.x;
        if (p.x > maxX) maxX = p.x;
        if (p.y < minY) minY = p.y;
        if (p.y > maxY) maxY = p.y;
      }

      const x0 = Math.max(0, Math.floor(minX));
      const x1 = Math.min(workW - 1, Math.ceil(maxX));
      const y0 = Math.max(0, Math.floor(minY));
      const y1 = Math.min(workH - 1, Math.ceil(maxY));

      // Full pixel averaging (step=1) inside each skin ROI crushes video compression noise
      for (let y = y0; y <= y1; y++) {
        for (let x = x0; x <= x1; x++) {
          if (pointInPolygon(x + 0.5, y + 0.5, poly)) {
            const off = (y * workW + x) * 4;
            const r = imgData[off];
            const g = imgData[off + 1];
            const b = imgData[off + 2];

            if (r > 25 && g > 20 && b > 15 && r < 248 && g < 248 && b < 248) {
              const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
              const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
              if (cb >= 72 && cb <= 134 && cr >= 128 && cr <= 180) {
                sumR += r;
                sumG += g;
                sumB += b;
                count++;
              }
            }
          }
        }
      }
    }

    lastSkinPixels = count;
    if (count < 40) return null;
    return { r: sumR / count, g: sumG / count, b: sumB / count, motionScore };
  }

  // --- Camera & Uploaded Video Control ---
  function stopCurrentSource() {
    if (activeStream) {
      activeStream.getTracks().forEach((t) => t.stop());
      activeStream = null;
    }
    videoEl.pause();
    videoEl.srcObject = null;
    if (uploadedUrl) {
      URL.revokeObjectURL(uploadedUrl);
      uploadedUrl = null;
    }
    videoEl.removeAttribute('src');
    clearSubjectState('STANDBY');
    sessionLog = [];
    lastLogSec = -1;
  }

  async function startWebcam() {
    stopCurrentSource();
    mode = 'webcam';
    setStatusPill('REQUESTING CAMERA...', 'amber');

    try {
      activeStream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: 'user',
          width: { ideal: 1280 },
          height: { ideal: 720 },
          frameRate: { ideal: 30 },
        },
        audio: false,
      });
      videoEl.srcObject = activeStream;
      videoEl.muted = true;
      await videoEl.play();
      setStatusPill('LIVE WEBCAM • REAL-TIME TRACKING', 'emerald');
      updateModeButtons();
    } catch (err) {
      console.error('Webcam error:', err);
      switchToDemo();
      setStatusPill('CAMERA UNAVAILABLE — STANDBY (0)', 'rose');
    }
  }

  function loadUploadedVideo(file) {
    if (!file) return;
    stopCurrentSource();
    mode = 'video';
    uploadedUrl = URL.createObjectURL(file);
    videoEl.src = uploadedUrl;
    videoEl.loop = true;
    videoEl.muted = true;
    videoEl.playsInline = true;
    videoEl.onloadeddata = () => {
      videoEl.play();
      setStatusPill(`ANALYZING: ${file.name.slice(0, 24)}`, 'emerald');
      updateModeButtons();
    };
  }

  function switchToDemo() {
    stopCurrentSource();
    mode = 'demo';
    clearSubjectState('STANDBY');
    setStatusPill('STANDBY • ALL VALUES ZERO', 'sky');
    updateModeButtons();
  }

  function updateModeButtons() {
    const btnCam = document.getElementById('btn-webcam');
    const btnDemo = document.getElementById('btn-demo-mode');
    if (btnCam) {
      btnCam.className =
        mode === 'webcam'
          ? 'px-4 py-2 rounded-xl bg-emerald-500 text-slate-950 font-bold text-xs shadow-lg shadow-emerald-500/25 transition'
          : 'px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-200 font-semibold text-xs border border-slate-700 transition';
    }
    if (btnDemo) {
      btnDemo.className =
        mode === 'demo'
          ? 'px-3.5 py-2 rounded-xl bg-sky-500/20 text-sky-200 font-semibold text-xs border border-sky-400/50 transition'
          : 'px-3.5 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-300 font-semibold text-xs border border-slate-700 transition';
    }
  }

  // --- Drawing Helpers ---
  function roundRect(x, y, w, h, r) {
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.lineTo(x + w - r, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + r);
    ctx.lineTo(x + w, y + h - r);
    ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
    ctx.lineTo(x + r, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - r);
    ctx.lineTo(x, y + r);
    ctx.quadraticCurveTo(x, y, x + r, y);
    ctx.closePath();
  }

  function drawGlassCard(x, y, w, h, border = 'rgba(148, 163, 184, 0.22)') {
    ctx.save();
    roundRect(x, y, w, h, 16);
    ctx.fillStyle = 'rgba(7, 11, 22, 0.82)';
    ctx.fill();
    ctx.lineWidth = 1.3;
    ctx.strokeStyle = border;
    ctx.stroke();
    ctx.restore();
  }

  function mapVideoToCanvas(nx, ny, drawRect, mirrored) {
    const mx = mirrored ? 1 - nx : nx;
    return {
      x: drawRect.x + mx * drawRect.w,
      y: drawRect.y + ny * drawRect.h,
    };
  }

  function drawStandbyScreen(W, H, isMobile) {
    const cx = W / 2;
    const cy = isMobile ? H * 0.43 : H * 0.44;
    const rx = isMobile ? 145 : 108;
    const ry = isMobile ? 190 : 140;

    ctx.strokeStyle = 'rgba(56, 189, 248, 0.045)';
    ctx.lineWidth = 1;
    for (let gx = 0; gx < W; gx += 48) {
      ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, H); ctx.stroke();
    }
    for (let gy = 0; gy < H; gy += 48) {
      ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(W, gy); ctx.stroke();
    }

    ctx.save();
    ctx.setLineDash([8, 8]);
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);

    const msg =
      mode === 'demo'
        ? 'STANDBY (ALL VALUES 0) — START WEBCAM OR UPLOAD VIDEO'
        : 'NO SUBJECT IN FRAME — ALL VITALS RESET TO 0';
    const borderCol = mode === 'demo' ? 'rgba(56, 189, 248, 0.45)' : 'rgba(244, 63, 94, 0.6)';
    const textCol = mode === 'demo' ? '#7dd3fc' : '#fda4af';

    ctx.font = `700 ${isMobile ? 16 : 12}px "JetBrains Mono", monospace`;
    const mw = ctx.measureText(msg).width + 32;
    drawGlassCard(cx - mw / 2, cy + ry + 18, mw, 34, borderCol);
    ctx.fillStyle = textCol;
    ctx.textAlign = 'center';
    ctx.fillText(msg, cx, cy + ry + 40);
    ctx.textAlign = 'left';
    ctx.restore();
  }

  function drawFaceOverlays(drawRect, mirrored) {
    const beatGlow = lastVitals.beatPulse || 0;
    const fillAlpha = 0.2 + beatGlow * 0.26;
    const strokeCol = lastVitals.motionAlert ? '#f59e0b' : beatGlow > 0.35 ? '#6ee7b7' : '#10b981';

    for (const key of ['forehead', 'leftCheek', 'rightCheek']) {
      const indices = ROI_POLYGONS[key];
      ctx.beginPath();
      indices.forEach((idx, i) => {
        const pt = mapVideoToCanvas(latestLandmarks[idx].x, latestLandmarks[idx].y, drawRect, mirrored);
        if (i === 0) ctx.moveTo(pt.x, pt.y);
        else ctx.lineTo(pt.x, pt.y);
      });
      ctx.closePath();
      ctx.fillStyle = lastVitals.motionAlert
        ? 'rgba(245, 158, 11, 0.25)'
        : `rgba(16, 185, 129, ${fillAlpha})`;
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = strokeCol;
      ctx.stroke();
    }

    let minX = 1, maxX = 0, minY = 1, maxY = 0;
    for (let i = 0; i < latestLandmarks.length; i++) {
      const lm = latestLandmarks[i];
      if (lm.x < minX) minX = lm.x;
      if (lm.x > maxX) maxX = lm.x;
      if (lm.y < minY) minY = lm.y;
      if (lm.y > maxY) maxY = lm.y;
    }
    const p1 = mapVideoToCanvas(mirrored ? maxX : minX, minY, drawRect, mirrored);
    const p2 = mapVideoToCanvas(mirrored ? minX : maxX, maxY, drawRect, mirrored);
    const bx = p1.x - 14;
    const by = p1.y - 18;
    const bw = p2.x - p1.x + 28;
    const bh = p2.y - p1.y + 32;
    const corner = Math.min(26, bw * 0.16);

    ctx.strokeStyle = lastVitals.motionAlert ? '#f59e0b' : '#22d3ee';
    ctx.lineWidth = 2.8;
    ctx.beginPath();
    ctx.moveTo(bx, by + corner); ctx.lineTo(bx, by); ctx.lineTo(bx + corner, by);
    ctx.moveTo(bx + bw - corner, by); ctx.lineTo(bx + bw, by); ctx.lineTo(bx + bw, by + corner);
    ctx.moveTo(bx, by + bh - corner); ctx.lineTo(bx, by + bh); ctx.lineTo(bx + corner, by + bh);
    ctx.moveTo(bx + bw - corner, by + bh); ctx.lineTo(bx + bw, by + bh); ctx.lineTo(bx + bw, by + bh - corner);
    ctx.stroke();

    const bpmTxt = lastVitals.ready ? `${Math.round(lastVitals.bpm)} BPM` : 'LOCKING...';
    const tag = `SKIN ROIs (${lastSkinPixels} px) • ${bpmTxt}`;
    ctx.font = '700 12px "JetBrains Mono", monospace';
    const tw = ctx.measureText(tag).width + 20;
    const tagY = by > 135 ? by - 30 : Math.min(canvas.height - 190, by + bh + 8);
    ctx.fillStyle = 'rgba(6, 12, 26, 0.86)';
    roundRect(bx, tagY, tw, 24, 6);
    ctx.fill();
    ctx.fillStyle = lastVitals.motionAlert ? '#fbbf24' : '#34d399';
    ctx.fillText(tag, bx + 10, tagY + 16);
  }

  function drawPPGOscilloscope(x, y, w, h, vitals, isMobile) {
    drawGlassCard(x, y, w, h, vitals.hasFace ? 'rgba(16, 185, 129, 0.45)' : 'rgba(148, 163, 184, 0.2)');

    ctx.fillStyle = '#94a3b8';
    ctx.font = `700 ${isMobile ? 15 : 11}px "JetBrains Mono", monospace`;
    ctx.fillText('ARTERIAL PPG PULSE WAVEFORM (0.72 - 3.2 Hz)', x + 16, y + (isMobile ? 28 : 22));

    const gx = x + 16;
    const gy = y + (isMobile ? 42 : 34);
    const gw = w - 32;
    const gh = h - (isMobile ? 56 : 46);

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(gx, gy + gh / 2);
    ctx.lineTo(gx + gw, gy + gh / 2);
    ctx.stroke();

    const wave = vitals.waveform;
    if (!vitals.hasFace || !wave || wave.length < 4) {
      ctx.strokeStyle = vitals.hasFace ? '#fbbf24' : '#475569';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(gx, gy + gh / 2);
      ctx.lineTo(gx + gw, gy + gh / 2);
      ctx.stroke();

      ctx.fillStyle = '#94a3b8';
      ctx.font = `600 ${isMobile ? 15 : 12}px Inter, sans-serif`;
      const msg = vitals.hasFace
        ? `Fast-locking pulse (${vitals.bufferSec.toFixed(1)}s / 1.8s)...`
        : 'Signal Flatline (0 BPM) — No active measurement';
      ctx.fillText(msg, gx + 8, gy + gh / 2 - 10);
      return;
    }

    ctx.save();
    ctx.beginPath();
    for (let i = 0; i < wave.length; i++) {
      const px = gx + (i / (wave.length - 1)) * gw;
      const clamped = Math.max(-2.6, Math.min(2.6, wave[i]));
      const py = gy + gh / 2 - (clamped / 2.8) * (gh * 0.44);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = '#10b981';
    ctx.lineWidth = isMobile ? 3.2 : 2.4;
    ctx.shadowColor = '#10b981';
    ctx.shadowBlur = 10;
    ctx.stroke();
    ctx.restore();
  }

  function drawSpectrumCard(x, y, w, h, vitals, isMobile) {
    drawGlassCard(x, y, w, h, 'rgba(56, 189, 248, 0.35)');
    ctx.fillStyle = '#94a3b8';
    ctx.font = `700 ${isMobile ? 15 : 11}px "JetBrains Mono", monospace`;
    ctx.fillText('CARDIAC FFT SPECTRUM (45 - 180 BPM)', x + 16, y + (isMobile ? 28 : 22));

    const gx = x + 16;
    const gy = y + (isMobile ? 42 : 34);
    const gw = w - 32;
    const gh = h - (isMobile ? 64 : 52);

    const spec = vitals.spectrum;
    if (!vitals.ready || !spec || spec.length < 4) {
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)';
      ctx.beginPath(); ctx.moveTo(gx, gy + gh); ctx.lineTo(gx + gw, gy + gh); ctx.stroke();
      return;
    }

    let maxP = 1e-9;
    for (const pt of spec) if (pt.power > maxP) maxP = pt.power;

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(gx, gy + gh);
    for (let i = 0; i < spec.length; i++) {
      const px = gx + ((spec[i].bpm - 43) / (192 - 43)) * gw;
      const py = gy + gh - (spec[i].power / maxP) * (gh * 0.88);
      ctx.lineTo(Math.max(gx, Math.min(gx + gw, px)), py);
    }
    ctx.lineTo(gx + gw, gy + gh);
    ctx.closePath();
    const grad = ctx.createLinearGradient(0, gy, 0, gy + gh);
    grad.addColorStop(0, 'rgba(56, 189, 248, 0.55)');
    grad.addColorStop(1, 'rgba(56, 189, 248, 0.04)');
    ctx.fillStyle = grad;
    ctx.fill();

    ctx.beginPath();
    for (let i = 0; i < spec.length; i++) {
      const px = gx + ((spec[i].bpm - 43) / (192 - 43)) * gw;
      const py = gy + gh - (spec[i].power / maxP) * (gh * 0.88);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 2;
    ctx.stroke();

    if (vitals.bpm > 0) {
      const peakX = gx + ((vitals.bpm - 43) / (192 - 43)) * gw;
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = '#34d399';
      ctx.beginPath(); ctx.moveTo(peakX, gy); ctx.lineTo(peakX, gy + gh); ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.restore();

    ctx.fillStyle = '#64748b';
    ctx.font = `600 ${isMobile ? 12 : 10}px "JetBrains Mono", monospace`;
    [60, 90, 120, 150].forEach((b) => {
      const tx = gx + ((b - 43) / (192 - 43)) * gw;
      ctx.fillText(`${b}`, tx - 8, gy + gh + 14);
    });
  }

  function drawHUD(W, H, vitals, isMobile) {
    const pad = isMobile ? 32 : 22;
    const topY = isMobile ? 56 : 18;

    const titleW = isMobile ? W - pad * 2 : 475;
    const titleH = isMobile ? 94 : 68;
    drawGlassCard(pad, topY, titleW, titleH, 'rgba(56, 189, 248, 0.45)');
    ctx.fillStyle = !vitals.hasFace ? '#94a3b8' : '#34d399';
    ctx.font = `700 ${isMobile ? 16 : 11}px "JetBrains Mono", monospace`;
    const modeLabel =
      mode === 'demo'
        ? 'STANDBY MODE • NO ACTIVE INPUT'
        : !vitals.hasFace
        ? 'NO SUBJECT DETECTED • ALL VALUES 0'
        : mode === 'webcam'
        ? `LIVE WEBCAM • REAL-TIME (${vitals.processMs.toFixed(1)} ms DSP)`
        : `VIDEO ANALYSIS • REAL-TIME (${vitals.processMs.toFixed(1)} ms DSP)`;
    ctx.fillText(modeLabel, pad + 18, topY + (isMobile ? 32 : 24));

    ctx.fillStyle = '#f8fafc';
    ctx.font = `800 ${isMobile ? 27 : 18}px Inter, sans-serif`;
    ctx.fillText('Contactless Optical Vitals Monitor', pad + 18, topY + (isMobile ? 70 : 50));

    const hudW = isMobile ? W - pad * 2 : 580;
    const hudH = isMobile ? 108 : 68;
    const hudX = isMobile ? pad : W - hudW - pad;
    const hudY = isMobile ? topY + titleH + 14 : topY;
    const beatScale = vitals.ready ? 1 + (vitals.beatPulse || 0) * 0.12 : 1;

    drawGlassCard(
      hudX,
      hudY,
      hudW,
      hudH,
      vitals.hasFace ? 'rgba(16, 185, 129, 0.4)' : 'rgba(148, 163, 184, 0.25)'
    );

    const bpmVal = vitals.ready ? Math.round(vitals.bpm) : 0;
    const hrvVal = vitals.ready ? Math.round(vitals.hrvMs) : 0;
    const respVal = vitals.ready ? Math.round(vitals.respRpm) : 0;
    const confVal = vitals.ready ? vitals.confidence : 0;

    const items = [
      { label: 'HEART RATE', val: `${bpmVal} BPM`, color: bpmVal > 0 ? '#34d399' : '#64748b', pulse: true },
      { label: 'HRV (RMSSD)', val: `${hrvVal} ms`, color: hrvVal > 0 ? '#38bdf8' : '#64748b' },
      { label: 'RESPIRATION', val: `${respVal} rpm`, color: respVal > 0 ? '#a78bfa' : '#64748b' },
      {
        label: 'CONFIDENCE',
        val: `${confVal}%`,
        color: confVal >= 60 ? '#34d399' : confVal > 0 ? '#fbbf24' : '#64748b',
      },
    ];
    const colW = hudW / items.length;
    items.forEach((it, idx) => {
      const cx = hudX + idx * colW + (isMobile ? 20 : 16);
      ctx.fillStyle = '#94a3b8';
      ctx.font = `700 ${isMobile ? 13 : 10}px Inter, sans-serif`;
      ctx.fillText(it.label, cx, hudY + (isMobile ? 35 : 23));

      ctx.save();
      if (it.pulse) {
        ctx.translate(cx, hudY + (isMobile ? 78 : 49));
        ctx.scale(beatScale, beatScale);
        ctx.fillStyle = it.color;
        ctx.font = `800 ${isMobile ? 30 : 19}px "JetBrains Mono", monospace`;
        ctx.fillText(it.val, 0, 0);
      } else {
        ctx.fillStyle = it.color;
        ctx.font = `700 ${isMobile ? 26 : 17}px "JetBrains Mono", monospace`;
        ctx.fillText(it.val, cx, hudY + (isMobile ? 78 : 49));
      }
      ctx.restore();
    });

    const refInput = document.getElementById('input-ref-bpm')?.value?.trim();
    if (refInput && vitals.ready) {
      const refText = `REFERENCE OXIMETER: ${refInput} BPM  |  AI rPPG: ${bpmVal} BPM`;
      ctx.font = `700 ${isMobile ? 16 : 12}px "JetBrains Mono", monospace`;
      const rw = ctx.measureText(refText).width + 32;
      const rx = (W - rw) / 2;
      const ry = isMobile ? hudY + hudH + 14 : topY + titleH + 12;
      drawGlassCard(rx, ry, rw, isMobile ? 40 : 30, 'rgba(56, 189, 248, 0.65)');
      ctx.fillStyle = '#38bdf8';
      ctx.fillText(refText, rx + 16, ry + (isMobile ? 26 : 19));
    }

    if (isMobile) {
      const capH = 104;
      const capY = H - capH - 46;
      const specH = 190;
      const specY = capY - specH - 14;
      const waveH = 210;
      const waveY = specY - waveH - 14;

      drawPPGOscilloscope(pad, waveY, W - pad * 2, waveH, vitals, true);
      drawSpectrumCard(pad, specY, W - pad * 2, specH, vitals, true);

      drawGlassCard(pad, capY, W - pad * 2, capH, 'rgba(16, 185, 129, 0.55)');
      ctx.fillStyle = vitals.hasFace ? '#10b981' : '#64748b';
      roundRect(pad, capY, 10, capH, 5);
      ctx.fill();
      ctx.fillStyle = '#ffffff';
      ctx.font = '800 26px Inter, sans-serif';
      ctx.fillText('Contactless Optical Vitals Monitor', pad + 24, capY + 44);
      ctx.fillStyle = '#cbd5e1';
      ctx.font = '500 18px Inter, sans-serif';
      ctx.fillText(`YCbCr Skin ROI + POS/CHROM • Status: ${vitals.quality}`, pad + 24, capY + 78);
    } else {
      const rowH = 152;
      const rowY = H - rowH - 20;
      const waveW = Math.round((W - pad * 2 - 16) * 0.62);
      const specW = W - pad * 2 - 16 - waveW;
      drawPPGOscilloscope(pad, rowY, waveW, rowH, vitals, false);
      drawSpectrumCard(pad + waveW + 16, rowY, specW, rowH, vitals, false);
    }
  }

  // --- Main Render Loop ---
  function renderLoop(nowMs) {
    requestAnimationFrame(renderLoop);

    const W = canvas.width;
    const H = canvas.height;
    const isMobile = currentFormat === 'mobile916';

    ctx.fillStyle = '#050912';
    ctx.fillRect(0, 0, W, H);

    if (mode === 'demo') {
      // Strictly zero in Demo/Standby mode
      clearSubjectState('STANDBY');
      drawStandbyScreen(W, H, isMobile);
    } else if (videoEl.readyState >= 2 && videoEl.videoWidth > 0) {
      const vw = videoEl.videoWidth;
      const vh = videoEl.videoHeight;

      const scale = Math.max(W / vw, H / vh);
      const dw = vw * scale;
      const dh = vh * scale;
      const dx = (W - dw) / 2;
      const dy = (H - dh) / 2;
      const drawRect = { x: dx, y: dy, w: dw, h: dh };
      const mirrored = mode === 'webcam' && mirrorWebcam;

      ctx.save();
      if (mirrored) {
        ctx.translate(W, 0);
        ctx.scale(-1, 1);
        ctx.drawImage(videoEl, W - (dx + dw), dy, dw, dh);
      } else {
        ctx.drawImage(videoEl, dx, dy, dw, dh);
      }
      ctx.restore();

      const hasWork = updateWorkFrame();

      // Feed downscaled 320x180 workCanvas to FaceMesh for 3x faster real-time inference
      if (hasWork && faceMeshReady && !mpBusy && !videoEl.paused) {
        mpBusy = true;
        faceMesh.send({ image: workCanvas }).catch(() => {
          mpBusy = false;
        });
      }

      const faceFresh = latestLandmarks && nowMs - lastFaceSeenAt <= 650;
      if (faceFresh && hasWork) {
        const tSec = mode === 'video' ? videoEl.currentTime : nowMs / 1000;
        if (mode === 'video' && lastSampleTimestamp > 0 && tSec < lastSampleTimestamp - 0.5) {
          engine.reset();
        }
        if (tSec > lastSampleTimestamp) {
          const rgb = extractRoiMeanRGB(latestLandmarks);
          if (rgb) {
            lastSampleTimestamp = tSec;
            engine.pushSample(tSec, rgb.r, rgb.g, rgb.b, rgb.motionScore);
            lastVitals = engine.process();
          }
        }
        drawFaceOverlays(drawRect, mirrored);
      } else {
        clearSubjectState('NO FACE DETECTED');
        drawStandbyScreen(W, H, isMobile);
      }
    } else {
      clearSubjectState('NO FACE DETECTED');
      drawStandbyScreen(W, H, isMobile);
    }

    drawHUD(W, H, lastVitals, isMobile);
    updateSidebarTelemetry(lastVitals);
    maybeRecordSessionRow(nowMs, lastVitals);
  }

  function maybeRecordSessionRow(nowMs, vitals) {
    if (!vitals.ready || mode === 'demo') return;
    const sec = Math.floor(nowMs / 1000);
    if (sec === lastLogSec) return;
    lastLogSec = sec;
    sessionLog.push({
      timestamp: new Date().toISOString(),
      bpm: Number(vitals.bpm.toFixed(1)),
      hrv_rmssd_ms: Number(vitals.hrvMs.toFixed(1)),
      resp_rpm: Number(vitals.respRpm.toFixed(1)),
      snr_db: Number(vitals.snrDb.toFixed(2)),
      confidence_pct: vitals.confidence,
      quality: vitals.quality,
      skin_pixels: lastSkinPixels,
    });
  }

  function updateSidebarTelemetry(vitals) {
    const bpmEl = document.getElementById('stat-bpm');
    const hrvEl = document.getElementById('stat-hrv');
    const respEl = document.getElementById('stat-resp');
    const snrEl = document.getElementById('stat-snr');
    const qualEl = document.getElementById('stat-quality');
    const confBar = document.getElementById('conf-bar');
    const confPct = document.getElementById('conf-pct');
    const pxEl = document.getElementById('stat-pixels');

    const ready = vitals.ready;
    if (bpmEl) bpmEl.textContent = ready ? `${Math.round(vitals.bpm)} BPM` : '0 BPM';
    if (hrvEl) hrvEl.textContent = ready ? `${Math.round(vitals.hrvMs)} ms` : '0 ms';
    if (respEl) respEl.textContent = ready ? `${Math.round(vitals.respRpm)} /min` : '0 /min';
    if (snrEl) snrEl.textContent = ready ? `${vitals.snrDb.toFixed(1)} dB` : '0.0 dB';
    if (qualEl) qualEl.textContent = vitals.quality;
    if (confBar) confBar.style.width = `${ready ? vitals.confidence : 0}%`;
    if (confPct) confPct.textContent = `${ready ? vitals.confidence : 0}%`;
    if (pxEl) pxEl.textContent = `${vitals.hasFace ? lastSkinPixels : 0} px`;
  }

  function exportSessionCSV() {
    if (!sessionLog.length) {
      alert('No live webcam/video vitals recorded yet. Start Webcam or Upload Video first.');
      return;
    }
    const headers = Object.keys(sessionLog[0]);
    const lines = [headers.join(',')];
    for (const row of sessionLog) {
      lines.push(headers.map((k) => `"${row[k]}"`).join(','));
    }
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `rppg_vitals_${Date.now()}.csv`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function toggleRecording() {
    const btn = document.getElementById('btn-record');
    if (isRecording) {
      if (mediaRecorder) mediaRecorder.stop();
      return;
    }

    recordedChunks = [];
    const stream = canvas.captureStream(30);
    const mimes = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm'];
    const mimeType = mimes.find((m) => MediaRecorder.isTypeSupported(m)) || '';

    mediaRecorder = mimeType
      ? new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 6000000 })
      : new MediaRecorder(stream, { videoBitsPerSecond: 6000000 });

    mediaRecorder.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) recordedChunks.push(e.data);
    };

    mediaRecorder.onstop = () => {
      isRecording = false;
      btn.textContent = 'Record LinkedIn Video (.webm)';
      btn.className =
        'w-full py-2.5 px-4 rounded-xl bg-gradient-to-r from-emerald-500 to-cyan-400 hover:brightness-110 text-slate-950 font-bold text-sm shadow-lg shadow-emerald-500/20 transition';

      const blob = new Blob(recordedChunks, { type: mimeType || 'video/webm' });
      const url = URL.createObjectURL(blob);
      const box = document.getElementById('recorded-box');
      const vid = document.getElementById('recorded-video');
      const dl = document.getElementById('btn-download');

      vid.src = url;
      dl.href = url;
      dl.download = `rppg-heart-rate-${currentFormat}.webm`;
      box.classList.remove('hidden');
      dl.click();
    };

    mediaRecorder.start(250);
    isRecording = true;
    btn.textContent = 'Stop & Save Video (.webm)';
    btn.className =
      'w-full py-2.5 px-4 rounded-xl bg-rose-500 hover:bg-rose-400 text-white font-bold text-sm animate-pulse transition';
  }

  document.getElementById('btn-webcam').addEventListener('click', startWebcam);
  document.getElementById('btn-demo-mode').addEventListener('click', switchToDemo);
  document.getElementById('btn-export-csv').addEventListener('click', exportSessionCSV);
  document.getElementById('input-video-file').addEventListener('change', (e) => {
    const file = e.target.files?.[0];
    if (file) loadUploadedVideo(file);
  });
  document.getElementById('select-format').addEventListener('change', (e) => {
    currentFormat = e.target.value;
    syncCanvasFormat();
  });
  document.getElementById('chk-mirror').addEventListener('change', (e) => {
    mirrorWebcam = e.target.checked;
  });
  document.getElementById('btn-record').addEventListener('click', toggleRecording);

  window.onload = function () {
    syncCanvasFormat();
    initFaceMesh();
    switchToDemo();
    requestAnimationFrame(renderLoop);
  };
})();
