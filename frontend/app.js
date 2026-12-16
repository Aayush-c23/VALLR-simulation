import { apiGet, apiPost, formatMs, formatRelativeTime } from '/api.js';
import { WaveformPlayer } from '/waveform.js';

const $ = (id) => document.getElementById(id);
const STEP_STAGES = ['crop', 'vallr_stage1', 'vallr_stage2', 'llm', 'tts'];

const state = {
  health: null,
  samples: [],
  history: [],
  hwMode: 'LAPTOP_CPU',
  voiceSource: 'clone_input',
  refFile: null,
  jobId: null,
  job: null,
  pollTimer: null,
  pollJobId: null,
  lastMedia: {},
  recording: false,
  mediaRecorder: null,
  stream: null,
  recChunks: [],
  recTimer: null,
  recAutoStop: null,
  recStart: 0,
  historyOpen: false,
};

let els = {};
let originalPlayer = null;
let recreatedPlayer = null;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

function cacheEls() {
  els = {
    modeLaptop: $('mode-laptop'),
    modeGpu: $('mode-gpu'),
    cudaNote: $('cuda-note'),
    pipelineStatusPill: $('pipeline-status-pill'),
    historyToggle: $('history-toggle'),
    fixtureBanner: $('fixture-banner'),
    inputSourceTag: $('input-source-tag'),
    inputVideo: $('input-video'),
    inputPlaceholder: $('input-placeholder'),
    recPill: $('rec-pill'),
    recTimer: $('rec-timer'),
    stripBadge: $('strip-badge'),
    stripBadgeText: $('strip-badge-text'),
    recordBtn: $('record-btn'),
    recordBtnLabel: $('record-btn-label'),
    recordAudioToggle: $('record-audio-toggle'),
    uploadVideoBtn: $('upload-video-btn'),
    uploadRefBtn: $('upload-ref-btn'),
    videoFileInput: $('video-file-input'),
    refFileInput: $('ref-file-input'),
    refFileName: $('ref-file-name'),
    inputHint: $('input-hint'),
    samplesList: $('samples-list'),
    hwTag: $('hw-tag'),
    roiVideo: $('roi-video'),
    roiThumb: $('roi-thumb'),
    roiPlaceholder: $('roi-placeholder'),
    totalLatency: $('total-latency'),
    activeDevice: $('active-device'),
    memReadout: $('mem-readout'),
    stepper: $('stepper'),
    blocksMeta: $('blocks-meta'),
    block1Badge: $('block1-badge'),
    block1Body: $('block1-body'),
    confFill: $('conf-fill'),
    confValue: $('conf-value'),
    b1Frames: $('b1-frames'),
    b1Steps: $('b1-steps'),
    block2Badge: $('block2-badge'),
    block2Body: $('block2-body'),
    block2Note: $('block2-note'),
    block3Badge: $('block3-badge'),
    block3Body: $('block3-body'),
    block3Changes: $('block3-changes'),
    block3Note: $('block3-note'),
    asrTag: $('asr-tag'),
    saidText: $('said-text'),
    guessedText: $('guessed-text'),
    werValue: $('wer-value'),
    cerValue: $('cer-value'),
    matchStatus: $('match-status'),
    ttsTag: $('tts-tag'),
    synthText: $('synth-text'),
    downloadWav: $('download-wav'),
    ttsNote: $('tts-note'),
    footerJobId: $('footer-job-id'),
    footerSilent: $('footer-silent'),
    footerStrip: $('footer-strip'),
    footerCache: $('footer-cache'),
    historyDrawer: $('history-drawer'),
    historyClose: $('history-close'),
    historyList: $('history-list'),
    drawerBackdrop: $('drawer-backdrop'),
  };
}

function setHint(text, kind = '') {
  if (!els.inputHint) return;
  els.inputHint.className = 'hint' + (kind ? ` ${kind}` : '');
  els.inputHint.textContent = text;
}

/* ------------------------------------------------------------------ */
/* Health, modes, samples                                              */
/* ------------------------------------------------------------------ */

async function loadHealth() {
  try {
    const health = await apiGet('/api/health');
    state.health = health;
    let saved = null;
    try {
      saved = localStorage.getItem('vallr_hw_mode');
    } catch (_) {
      saved = null;
    }
    if (saved === 'GPU_FULL' || saved === 'LAPTOP_CPU') {
      state.hwMode = saved;
    } else {
      state.hwMode = health?.hardware?.profile === 'GPU_FULL' ? 'GPU_FULL' : 'LAPTOP_CPU';
    }
  } catch (err) {
    setHint(`Health check failed: ${err.message}`, 'error');
  }
  updateModeUI();
}

function updateModeUI() {
  for (const btn of [els.modeLaptop, els.modeGpu]) {
    if (!btn) continue;
    const active = btn.dataset.mode === state.hwMode;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-pressed', String(active));
  }
  const cuda = state.health?.hardware?.cuda;
  if (els.cudaNote) {
    if (cuda) {
      els.cudaNote.textContent = cuda.cuda ? `CUDA: ${cuda.name || 'available'}` : 'CUDA: unavailable (CPU)';
    } else {
      els.cudaNote.textContent = 'CUDA: checking…';
    }
  }
  if (els.hwTag) {
    els.hwTag.textContent = state.hwMode === 'LAPTOP_CPU' ? 'LAPTOP_CPU · THREAD-CAPPED' : 'GPU_FULL';
    els.hwTag.title = state.health
      ? `CPU threads: ${state.health.hardware.cpu_threads} · FFmpeg threads: ${state.health.hardware.ffmpeg_threads} · isolated worker subprocesses`
      : '';
  }
}

function setMode(mode) {
  state.hwMode = mode;
  try {
    localStorage.setItem('vallr_hw_mode', mode);
  } catch (_) {
    // ignore storage errors
  }
  updateModeUI();
  const cuda = state.health?.hardware?.cuda;
  if (mode === 'GPU_FULL' && cuda && !cuda.cuda) {
    setHint('GPU_FULL selected, but CUDA is not available on this machine — workers will fall back to CPU.', '');
  } else {
    setHint(`Hardware profile set to ${mode}. Applies to the next processed clip.`, '');
  }
}

async function loadSamples() {
  try {
    const data = await apiGet('/api/samples');
    state.samples = data.samples || [];
  } catch (err) {
    state.samples = [];
    setHint(`Could not load sample clips: ${err.message}`, 'error');
  }
  renderSamples();
}

function renderSamples() {
  if (!els.samplesList) return;
  els.samplesList.replaceChildren();
  if (!state.samples.length) {
    els.samplesList.appendChild(el('span', 'muted', 'No sample clips in ./samples yet'));
    return;
  }
  state.samples.forEach((sample, i) => {
    const btn = el('button', 'sample-btn');
    btn.type = 'button';
    btn.appendChild(el('span', 'sample-idx', String(i + 1).padStart(2, '0')));
    btn.appendChild(el('span', 'sample-name', sample.name));
    if (sample.duration != null) {
      btn.appendChild(el('span', 'sample-dur', `${Number(sample.duration).toFixed(1)}s`));
    }
    btn.title = `Run sample clip: ${sample.filename}`;
    btn.addEventListener('click', () => submitSample(sample));
    els.samplesList.appendChild(btn);
  });
}

/* ------------------------------------------------------------------ */
/* Input preview + webcam recording                                    */
/* ------------------------------------------------------------------ */

function showInputVideoUrl(url) {
  if (!els.inputVideo) return;
  try {
    els.inputVideo.pause();
  } catch (_) {
    // ignore
  }
  els.inputVideo.srcObject = null;
  els.inputVideo.src = url;
  els.inputVideo.muted = true;
  els.inputVideo.controls = true;
  els.inputVideo.loop = true;
  try {
    els.inputVideo.currentTime = 0;
  } catch (_) {
    // ignore
  }
  els.inputVideo.play().catch(() => {});
  els.inputPlaceholder.classList.add('hidden');
}

function stopWebcamTracks() {
  if (state.stream) {
    try {
      state.stream.getTracks().forEach((t) => t.stop());
    } catch (_) {
      // ignore
    }
    state.stream = null;
  }
}

function pickMimeType() {
  if (!window.MediaRecorder || typeof MediaRecorder.isTypeSupported !== 'function') return '';
  const candidates = [
    'video/webm;codecs=vp9,opus',
    'video/webm;codecs=vp8,opus',
    'video/webm',
    'video/mp4',
  ];
  for (const c of candidates) {
    if (MediaRecorder.isTypeSupported(c)) return c;
  }
  return '';
}

function setRecordingUI(active) {
  els.recordBtn.classList.toggle('recording', active);
  els.recordBtnLabel.textContent = active ? 'Stop Recording' : 'Start Recording';
  els.recPill.classList.toggle('hidden', !active);
  if (!active) els.recTimer.textContent = '00:00.0';
}

function updateRecTimer() {
  const elapsed = Math.max(0, (performance.now() - state.recStart) / 1000);
  const mm = String(Math.floor(elapsed / 60)).padStart(2, '0');
  const ss = String(Math.floor(elapsed % 60)).padStart(2, '0');
  const tenths = Math.floor((elapsed % 1) * 10);
  els.recTimer.textContent = `${mm}:${ss}.${tenths}`;
}

async function startRecording() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setHint('Webcam API unavailable in this browser. Use Upload Video or a Sample Clip.', 'error');
    return;
  }
  if (typeof window.MediaRecorder === 'undefined') {
    setHint('MediaRecorder is not supported in this browser. Use Upload Video or a Sample Clip.', 'error');
    return;
  }
  const wantAudio = els.recordAudioToggle.checked;
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
      audio: wantAudio,
    });
  } catch (err) {
    if (wantAudio) {
      try {
        stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
        setHint('Microphone unavailable — recording video only.', '');
      } catch (err2) {
        setHint(`Camera unavailable: ${err2.message || err2.name}. Use Upload Video or a Sample Clip.`, 'error');
        return;
      }
    } else {
      setHint(`Camera unavailable: ${err.message || err.name}. Use Upload Video or a Sample Clip.`, 'error');
      return;
    }
  }

  state.stream = stream;
  els.inputVideo.removeAttribute('src');
  els.inputVideo.srcObject = stream;
  els.inputVideo.muted = true;
  els.inputVideo.controls = false;
  els.inputVideo.play().catch(() => {});
  els.inputPlaceholder.classList.add('hidden');
  els.inputSourceTag.textContent = 'WEBCAM · LIVE';

  const mime = pickMimeType();
  let recorder;
  try {
    recorder = mime ? new MediaRecorder(stream, { mimeType: mime }) : new MediaRecorder(stream);
  } catch (err) {
    setHint(`MediaRecorder unavailable: ${err.message}`, 'error');
    stopWebcamTracks();
    return;
  }

  state.mediaRecorder = recorder;
  state.recChunks = [];
  recorder.ondataavailable = (e) => {
    if (e.data && e.data.size > 0) state.recChunks.push(e.data);
  };
  recorder.onstop = handleRecorderStop;
  recorder.start(100);

  state.recording = true;
  state.recStart = performance.now();
  setRecordingUI(true);
  state.recTimer = setInterval(updateRecTimer, 100);
  state.recAutoStop = setTimeout(() => {
    if (state.recording) {
      setHint('Reached 30s recording cap — stopping automatically.', '');
      stopRecording();
    }
  }, 30000);
  setHint('Recording… face the camera and speak clearly, then press Stop Recording. 5–15 seconds gives a good voice-clone reference.', '');
}

function stopRecording() {
  if (!state.mediaRecorder || state.mediaRecorder.state === 'inactive') {
    state.recording = false;
    setRecordingUI(false);
    return;
  }
  if (state.recTimer) clearInterval(state.recTimer);
  if (state.recAutoStop) clearTimeout(state.recAutoStop);
  state.recTimer = null;
  state.recAutoStop = null;
  try {
    state.mediaRecorder.stop();
  } catch (_) {
    // ignore
  }
  state.recording = false;
  setRecordingUI(false);
}

function handleRecorderStop() {
  const chunks = state.recChunks || [];
  state.recChunks = [];
  const mime = (state.mediaRecorder && state.mediaRecorder.mimeType) || 'video/webm';
  stopWebcamTracks();
  state.mediaRecorder = null;

  if (state.recTimer) clearInterval(state.recTimer);
  if (state.recAutoStop) clearTimeout(state.recAutoStop);
  state.recTimer = null;
  state.recAutoStop = null;

  if (!chunks.length) {
    setHint('Recording was empty — please try again.', 'error');
    return;
  }
  const blob = new Blob(chunks, { type: mime });
  const ext = mime.includes('mp4') ? 'mp4' : 'webm';
  const file = new File([blob], `webcam_${Date.now()}.${ext}`, { type: mime });
  const url = URL.createObjectURL(blob);
  showInputVideoUrl(url);
  els.inputSourceTag.textContent = 'WEBCAM · RECORDED';
  submitVideoFile(file);
}

async function toggleRecording() {
  if (state.recording) {
    stopRecording();
  } else {
    await startRecording();
  }
}

/* ------------------------------------------------------------------ */
/* Submission + polling                                                */
/* ------------------------------------------------------------------ */

function submitVideoFile(file) {
  const fd = new FormData();
  fd.append('video', file, file.name || 'clip.webm');
  if (state.refFile) fd.append('ref_voice', state.refFile, state.refFile.name);
  fd.append('voice_source', state.voiceSource);
  fd.append('hw_mode', state.hwMode);
  submitForm('/api/process', fd);
}

function submitSample(sample) {
  if (state.recording) {
    setHint('Stop the recording before loading another clip.', 'error');
    return;
  }
  stopWebcamTracks();
  showInputVideoUrl(sample.url);
  els.inputSourceTag.textContent = `SAMPLE · ${String(sample.name || '').toUpperCase()}`;
  const fd = new FormData();
  fd.append('sample_id', sample.id);
  if (state.refFile) fd.append('ref_voice', state.refFile, state.refFile.name);
  fd.append('voice_source', state.voiceSource);
  fd.append('hw_mode', state.hwMode);
  submitForm('/api/process', fd);
}

async function submitForm(url, formData) {
  setHint('Submitting clip to pipeline…', '');
  setPipelineStatus('queued', 0);
  try {
    const data = await apiPost(url, formData);
    if (!data || !data.job_id) throw new Error('Server did not return a job id');
    stopPolling();
    state.jobId = data.job_id;
    els.footerJobId.textContent = data.job_id;
    resetJobView();
    els.footerJobId.textContent = data.job_id;
    setHint('Job queued — streaming stage telemetry…', '');
    startPolling(data.job_id);
  } catch (err) {
    setHint(`Could not start job: ${err.message}`, 'error');
    setPipelineStatus('idle');
  }
}

function startPolling(jobId) {
  stopPolling();
  state.pollJobId = jobId;
  const tick = async () => {
    if (state.pollJobId !== jobId) return;
    try {
      const job = await apiGet(`/api/jobs/${encodeURIComponent(jobId)}`);
      if (state.pollJobId !== jobId) return;
      renderJob(job);
      if (['completed', 'partial', 'error'].includes(job.status)) {
        stopPolling();
        if (job.status === 'completed') {
          setHint('Pipeline complete — review the 3-block decode, WER evaluation and voice recreation below.', 'ok');
        } else if (job.status === 'partial') {
          setHint('Pipeline finished with missing assets or skipped stages — check the amber stage indicators and notes.', '');
        } else {
          setHint('Pipeline finished with an error — check the affected stage card for details.', 'error');
        }
        return;
      }
    } catch (err) {
      // transient polling failures are retried; keep going
    }
    state.pollTimer = setTimeout(tick, 450);
  };
  tick();
}

function stopPolling() {
  if (state.pollTimer) {
    clearTimeout(state.pollTimer);
    state.pollTimer = null;
  }
  state.pollJobId = null;
}

/* ------------------------------------------------------------------ */
/* Renderers                                                           */
/* ------------------------------------------------------------------ */

function setPipelineStatus(status, doneCount) {
  const pill = els.pipelineStatusPill;
  if (!pill) return;
  const classes = {
    idle: 'pill-idle',
    queued: 'pill-queued',
    running: 'pill-running',
    completed: 'pill-completed',
    partial: 'pill-partial',
    error: 'pill-error',
  };
  pill.className = 'pill ' + (classes[status] || 'pill-idle');
  let label = 'Pipeline: IDLE';
  if (status === 'queued') label = 'Pipeline: QUEUED';
  else if (status === 'running') label = `Pipeline: RUNNING${doneCount !== undefined && doneCount !== null ? ` · ${doneCount}/5` : ''}`;
  else if (status === 'completed') label = 'Pipeline: COMPLETED';
  else if (status === 'partial') label = 'Pipeline: PARTIAL';
  else if (status === 'error') label = 'Pipeline: ERROR';
  pill.textContent = label;
}

function renderStepper(job) {
  const steps = els.stepper ? els.stepper.querySelectorAll('.step') : [];
  steps.forEach((li) => {
    const stage = li.dataset.stage;
    const idx = STEP_STAGES.indexOf(stage) + 1;
    const st = (job && job.stages && job.stages[stage]) || { status: 'pending' };
    const status = st.status || 'pending';
    li.className = 'step ' + status;
    const glyph = li.querySelector('.step-glyph');
    const timeEl = li.querySelector('.step-time');
    if (status === 'done') glyph.textContent = '✓';
    else if (status === 'running') glyph.textContent = '';
    else if (status === 'error' || status === 'tts_error' || status === 'asr_error' || status === 'weights_missing') glyph.textContent = '!';
    else if (status === 'tts_unavailable' || status === 'asr_unavailable') glyph.textContent = '×';
    else if (status === 'skipped') glyph.textContent = '–';
    else glyph.textContent = String(idx);

    if (status === 'running') timeEl.textContent = '…';
    else if (status !== 'pending' && st.latency_ms !== null && st.latency_ms !== undefined) timeEl.textContent = formatMs(st.latency_ms);
    else timeEl.textContent = '—';

    li.title = st.detail || st.manual_hint || st.expected_path || '';
  });
}

function renderTelemetry(job) {
  if (!job) {
    els.totalLatency.textContent = '—';
    els.activeDevice.textContent = '—';
    els.memReadout.textContent = '—';
    return;
  }
  if (job.status === 'running' && job.timings && job.timings.started_epoch) {
    const elapsed = (Date.now() / 1000 - job.timings.started_epoch) * 1000;
    els.totalLatency.textContent = Number.isFinite(elapsed) && elapsed > 0 ? `${formatMs(elapsed)}…` : '—';
  } else if (job.timings && job.timings.total_ms != null) {
    els.totalLatency.textContent = formatMs(job.timings.total_ms);
  } else {
    els.totalLatency.textContent = '—';
  }

  const deviceParts = [];
  if (job.hw_mode) deviceParts.push(job.hw_mode);
  if (job.vallr_detail && job.vallr_detail.device_type) {
    deviceParts.push(String(job.vallr_detail.device_type).toUpperCase());
  } else if (job.asr && job.asr.device) {
    deviceParts.push(String(job.asr.device).toUpperCase());
  } else if (job.tts && job.tts.device) {
    deviceParts.push(String(job.tts.device).toUpperCase());
  }
  els.activeDevice.textContent = deviceParts.length ? deviceParts.join(' · ') : '—';
  els.activeDevice.title = job.vallr_detail && job.vallr_detail.device ? `VALLR device: ${job.vallr_detail.device}` : '';

  const mem = job.memory || {};
  if (mem.ram_used_gb != null) {
    els.memReadout.textContent = `${Number(mem.ram_used_gb).toFixed(1)} GB · ${Math.round(mem.ram_percent || 0)}%`;
  } else {
    els.memReadout.textContent = '—';
  }
}

function renderRoi(job) {
  const urls = (job && job.media_urls) || {};
  const roiUrl = urls.mouth_roi || null;
  const thumbUrl = urls.thumbnail || null;

  if (roiUrl) {
    els.roiPlaceholder.classList.add('hidden');
    els.roiThumb.classList.add('hidden');
    els.roiVideo.classList.remove('hidden');
    if (state.lastMedia.roi !== roiUrl) {
      state.lastMedia.roi = roiUrl;
      els.roiVideo.src = roiUrl;
      els.roiVideo.load();
      els.roiVideo.play().catch(() => {});
    }
  } else if (thumbUrl) {
    if (state.lastMedia.roi) {
      state.lastMedia.roi = null;
      els.roiVideo.removeAttribute('src');
      els.roiVideo.load();
    }
    els.roiVideo.classList.add('hidden');
    els.roiPlaceholder.classList.add('hidden');
    els.roiThumb.classList.remove('hidden');
    if (state.lastMedia.roiThumb !== thumbUrl) {
      state.lastMedia.roiThumb = thumbUrl;
      els.roiThumb.src = thumbUrl;
    }
  } else {
    if (state.lastMedia.roi) {
      state.lastMedia.roi = null;
      els.roiVideo.removeAttribute('src');
      els.roiVideo.load();
    }
    els.roiVideo.classList.add('hidden');
    els.roiThumb.classList.add('hidden');
    els.roiPlaceholder.classList.remove('hidden');
  }
}

function renderInputPreview(job) {
  if (!job || state.recording || state.stream) return;
  if (job.source && job.source.name) {
    els.inputSourceTag.textContent = `${String(job.source.kind || 'source').toUpperCase()} · ${job.source.name}`;
  }
  const urls = job.media_urls || {};
  const url = urls.input || null;
  if (url) {
    const key = `${job.id}|${url}`;
    if (state.lastMedia.input !== key) {
      state.lastMedia.input = key;
      showInputVideoUrl(url);
    }
  }
}

function setBlockBadge(node, text, tone) {
  node.textContent = text;
  node.className = 'block-badge' + (tone ? ` badge-${tone}` : '');
}

function resetBlock1Stats() {
  els.confFill.style.width = '0%';
  els.confValue.textContent = '—';
  els.b1Frames.textContent = '—';
  els.b1Steps.textContent = '—';
}

function makeMissingBox(title, codeText, hint) {
  const box = el('div', 'missing-box');
  box.appendChild(el('strong', null, title));
  if (codeText) box.appendChild(el('code', null, codeText));
  if (hint) box.appendChild(el('span', null, hint));
  return box;
}

function renderBlock1(job) {
  const body = els.block1Body;
  body.replaceChildren();
  const b1 = (job && job.blocks && job.blocks.block1) || {};
  const stage = (job && job.stages && job.stages.vallr_stage1) || { status: 'pending' };

  if (stage.status === 'weights_missing') {
    setBlockBadge(els.block1Badge, 'WEIGHTS MISSING', 'warn');
    const expected = stage.expected_path || 'weights/vallr/vallr_pretrained.pth';
    body.appendChild(
      makeMissingBox(
        'VALLR pretrained weights missing',
        expected,
        stage.manual_hint || 'Place the pretrained VALLR checkpoint in weights/vallr/ and re-run — no code changes needed.'
      )
    );
    resetBlock1Stats();
    return;
  }
  if (stage.status === 'running') {
    setBlockBadge(els.block1Badge, 'PROCESSING', '');
    body.appendChild(el('p', 'pending-copy', 'VALLR Video Transformer decoding phoneme CTC…'));
    resetBlock1Stats();
    return;
  }
  if (b1.status === 'done') {
    setBlockBadge(els.block1Badge, `VALLR ${b1.model_version || 'V1'}`, 'done');
    if (Array.isArray(b1.phonemes) && b1.phonemes.length) {
      const seq = el('div', 'phoneme-seq');
      b1.phonemes.forEach((p) => seq.appendChild(el('span', 'phoneme-chip', String(p))));
      body.appendChild(seq);
      body.appendChild(el('p', 'phoneme-raw', b1.phoneme_string || b1.phonemes.join(' ')));
    } else {
      body.appendChild(el('p', 'pending-copy', 'CTC decoder emitted no phonemes for this clip.'));
    }
    const conf = typeof b1.confidence === 'number' ? Math.max(0, Math.min(100, b1.confidence * 100)) : null;
    els.confFill.style.width = conf != null ? `${conf}%` : '0%';
    els.confValue.textContent = conf != null ? `${conf.toFixed(1)}%` : '—';
    els.b1Frames.textContent = b1.frame_count != null ? String(b1.frame_count) : '—';
    els.b1Steps.textContent = b1.ctc_steps != null ? String(b1.ctc_steps) : '—';
    return;
  }
  if (stage.status === 'error' || b1.status === 'error') {
    setBlockBadge(els.block1Badge, 'ERROR', 'err');
    body.appendChild(makeMissingBox('VALLR Stage 1 failed', null, stage.detail || 'Worker error — see server logs.'));
    resetBlock1Stats();
    return;
  }
  if (stage.status === 'skipped') {
    setBlockBadge(els.block1Badge, 'SKIPPED', 'warn');
    body.appendChild(el('p', 'empty-copy', stage.detail || 'VALLR Stage 1 skipped.'));
    resetBlock1Stats();
    return;
  }
  setBlockBadge(els.block1Badge, '—', '');
  body.appendChild(el('p', 'empty-copy', 'Run a clip to decode ARPAbet phonemes from the lip crop.'));
  resetBlock1Stats();
}

function renderBlock2(job) {
  const body = els.block2Body;
  body.replaceChildren();
  const b2 = (job && job.blocks && job.blocks.block2) || {};
  const stage = (job && job.stages && job.stages.vallr_stage2) || { status: 'pending' };

  if (stage.status === 'weights_missing') {
    setBlockBadge(els.block2Badge, 'STAGE 2 WAITING', 'warn');
    body.appendChild(
      makeMissingBox(
        'Stage 2 waiting on Stage 1',
        'weights/vallr/vallr_pretrained.pth',
        'VALLR pretrained weights are missing, so no phoneme stream is available for Stage 2.'
      )
    );
    els.block2Note.textContent = '—';
    return;
  }
  if (stage.status === 'running') {
    setBlockBadge(els.block2Badge, 'PROCESSING', '');
    body.appendChild(el('p', 'pending-copy', 'Reconstructing words from the phoneme stream…'));
    els.block2Note.textContent = '—';
    return;
  }
  if (b2.status === 'done') {
    const isFallback = b2.mode === 'dictionary_fallback';
    setBlockBadge(els.block2Badge, isFallback ? 'DICTIONARY FALLBACK' : 'STAGE 2 LLM', isFallback ? 'warn' : 'done');
    if (b2.sentence) {
      body.appendChild(el('p', 'sentence-quote', b2.sentence));
    } else {
      body.appendChild(el('p', 'pending-copy', 'Stage 2 produced an empty sentence.'));
    }
    els.block2Note.textContent = b2.note || b2.mode || '—';
    return;
  }
  if (stage.status === 'error' || b2.status === 'error') {
    setBlockBadge(els.block2Badge, 'ERROR', 'err');
    body.appendChild(makeMissingBox('Stage 2 failed', null, stage.detail || 'Worker error — see server logs.'));
    els.block2Note.textContent = '—';
    return;
  }
  if (stage.status === 'skipped') {
    setBlockBadge(els.block2Badge, 'SKIPPED', 'warn');
    body.appendChild(el('p', 'empty-copy', stage.detail || 'Stage 2 skipped.'));
    els.block2Note.textContent = '—';
    return;
  }
  setBlockBadge(els.block2Badge, '—', '');
  body.appendChild(el('p', 'empty-copy', 'The raw phoneme-to-sentence reconstruction appears here before any post-processing.'));
  els.block2Note.textContent = '—';
}

function renderChangeChips(changes) {
  els.block3Changes.replaceChildren();
  if (!Array.isArray(changes)) return;
  changes.forEach((c) => {
    if (!c || typeof c !== 'object') return;
    const chip = el('span', 'chip');
    if (c.op === 'insert' || (c.from == null && c.to)) {
      chip.classList.add('chip-insert');
      chip.appendChild(el('span', null, `+ ${c.to ?? ''}`));
    } else if (c.op === 'delete' || (c.to == null && c.from)) {
      chip.classList.add('chip-delete');
      chip.appendChild(el('span', null, `− ${c.from ?? ''}`));
    } else {
      chip.appendChild(el('span', null, String(c.from ?? '')));
      chip.appendChild(el('span', 'chip-arrow', '→'));
      chip.appendChild(el('span', null, String(c.to ?? '')));
    }
    if (c.reason) {
      const reason = el('span', 'chip-reason', `· ${c.reason}`);
      chip.appendChild(reason);
    }
    chip.title = c.reason || '';
    els.block3Changes.appendChild(chip);
  });
}

function renderBlock3(job) {
  const body = els.block3Body;
  body.replaceChildren();
  const b3 = (job && job.blocks && job.blocks.block3) || {};
  const stage = (job && job.stages && job.stages.llm) || { status: 'pending' };

  if (stage.status === 'running') {
    setBlockBadge(els.block3Badge, 'REFINING', '');
    body.appendChild(el('p', 'pending-copy', 'LLM post-processor correcting viseme/homophone confusions…'));
    renderChangeChips([]);
    els.block3Note.textContent = '—';
    return;
  }
  if (b3.status === 'done' && b3.sentence) {
    setBlockBadge(els.block3Badge, 'CONTEXT & SYNTAX REFINED', 'done');
    body.appendChild(el('p', 'sentence-quote', b3.sentence));
    renderChangeChips(b3.changes || []);
    const parts = [];
    if (b3.backend) parts.push(`Backend: ${b3.backend}`);
    if (b3.note) parts.push(b3.note);
    const detail = (job && job.llm_detail) || {};
    if (detail.is_fallback && detail.manual_hint) parts.push(detail.manual_hint);
    els.block3Note.textContent = parts.length ? parts.join(' — ') : '—';
    els.block3Note.title = detail.manual_hint || '';
    return;
  }
  if (stage.status === 'skipped') {
    setBlockBadge(els.block3Badge, 'SKIPPED', 'warn');
    body.appendChild(el('p', 'empty-copy', stage.detail || 'LLM post-processing skipped.'));
    renderChangeChips([]);
    els.block3Note.textContent = '—';
    return;
  }
  if (stage.status === 'error' || b3.status === 'error') {
    setBlockBadge(els.block3Badge, 'ERROR', 'err');
    body.appendChild(makeMissingBox('LLM post-processor failed', null, stage.detail || 'Worker error — see server logs.'));
    renderChangeChips([]);
    els.block3Note.textContent = '—';
    return;
  }
  setBlockBadge(els.block3Badge, '—', '');
  body.appendChild(el('p', 'empty-copy', 'Viseme/homophone fixes and grammar cleanup land here, with word-level change chips.'));
  renderChangeChips([]);
  els.block3Note.textContent = '—';
}

function setMatchBadge(text) {
  const node = els.matchStatus;
  let cls = 'status-badge status-idle';
  if (text === 'PERFECT MATCH') cls = 'status-badge status-perfect';
  else if (text === 'HIGH ACCURACY') cls = 'status-badge status-high';
  else if (text === 'PARTIAL MATCH') cls = 'status-badge status-partial';
  else if (text === 'SILENT INPUT' || text === 'NO PREDICTION') cls = 'status-badge status-silent';
  node.className = cls;
  node.textContent = text || 'AWAITING RUN';
}

function renderEvaluation(job) {
  const ev = (job && job.evaluation) || {};
  const asr = (job && job.asr) || {};
  if (!job) {
    els.saidText.className = 'eval-text placeholder-text';
    els.saidText.textContent = '—';
    els.guessedText.className = 'eval-text placeholder-text';
    els.guessedText.textContent = '—';
    els.werValue.textContent = '—';
    els.cerValue.textContent = '—';
    setMatchBadge('AWAITING RUN');
    els.asrTag.textContent = 'WHISPER —';
    return;
  }

  if (asr.has_audio === false) {
    els.asrTag.textContent = 'WHISPER · SILENT INPUT';
  } else if (asr.model) {
    els.asrTag.textContent = `WHISPER ${String(asr.model).toUpperCase()}`;
  } else {
    els.asrTag.textContent = 'WHISPER —';
  }

  if (!ev.match_status) {
    const pending = job.status === 'running' || job.status === 'queued';
    const msg = job.status === 'queued' ? 'Waiting in queue…' : pending ? 'Awaiting pipeline result…' : 'No evaluation data.';
    els.saidText.className = 'eval-text placeholder-text';
    els.saidText.textContent = msg;
    els.guessedText.className = 'eval-text placeholder-text';
    els.guessedText.textContent = msg;
    els.werValue.textContent = '—';
    els.cerValue.textContent = '—';
    setMatchBadge(pending ? 'RUNNING' : 'AWAITING RUN');
    return;
  }

  if (ev.has_audio === false || ev.match_status === 'SILENT INPUT') {
    els.saidText.className = 'eval-text placeholder-text';
    els.saidText.textContent = 'Silent video — no audio track to compare.';
    els.guessedText.className = 'eval-text placeholder-text';
    els.guessedText.textContent = 'Silent video — no audio track to compare.';
    els.werValue.textContent = '—';
    els.cerValue.textContent = '—';
    setMatchBadge('SILENT INPUT');
    return;
  }

  if (ev.match_status === 'NO PREDICTION') {
    els.saidText.className = 'eval-text placeholder-text';
    els.saidText.textContent = ev.ref_text || '—';
    els.guessedText.className = 'eval-text placeholder-text';
    els.guessedText.textContent = 'No decoded sentence available to compare.';
    els.werValue.textContent = '—';
    els.cerValue.textContent = '—';
    setMatchBadge('NO PREDICTION');
    return;
  }

  els.saidText.className = 'eval-text';
  els.guessedText.className = 'eval-text';
  els.saidText.replaceChildren();
  els.guessedText.replaceChildren();
  const diff = Array.isArray(ev.diff) ? ev.diff : [];
  let saidCount = 0;
  let guessedCount = 0;
  diff.forEach((item) => {
    if (!item) return;
    if (item.op === 'equal') {
      els.saidText.appendChild(el('span', 'tok tok-equal', item.ref || ''));
      els.guessedText.appendChild(el('span', 'tok tok-equal', item.hyp || ''));
      saidCount += 1;
      guessedCount += 1;
    } else if (item.op === 'replace') {
      els.saidText.appendChild(el('span', 'tok tok-replace', item.ref || ''));
      els.guessedText.appendChild(el('span', 'tok tok-replace', item.hyp || ''));
      saidCount += 1;
      guessedCount += 1;
    } else if (item.op === 'delete') {
      els.saidText.appendChild(el('span', 'tok tok-delete', item.ref || ''));
      saidCount += 1;
    } else if (item.op === 'insert') {
      els.guessedText.appendChild(el('span', 'tok tok-insert', item.hyp || ''));
      guessedCount += 1;
    }
  });
  if (!saidCount && ev.ref_text) els.saidText.appendChild(el('span', 'tok tok-equal', ev.ref_text));
  if (!guessedCount && ev.hyp_text) els.guessedText.appendChild(el('span', 'tok tok-equal', ev.hyp_text));
  if (!saidCount && !ev.ref_text) els.saidText.appendChild(el('span', 'tok tok-equal', '(empty)'));
  if (!guessedCount && !ev.hyp_text) els.guessedText.appendChild(el('span', 'tok tok-equal', '(empty)'));

  els.werValue.textContent = ev.wer_pct != null ? `${Number(ev.wer_pct).toFixed(1)}%` : '—';
  els.cerValue.textContent = ev.cer_pct != null ? `${Number(ev.cer_pct).toFixed(1)}%` : '—';
  setMatchBadge(ev.match_status);
}

function renderVoice(job) {
  const b3 = (job && job.blocks && job.blocks.block3) || {};
  const b2 = (job && job.blocks && job.blocks.block2) || {};
  const tts = (job && job.tts) || {};
  const text = String(b3.sentence || b2.sentence || '').trim();
  els.synthText.textContent = text || '—';

  if (!job) {
    els.ttsTag.textContent = 'CHATTERBOX —';
  } else if (job.fixture) {
    els.ttsTag.textContent = 'CHATTERBOX · FIXTURE';
  } else if (tts.status === 'ok' && tts.model) {
    els.ttsTag.textContent = `CHATTERBOX ${String(tts.model).toUpperCase()}`;
  } else if (tts.status === 'running') {
    els.ttsTag.textContent = 'CHATTERBOX · RUNNING';
  } else if (tts.status && tts.status !== 'pending') {
    els.ttsTag.textContent = `CHATTERBOX · ${String(tts.status).replace(/_/g, ' ').toUpperCase()}`;
  } else {
    els.ttsTag.textContent = 'CHATTERBOX —';
  }

  const urls = (job && job.media_urls) || {};
  const origUrl = job && job.voice_source === 'upload_ref' && urls.ref_audio
    ? urls.ref_audio
    : (urls.audio || urls.ref_audio || null);
  const recUrl = urls.recreated || null;

  let origEmpty = 'No audio loaded';
  if (job && !origUrl) {
    if (job.asr && job.asr.has_audio === false) origEmpty = 'No audio track — silent video';
    else if (job.status === 'running' || job.status === 'queued') origEmpty = 'Extracting reference audio…';
    else origEmpty = 'No audio track available';
  }
  const origKey = job ? `${job.id}|${origUrl || origEmpty}` : 'none';
  if (state.lastMedia.orig !== origKey) {
    state.lastMedia.orig = origKey;
    if (origUrl) {
      originalPlayer.load(origUrl, {
        statusText: job.voice_source === 'upload_ref' ? 'Uploaded reference clip' : 'Extracted audio.wav',
      });
    } else {
      originalPlayer.clear(origEmpty);
    }
  }

  let recEmpty = 'No audio loaded';
  if (job && !recUrl) {
    if (tts.status === 'running') recEmpty = 'Chatterbox synthesizing voice…';
    else if (tts.status === 'tts_unavailable') recEmpty = 'Chatterbox TTS unavailable';
    else if (tts.status === 'tts_error') recEmpty = 'Voice synthesis failed';
    else if (tts.status === 'skipped' || tts.status === 'pending') recEmpty = 'No sentence to synthesize';
    else if (job.status === 'queued' || job.status === 'running') recEmpty = 'Waiting for synthesis…';
    else recEmpty = 'No recreated voice available';
  }
  const recKey = job ? `${job.id}|${recUrl || recEmpty}` : 'none';
  if (state.lastMedia.recreated !== recKey) {
    state.lastMedia.recreated = recKey;
    if (recUrl) {
      const statusText = tts.model
        ? `${tts.model}${tts.sample_rate ? ` · ${tts.sample_rate} Hz` : ''}`
        : undefined;
      recreatedPlayer.load(recUrl, { statusText });
    } else {
      recreatedPlayer.clear(recEmpty);
    }
  }

  if (recUrl) {
    els.downloadWav.href = recUrl;
    els.downloadWav.download = `vallr_${job.id}_recreated.wav`;
    els.downloadWav.classList.remove('is-disabled');
    els.downloadWav.setAttribute('aria-disabled', 'false');
  } else {
    els.downloadWav.href = '#';
    els.downloadWav.classList.add('is-disabled');
    els.downloadWav.setAttribute('aria-disabled', 'true');
  }

  let note = '—';
  if (job) {
    if (tts.status === 'ok') {
      const parts = [];
      if (tts.model) parts.push(String(tts.model));
      if (tts.voice_source_used) parts.push(String(tts.voice_source_used).replace(/_/g, ' '));
      if (tts.device) parts.push(String(tts.device).toUpperCase());
      let line = parts.join(' · ');
      if (tts.note) line += ` — ${tts.note}`;
      if (tts.ref_padded) line += ' Reference clip padded for cloning.';
      note = line || '—';
    } else if (tts.status === 'running') {
      note = 'Chatterbox worker running in isolated .venv_tts subprocess…';
    } else if (tts.status === 'tts_unavailable') {
      note = tts.manual_hint || 'chatterbox-tts is not installed in .venv_tts.';
    } else if (tts.status === 'skipped') {
      note = tts.note || 'No sentence to synthesize.';
    } else if (tts.status === 'tts_error') {
      note = (tts.error || 'Voice synthesis failed.') + (tts.manual_hint ? ` ${tts.manual_hint}` : '');
    } else if (tts.status === 'pending' || job.status === 'queued' || job.status === 'running') {
      note = 'Awaiting synthesis…';
    }
  }
  els.ttsNote.textContent = note;
  els.ttsNote.title = tts.manual_hint || '';
}

function renderFooter(job) {
  if (!job) {
    els.footerJobId.textContent = '—';
    els.footerSilent.textContent = '—';
    els.footerStrip.textContent = 'AUDIO STREAMS: —';
    els.footerCache.textContent = '—';
    return;
  }
  els.footerJobId.textContent = job.id || '—';
  const silent = (job.audio_strip && job.audio_strip.silent_path) || (job.files && job.files.silent) || '—';
  els.footerSilent.textContent = silent;
  els.footerSilent.title = silent;
  const strip = job.audio_strip || {};
  if (strip.enforced) {
    els.footerStrip.textContent = `AUDIO STREAMS: ${strip.audio_streams ?? 0} (FFPROBE VERIFIED)`;
  } else {
    els.footerStrip.textContent = 'AUDIO STREAMS: —';
  }
  const mem = job.memory || {};
  if (mem.cache_cleared) {
    els.footerCache.textContent = mem.ram_used_gb != null
      ? `RAM ${Number(mem.ram_used_gb).toFixed(1)} GB · CACHE CLEARED`
      : 'CACHE CLEARED';
  } else {
    els.footerCache.textContent = '—';
  }
}

function renderJob(job) {
  if (!job) return;
  state.job = job;
  state.jobId = job.id;

  els.fixtureBanner.classList.toggle('hidden', !job.fixture);
  if (job.fixture) {
    els.fixtureBanner.textContent =
      job.fixture_label || 'TEST FIXTURE — synthetic layout preview only, not model inference.';
  }

  const strip = job.audio_strip || {};
  if (strip.enforced) {
    els.stripBadge.classList.remove('hidden');
    els.stripBadgeText.textContent =
      `AUDIO STRIPPED FOR VALLR INFERENCE (${strip.audio_streams ?? 0} Audio Streams)`;
  } else {
    els.stripBadge.classList.add('hidden');
  }

  renderInputPreview(job);
  renderStepper(job);
  renderTelemetry(job);
  renderRoi(job);
  renderBlock1(job);
  renderBlock2(job);
  renderBlock3(job);
  renderEvaluation(job);
  renderVoice(job);
  renderFooter(job);

  if (job.blocks) {
    const b1 = job.blocks.block1 || {};
    const b2 = job.blocks.block2 || {};
    els.blocksMeta.textContent =
      `VALLR ${b1.model_version || 'V1'} · Stage 2: ${(b2.mode || '—').replace(/_/g, ' ')}`;
  } else {
    els.blocksMeta.textContent = 'Phonemes → Initial Sentence → Refined Sentence';
  }

  const doneCount = STEP_STAGES.filter((s) => job.stages && job.stages[s] && job.stages[s].status === 'done').length;
  setPipelineStatus(job.status || 'queued', doneCount);
}

function resetJobView() {
  state.job = null;
  state.lastMedia = {};
  els.fixtureBanner.classList.add('hidden');
  els.stripBadge.classList.add('hidden');
  els.blocksMeta.textContent = 'Phonemes → Initial Sentence → Refined Sentence';
  renderStepper(null);
  renderTelemetry(null);
  renderRoi(null);
  renderBlock1(null);
  renderBlock2(null);
  renderBlock3(null);
  renderEvaluation(null);
  renderVoice(null);
  renderFooter(null);
  setPipelineStatus('queued', 0);
}

/* ------------------------------------------------------------------ */
/* History drawer                                                      */
/* ------------------------------------------------------------------ */

async function toggleHistory(open) {
  const willOpen = open === undefined ? els.historyDrawer.hidden : Boolean(open);
  state.historyOpen = willOpen;
  els.historyDrawer.hidden = !willOpen;
  els.drawerBackdrop.hidden = !willOpen;
  els.historyToggle.setAttribute('aria-expanded', String(willOpen));
  if (willOpen) await loadHistory();
}

async function loadHistory() {
  try {
    const data = await apiGet('/api/history');
    state.history = data.history || [];
  } catch (err) {
    state.history = [];
  }
  renderHistory();
}

function renderHistory() {
  const list = els.historyList;
  list.replaceChildren();
  if (!state.history.length) {
    list.appendChild(el('p', 'muted', 'No runs yet. Process a clip to see it here.'));
    return;
  }
  state.history.forEach((item) => {
    const btn = el('button', 'history-item');
    btn.type = 'button';
    const top = el('div', 'history-item-top');
    top.appendChild(el('span', 'history-source', item.source_name || item.id));
    top.appendChild(
      el('span', 'history-meta', `${formatRelativeTime(item.created_at)} · ${item.hw_mode || ''}`.trim())
    );
    btn.appendChild(top);
    btn.appendChild(el('div', 'history-sentence', item.sentence || 'No sentence decoded'));
    const badges = el('div', 'history-badges');
    badges.appendChild(el('span', 'history-badge', String(item.status || '—').toUpperCase()));
    if (item.wer_pct != null) badges.appendChild(el('span', 'history-badge', `WER ${Number(item.wer_pct).toFixed(1)}%`));
    if (item.match_status) badges.appendChild(el('span', 'history-badge', item.match_status));
    if (item.fixture) badges.appendChild(el('span', 'history-badge badge-fixture', 'FIXTURE'));
    btn.appendChild(badges);
    btn.addEventListener('click', () => selectHistoryJob(item.id));
    list.appendChild(btn);
  });
}

async function selectHistoryJob(id) {
  try {
    stopPolling();
    const job = await apiGet(`/api/jobs/${encodeURIComponent(id)}`);
    state.lastMedia = {};
    state.jobId = job.id;
    renderJob(job);
    await toggleHistory(false);
    setHint(`Loaded job ${job.id} from history.`, '');
  } catch (err) {
    setHint(`Could not load history item: ${err.message}`, 'error');
  }
}

/* ------------------------------------------------------------------ */
/* Isolated fixture preview (automated UI tests only)                  */
/* ------------------------------------------------------------------ */

async function loadFixture() {
  try {
    const res = await apiPost(
      `/api/test/fixture-job?voice_source=${encodeURIComponent(state.voiceSource)}&hw_mode=${encodeURIComponent(state.hwMode)}`
    );
    if (res && res.job_id) {
      const job = await apiGet(`/api/jobs/${encodeURIComponent(res.job_id)}`);
      state.lastMedia = {};
      state.jobId = job.id;
      renderJob(job);
    }
  } catch (err) {
    setHint(`Fixture preview failed: ${err.message}`, 'error');
  }
}

/* ------------------------------------------------------------------ */
/* Event wiring + boot                                                 */
/* ------------------------------------------------------------------ */

function bindEvents() {
  els.modeLaptop.addEventListener('click', () => setMode('LAPTOP_CPU'));
  els.modeGpu.addEventListener('click', () => setMode('GPU_FULL'));

  els.recordBtn.addEventListener('click', toggleRecording);
  els.uploadVideoBtn.addEventListener('click', () => els.videoFileInput.click());
  els.uploadRefBtn.addEventListener('click', () => els.refFileInput.click());

  els.videoFileInput.addEventListener('change', (ev) => {
    const file = ev.target.files && ev.target.files[0];
    ev.target.value = '';
    if (!file) return;
    if (state.recording) {
      setHint('Stop the recording before uploading a video.', 'error');
      return;
    }
    stopWebcamTracks();
    const url = URL.createObjectURL(file);
    showInputVideoUrl(url);
    els.inputSourceTag.textContent = `UPLOAD · ${file.name}`;
    submitVideoFile(file);
  });

  els.refFileInput.addEventListener('change', (ev) => {
    const file = ev.target.files && ev.target.files[0];
    ev.target.value = '';
    if (!file) return;
    state.refFile = file;
    els.refFileName.textContent = `Ref: ${file.name}`;
    els.refFileName.title = file.name;
    state.voiceSource = 'upload_ref';
    const radio = document.querySelector('input[name="voice-source"][value="upload_ref"]');
    if (radio) radio.checked = true;
    setHint('Reference voice loaded — it will be used to clone the voice on the next processed clip.', 'ok');
  });

  document.querySelectorAll('input[name="voice-source"]').forEach((radio) => {
    radio.addEventListener('change', (ev) => {
      if (!ev.target.checked) return;
      state.voiceSource = ev.target.value;
      if (state.voiceSource === 'upload_ref' && !state.refFile) {
        setHint('Upload a 5–15s reference voice clip with the Ref Voice button before processing the next clip.', '');
      } else {
        setHint(`Voice source for the next run: ${ev.target.value.replace(/_/g, ' ')}.`, '');
      }
    });
  });

  els.historyToggle.addEventListener('click', () => toggleHistory());
  els.historyClose.addEventListener('click', () => toggleHistory(false));
  els.drawerBackdrop.addEventListener('click', () => toggleHistory(false));

  window.addEventListener('keydown', (ev) => {
    if (ev.key === 'Escape' && state.historyOpen) toggleHistory(false);
  });

  window.addEventListener('beforeunload', () => {
    stopWebcamTracks();
    if (state.mediaRecorder && state.mediaRecorder.state !== 'inactive') {
      try {
        state.mediaRecorder.stop();
      } catch (_) {
        // ignore
      }
    }
  });
}

async function init() {
  cacheEls();
  originalPlayer = new WaveformPlayer($('player-original'), '#f6b84a');
  recreatedPlayer = new WaveformPlayer($('player-recreated'), '#a98bff');
  originalPlayer.clear('No audio loaded');
  recreatedPlayer.clear('No audio loaded');
  bindEvents();
  renderStepper(null);
  await Promise.allSettled([loadHealth(), loadSamples()]);
  const params = new URLSearchParams(window.location.search);
  if (params.get('fixture') === '1') {
    await loadFixture();
  }
}

init();
