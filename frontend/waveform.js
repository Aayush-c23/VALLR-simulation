// Canvas waveform player using Web Audio API decodeAudioData (no external libs)
import { formatSeconds } from '/api.js';

export class WaveformPlayer {
  constructor(rootEl, accent = '#2ee6d6') {
    this.root = rootEl;
    this.canvas = rootEl.querySelector('.wave-canvas');
    this.playBtn = rootEl.querySelector('[data-role="play"]');
    this.timeEl = rootEl.querySelector('[data-role="time"]');
    this.statusEl = rootEl.querySelector('[data-role="status"]');
    this.accent = accent;
    this.audio = new Audio();
    this.audio.preload = 'auto';
    this.buffer = null;
    this.url = null;
    this.duration = 0;
    this.playing = false;
    this.raf = null;
    this.ctx = null;
    this.loadToken = 0;
    this._bindAudio();
    this._bindButton();
  }

  _bindButton() {
    this.playBtn.addEventListener('click', () => this.toggle());
  }

  _bindAudio() {
    this.audio.addEventListener('ended', () => {
      this.playing = false;
      this.playBtn.classList.remove('playing');
      this._cancelRaf();
      this._draw(1);
      this._setTime(this.duration || 0, this.duration || 0);
    });
    this.audio.addEventListener('loadedmetadata', () => {
      if (Number.isFinite(this.audio.duration) && this.audio.duration > 0) {
        this.duration = this.audio.duration;
      }
      this._setTime(this.audio.currentTime || 0, this.duration);
    });
    this.audio.addEventListener('error', () => {
      if (!this.url) return;
      this.playing = false;
      this.playBtn.classList.remove('playing');
      this.statusEl.textContent = 'Audio failed to load';
    });
  }

  _rebindAudio(newAudio) {
    this.audio.pause();
    this.audio = newAudio;
    this._bindAudio();
  }

  clear(message = 'No audio loaded') {
    this.loadToken += 1;
    this._stopPlayback();
    this.buffer = null;
    this.url = null;
    this.duration = 0;
    this.playBtn.disabled = true;
    this.playBtn.classList.remove('playing');
    this.statusEl.textContent = message;
    this._setTime(0, 0);
    this._drawEmpty();
  }

  async load(url, options = {}) {
    if (!url) {
      this.clear(options.emptyText || 'No audio available');
      return;
    }
    const token = ++this.loadToken;
    this._stopPlayback();
    this.buffer = null;
    this.url = url;
    this.duration = 0;
    this.playBtn.disabled = true;
    this.playBtn.classList.remove('playing');
    this.statusEl.textContent = 'Loading audio…';
    this._setTime(0, 0);
    this._drawEmpty();

    const audio = new Audio();
    audio.preload = 'auto';
    audio.src = url;
    this._rebindAudio(audio);

    try {
      const resp = await fetch(url, { cache: 'no-store' });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const arr = await resp.arrayBuffer();
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) throw new Error('Web Audio unavailable');
      if (!this.ctx) this.ctx = new AudioCtx();
      const decoded = await this.ctx.decodeAudioData(arr.slice(0));
      if (token !== this.loadToken) return;
      this.buffer = decoded;
      this.duration = decoded.duration || 0;
      this.playBtn.disabled = false;
      const layout = decoded.numberOfChannels > 1 ? 'stereo' : 'mono';
      this.statusEl.textContent = options.statusText || `${layout} · ${decoded.sampleRate} Hz`;
      this._setTime(0, this.duration);
      this._draw(0);
    } catch (err) {
      if (token !== this.loadToken) return;
      // Keep playback possible even if waveform decoding fails
      this.buffer = null;
      this.duration = Number.isFinite(audio.duration) ? audio.duration : 0;
      this.playBtn.disabled = false;
      this.statusEl.textContent = options.statusText || 'Waveform preview unavailable — playback enabled';
      this._drawEmpty();
    }
  }

  toggle() {
    if (this.playing) {
      this.pause();
    } else {
      this.play();
    }
  }

  play() {
    if (!this.url) return;
    const p = this.audio.play();
    if (p && typeof p.catch === 'function') {
      p.catch(() => {
        this.statusEl.textContent = 'Playback blocked or failed';
      });
    }
    this.playing = true;
    this.playBtn.classList.add('playing');
    this._tick();
  }

  pause() {
    this.playing = false;
    try {
      this.audio.pause();
    } catch (_) {
      // ignore
    }
    this.playBtn.classList.remove('playing');
    this._cancelRaf();
    const dur = this.duration || this.audio.duration || 0;
    this._draw(dur ? (this.audio.currentTime || 0) / dur : 0);
  }

  _stopPlayback() {
    this.playing = false;
    this._cancelRaf();
    try {
      if (this.audio) {
        this.audio.pause();
        this.audio.removeAttribute('src');
        this.audio.load();
      }
    } catch (_) {
      // ignore
    }
  }

  _tick() {
    if (!this.playing) return;
    const dur = this.duration || this.audio.duration || 0;
    const cur = this.audio.currentTime || 0;
    const frac = dur > 0 ? Math.min(1, cur / dur) : 0;
    this._draw(frac);
    this._setTime(cur, dur);
    this.raf = requestAnimationFrame(() => this._tick());
  }

  _cancelRaf() {
    if (this.raf) {
      cancelAnimationFrame(this.raf);
      this.raf = null;
    }
  }

  _setTime(current, duration) {
    this.timeEl.textContent = `${formatSeconds(current)} / ${formatSeconds(duration)}`;
  }

  _setupCanvas() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const rect = this.canvas.getBoundingClientRect();
    const width = Math.max(1, Math.round((rect.width || 240) * dpr));
    const height = Math.max(1, Math.round((rect.height || 64) * dpr));
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
    const ctx = this.canvas.getContext('2d');
    ctx.clearRect(0, 0, width, height);
    return { ctx, width, height, dpr };
  }

  _drawEmpty() {
    const { ctx, width, height } = this._setupCanvas();
    ctx.strokeStyle = 'rgba(142,160,181,0.28)';
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 4]);
    ctx.beginPath();
    ctx.moveTo(8, height / 2);
    ctx.lineTo(width - 8, height / 2);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  _draw(progress) {
    if (!this.buffer) {
      this._drawEmpty();
      return;
    }
    const { ctx, width, height } = this._setupCanvas();
    const data = this.buffer.getChannelData(0);
    const total = data.length;
    const mid = height / 2;
    const barWidth = 2;
    const gap = 1;
    const cols = Math.max(1, Math.floor(width / (barWidth + gap)));
    const step = Math.max(1, Math.floor(total / cols));
    const playedCols = Math.floor(cols * Math.max(0, Math.min(1, progress)));

    for (let c = 0; c < cols; c++) {
      const start = c * step;
      const end = Math.min(total, start + step);
      let min = 1;
      let max = -1;
      for (let i = start; i < end && i < total; i += Math.max(1, Math.floor(step / 24))) {
        const v = data[i];
        if (v < min) min = v;
        if (v > max) max = v;
      }
      if (min > max) {
        min = 0;
        max = 0;
      }
      const amp = Math.max(0.02, Math.min(1, Math.max(Math.abs(min), Math.abs(max))));
      const barHeight = Math.max(2, amp * (height - 8));
      const x = c * (barWidth + gap) + 1;

      if (c < playedCols) {
        ctx.fillStyle = this.accent;
        ctx.globalAlpha = 0.95;
      } else {
        ctx.fillStyle = this.accent;
        ctx.globalAlpha = 0.32;
      }
      ctx.fillRect(x, mid - barHeight / 2, barWidth, barHeight);
    }
    ctx.globalAlpha = 1;
  }
}
