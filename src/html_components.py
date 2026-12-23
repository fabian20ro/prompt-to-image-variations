"""Shared HTML, JavaScript, and CSS components for galleries.

This module consolidates duplicate UI components from gallery.py and gallery_index.py
to improve maintainability and reduce code duplication.
"""


from urllib.parse import quote

# Keep the Studio mark self-contained for offline galleries and nested archive URLs.
_STUDIO_MARK = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16">
  <rect width="16" height="16" rx="4" fill="#101416"/>
  <path fill="#91e7c4" fill-rule="evenodd"
        d="M8 1 15 8 8 15 1 8Z M8 4 12 8 8 12 4 8Z M8 6 10 8 8 10 6 8Z"/>
</svg>"""
STUDIO_FAVICON = (
    f'<link rel="icon" type="image/svg+xml" sizes="any" href="data:image/svg+xml,{quote(_STUDIO_MARK)}">'
)


STUDIO_PWA = """
  <link rel="manifest" href="/manifest.webmanifest">
  <link rel="apple-touch-icon" sizes="180x180" href="/studio-180.png">
  <meta name="apple-mobile-web-app-title" content="Studio">
  <meta name="theme-color" content="#101416">
  <script>
    if (window.isSecureContext && location.protocol !== 'file:' && 'serviceWorker' in navigator) {
      navigator.serviceWorker.register('/studio-sw.js').catch(error => console.warn('Studio offline page unavailable', error));
    }
  </script>
"""


class LogPanel:
    """Log panel component for displaying generation logs."""

    REQUIRED_HTML_IDS = ("log-panel", "log-content", "log-count", "btn-clear-logs", "btn-scroll-bottom")

    @classmethod
    def validate(cls) -> None:
        """Assert the produced HTML contains every required element ID.

        Raises ValueError if any critical DOM node is missing — which would break
        JavaScript bindings in log panel consumers. Calling this after editing
        LogPanel.html() catches regressions (e.g., renaming an id or removing a
        required button) before they reach production galleries.
        """
        produced = cls.html()
        for element_id in cls.REQUIRED_HTML_IDS:
            if f'id="{element_id}"' not in produced and f"id='{element_id}'" not in produced:
                raise ValueError(
                    f"LogPanel HTML is missing required element id='{element_id}'. "
                    f"The panel will silently fail to bind JavaScript event handlers."
                )

    @staticmethod
    def html() -> str:
        """Build the collapsible log panel HTML."""
        return '''
  <details id="log-panel" class="log-panel">
    <summary>
      <span class="log-title">Generation Logs</span>
      <span id="log-count" class="log-count">0</span>
      <button id="btn-clear-logs" class="btn-small btn-secondary" onclick="event.preventDefault(); clearLogs();">Clear</button>
    </summary>
    <div id="log-content" class="log-content">
      <button id="btn-scroll-bottom" class="btn-scroll-bottom hidden">Jump to latest</button>
    </div>
  </details>'''

    @staticmethod
    def css() -> str:
        """CSS for log panel."""
        return '''
    /* Log panel */
    .log-panel { background: #2a2a2a; border-radius: 8px; margin-bottom: 20px; }
    .log-panel summary { padding: 12px 16px; cursor: pointer; display: flex; align-items: center; gap: 12px; list-style: none; }
    .log-panel summary::-webkit-details-marker { display: none; }
    .log-title { color: #888; font-size: 14px; }
    .log-count { background: #444; color: #ddd; font-size: 11px; padding: 2px 8px; border-radius: 10px; }
    .log-content { max-height: 300px; overflow-y: auto; padding: 0 16px 16px; font-family: monospace; font-size: 12px; line-height: 1.6; }
    .log-line { color: #aaa; white-space: pre-wrap; word-break: break-all; }
    .log-line .timestamp { color: #6af; margin-right: 8px; }
    .log-line.error { color: #f88; }
    .log-line.warning { color: #fa0; }
    .btn-scroll-bottom { position: sticky; bottom: 8px; margin-top: 8px; padding: 4px 12px; background: #4a9eff; color: #fff; border: none; border-radius: 12px; font-size: 11px; cursor: pointer; }
    .btn-scroll-bottom.hidden { display: none; }'''

    @staticmethod
    def js() -> str:
        """JavaScript for log panel functionality."""
        return '''
  let logLineCount = 0;
  const MAX_LOG_LINES = 500;

  function appendLog(timestamp, message) {
    const logContent = document.getElementById('log-content');
    const logCount = document.getElementById('log-count');
    if (!logContent) return;

    const line = document.createElement('div');
    line.className = 'log-line';
    if (message.toLowerCase().includes('error')) line.className += ' error';
    else if (message.toLowerCase().includes('warning')) line.className += ' warning';

    const time = timestamp ? new Date(timestamp).toLocaleTimeString() : '';
    line.innerHTML = `<span class="timestamp">${time}</span>${escapeHtml(message)}`;

    logContent.appendChild(line);
    logLineCount++;
    if (logCount) logCount.textContent = logLineCount;

    // Auto-scroll to bottom only while the user is already near the bottom
    const nearBottom = logContent.scrollTop + logContent.clientHeight >= logContent.scrollHeight - 4;
    const jumpBtn = document.getElementById('btn-scroll-bottom');
    if (nearBottom) {
      logContent.scrollTop = logContent.scrollHeight;
      if (jumpBtn) jumpBtn.classList.add('hidden');
    } else if (jumpBtn) {
      jumpBtn.classList.remove('hidden');
    }

    // Trim old lines if too many — target log lines only, never the jump button
    while (logContent.children.length > MAX_LOG_LINES) {
      const oldest = logContent.querySelector('.log-line');
      if (!oldest) break;
      logContent.removeChild(oldest);
      logLineCount--;
    }
  }

  function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
  }

  const scrollBottomBtn = document.getElementById('btn-scroll-bottom');
  if (scrollBottomBtn) {
    scrollBottomBtn.addEventListener('click', function() {
      const logContent = document.getElementById('log-content');
      if (logContent) {
        logContent.scrollTop = logContent.scrollHeight;
      }
      this.classList.add('hidden');
    });
  }

  window.clearLogs = function() {
    const logContent = document.getElementById('log-content');
    const logCount = document.getElementById('log-count');
    const jumpBtn = document.getElementById('btn-scroll-bottom');
    if (logContent) {
      logContent.innerHTML = '';
      if (jumpBtn) {
        logContent.appendChild(jumpBtn);
        jumpBtn.classList.add('hidden');
      }
      logLineCount = 0;
      if (logCount) logCount.textContent = '0';
    }
  };'''


class QueueStatusBar:
    """Shared, non-modal queue disclosure for interactive pages."""

    @staticmethod
    def html() -> str:
        """Build the queue status bar HTML."""
        return '''
  <details id="queue-status" class="queue-status">
    <summary class="queue-info">
      <span id="queue-text">Queue · Loading…</span>
      <span id="queue-disclosure" aria-hidden="true"></span>
      <span id="progress-text"></span>
      <span id="queue-connection" role="status"></span>
    </summary>
    <div id="progress-container" class="progress-container" hidden>
      <div class="progress-bar"><div id="progress-fill" class="progress-fill" style="width: 0%"></div></div>
    </div>
    <div class="queue-body">
      <p id="queue-outcome" hidden></p>
      <h2 id="queue-running-heading" hidden>Running</h2>
      <ul id="queue-running"></ul>
      <h2>Waiting</h2>
      <p id="queue-empty" hidden>No waiting jobs</p>
      <ol id="queue-waiting"></ol>
      <div class="queue-actions">
        <button id="btn-kill" type="button" class="btn-danger btn-small" disabled>Stop current</button>
        <button id="btn-clear" type="button" class="btn-secondary btn-small" disabled>Clear waiting jobs</button>
        <button id="queue-retry" type="button" class="btn-secondary btn-small" hidden>Retry queue status</button>
      </div>
    </div>
  </details>
  <span id="queue-announcement" class="queue-sr-only" role="status"></span>'''

    @staticmethod
    def css() -> str:
        """CSS for queue status bar."""
        return '''
    /* Queue status bar */
    body { padding-bottom: 110px; }
    .queue-status { position: fixed; bottom: 0; left: 0; right: 0; background: #24282f; color: #eee; border-top: 1px solid #525c69; z-index: 1000; box-shadow: 0 -4px 20px #0003; }
    .queue-status > summary { min-height: 52px; padding: 12px 20px; cursor: pointer; display: flex; align-items: center; gap: 12px; flex-wrap: wrap; list-style: none; }
    .queue-status > summary::-webkit-details-marker { display: none; }
    .queue-info { font-size: 14px; }
    #queue-disclosure { margin-left: auto; color: #a9cfff; }
    #queue-disclosure::after { content: 'Expand ▴'; }
    .queue-status[open] #queue-disclosure::after { content: 'Collapse ▾'; }
    .queue-status summary:focus-visible, .queue-status button:focus-visible, .queue-status a:focus-visible { outline: 2px solid #8fc4ff; outline-offset: -2px; }
    .queue-body { padding: 0 20px 16px; max-height: 55dvh; overflow-y: auto; overscroll-behavior: contain; }
    .queue-body h2 { font-size: 14px; color: #b8c8db; margin: 12px 0 8px; }
    .queue-status a { color: #a9cfff; }
    .queue-status button, .queue-status summary { min-height: 44px; }
    .queue-status [hidden] { display: none !important; }
    .queue-actions { display: flex; gap: 8px; flex-wrap: wrap; padding-top: 12px; }
    #queue-running { list-style: none; padding: 0; }
    #queue-waiting { padding-left: 28px; }
    .queue-job { padding: 12px; margin-bottom: 8px; background: #303640; border-radius: 6px; overflow-wrap: anywhere; }
    .queue-job > a { display: block; margin-top: 4px; }
    .queue-job p { margin: 6px 0; white-space: pre-wrap; }
    .queue-job summary { cursor: pointer; display: flex; align-items: center; color: #b8c8db; font-size: 13px; }
    .queue-settings { white-space: pre-line; font-size: 13px; color: #cbd4e1; }
    .progress-container { padding: 0 20px 8px; }
    .progress-bar { height: 4px; background: #444; border-radius: 4px; overflow: hidden; }
    .progress-fill { height: 100%; background: #78b6ff; }
    #progress-text { flex-basis: 100%; min-width: 0; color: #bbc5d2; font-size: 12px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    #progress-text:empty { display: none; }
    #queue-connection { color: #ffd28a; font-size: 12px; flex-basis: 100%; }
    #queue-connection:empty { display: none; }
    .queue-sr-only { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }
    @media (max-width: 720px) {
      .queue-status > summary { padding: 10px 12px; }
      .queue-body { padding: 0 12px 12px; }
    }'''

    @staticmethod
    def js() -> str:
        """Bind the shared disclosure to queue events."""
        return '''
  function initQueuePanel(es) {
    const panel = document.getElementById('queue-status');
    const text = document.getElementById('queue-text');
    const running = document.getElementById('queue-running');
    const waiting = document.getElementById('queue-waiting');
    const stop = document.getElementById('btn-kill');
    const clear = document.getElementById('btn-clear');
    const retry = document.getElementById('queue-retry');
    const names = {
      generate_direct: 'Direct images',
      generate_pipeline: 'Generate prompts', generate_from_grammar: 'Create gallery from grammar',
      regenerate_prompts: 'Regenerate prompts', generate_image: 'Generate image',
      enhance_image: 'Enhance image', generate_all_images: 'Generate images',
      enhance_all_images: 'Enhance images', delete_gallery: 'Delete gallery'
    };
    const settingsNames = {
      count: 'Prompt count', images_per_prompt: 'Images per prompt', max_prompts: 'Max prompts',
      width: 'Width', height: 'Height', seed: 'Seed', temperature: 'Temperature',
      generate_images: 'Generate images', resume: 'Resume', enhance: 'Enhance',
      softness: 'Softness', enhance_softness: 'Enhancement softness',
      enhance_after: 'Enhance after', enhance_tiled_vae: 'Tiled enhancement'
    };
    const rows = new Map();
    let snapshot = null;
    let statusFresh = false;
    let clearing = false;
    let stopping = false;
    let refreshing = false;
    let refreshRequested = false;
    let epoch = 0;
    let streamState = 'connecting';
    const connection = document.getElementById('queue-connection');
    const announcement = document.getElementById('queue-announcement');
    const outcome = document.getElementById('queue-outcome');

    function element(tag, parent, className = '') {
      const node = document.createElement(tag);
      node.className = className;
      parent.appendChild(node);
      return node;
    }

    function row(task) {
      let parts = rows.get(task.id);
      if (!parts) {
        const node = document.createElement('li');
        node.className = 'queue-job';
        node.dataset.taskId = task.id;
        const title = element('strong', node);
        const link = element('a', node);
        const preview = element('p', node);
        const progress = element('p', node);
        const details = element('details', node);
        element('summary', details).textContent = 'Requested settings';
        const settings = element('div', details, 'queue-settings');
        parts = {node, title, link, preview, progress, details, settings};
        rows.set(task.id, parts);
      }
      parts.title.textContent = names[task.type] || 'Queue job';
      parts.link.hidden = !task.run_id;
      if (task.run_id) {
        parts.link.textContent = task.run_id;
        parts.link.href = '/gallery/' + encodeURIComponent(task.run_id);
      }
      parts.preview.textContent = task.preview;
      parts.preview.hidden = !task.preview;
      parts.progress.textContent = task.status === 'running' ? progressText(task.progress) : '';
      const settings = Object.entries(task.settings || {}).filter(([key]) => settingsNames[key]);
      parts.details.hidden = !settings.length;
      parts.settings.textContent = settings.map(([key, value]) => `${settingsNames[key]}: ${value}`).join('\\n');
      return parts.node;
    }

    function progressText(progress) {
      if (!progress) return '';
      const count = progress.total > 0 ? `${progress.current}/${progress.total}` : '';
      return [progress.message || progress.stage, count].filter(Boolean).join(' · ');
    }

    function render(data) {
      const focused = document.activeElement;
      const focusedRow = focused?.closest('.queue-job');
      snapshot = data;
      const current = data.current_task;
      const pending = data.pending;
      text.textContent = current || pending.length
        ? `Queue · ${current ? 1 : 0} running · ${pending.length} waiting` : 'Queue · Empty';
      stop.disabled = !statusFresh || streamState !== 'connected' || stopping || !current;
      clear.disabled = !statusFresh || streamState !== 'connected' || clearing || !pending.length;
      document.getElementById('queue-empty').hidden = !!pending.length;
      document.getElementById('queue-running-heading').hidden = !current;
      document.getElementById('progress-text').textContent = progressText(current?.progress);
      const total = current?.progress.total || 0;
      document.getElementById('progress-container').hidden = !total;
      document.getElementById('progress-fill').style.width = total
        ? Math.max(0, Math.min(100, current.progress.current / total * 100)) + '%' : '0%';
      const active = new Set([...(current ? [current.id] : []), ...pending.map(task => task.id)]);
      for (const [id, parts] of rows) {
        if (!active.has(id)) { parts.node.remove(); rows.delete(id); }
      }
      for (const [parent, tasks] of [[running, current ? [current] : []], [waiting, pending]]) {
        tasks.forEach((task, index) => {
          const node = row(task);
          if (parent.children[index] !== node) parent.insertBefore(node, parent.children[index] || null);
        });
      }
      if (focusedRow && !focused.isConnected) panel.querySelector('summary').focus({preventScroll: true});
      else if (focusedRow && document.activeElement !== focused) focused.focus({preventScroll: true});
    }

    async function refresh() {
      epoch++;
      refreshRequested = true;
      if (refreshing) return;
      refreshing = true;
      retry.disabled = true;
      try {
        while (refreshRequested) {
          refreshRequested = false;
          const requestedEpoch = epoch;
          try {
            const response = await fetch('/api/status', {cache: 'no-store', signal: AbortSignal.timeout(10000)});
            if (!response.ok) throw new Error('Queue status unavailable');
            const data = await response.json();
            if (requestedEpoch !== epoch) { refreshRequested = true; continue; }
            statusFresh = true;
            render(data);
            retry.hidden = true;
            connection.textContent = streamState === 'connected' ? '' : 'Reconnecting · showing last known state';
          } catch (_error) {
            if (requestedEpoch === epoch) {
              statusFresh = false;
              retry.hidden = false;
              connection.textContent = snapshot ? 'Queue unavailable · showing last known state' : 'Queue unavailable';
              if (!snapshot) text.textContent = 'Queue · Unavailable';
              else render(snapshot);
            }
          }
        }
      } finally { refreshing = false; retry.disabled = false; }
    }

    retry.addEventListener('click', refresh);

    clear.addEventListener('click', async () => {
      clearing = true;
      clear.disabled = true;
      try {
        const response = await fetch('/api/queue/clear', {method: 'POST'});
        if (!response.ok) throw new Error('Clear waiting jobs failed');
        showToast('Waiting jobs cleared', 'success');
      } catch (error) {
        showToast(error.message, 'error');
      } finally {
        clearing = false;
        await refresh();
        if (snapshot) render(snapshot);
      }
    });

    stop.addEventListener('click', async () => {
      stopping = true;
      stop.disabled = true;
      try {
        const response = await fetch('/api/worker/kill', {method: 'POST'});
        if (!response.ok) throw new Error('Stop current failed');
        const result = await response.json();
        showToast(result.message || 'Stop requested', 'success');
      } catch (error) {
        showToast(error.message, 'error');
      } finally {
        stopping = false;
        await refresh();
        if (snapshot) render(snapshot);
      }
    });

    es.addEventListener('status', refresh);
    es.addEventListener('connection', e => {
      streamState = e.detail;
      statusFresh = false;
      epoch++;
      connection.textContent = streamState === 'connected' ? 'Refreshing queue…' : streamState === 'unavailable'
        ? 'Live updates unavailable · reload to reconnect' : 'Reconnecting · showing last known state';
      if (snapshot) render(snapshot);
      if (streamState === 'connected') refresh();
    });
    for (const event of ['queue_updated', 'queue_cleared', 'task_started', 'task_completed', 'task_failed', 'task_cancelled']) {
      es.addEventListener(event, refresh);
    }
    for (const [event, label] of [['task_failed', 'Failed'], ['task_cancelled', 'Queue job cancelled']]) {
      es.addEventListener(event, e => {
        const data = JSON.parse(e.data);
        const message = data.error ? `${label}: ${data.error}` : label;
        outcome.hidden = false;
        outcome.textContent = message;
        announcement.textContent = message;
        if (event === 'task_failed') showToast(message, 'error');
      });
    }
    es.addEventListener('task_completed', e => {
      const data = JSON.parse(e.data);
      announcement.textContent = 'Queue job completed';
      outcome.hidden = false;
      outcome.textContent = 'Queue job completed';
      if (!data.result?.run_id) return;
      outcome.textContent = data.result.deleted ? 'Gallery deleted. ' : 'Gallery updated. ';
      if (!data.result.deleted) {
        const link = element('a', outcome);
        link.textContent = 'Open completed gallery';
        link.href = '/gallery/' + encodeURIComponent(data.result.run_id);
      }
      const reload = element('button', outcome, 'btn-secondary btn-small');
      reload.type = 'button';
      reload.textContent = 'Refresh this page';
      reload.addEventListener('click', () => location.reload());
      showToast(data.result.deleted ? 'Gallery deleted · refresh the list when ready' : 'Gallery updated · open the queue for its link', 'success');
    });
    es.addEventListener('task_progress', e => {
      const progress = JSON.parse(e.data);
      // Events are invalidations, not authoritative state: a queued event may
      // arrive after a newer HTTP snapshot. One coalesced reader owns rendering.
      if (progress.stage !== 'heartbeat') refresh();
    });
    refresh();
  }
'''


class ProgressBar:
    """Progress bar component for gallery pages."""

    @staticmethod
    def html() -> str:
        """Build the fixed progress bar HTML."""
        return f'''
  <div id="progress-bar" class="progress-bar-fixed hidden">
    <div class="progress-info">
      <span id="progress-message">Idle</span>
    </div>
    <div class="progress-container">
      <div class="progress-track">
        <div id="progress-fill" class="progress-fill" style="width: 0%"></div>
      </div>
      <span id="progress-text">Generated: 0 / 0 images</span>
    </div>
  </div>'''

    @staticmethod
    def css() -> str:
        """CSS for progress bar."""
        return '''
    /* Progress bar */
    .progress-bar-fixed { position: fixed; bottom: 0; left: 0; right: 0; background: #2a2a2a; border-top: 1px solid #444; padding: 12px 20px; display: flex; align-items: center; gap: 16px; z-index: 1000; flex-wrap: wrap; }
    .progress-bar-fixed.hidden { display: none; }
    .progress-info { flex: 1; font-size: 14px; color: #ddd; }
    .progress-track { width: min(38vw, 240px); min-width: 140px; height: 8px; background: #444; border-radius: 4px; overflow: hidden; }
    @media (max-width: 720px) {
      .progress-bar-fixed { padding: 10px 12px; gap: 10px; }
      .progress-info { width: 100%; flex: 1 0 100%; }
    }'''


class Notifications:
    """Toast and modal helpers for non-blocking UI feedback."""

    @staticmethod
    def html() -> str:
        """Build toast region + confirm modal markup."""
        return '''
  <div id="toast-region" class="toast-region" aria-live="polite" aria-atomic="true"></div>
  <div id="confirm-modal" class="confirm-modal hidden" role="dialog" aria-modal="true" aria-labelledby="confirm-title">
    <div class="confirm-card">
      <h3 id="confirm-title">Confirm Action</h3>
      <p id="confirm-message"></p>
      <div class="confirm-actions">
        <button id="confirm-cancel" type="button" class="btn-secondary">Cancel</button>
        <button id="confirm-ok" type="button" class="btn-danger">Confirm</button>
      </div>
    </div>
  </div>'''

    @staticmethod
    def css() -> str:
        """CSS for toast and confirm dialog."""
        return '''
    @keyframes fadeIn { from { opacity: 0; transform: translateY(-4px); } to { opacity: 1; transform: translateY(0); } }
    .toast-region { position: fixed; top: 12px; right: 12px; z-index: 2500; display: flex; flex-direction: column; gap: 8px; max-width: min(92vw, 360px); }
    .toast { border-radius: 8px; padding: 10px 12px; font-size: 14px; color: #fff; background: #2f3a48; border: 1px solid #44556b; box-shadow: 0 4px 14px rgba(0,0,0,0.25); animation: fadeIn 0.2s ease-out; }
    .toast.success { background: #1f4b2f; border-color: #2f7244; }
    .toast.error { background: #562727; border-color: #8f3d3d; }
    .confirm-modal { position: fixed; inset: 0; z-index: 2600; display: flex; align-items: center; justify-content: center; background: rgba(0,0,0,0.45); padding: 16px; }
    .confirm-modal.hidden { display: none; }
    .confirm-card { background: #222; border: 1px solid #444; border-radius: 10px; padding: 16px; width: min(92vw, 420px); }
    .confirm-card h3 { margin: 0 0 8px; font-size: 18px; color: #eee; }
    .confirm-card p { margin: 0 0 14px; color: #bbb; font-size: 14px; line-height: 1.5; }
    .confirm-actions { display: flex; justify-content: flex-end; gap: 10px; }'''

    @staticmethod
    def js() -> str:
        """JavaScript for toast and modal behavior."""
        return '''
  function showToast(message, type = 'info', timeoutMs = 3200) {
    const region = document.getElementById('toast-region');
    if (!region) return;
    const el = document.createElement('div');
    el.className = `toast ${type}`;
    el.textContent = message;
    el.style.cursor = 'pointer';
    el.title = 'Click to dismiss';
    el.onclick = () => el.remove();
    region.appendChild(el);
    setTimeout(() => {
      el.remove();
    }, timeoutMs);
  }

  function confirmAction(message, opts = {}) {
    const modal = document.getElementById('confirm-modal');
    const msg = document.getElementById('confirm-message');
    const ok = document.getElementById('confirm-ok');
    const cancel = document.getElementById('confirm-cancel');
    if (!modal || !msg || !ok || !cancel) return Promise.resolve(false);

    msg.textContent = message;
    ok.textContent = opts.confirmText || 'Confirm';
    cancel.textContent = opts.cancelText || 'Cancel';

    return new Promise((resolve) => {
      const cleanup = () => {
        ok.onclick = null;
        cancel.onclick = null;
        modal.onclick = null;
        document.removeEventListener('keydown', onEsc);
        modal.classList.add('hidden');
      };
      const onEsc = (e) => {
        if (e.key === 'Escape') {
          cleanup();
          resolve(false);
        }
      };
      ok.onclick = () => {
        cleanup();
        resolve(true);
      };
      cancel.onclick = () => {
        cleanup();
        resolve(false);
      };
      modal.onclick = (e) => {
        if (e.target === modal) {
          cleanup();
          resolve(false);
        }
      };
      document.addEventListener('keydown', onEsc);
      modal.classList.remove('hidden');
      ok.focus();
    });
  }'''


class SSEClient:
    """SSE client JavaScript for real-time updates."""

    @staticmethod
    def js() -> str:
        """Build SSE connection and reconnection logic."""
        return '''
  let eventSource = null;
  let sseRetryCount = 0;
  const MAX_SSE_RETRIES = 10;
  const sseListeners = [];
  // Stable subscriptions: callers register once; every new transport reattaches.
  const sseClient = {
    addEventListener(type, listener) {
      sseListeners.push([type, listener]);
      if (eventSource) eventSource.addEventListener(type, listener);
    }
  };

  function connectionState(state) {
    for (const [type, listener] of sseListeners) {
      if (type === 'connection') listener(new CustomEvent('connection', {detail: state}));
    }
  }

  function connectSSE() {
    if (eventSource) eventSource.close();
    eventSource = null;
    if (sseRetryCount >= MAX_SSE_RETRIES) {
      connectionState('unavailable');
      return sseClient;
    }
    try {
      const source = new EventSource('/api/events');
      eventSource = source;
      for (const [type, listener] of sseListeners) source.addEventListener(type, listener);
      source.onopen = () => {
        sseRetryCount = 0;
        connectionState('connected');
      };
      source.onerror = () => {
        if (eventSource !== source) return;
        source.close();
        eventSource = null;
        retrySSE();
      };
      source.addEventListener('ping', () => {});
    } catch (_error) {
      retrySSE();
    }
    return sseClient;
  }

  function retrySSE() {
    sseRetryCount++;
    connectionState(sseRetryCount >= MAX_SSE_RETRIES ? 'unavailable' : 'reconnecting');
    const delay = Math.min(3000 * Math.pow(2, sseRetryCount - 1), 30000);
    if (sseRetryCount < MAX_SSE_RETRIES) setTimeout(connectSSE, delay);
  }'''


class Buttons:
    """Button style components."""

    @staticmethod
    def css() -> str:
        """CSS for button styles."""
        return '''
    /* Buttons */
    .btn-primary { background: #4a9eff; color: #fff; border: none; border-radius: 6px; padding: 10px 20px; font-size: 14px; cursor: pointer; font-weight: 500; min-height: 40px; }
    .btn-primary:hover { background: #3d8be0; }
    .btn-secondary { background: #444; color: #fff; border: none; border-radius: 6px; padding: 10px 20px; font-size: 14px; cursor: pointer; min-height: 40px; }
    .btn-secondary:hover { background: #555; }
    .btn-danger { background: #d44; color: #fff; border: none; border-radius: 6px; padding: 10px 20px; font-size: 14px; cursor: pointer; min-height: 40px; }
    .btn-danger:hover { background: #c33; }
    .btn-small { padding: 6px 12px; font-size: 12px; min-height: 32px; }
    .btn-primary:disabled, .btn-secondary:disabled, .btn-danger:disabled { opacity: 0.55; cursor: not-allowed; }
    @media (pointer: coarse) {
      .btn-primary, .btn-secondary, .btn-danger, .btn-small { min-height: 44px; padding: 10px 14px; }
    }'''


class NavHeader:
    """Navigation header component."""

    @staticmethod
    def html() -> str:
        """Build navigation header with back link."""
        return '''
  <nav class="nav-header">
    <a href="/index" class="nav-link">&larr; Back to Index</a>
  </nav>'''

    @staticmethod
    def css() -> str:
        """CSS for navigation header."""
        return '''
    /* Navigation header */
    .nav-header { margin-bottom: 16px; }
    .nav-link { color: #6af; text-decoration: none; font-size: 14px; }
    .nav-link:hover { text-decoration: underline; }'''


class InteractiveStyles:
    """Combined interactive styles for galleries."""

    @staticmethod
    def css() -> str:
        """All interactive mode CSS."""
        return (
            NavHeader.css() +
            Buttons.css() +
            LogPanel.css() +
            ProgressBar.css() +
            '''
    /* Body padding for fixed bars */
    body { padding-bottom: 80px; }'''
        )


class FormStyles:
    """Form styles for the index page."""

    @staticmethod
    def css() -> str:
        """CSS for form elements."""
        return '''
    /* Form styles */
    .form-section { background: #2a2a2a; border-radius: 12px; padding: 24px; margin-bottom: 24px; }
    .form-section h2 { margin: 0 0 20px 0; font-size: 18px; }
    .form-row { display: flex; gap: 16px; margin-bottom: 16px; flex-wrap: wrap; }
    .form-group { display: flex; flex-direction: column; gap: 6px; min-width: 120px; }
    .form-group.flex-grow { flex: 1; min-width: 200px; }
    .form-group label { font-size: 12px; color: #888; }
    .form-group input, .form-group select, .form-group textarea { background: #1a1a1a; border: 1px solid #444; border-radius: 6px; padding: 8px 12px; color: #fff; font-size: 14px; }
    .form-group input:focus, .form-group select:focus, .form-group textarea:focus { outline: none; border-color: #6af; }
    .form-group input::placeholder { color: #666; }
    .form-group textarea { resize: vertical; font-family: monospace; min-height: 160px; }
    .checkbox-group { flex-direction: row; align-items: center; }
    .checkbox-group label { display: flex; align-items: center; gap: 8px; font-size: 14px; color: #ddd; cursor: pointer; }
    .checkbox-group input[type="checkbox"] { width: 16px; height: 16px; }
    .settings-section { background: #222; border-radius: 8px; margin-bottom: 16px; }
    .settings-section summary { padding: 12px 16px; cursor: pointer; color: #888; font-size: 14px; list-style: none; }
    .settings-section summary::-webkit-details-marker { display: none; }
    .settings-section summary::before { content: "\\25B6"; margin-right: 8px; font-size: 10px; display: inline-block; transition: transform 0.2s; }
    .settings-section[open] summary::before { transform: rotate(90deg); }
    .settings-section[open] { padding-bottom: 16px; }
    .settings-section > div { padding: 0 16px; }
    .form-actions { margin-top: 20px; }'''


class GalleryStyles:
    """Gallery-specific interactive styles."""

    @staticmethod
    def css() -> str:
        """CSS for interactive gallery features."""
        return '''
    /* Interactive grammar section */
    .grammar-section-interactive { background: #2a2a2a; border-radius: 8px; margin-bottom: 20px; padding: 16px; }
    .grammar-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; }
    .grammar-title { font-size: 14px; color: #888; }
    .grammar-actions { display: flex; gap: 8px; }
    .grammar-editor { width: 100%; height: 200px; background: #1a1a1a; border: 1px solid #444; border-radius: 6px; padding: 12px; color: #8f8; font-family: monospace; font-size: 12px; resize: vertical; }
    .grammar-editor:focus { outline: none; border-color: #6af; }

    /* Action bar */
    .action-bar { display: flex; gap: 12px; margin-bottom: 20px; flex-wrap: wrap; align-items: center; }
    .action-spacer { flex: 1; }

    /* Card actions */
    .card-actions { padding: 8px 12px; display: flex; gap: 8px; border-top: 1px solid #333; }'''


class IndexStyles:
    """Index page specific styles."""

    @staticmethod
    def css() -> str:
        """CSS for delete button on index cards."""
        return '''
    /* Delete button on cards */
    .btn-delete { position: absolute; top: 8px; right: 8px; background: rgba(200, 50, 50, 0.85); color: #fff; border: none; border-radius: 6px; padding: 6px 8px; cursor: pointer; opacity: 0; transition: opacity 0.2s, background 0.2s; z-index: 10; }
    .btn-delete:hover { background: rgba(220, 60, 60, 1); }
    .card:hover .btn-delete { opacity: 1; }
    .card:focus-within .btn-delete { opacity: 1; }
    @media (hover: none), (pointer: coarse) {
      .btn-delete { opacity: 1; min-width: 44px; min-height: 44px; }
    }'''
