// WrongWay Cycle Tournament Frontend Application

let appState = {
  status: 'idle',
  bots: [],
  selectedBots: new Set(),
  tournamentData: null,
  pollInterval: null,
  currentReplay: null,
  replayStep: 0,
  replayTimer: null,
};

// DOM Elements
const el = {
  statusBadge: document.getElementById('status-badge'),
  btnStart: document.getElementById('btn-start'),
  btnPause: document.getElementById('btn-pause'),
  btnStop: document.getElementById('btn-stop'),
  btnReset: document.getElementById('btn-reset'),
  btnExport: document.getElementById('btn-export'),

  metricBotsCount: document.getElementById('metric-bots-count'),
  metricProgress: document.getElementById('metric-progress'),
  metricProgressBar: document.getElementById('metric-progress-bar'),
  metricLeader: document.getElementById('metric-leader'),
  metricActiveMatch: document.getElementById('metric-active-match'),

  leaderboardBody: document.getElementById('leaderboard-body'),
  crossTableHead: document.getElementById('cross-table-head'),
  crossTableBody: document.getElementById('cross-table-body'),
  matchesLogBody: document.getElementById('matches-log-body'),

  botSearchInput: document.getElementById('bot-search-input'),
  botItemsContainer: document.getElementById('bot-items-container'),
  btnSelectAllBots: document.getElementById('btn-select-all-bots'),
  btnDeselectAllBots: document.getElementById('btn-deselect-all-bots'),

  dropzone: document.getElementById('dropzone'),
  fileInput: document.getElementById('file-input'),

  cfgCycles: document.getElementById('cfg-cycles'),
  cfgTime: document.getElementById('cfg-time'),
  cfgTurns: document.getElementById('cfg-turns'),
  cfgWorkers: document.getElementById('cfg-workers'),
  cfgOpen: document.getElementById('cfg-open'),

  // Modal
  replayModal: document.getElementById('replay-modal'),
  replayClose: document.getElementById('replay-close'),
  replayTitle: document.getElementById('replay-title'),
  replayBoard: document.getElementById('quoridor-board'),
  replaySlider: document.getElementById('replay-slider'),
  replayStepLabel: document.getElementById('replay-step-label'),
  replayDetails: document.getElementById('replay-details'),
  btnReplayFirst: document.getElementById('btn-replay-first'),
  btnReplayPrev: document.getElementById('btn-replay-prev'),
  btnReplayPlay: document.getElementById('btn-replay-play'),
  btnReplayNext: document.getElementById('btn-replay-next'),
  btnReplayLast: document.getElementById('btn-replay-last'),
  toastContainer: document.getElementById('toast-container'),
};

// Initialize
document.addEventListener('DOMContentLoaded', () => {
  initTabs();
  initUpload();
  initControls();
  initReplayControls();
  fetchBots();
  startPolling();
});

// Toast Notifications
function showToast(message, type = 'info') {
  const toast = document.createElement('div');
  toast.className = `toast toast-${type}`;
  toast.textContent = message;
  el.toastContainer.appendChild(toast);
  setTimeout(() => {
    toast.remove();
  }, 3500);
}

// Tab Switching
function initTabs() {
  const tabBtns = document.querySelectorAll('.tab-btn');
  tabBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      tabBtns.forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
      btn.classList.add('active');
      const tabId = btn.getAttribute('data-tab');
      const target = document.getElementById(tabId);
      if (target) target.classList.add('active');
    });
  });
}

// Fetch Bots
async function fetchBots() {
  try {
    const res = await fetch('/api/bots');
    const data = await res.json();
    appState.bots = data.bots || [];
    renderBotList();
  } catch (err) {
    showToast('Lỗi khi tải danh sách bot: ' + err.message, 'error');
  }
}

// Render Bot Selection List
function renderBotList() {
  const query = (el.botSearchInput.value || '').toLowerCase().trim();
  el.botItemsContainer.innerHTML = '';

  const filtered = appState.bots.filter(b => b.name.toLowerCase().includes(query));
  if (filtered.length === 0) {
    el.botItemsContainer.innerHTML = '<div style="padding: 16px; text-align: center; color: var(--text-dim);">Không tìm thấy bot phù hợp</div>';
    return;
  }

  filtered.forEach(bot => {
    const item = document.createElement('div');
    item.className = 'bot-item';

    const isChecked = appState.selectedBots.has(bot.path);

    item.innerHTML = `
      <label class="bot-label">
        <input type="checkbox" value="${bot.path}" ${isChecked ? 'checked' : ''} class="bot-checkbox">
        <div>
          <div class="bot-tag">${bot.name}</div>
          <div class="bot-meta">${bot.size_kb} KB • ${bot.modified}</div>
        </div>
      </label>
      <span style="font-size: 0.75rem; color: ${bot.valid ? 'var(--accent-green)' : 'var(--accent-red)'}">
        ${bot.valid ? '✓ Ready' : '⚠ Invalid'}
      </span>
    `;

    const checkbox = item.querySelector('.bot-checkbox');
    checkbox.addEventListener('change', (e) => {
      if (e.target.checked) {
        appState.selectedBots.add(bot.path);
      } else {
        appState.selectedBots.delete(bot.path);
      }
      updateSelectedMetric();
    });

    el.botItemsContainer.appendChild(item);
  });

  updateSelectedMetric();
}

function updateSelectedMetric() {
  el.metricBotsCount.textContent = appState.selectedBots.size;
}

// Drag & Drop Bot Upload
function initUpload() {
  el.dropzone.addEventListener('click', () => el.fileInput.click());
  el.dropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    el.dropzone.classList.add('dragover');
  });
  el.dropzone.addEventListener('dragleave', () => el.dropzone.classList.remove('dragover'));
  el.dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    el.dropzone.classList.remove('dragover');
    if (e.dataTransfer.files.length > 0) {
      handleFileUpload(e.dataTransfer.files[0]);
    }
  });

  el.fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
      handleFileUpload(e.target.files[0]);
    }
  });

  el.botSearchInput.addEventListener('input', renderBotList);

  el.btnSelectAllBots.addEventListener('click', () => {
    appState.bots.forEach(b => appState.selectedBots.add(b.path));
    renderBotList();
  });

  el.btnDeselectAllBots.addEventListener('click', () => {
    appState.selectedBots.clear();
    renderBotList();
  });
}

async function handleFileUpload(file) {
  if (!file.name.endsWith('.py')) {
    showToast('Chỉ chấp nhận file script .py!', 'error');
    return;
  }
  const formData = new FormData();
  formData.append('file', file);

  try {
    const res = await fetch('/api/upload_bot', {
      method: 'POST',
      body: formData,
    });
    const data = await res.json();
    if (res.ok) {
      showToast(`Nạp bot ${data.bot.name} thành công!`, 'success');
      await fetchBots();
      appState.selectedBots.add(data.bot.path);
      renderBotList();
    } else {
      showToast(`Lỗi upload: ${data.detail || 'Không xác định'}`, 'error');
    }
  } catch (err) {
    showToast('Lỗi mạng khi tải lên: ' + err.message, 'error');
  }
}

// Tournament Controls
function initControls() {
  el.btnStart.addEventListener('click', async () => {
    const selected = Array.from(appState.selectedBots);
    if (selected.length < 2) {
      showToast('Vui lòng chọn ít nhất 2 bot để đấu vòng tròn!', 'error');
      return;
    }

    const payload = {
      bots: selected,
      cycles: parseInt(el.cfgCycles.value) || 1,
      time_limit: parseFloat(el.cfgTime.value) || 0.5,
      max_turns: parseInt(el.cfgTurns.value) || 300,
      workers: parseInt(el.cfgWorkers.value) || 2,
      open_plies: parseInt(el.cfgOpen.value) || 0,
      record_replays: true,
    };

    try {
      const res = await fetch('/api/tournament/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (res.ok) {
        showToast(`Giải đấu đã bắt đầu! Tổng ${data.total_matches} trận (${data.cycles} cycle).`, 'success');
        updateUI();
      } else {
        showToast(data.detail || 'Không thể bắt đầu giải đấu', 'error');
      }
    } catch (err) {
      showToast('Lỗi: ' + err.message, 'error');
    }
  });

  el.btnPause.addEventListener('click', async () => {
    const endpoint = appState.status === 'paused' ? '/api/tournament/resume' : '/api/tournament/pause';
    try {
      const res = await fetch(endpoint, { method: 'POST' });
      const data = await res.json();
      if (res.ok) {
        showToast(appState.status === 'paused' ? 'Đã tiếp tục giải đấu' : 'Đã tạm dừng giải đấu', 'info');
      }
    } catch (err) {
      showToast(err.message, 'error');
    }
  });

  el.btnStop.addEventListener('click', async () => {
    if (!confirm('Bạn có chắc muốn dừng giải đấu hiện tại?')) return;
    try {
      await fetch('/api/tournament/stop', { method: 'POST' });
      showToast('Đã dừng giải đấu.', 'warning');
    } catch (err) {
      showToast(err.message, 'error');
    }
  });

  el.btnReset.addEventListener('click', async () => {
    if (!confirm('Reset toàn bộ điểm số và kết quả giải đấu?')) return;
    try {
      await fetch('/api/tournament/reset', { method: 'POST' });
      showToast('Đã reset giải đấu!', 'info');
      updateUI();
    } catch (err) {
      showToast(err.message, 'error');
    }
  });

  el.btnExport.addEventListener('click', () => {
    window.open('/api/export', '_blank');
  });
}

// Polling Loop
function startPolling() {
  if (appState.pollInterval) clearInterval(appState.pollInterval);
  appState.pollInterval = setInterval(updateUI, 1200);
}

// Fetch & Update UI
async function updateUI() {
  try {
    const res = await fetch('/api/tournament/state');
    if (!res.ok) return;
    const data = await res.json();
    appState.tournamentData = data;
    appState.status = data.status;

    // Header Status Badge
    el.statusBadge.className = `status-badge status-${data.status}`;
    el.statusBadge.textContent = data.status.toUpperCase();

    // Controls states
    el.btnStart.disabled = data.status === 'running';
    el.btnPause.disabled = data.status !== 'running' && data.status !== 'paused';
    el.btnPause.textContent = data.status === 'paused' ? '▶ Tiếp Tục' : '⏸ Tạm Dừng';
    el.btnStop.disabled = data.status === 'idle' || data.status === 'finished';

    // Overview Metrics
    const prog = data.progress;
    el.metricProgress.textContent = `${prog.done} / ${prog.total}`;
    el.metricProgressBar.style.width = `${prog.percent}%`;

    // Leader
    if (data.leaderboard && data.leaderboard.length > 0) {
      const top = data.leaderboard[0];
      el.metricLeader.innerHTML = `<span style="color: #fbbf24;">👑 ${top.name}</span> <span style="font-size: 1rem; color: #10b981;">(${top.points}đ)</span>`;
    } else {
      el.metricLeader.textContent = '—';
    }

    // Active Match
    if (data.current_match) {
      el.metricActiveMatch.innerHTML = `<span style="color: var(--p0-color);">${data.current_match.p0}</span> <span style="color: var(--text-dim);">vs</span> <span style="color: var(--p1-color);">${data.current_match.p1}</span>`;
    } else if (data.status === 'finished') {
      el.metricActiveMatch.textContent = 'Hoàn tất tất cả vòng đấu!';
    } else {
      el.metricActiveMatch.textContent = 'Chưa có trận đấu';
    }

    // Render Tables
    renderLeaderboard(data.leaderboard || []);
    renderCrossTable(data.cross_table || {}, data.leaderboard || []);
    renderMatchesLog(data.recent_matches || []);
  } catch (err) {
    console.error('Polling error:', err);
  }
}

// Render Leaderboard
function renderLeaderboard(board) {
  el.leaderboardBody.innerHTML = '';
  if (board.length === 0) {
    el.leaderboardBody.innerHTML = `<tr><td colspan="10" style="text-align: center; color: var(--text-dim); padding: 24px;">Chưa có dữ liệu bảng xếp hạng. Hãy chọn bot và bấm "Bắt Đầu Giải Đấu".</td></tr>`;
    return;
  }

  board.forEach(row => {
    const tr = document.createElement('tr');

    let rankClass = 'rank-other';
    if (row.rank === 1) rankClass = 'rank-1';
    else if (row.rank === 2) rankClass = 'rank-2';
    else if (row.rank === 3) rankClass = 'rank-3';

    tr.innerHTML = `
      <td><span class="rank-badge ${rankClass}">${row.rank}</span></td>
      <td><span class="bot-tag">${row.name}</span></td>
      <td><span class="points-pill">${row.points}</span></td>
      <td>${row.played}</td>
      <td><strong>${row.wins}</strong> / ${row.draws} / ${row.losses}</td>
      <td style="color: ${row.win_rate >= 50 ? 'var(--accent-green)' : 'var(--text-muted)'}; font-weight: 600;">
        ${row.win_rate}%
      </td>
      <td><span style="color: var(--p0-color); font-weight: 600;">${row.p0_wins}</span> / ${row.p0_played}</td>
      <td><span style="color: var(--p1-color); font-weight: 600;">${row.p1_wins}</span> / ${row.p1_played}</td>
      <td style="color: ${row.errors > 0 ? 'var(--accent-red)' : 'var(--text-dim)'}; font-weight: ${row.errors > 0 ? '700' : '400'};">
        ${row.errors}
      </td>
      <td>${row.avg_time_ms} ms</td>
    `;
    el.leaderboardBody.appendChild(tr);
  });
}

// Render Cross Table Matrix
function renderCrossTable(matrix, leaderboard) {
  const botNames = leaderboard.map(b => b.name);
  if (botNames.length === 0) {
    el.crossTableHead.innerHTML = '';
    el.crossTableBody.innerHTML = `<tr><td style="text-align: center; color: var(--text-dim); padding: 24px;">Chưa có dữ liệu ma trận.</td></tr>`;
    return;
  }

  // Header row
  let headHtml = '<tr><th style="min-width: 140px;">Bot \\ Đối Thủ</th>';
  botNames.forEach(name => {
    headHtml += `<th title="${name}" style="text-align: center; max-width: 90px; overflow: hidden; text-overflow: ellipsis;">${name.slice(0, 10)}</th>`;
  });
  headHtml += '<th>Tổng Điểm</th></tr>';
  el.crossTableHead.innerHTML = headHtml;

  // Body rows
  el.crossTableBody.innerHTML = '';
  botNames.forEach(botA => {
    const tr = document.createElement('tr');
    let rowHtml = `<td><span class="bot-tag">${botA}</span></td>`;
    let totalPts = 0;

    botNames.forEach(botB => {
      if (botA === botB) {
        rowHtml += `<td class="cross-cell cross-self">—</td>`;
      } else {
        const stats = (matrix[botA] && matrix[botA][botB]) || { w: 0, d: 0, l: 0, pts: 0 };
        totalPts += stats.pts;
        let colorClass = '';
        if (stats.w > stats.l) colorClass = 'cross-win';
        else if (stats.w < stats.l) colorClass = 'cross-loss';
        else if (stats.w > 0 || stats.d > 0) colorClass = 'cross-draw';

        rowHtml += `
          <td class="cross-cell ${colorClass}" title="${botA} vs ${botB}: ${stats.w}W-${stats.d}D-${stats.l}L (${stats.pts}đ)">
            <strong>${stats.pts}đ</strong><br><span style="font-size: 0.7rem; color: var(--text-dim);">${stats.w}-${stats.d}-${stats.l}</span>
          </td>
        `;
      }
    });

    rowHtml += `<td><span class="points-pill">${totalPts}</span></td>`;
    tr.innerHTML = rowHtml;
    el.crossTableBody.appendChild(tr);
  });
}

// Render Match Log Feed
function renderMatchesLog(matches) {
  el.matchesLogBody.innerHTML = '';
  if (matches.length === 0) {
    el.matchesLogBody.innerHTML = `<tr><td colspan="8" style="text-align: center; color: var(--text-dim); padding: 24px;">Chưa có trận nào hoàn thành.</td></tr>`;
    return;
  }

  matches.forEach(m => {
    const tr = document.createElement('tr');

    let outcomeText = 'Hòa (1-1)';
    let outcomeClass = 'color: #f59e0b;';
    if (m.winner === 0) {
      outcomeText = `P0 Thắng (+3)`;
      outcomeClass = 'color: var(--p0-color); font-weight: 700;';
    } else if (m.winner === 1) {
      outcomeText = `P1 Thắng (+3)`;
      outcomeClass = 'color: var(--p1-color); font-weight: 700;';
    }

    tr.innerHTML = `
      <td>#${m.id}</td>
      <td>Vòng ${m.cycle}</td>
      <td><span style="color: var(--p0-color); font-weight: 600;">${m.p0}</span></td>
      <td><span style="color: var(--p1-color); font-weight: 600;">${m.p1}</span></td>
      <td style="${outcomeClass}">${outcomeText}</td>
      <td><span style="font-size: 0.8rem; color: var(--text-muted);">${m.reason}</span></td>
      <td>${m.plies}</td>
      <td>
        <button class="btn btn-secondary btn-sm" onclick="openReplay(${m.id})">
          👁️ Replay
        </button>
      </td>
    `;
    el.matchesLogBody.appendChild(tr);
  });
}

// Visual Board Replay Modal
async function openReplay(matchId) {
  try {
    const res = await fetch(`/api/match/${matchId}/replay`);
    if (!res.ok) {
      showToast('Không tìm thấy dữ liệu replay trận này.', 'error');
      return;
    }
    const data = await res.json();
    appState.currentReplay = data.turns || [];
    appState.replayStep = 0;

    el.replayTitle.textContent = `Xem Replay Trận #${matchId}`;
    el.replaySlider.max = Math.max(0, appState.currentReplay.length - 1);
    el.replaySlider.value = 0;

    el.replayModal.classList.add('active');
    renderReplayStep(0);
  } catch (err) {
    showToast('Lỗi xem replay: ' + err.message, 'error');
  }
}

// Board Replay Rendering
function renderReplayStep(stepIdx) {
  if (!appState.currentReplay || appState.currentReplay.length === 0) return;
  stepIdx = Math.max(0, Math.min(stepIdx, appState.currentReplay.length - 1));
  appState.replayStep = stepIdx;
  el.replaySlider.value = stepIdx;

  const st = appState.currentReplay[stepIdx];
  el.replayStepLabel.textContent = `Nước đi: ${st.ply} / ${appState.currentReplay.length - 1}`;

  // Action text
  let actStr = 'Khởi đầu bàn cờ';
  if (st.action) {
    if (st.action.type === 'move') {
      actStr = `P${st.player} di chuyển đến (${st.action.to[0]}, ${st.action.to[1]}) [${st.move_time_ms || 0}ms]`;
    } else if (st.action.type === 'wall') {
      actStr = `P${st.player} đặt tường ${st.action.orientation} tại (${st.action.row}, ${st.action.col}) [${st.move_time_ms || 0}ms]`;
    } else {
      actStr = `P${st.player} ${st.action.type}`;
    }
  }

  el.replayDetails.innerHTML = `
    <div style="font-weight: 600; margin-bottom: 6px; color: ${st.player === 0 ? 'var(--p0-color)' : 'var(--p1-color)'};">
      ${actStr}
    </div>
    <div style="font-size: 0.85rem; color: var(--text-muted);">
      Tường còn lại: P0 = <strong style="color: var(--p0-color);">${st.walls_remaining ? st.walls_remaining[0] : '—'}</strong> | 
      P1 = <strong style="color: var(--p1-color);">${st.walls_remaining ? st.walls_remaining[1] : '—'}</strong>
    </div>
  `;

  // Draw 9x9 Board with SVG
  drawQuoridorSvg(st);
}

function drawQuoridorSvg(st) {
  const size = 420;
  const cellSize = 38;
  const gap = 8;
  const margin = 8;

  let svg = `<svg width="${size}" height="${size}" viewBox="0 0 ${size} ${size}" xmlns="http://www.w3.org/2000/svg">`;

  // Background
  svg += `<rect width="${size}" height="${size}" fill="#0f172a" rx="8"/>`;

  // Goal indicators
  svg += `<rect x="${margin}" y="${margin}" width="${size - margin * 2}" height="${cellSize}" fill="rgba(249, 115, 22, 0.12)" rx="4"/>`;
  svg += `<rect x="${margin}" y="${margin + 8 * (cellSize + gap)}" width="${size - margin * 2}" height="${cellSize}" fill="rgba(6, 182, 212, 0.12)" rx="4"/>`;

  // Draw 81 cells
  for (let r = 0; r < 9; r++) {
    for (let c = 0; c < 9; c++) {
      const x = margin + c * (cellSize + gap);
      const y = margin + r * (cellSize + gap);
      svg += `<rect x="${x}" y="${y}" width="${cellSize}" height="${cellSize}" fill="#1e293b" rx="4" stroke="#334155" stroke-width="1"/>`;
    }
  }

  // Draw Horizontal Walls
  if (st.walls_h) {
    st.walls_h.forEach(([r, c]) => {
      const x = margin + c * (cellSize + gap);
      const y = margin + (r + 1) * (cellSize + gap) - gap;
      const w = cellSize * 2 + gap;
      const h = gap;
      svg += `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="#fbbf24" rx="3" stroke="#d97706" stroke-width="1"/>`;
    });
  }

  // Draw Vertical Walls
  if (st.walls_v) {
    st.walls_v.forEach(([r, c]) => {
      const x = margin + (c + 1) * (cellSize + gap) - gap;
      const y = margin + r * (cellSize + gap);
      const w = gap;
      const h = cellSize * 2 + gap;
      svg += `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="#fbbf24" rx="3" stroke="#d97706" stroke-width="1"/>`;
    });
  }

  // Draw Pawns
  // P0 (Orange)
  if (st.p0_pos) {
    const cx = margin + st.p0_pos[1] * (cellSize + gap) + cellSize / 2;
    const cy = margin + st.p0_pos[0] * (cellSize + gap) + cellSize / 2;
    svg += `
      <circle cx="${cx}" cy="${cy}" r="${cellSize / 2 - 4}" fill="#f97316" stroke="#ffffff" stroke-width="2"/>
      <text x="${cx}" y="${cy + 5}" font-size="14" font-weight="bold" fill="#ffffff" text-anchor="middle">0</text>
    `;
  }

  // P1 (Cyan)
  if (st.p1_pos) {
    const cx = margin + st.p1_pos[1] * (cellSize + gap) + cellSize / 2;
    const cy = margin + st.p1_pos[0] * (cellSize + gap) + cellSize / 2;
    svg += `
      <circle cx="${cx}" cy="${cy}" r="${cellSize / 2 - 4}" fill="#06b6d4" stroke="#ffffff" stroke-width="2"/>
      <text x="${cx}" y="${cy + 5}" font-size="14" font-weight="bold" fill="#ffffff" text-anchor="middle">1</text>
    `;
  }

  svg += `</svg>`;
  el.replayBoard.innerHTML = svg;
}

// Replay Navigation Controls
function initReplayControls() {
  el.replayClose.addEventListener('click', () => {
    el.replayModal.classList.remove('active');
    stopReplayTimer();
  });

  el.replaySlider.addEventListener('input', (e) => {
    stopReplayTimer();
    renderReplayStep(parseInt(e.target.value));
  });

  el.btnReplayFirst.addEventListener('click', () => {
    stopReplayTimer();
    renderReplayStep(0);
  });

  el.btnReplayPrev.addEventListener('click', () => {
    stopReplayTimer();
    renderReplayStep(appState.replayStep - 1);
  });

  el.btnReplayNext.addEventListener('click', () => {
    stopReplayTimer();
    renderReplayStep(appState.replayStep + 1);
  });

  el.btnReplayLast.addEventListener('click', () => {
    stopReplayTimer();
    if (appState.currentReplay) {
      renderReplayStep(appState.currentReplay.length - 1);
    }
  });

  el.btnReplayPlay.addEventListener('click', () => {
    if (appState.replayTimer) {
      stopReplayTimer();
    } else {
      startReplayTimer();
    }
  });
}

function startReplayTimer() {
  el.btnReplayPlay.textContent = '⏸ Pause';
  appState.replayTimer = setInterval(() => {
    if (!appState.currentReplay || appState.replayStep >= appState.currentReplay.length - 1) {
      stopReplayTimer();
      return;
    }
    renderReplayStep(appState.replayStep + 1);
  }, 600);
}

function stopReplayTimer() {
  if (appState.replayTimer) {
    clearInterval(appState.replayTimer);
    appState.replayTimer = null;
    el.btnReplayPlay.textContent = '▶ Play';
  }
}
