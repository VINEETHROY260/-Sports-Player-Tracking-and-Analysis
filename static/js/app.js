/* Sports Person Tracking & Analytics Frontend Controller */

(() => {
  const ALLOWED_EXTS = [".mp4", ".avi", ".mov", ".mkv", ".webm"];

  const state = {
    capabilities: null,
    jobs: [],
    currentUploadJobId: null,
    activeProcessJobId: null,
    activeResultsJobId: null,
    selectedSport: "football",
    pollTimer: null,
    currentPlayers: [],
    currentUnits: { dist: "px", speed: "px/s" },
  };

  // DOM helpers
  const $ = (id) => document.getElementById(id);

  function showToast(message, type = "info") {
    const container = $("toast-container");
    const el = document.createElement("div");
    el.className = `toast ${type === "error" ? "toast-error" : type === "success" ? "toast-success" : ""}`;
    el.textContent = message;
    container.appendChild(el);
    setTimeout(() => {
      el.remove();
    }, 4200);
  }

  function formatBytes(bytes) {
    if (!bytes && bytes !== 0) return "-";
    const units = ["B", "KB", "MB", "GB"];
    let val = Number(bytes);
    let idx = 0;
    while (val >= 1024 && idx < units.length - 1) {
      val /= 1024;
      idx += 1;
    }
    return `${val.toFixed(idx === 0 ? 0 : 2)} ${units[idx]}`;
  }

  function formatTimestamp(iso) {
    if (!iso) return "-";
    const d = new Date(iso);
    return Number.isNaN(d.getTime()) ? iso : d.toLocaleString();
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }

  function switchView(viewName) {
    document.querySelectorAll(".view").forEach((el) => {
      el.classList.toggle("active", el.id === `view-${viewName}`);
    });
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === viewName);
    });
    $("sidebar").classList.remove("open");

    if (viewName === "home") {
      loadJobs();
    } else if (viewName === "results" && state.activeResultsJobId) {
      loadResults(state.activeResultsJobId);
    } else if (viewName === "downloads" && state.activeResultsJobId) {
      loadDownloads(state.activeResultsJobId);
    }
  }

  async function apiJson(url, options = {}) {
    const resp = await fetch(url, options);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(data.error || `Request failed (${resp.status})`);
    }
    return data;
  }

  // Capabilities & Hardware Status
  async function loadCapabilities() {
    try {
      const data = await apiJson("/api/health");
      state.capabilities = data.capabilities;
      const caps = data.capabilities;

      const cudaOpt = $("opt-cuda");
      if (caps.cuda_available) {
        cudaOpt.disabled = false;
        cudaOpt.textContent = `CUDA GPU (${caps.cuda_device_name || "NVIDIA"})`;
        $("hw-badge-text").textContent = `CUDA Ready · ${caps.cuda_device_name || "GPU"}`;
        $("device-hint").textContent = "CUDA GPU detected and available.";
      } else {
        cudaOpt.disabled = true;
        cudaOpt.textContent = "CUDA GPU (Unavailable on host)";
        $("hw-badge-text").textContent = "CPU Runtime Ready";
        $("device-hint").textContent = "No CUDA GPU detected; Auto uses CPU.";
      }
      $("max-upload-mb").textContent = caps.max_upload_mb || 500;
    } catch (err) {
      $("hw-badge-text").textContent = "Backend unreachable";
      showToast(err.message, "error");
    }
  }

  // Home Dashboard & Job History
  async function loadJobs() {
    try {
      const data = await apiJson("/api/jobs");
      state.jobs = data.jobs || [];
      const stats = data.stats || {};

      $("stat-total-jobs").textContent = stats.total_jobs ?? 0;
      $("stat-completed-jobs").textContent = stats.completed_jobs ?? 0;
      $("stat-total-players").textContent = stats.total_players_tracked ?? 0;
      $("stat-total-frames").textContent = stats.total_frames_processed ?? 0;

      renderJobsTable();
      populateCompletedJobSelects();
    } catch (err) {
      showToast(`Failed to load jobs: ${err.message}`, "error");
    }
  }

  function renderJobsTable() {
    const tbody = $("recent-jobs-tbody");
    if (!state.jobs.length) {
      tbody.innerHTML =
        '<tr><td colspan="7" class="empty-cell">No processing jobs yet. Upload a sports video to begin.</td></tr>';
      return;
    }

    tbody.innerHTML = state.jobs
      .map((job) => {
        const frames =
          job.summary_meta?.frames_processed ??
          job.progress?.frames_processed ??
          0;
        const players =
          job.summary_meta?.total_unique_players ??
          job.progress?.unique_players ??
          "-";

        let actionBtns = "";
        if (job.status === "completed") {
          actionBtns += `<button class="btn btn-primary btn-sm" data-action="open-results" data-job="${escapeHtml(job.job_id)}">Results</button>`;
        } else if (["queued", "processing", "cancelling"].includes(job.status)) {
          actionBtns += `<button class="btn btn-secondary btn-sm" data-action="watch-job" data-job="${escapeHtml(job.job_id)}">Monitor</button>`;
        } else if (job.status === "uploaded" || job.status === "failed" || job.status === "cancelled") {
          actionBtns += `<button class="btn btn-secondary btn-sm" data-action="reconfigure" data-job="${escapeHtml(job.job_id)}">Configure</button>`;
        }
        actionBtns += `<button class="btn btn-danger btn-sm" data-action="delete-job" data-job="${escapeHtml(job.job_id)}">Delete</button>`;

        return `
          <tr>
            <td><strong>${escapeHtml(job.original_filename)}</strong></td>
            <td>${escapeHtml(job.selected_sport)}</td>
            <td><span class="status-pill status-${escapeHtml(job.status)}">${escapeHtml(job.status)}</span></td>
            <td>${frames}</td>
            <td>${players}</td>
            <td>${escapeHtml(formatTimestamp(job.upload_timestamp))}</td>
            <td><div class="action-row">${actionBtns}</div></td>
          </tr>
        `;
      })
      .join("");
  }

  function populateCompletedJobSelects() {
    const completed = state.jobs.filter((j) => j.status === "completed");
    if (!state.activeResultsJobId && completed.length > 0) {
      state.activeResultsJobId = completed[0].job_id;
    }

    const optsHtml = completed.length
      ? completed
          .map(
            (j) =>
              `<option value="${escapeHtml(j.job_id)}">${escapeHtml(j.original_filename)} (${escapeHtml(j.selected_sport)})</option>`
          )
          .join("")
      : '<option value="">No completed jobs</option>';

    $("results-job-select").innerHTML = optsHtml;
    $("downloads-job-select").innerHTML = optsHtml;

    if (state.activeResultsJobId && completed.some((j) => j.job_id === state.activeResultsJobId)) {
      $("results-job-select").value = state.activeResultsJobId;
      $("downloads-job-select").value = state.activeResultsJobId;
    }
  }

  // Video Upload Flow
  function validateLocalFile(file) {
    if (!file) return "Please choose a video file.";
    const dotIdx = file.name.lastIndexOf(".");
    const ext = dotIdx >= 0 ? file.name.slice(dotIdx).toLowerCase() : "";
    if (!ALLOWED_EXTS.includes(ext)) {
      return `Unsupported format '${ext || "unknown"}'. Allowed: ${ALLOWED_EXTS.join(", ").toUpperCase()}.`;
    }
    const maxBytes = (state.capabilities?.max_upload_mb || 500) * 1024 * 1024;
    if (file.size > maxBytes) {
      return `File exceeds maximum size of ${state.capabilities?.max_upload_mb || 500} MB.`;
    }
    if (file.size === 0) {
      return "Selected file is empty.";
    }
    return null;
  }

  function uploadVideoFile(file) {
    const errBox = $("upload-error-box");
    const okBox = $("upload-success-box");
    errBox.classList.add("hidden");
    okBox.classList.add("hidden");

    const localErr = validateLocalFile(file);
    if (localErr) {
      errBox.textContent = localErr;
      errBox.classList.remove("hidden");
      showToast(localErr, "error");
      return;
    }

    $("upload-progress-wrap").classList.remove("hidden");
    $("upload-progress-bar").style.width = "0%";
    $("upload-percent-label").textContent = "0%";
    $("upload-status-label").textContent = `Uploading ${file.name}...`;
    $("start-processing-btn").disabled = true;

    const formData = new FormData();
    formData.append("video", file);

    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/upload", true);

    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable) {
        const pct = Math.round((ev.loaded / ev.total) * 100);
        $("upload-progress-bar").style.width = `${pct}%`;
        $("upload-percent-label").textContent = `${pct}%`;
      }
    };

    xhr.onload = () => {
      let data = {};
      try {
        data = JSON.parse(xhr.responseText);
      } catch (_e) {
        data = {};
      }
      if (xhr.status >= 200 && xhr.status < 300 && data.job) {
        applyUploadedJob(data.job);
        okBox.textContent = `Uploaded '${data.job.original_filename}' successfully. Ready to configure and process.`;
        okBox.classList.remove("hidden");
        showToast("Video uploaded and validated.", "success");
        loadJobs();
      } else {
        const msg = data.error || `Upload failed (HTTP ${xhr.status}).`;
        errBox.textContent = msg;
        errBox.classList.remove("hidden");
        $("upload-progress-wrap").classList.add("hidden");
        showToast(msg, "error");
      }
    };

    xhr.onerror = () => {
      const msg = "Network error while uploading video.";
      errBox.textContent = msg;
      errBox.classList.remove("hidden");
      $("upload-progress-wrap").classList.add("hidden");
      showToast(msg, "error");
    };

    xhr.send(formData);
  }

  function applyUploadedJob(job) {
    state.currentUploadJobId = job.job_id;
    const info = job.video_info || {};
    $("meta-filename").textContent = job.original_filename;
    $("meta-filesize").textContent = formatBytes(job.file_size);
    $("meta-format").textContent = (job.file_format || "").toUpperCase();
    $("meta-resolution").textContent =
      info.width && info.height ? `${info.width} x ${info.height}` : "-";
    $("meta-fps").textContent = info.fps ? `${info.fps} FPS` : "-";
    $("meta-duration").textContent =
      info.duration_sec !== null && info.duration_sec !== undefined
        ? `${info.duration_sec}s`
        : "-";

    const previewVideo = $("upload-preview-video");
    previewVideo.src = job.preview_url;
    previewVideo.load();

    $("uploaded-meta-card").classList.remove("hidden");
    $("start-processing-btn").disabled = false;
  }

  // Processing Launch & Polling
  async function handleStartProcessing(e) {
    e.preventDefault();
    const errBox = $("process-error-box");
    errBox.classList.add("hidden");

    if (!state.currentUploadJobId) {
      errBox.textContent = "Please upload a video first.";
      errBox.classList.remove("hidden");
      return;
    }

    const maxFramesRaw = $("cfg-max-frames").value.trim();
    const resizeRaw = $("cfg-resize").value;
    const payload = {
      job_id: state.currentUploadJobId,
      sport: state.selectedSport,
      settings: {
        model_path: $("cfg-model").value,
        device: $("cfg-device").value,
        reid_enabled: $("cfg-reid").checked,
        cmc_enabled: $("cfg-cmc").checked,
        team_classification: $("cfg-teams-enabled").checked,
        num_teams: Number($("cfg-num-teams").value),
        conf_thresh: Number($("cfg-conf").value),
        frame_skip: Number($("cfg-frame-skip").value),
        resize_width: resizeRaw ? Number(resizeRaw) : null,
        max_frames: maxFramesRaw ? Number(maxFramesRaw) : null,
      },
    };

    $("start-processing-btn").disabled = true;
    try {
      const data = await apiJson("/api/process", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      state.activeProcessJobId = data.job.job_id;
      showToast("Tracking job queued.", "success");
      switchView("processing");
      startPollingJob(data.job.job_id);
    } catch (err) {
      errBox.textContent = err.message;
      errBox.classList.remove("hidden");
      $("start-processing-btn").disabled = false;
      showToast(err.message, "error");
    }
  }

  function startPollingJob(jobId) {
    if (state.pollTimer) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
    }
    state.activeProcessJobId = jobId;
    pollJobOnce(jobId);
    state.pollTimer = setInterval(() => pollJobOnce(jobId), 1000);
  }

  async function pollJobOnce(jobId) {
    try {
      const data = await apiJson(`/api/status/${jobId}`);
      const job = data.job;
      updateProcessingView(job);

      if (["completed", "failed", "cancelled"].includes(job.status)) {
        if (state.pollTimer) {
          clearInterval(state.pollTimer);
          state.pollTimer = null;
        }
        loadJobs();
        if (job.status === "completed") {
          state.activeResultsJobId = job.job_id;
          showToast("Video processing completed!", "success");
        } else if (job.status === "failed") {
          showToast(`Job failed: ${job.error_message || "Unknown error"}`, "error");
        }
      }
    } catch (err) {
      if (state.pollTimer) {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
      }
      showToast(err.message, "error");
    }
  }

  function updateProcessingView(job) {
    const prog = job.progress || {};
    $("proc-filename").textContent = job.original_filename;
    $("proc-job-meta").textContent = `Job ID: ${job.job_id} · Sport: ${job.selected_sport} · Model: ${job.settings?.model_path || "yolo11m.pt"}`;

    const pill = $("proc-status-pill");
    pill.textContent = job.status;
    pill.className = `status-pill status-${job.status}`;

    const pct = Number(prog.percent || 0);
    $("proc-progress-bar").style.width = `${pct}%`;
    $("proc-percent-label").textContent = `${pct.toFixed(1)}%`;

    const stageNames = {
      uploaded: "Uploaded, waiting to start",
      queued: "Queued for worker...",
      loading_models: "Loading YOLO11 & ResNet50 weights...",
      tracking: "Detecting & tracking players frame-by-frame...",
      encoding_video: "Encoding browser-compatible H.264 video...",
      completed: "Processing complete!",
      cancelled: "Processing cancelled.",
    };
    $("proc-stage-label").textContent = stageNames[prog.stage] || prog.stage || job.status;

    const totalStr = prog.total_frames ? ` / ${prog.total_frames}` : "";
    $("proc-frames").textContent = `${prog.frames_processed ?? 0}${totalStr}`;
    $("proc-fps").textContent = Number(prog.processing_fps || 0).toFixed(1);
    $("proc-active-tracks").textContent = prog.active_tracks ?? 0;
    $("proc-unique-players").textContent = prog.unique_players ?? 0;

    const isActive = ["queued", "processing"].includes(job.status);
    $("cancel-job-btn").disabled = !isActive;
    $("goto-results-btn").classList.toggle("hidden", job.status !== "completed");

    const errBox = $("proc-error-box");
    const okBox = $("proc-success-box");
    if (job.status === "failed" || job.status === "cancelled") {
      errBox.textContent = job.error_message || `Job ${job.status}.`;
      errBox.classList.remove("hidden");
      okBox.classList.add("hidden");
    } else if (job.status === "completed") {
      errBox.classList.add("hidden");
      okBox.textContent = "Tracking finished! Open the Results Dashboard or Download Center.";
      okBox.classList.remove("hidden");
    } else {
      errBox.classList.add("hidden");
      okBox.classList.add("hidden");
    }
  }

  // Results & Charts
  async function loadResults(jobId) {
    if (!jobId) return;
    state.activeResultsJobId = jobId;
    try {
      const data = await apiJson(`/api/results/${jobId}`);
      renderResultsDashboard(data);
      renderDownloadCenter(data);
    } catch (err) {
      $("results-empty-state").classList.remove("hidden");
      $("results-content").classList.add("hidden");
      showToast(err.message, "error");
    }
  }

  async function loadDownloads(jobId) {
    if (!jobId) return;
    state.activeResultsJobId = jobId;
    try {
      const data = await apiJson(`/api/results/${jobId}`);
      renderDownloadCenter(data);
    } catch (err) {
      $("downloads-empty-state").classList.remove("hidden");
      $("downloads-content").classList.add("hidden");
      showToast(err.message, "error");
    }
  }

  function renderResultsDashboard(data) {
    $("results-empty-state").classList.add("hidden");
    $("results-content").classList.remove("hidden");

    const job = data.job;
    const summary = data.summary || {};
    const distUnit = summary.distance_unit || "px";
    const speedUnit = summary.speed_unit || "px/s";
    state.currentUnits = { dist: distUnit, speed: speedUnit };

    $("res-subtitle").textContent = `${job.original_filename} · Sport: ${job.selected_sport} · Model: ${job.settings?.model_path || "yolo11m.pt"}`;
    $("res-unique-ids").textContent = summary.total_unique_players ?? 0;
    $("res-frames").textContent = data.frames_processed ?? 0;
    $("res-fps").textContent = Number(data.avg_processing_fps || 0).toFixed(1);
    $("res-detections").textContent = data.total_detections ?? 0;
    $("res-sport-badge").textContent = job.selected_sport.toUpperCase();
    $("res-dist-unit").textContent = distUnit;
    $("res-speed-unit").textContent = speedUnit;

    $("th-dist").textContent = `Distance (${distUnit})`;
    $("th-avg-spd").textContent = `Avg Speed (${speedUnit})`;
    $("th-max-spd").textContent = `Max Speed (${speedUnit})`;

    const videoEl = $("res-video-player");
    if (data.video_url) {
      videoEl.src = data.video_url;
      videoEl.load();
    }

    // Team summary
    const teams = data.teams || [];
    if (teams.length > 0) {
      $("res-team-section").classList.remove("hidden");
      $("res-team-cards").innerHTML = teams
        .map(
          (t) => `
          <div class="team-mini-card">
            <strong>${escapeHtml(t.label)}</strong>
            <div>Players: ${t.player_count}</div>
            <div>Total Dist: ${t.total_distance} ${escapeHtml(distUnit)}</div>
            <div>Avg Speed: ${t.avg_speed} ${escapeHtml(speedUnit)}</div>
          </div>
        `
        )
        .join("");
    } else {
      $("res-team-section").classList.add("hidden");
    }

    const players = Object.values(summary.players || {});
    state.currentPlayers = players;
    renderPlayersTable(players);

    // Draw Canvas Charts from real data
    requestAnimationFrame(() => {
      drawTimelineChart($("chart-timeline"), data.timeline || []);
      drawDistanceChart($("chart-distance"), players, distUnit);
      drawSpeedChart($("chart-speed"), players, speedUnit);
    });

    // Heatmaps
    const heatmaps = data.downloads?.heatmaps || [];
    const allHm = heatmaps.find((h) => h.filename === "heatmap_all.png");
    const indivHms = heatmaps.filter((h) => h.filename !== "heatmap_all.png");

    $("heatmap-all-wrap").innerHTML = allHm
      ? `<img src="${escapeHtml(allHm.view_url)}" alt="All Players Spatial Heatmap" loading="lazy" />`
      : '<p class="form-hint">All-player heatmap was not generated (no detections).</p>';

    $("heatmap-grid").innerHTML = indivHms
      .map(
        (hm) => `
        <div class="heatmap-card">
          <img src="${escapeHtml(hm.view_url)}" alt="${escapeHtml(hm.filename)}" loading="lazy" />
          <div class="heatmap-card-foot">
            <span>${escapeHtml(hm.filename)}</span>
            <a class="btn btn-secondary btn-sm" href="${escapeHtml(hm.download_url)}">PNG</a>
          </div>
        </div>
      `
      )
      .join("");
  }

  function renderPlayersTable(players) {
    const query = $("player-search").value.trim().toLowerCase();
    const distKey = `distance_${state.currentUnits.dist}`;
    const spdSuffix = state.currentUnits.speed.replace("/", "_per_");
    const avgKey = `avg_speed_${spdSuffix}`;
    const maxKey = `max_speed_${spdSuffix}`;

    const filtered = players.filter((p) => {
      if (!query) return true;
      const idStr = `id ${p.track_id}`;
      const teamStr = p.team_id !== null && p.team_id !== undefined ? `team ${p.team_id + 1}` : "unassigned";
      return idStr.includes(query) || String(p.track_id).includes(query) || teamStr.includes(query);
    });

    const tbody = $("players-stats-tbody");
    if (!filtered.length) {
      tbody.innerHTML = '<tr><td colspan="7" class="empty-cell">No matching player tracks found.</td></tr>';
      return;
    }

    tbody.innerHTML = filtered
      .map((p) => {
        const teamLabel =
          p.team_id !== null && p.team_id !== undefined
            ? `Team ${Number(p.team_id) + 1}`
            : "-";
        return `
          <tr>
            <td><strong>#${p.track_id}</strong></td>
            <td>${escapeHtml(teamLabel)}</td>
            <td>${p.frames_seen}</td>
            <td>${Number(p.time_on_screen_sec || 0).toFixed(2)}</td>
            <td>${Number(p[distKey] || 0).toFixed(2)}</td>
            <td>${Number(p[avgKey] || 0).toFixed(2)}</td>
            <td>${Number(p[maxKey] || 0).toFixed(2)}</td>
          </tr>
        `;
      })
      .join("");
  }

  function renderDownloadCenter(data) {
    $("downloads-empty-state").classList.add("hidden");
    $("downloads-content").classList.remove("hidden");

    const dl = data.downloads || {};
    const primaryItems = [
      {
        title: "Annotated MP4 Video",
        desc: "Processed video with bounding boxes, IDs, motion trails, and FPS HUD.",
        url: dl.video,
        btn: "Download annotated.mp4",
      },
      {
        title: "Player Tracking CSV",
        desc: "Frame-by-frame detections: frame, id, x1, y1, x2, y2, conf, team.",
        url: dl.csv,
        btn: "Download tracks.csv",
      },
      {
        title: "MOTChallenge TXT",
        desc: "Standard MOT evaluation format compatible with evaluate.py.",
        url: dl.mot,
        btn: "Download tracks_mot.txt",
      },
      {
        title: "Analytics JSON",
        desc: "Structured per-player distance, speed, frames seen, and summary metadata.",
        url: dl.json,
        btn: "Download stats.json",
      },
    ];

    $("primary-downloads-grid").innerHTML = primaryItems
      .map(
        (item) => `
        <div class="download-card">
          <div>
            <h3>${escapeHtml(item.title)}</h3>
            <p>${escapeHtml(item.desc)}</p>
          </div>
          ${
            item.url
              ? `<a class="btn btn-primary" href="${escapeHtml(item.url)}">${escapeHtml(item.btn)}</a>`
              : '<button class="btn btn-secondary" disabled>Not Generated</button>'
          }
        </div>
      `
      )
      .join("");

    const heatmaps = dl.heatmaps || [];
    $("dl-heatmap-count").textContent = `${heatmaps.length} files`;
    $("dl-heatmaps-grid").innerHTML = heatmaps.length
      ? heatmaps
          .map(
            (hm) => `
          <div class="heatmap-card">
            <img src="${escapeHtml(hm.view_url)}" alt="${escapeHtml(hm.filename)}" loading="lazy" />
            <div class="heatmap-card-foot">
              <span>${escapeHtml(hm.filename)}</span>
              <a class="btn btn-primary btn-sm" href="${escapeHtml(hm.download_url)}">Download</a>
            </div>
          </div>
        `
          )
          .join("")
      : '<p class="form-hint">No heatmap PNGs available for this job.</p>';
  }

  // Zero-Dependency HiDPI Canvas Charts
  function prepareCanvas(canvas) {
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(300, Math.floor(rect.width));
    const h = Math.max(220, Math.floor(rect.height));
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }

  function drawEmptyChart(ctx, w, h, msg) {
    ctx.fillStyle = "#64748b";
    ctx.font = "13px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(msg, w / 2, h / 2);
  }

  function drawTimelineChart(canvas, timeline) {
    const { ctx, w, h } = prepareCanvas(canvas);
    if (!timeline.length) {
      drawEmptyChart(ctx, w, h, "No timeline detections recorded.");
      return;
    }

    const pad = { top: 20, right: 18, bottom: 32, left: 40 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;
    const maxY = Math.max(1, ...timeline.map((p) => p.active_players));
    const minF = timeline[0].frame;
    const maxF = Math.max(minF + 1, timeline[timeline.length - 1].frame);

    // Grid
    ctx.strokeStyle = "#243147";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px sans-serif";
    ctx.textAlign = "right";
    for (let i = 0; i <= 4; i += 1) {
      const y = pad.top + (ph * i) / 4;
      const val = Math.round(maxY * (1 - i / 4));
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(w - pad.right, y);
      ctx.stroke();
      ctx.fillText(String(val), pad.left - 6, y + 4);
    }

    // Area + Line
    const pts = timeline.map((p) => ({
      x: pad.left + ((p.frame - minF) / (maxF - minF)) * pw,
      y: pad.top + ph - (p.active_players / maxY) * ph,
    }));

    const grad = ctx.createLinearGradient(0, pad.top, 0, pad.top + ph);
    grad.addColorStop(0, "rgba(56, 189, 248, 0.35)");
    grad.addColorStop(1, "rgba(56, 189, 248, 0.0)");
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pad.top + ph);
    pts.forEach((pt) => ctx.lineTo(pt.x, pt.y));
    ctx.lineTo(pts[pts.length - 1].x, pad.top + ph);
    ctx.closePath();
    ctx.fillStyle = grad;
    ctx.fill();

    ctx.beginPath();
    pts.forEach((pt, idx) => (idx === 0 ? ctx.moveTo(pt.x, pt.y) : ctx.lineTo(pt.x, pt.y)));
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    ctx.stroke();

    ctx.fillStyle = "#94a3b8";
    ctx.textAlign = "center";
    ctx.fillText(`Frame ${minF}`, pad.left + 28, h - 10);
    ctx.fillText(`Frame ${maxF}`, w - pad.right - 32, h - 10);
  }

  function drawDistanceChart(canvas, players, distUnit) {
    const { ctx, w, h } = prepareCanvas(canvas);
    const key = `distance_${distUnit}`;
    const top = [...players]
      .sort((a, b) => Number(b[key] || 0) - Number(a[key] || 0))
      .slice(0, 8);
    if (!top.length) {
      drawEmptyChart(ctx, w, h, "No player distance data available.");
      return;
    }

    const pad = { top: 16, right: 20, bottom: 32, left: 42 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;
    const maxVal = Math.max(1, ...top.map((p) => Number(p[key] || 0)));
    const barW = Math.max(14, (pw / top.length) * 0.6);
    const step = pw / top.length;

    top.forEach((p, idx) => {
      const val = Number(p[key] || 0);
      const bh = (val / maxVal) * ph;
      const x = pad.left + idx * step + (step - barW) / 2;
      const y = pad.top + ph - bh;

      ctx.fillStyle = "#10b981";
      ctx.fillRect(x, y, barW, bh);

      ctx.fillStyle = "#e8eef8";
      ctx.font = "11px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(`#${p.track_id}`, x + barW / 2, h - 10);
      ctx.fillStyle = "#94a3b8";
      ctx.fillText(Math.round(val).toString(), x + barW / 2, Math.max(12, y - 4));
    });
  }

  function drawSpeedChart(canvas, players, speedUnit) {
    const { ctx, w, h } = prepareCanvas(canvas);
    const suffix = speedUnit.replace("/", "_per_");
    const avgKey = `avg_speed_${suffix}`;
    const maxKey = `max_speed_${suffix}`;
    const top = [...players]
      .sort((a, b) => Number(b.frames_seen || 0) - Number(a.frames_seen || 0))
      .slice(0, 8);
    if (!top.length) {
      drawEmptyChart(ctx, w, h, "No player speed data available.");
      return;
    }

    const pad = { top: 24, right: 20, bottom: 32, left: 42 };
    const pw = w - pad.left - pad.right;
    const ph = h - pad.top - pad.bottom;
    const maxVal = Math.max(1, ...top.map((p) => Number(p[maxKey] || 0)));
    const step = pw / top.length;
    const barW = Math.max(8, (step * 0.7) / 2);

    // Legend
    ctx.font = "11px sans-serif";
    ctx.fillStyle = "#38bdf8";
    ctx.fillRect(pad.left, 6, 10, 10);
    ctx.fillStyle = "#94a3b8";
    ctx.textAlign = "left";
    ctx.fillText("Avg", pad.left + 14, 15);
    ctx.fillStyle = "#f59e0b";
    ctx.fillRect(pad.left + 50, 6, 10, 10);
    ctx.fillStyle = "#94a3b8";
    ctx.fillText("Max", pad.left + 64, 15);

    top.forEach((p, idx) => {
      const avgV = Number(p[avgKey] || 0);
      const maxV = Number(p[maxKey] || 0);
      const cx = pad.left + idx * step + step / 2;

      const h1 = (avgV / maxVal) * ph;
      const h2 = (maxV / maxVal) * ph;

      ctx.fillStyle = "#38bdf8";
      ctx.fillRect(cx - barW - 1, pad.top + ph - h1, barW, h1);

      ctx.fillStyle = "#f59e0b";
      ctx.fillRect(cx + 1, pad.top + ph - h2, barW, h2);

      ctx.fillStyle = "#e8eef8";
      ctx.textAlign = "center";
      ctx.fillText(`#${p.track_id}`, cx, h - 10);
    });
  }

  // Event Binding
  function initEvents() {
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });

    $("menu-toggle").addEventListener("click", () => {
      $("sidebar").classList.toggle("open");
    });

    $("hero-upload-btn").addEventListener("click", () => switchView("upload"));
    $("hero-refresh-btn").addEventListener("click", loadJobs);

    // Dropzone & Browse
    const dropzone = $("dropzone");
    const fileInput = $("video-file-input");

    $("browse-file-btn").addEventListener("click", (e) => {
      e.stopPropagation();
      fileInput.click();
    });
    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fileInput.click();
      }
    });
    fileInput.addEventListener("change", () => {
      if (fileInput.files.length > 0) {
        uploadVideoFile(fileInput.files[0]);
      }
    });

    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
    dropzone.addEventListener("dragleave", () => {
      dropzone.classList.remove("dragover");
    });
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      if (e.dataTransfer.files.length > 0) {
        uploadVideoFile(e.dataTransfer.files[0]);
      }
    });

    // Sport chips
    document.querySelectorAll(".sport-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        document.querySelectorAll(".sport-chip").forEach((c) => c.classList.remove("active"));
        chip.classList.add("active");
        state.selectedSport = chip.dataset.sport;
        const notes = state.capabilities?.sports?.[state.selectedSport]?.notes;
        if (notes) $("sport-note").textContent = notes;
      });
    });

    // Config toggles
    $("cfg-teams-enabled").addEventListener("change", (e) => {
      $("num-teams-group").classList.toggle("hidden", !e.target.checked);
    });
    $("cfg-conf").addEventListener("input", (e) => {
      $("cfg-conf-val").textContent = Number(e.target.value).toFixed(2);
    });
    $("config-form").addEventListener("submit", handleStartProcessing);

    // Recent jobs actions delegation
    $("recent-jobs-tbody").addEventListener("click", async (e) => {
      const btn = e.target.closest("button[data-action]");
      if (!btn) return;
      const action = btn.dataset.action;
      const jobId = btn.dataset.job;

      if (action === "open-results") {
        state.activeResultsJobId = jobId;
        switchView("results");
      } else if (action === "watch-job") {
        switchView("processing");
        startPollingJob(jobId);
      } else if (action === "reconfigure") {
        const job = state.jobs.find((j) => j.job_id === jobId);
        if (job) {
          applyUploadedJob(job);
          switchView("upload");
        }
      } else if (action === "delete-job") {
        try {
          await apiJson(`/api/jobs/${jobId}`, { method: "DELETE" });
          if (state.activeResultsJobId === jobId) state.activeResultsJobId = null;
          if (state.currentUploadJobId === jobId) state.currentUploadJobId = null;
          showToast("Job and output files deleted.", "success");
          loadJobs();
        } catch (err) {
          showToast(err.message, "error");
        }
      }
    });

    // Cancel & Results buttons
    $("cancel-job-btn").addEventListener("click", async () => {
      if (!state.activeProcessJobId) return;
      try {
        await apiJson(`/api/jobs/${state.activeProcessJobId}/cancel`, { method: "POST" });
        showToast("Cancellation requested.", "info");
        pollJobOnce(state.activeProcessJobId);
      } catch (err) {
        showToast(err.message, "error");
      }
    });

    $("goto-results-btn").addEventListener("click", () => {
      if (state.activeProcessJobId) {
        state.activeResultsJobId = state.activeProcessJobId;
        switchView("results");
      }
    });

    $("res-goto-downloads-btn").addEventListener("click", () => {
      switchView("downloads");
    });

    $("results-job-select").addEventListener("change", (e) => {
      if (e.target.value) loadResults(e.target.value);
    });
    $("downloads-job-select").addEventListener("change", (e) => {
      if (e.target.value) loadDownloads(e.target.value);
    });

    $("player-search").addEventListener("input", () => {
      renderPlayersTable(state.currentPlayers);
    });
  }

  // Boot
  window.addEventListener("DOMContentLoaded", async () => {
    initEvents();
    await loadCapabilities();
    await loadJobs();
  });
})();
