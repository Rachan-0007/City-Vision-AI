/* CityVision AI – Smart City Traffic Command Center Controller */

const DEFAULT_RENDER_API_BASE = "https://city-vision-ai.onrender.com";

function resolveApiBase() {
    if (typeof window !== "undefined") {
        const configured = window.CITYVISION_API_BASE;
        if (configured && String(configured).trim()) {
            return String(configured).trim().replace(/\/+$/, "");
        }
        const host = window.location && window.location.hostname ? window.location.hostname : "";
        if (host.endsWith(".vercel.app")) {
            return DEFAULT_RENDER_API_BASE;
        }
    }
    return "";
}

const API_BASE = resolveApiBase();

function apiUrl(path) {
    if (!API_BASE) return path;
    return `${API_BASE}${path.startsWith("/") ? path : `/${path}`}`;
}

const CAMERA_IDS = ["CAM-01", "CAM-02", "CAM-03"];
const CAMERA_SHORT_NAMES = {
    "CAM-01": "MG Road",
    "CAM-02": "Silk Board",
    "CAM-03": "Indiranagar",
};
const CATEGORY_LABELS = ["Car", "Bike", "Bus", "Truck", "Auto-Rickshaw"];
const CATEGORY_KEYS = ["car", "bike", "bus", "truck", "auto_rickshaw"];

let densityTrendChart = null;
let categoryChart = null;
let cachedPlates = [];
let lastPlatesSignature = "";
let lastDistSignature = "";
const animatedValueFrames = new WeakMap();

function animateNumericValue(el, nextValue) {
    if (!el) return;
    const target = Number(nextValue);
    if (!Number.isFinite(target)) {
        el.textContent = "--";
        return;
    }

    const prevText = (el.textContent || "").replace(/,/g, "").trim();
    const start = /^\d+$/.test(prevText) ? Number(prevText) : target;

    if (start === target) {
        el.textContent = target.toLocaleString();
        return;
    }

    const prevRaf = animatedValueFrames.get(el);
    if (prevRaf) {
        cancelAnimationFrame(prevRaf);
    }

    const duration = 320;
    const startTime = performance.now();

    function step(now) {
        const progress = Math.min(1, (now - startTime) / duration);
        const eased = 1 - Math.pow(1 - progress, 3);
        const current = Math.round(start + (target - start) * eased);
        el.textContent = current.toLocaleString();
        if (progress < 1) {
            animatedValueFrames.set(el, requestAnimationFrame(step));
        } else {
            animatedValueFrames.delete(el);
        }
    }

    animatedValueFrames.set(el, requestAnimationFrame(step));
}

function initClock() {
    const dateEl = document.getElementById("clock-date");
    const timeEl = document.getElementById("clock-time");
    if (!dateEl || !timeEl) return;

    function updateClock() {
        const now = new Date();
        dateEl.textContent = now.toLocaleDateString(undefined, {
            weekday: "short",
            year: "numeric",
            month: "short",
            day: "2-digit",
        });
        timeEl.textContent = now.toLocaleTimeString(undefined, {
            hour12: false,
            hour: "2-digit",
            minute: "2-digit",
            second: "2-digit",
        });
    }

    updateClock();
    setInterval(updateClock, 1000);
}

function initSidebarNavigation() {
    const shell = document.getElementById("app-shell");
    const collapseBtn = document.getElementById("sidebar-collapse-btn");
    const mobileBtn = document.getElementById("mobile-menu-btn");
    const backdrop = document.getElementById("sidebar-backdrop");
    const navItems = Array.from(document.querySelectorAll(".nav-item[data-nav-target]"));

    try {
        if (shell && localStorage.getItem("cv_sidebar_collapsed") === "true") {
            shell.classList.add("sidebar-collapsed");
            if (collapseBtn) collapseBtn.setAttribute("aria-expanded", "false");
        }
    } catch (_) {
        // Ignore storage errors in restricted contexts
    }

    if (collapseBtn && shell) {
        collapseBtn.addEventListener("click", () => {
            const collapsed = shell.classList.toggle("sidebar-collapsed");
            collapseBtn.setAttribute("aria-expanded", String(!collapsed));
            try {
                localStorage.setItem("cv_sidebar_collapsed", String(collapsed));
            } catch (_) {
                // Ignore storage errors in restricted contexts
            }
        });
    }

    function setMobileOpen(open) {
        if (!shell || !backdrop) return;
        shell.classList.toggle("mobile-nav-open", open);
        backdrop.classList.toggle("hidden", !open);
    }

    if (mobileBtn) {
        mobileBtn.addEventListener("click", () => {
            const isOpen = shell && shell.classList.contains("mobile-nav-open");
            setMobileOpen(!isOpen);
        });
    }

    if (backdrop) {
        backdrop.addEventListener("click", () => setMobileOpen(false));
    }

    function setActiveNav(targetId) {
        navItems.forEach((n) => {
            const isActive = n.dataset.navTarget === targetId;
            n.classList.toggle("active", isActive);
            if (isActive) {
                n.setAttribute("aria-current", "true");
            } else {
                n.removeAttribute("aria-current");
            }
        });
    }

    navItems.forEach((item) => {
        item.addEventListener("click", (evt) => {
            const targetId = item.dataset.navTarget;
            const targetEl = targetId ? document.getElementById(targetId) : null;
            if (targetEl) {
                evt.preventDefault();
                targetEl.scrollIntoView({ behavior: "smooth", block: "start" });
            }
            setActiveNav(targetId);
            setMobileOpen(false);
        });
    });

    const sectionIds = [
        "section-overview",
        "section-cameras",
        "section-analytics",
        "section-anpr",
        "vehicle-search-section",
        "section-system-status",
    ];
    const sections = sectionIds
        .map((id) => document.getElementById(id))
        .filter(Boolean);

    if ("IntersectionObserver" in window && sections.length > 0) {
        const observer = new IntersectionObserver(
            (entries) => {
                const visible = entries
                    .filter((e) => e.isIntersecting)
                    .sort((a, b) => b.intersectionRatio - a.intersectionRatio)[0];
                if (!visible) return;
                setActiveNav(visible.target.id);
            },
            { rootMargin: "-22% 0px -55% 0px", threshold: [0.1, 0.35] }
        );

        sections.forEach((sec) => observer.observe(sec));

        window.addEventListener(
            "scroll",
            () => {
                const nearBottom =
                    window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 40;
                if (nearBottom) {
                    setActiveNav("section-system-status");
                }
            },
            { passive: true }
        );
    }
}

function syncFullscreenIcons() {
    document.querySelectorAll(".btn-fullscreen[data-fullscreen-target]").forEach((btn) => {
        const targetId = btn.dataset.fullscreenTarget;
        const card = targetId ? document.getElementById(targetId) : null;
        if (!card) return;
        const isExpanded =
            document.fullscreenElement === card || card.classList.contains("is-theater");
        const expandIcon = btn.querySelector(".icon-expand");
        const compressIcon = btn.querySelector(".icon-compress");
        if (expandIcon) expandIcon.classList.toggle("hidden", isExpanded);
        if (compressIcon) compressIcon.classList.toggle("hidden", !isExpanded);
    });
}

function initFullscreenButtons() {
    document.querySelectorAll(".btn-fullscreen[data-fullscreen-target]").forEach((btn) => {
        btn.addEventListener("click", async () => {
            const targetId = btn.dataset.fullscreenTarget;
            const card = targetId ? document.getElementById(targetId) : null;
            if (!card) return;

            if (card.classList.contains("is-theater")) {
                card.classList.remove("is-theater");
                syncFullscreenIcons();
                return;
            }

            try {
                if (document.fullscreenElement === card) {
                    await document.exitFullscreen();
                } else if (card.requestFullscreen) {
                    await card.requestFullscreen();
                } else {
                    card.classList.add("is-theater");
                }
            } catch (_) {
                card.classList.toggle("is-theater");
            }
            syncFullscreenIcons();
        });
    });

    document.addEventListener("fullscreenchange", syncFullscreenIcons);
    document.addEventListener("keydown", (evt) => {
        if (evt.key === "Escape") {
            document.querySelectorAll(".camera-card.is-theater").forEach((card) => {
                card.classList.remove("is-theater");
            });
            syncFullscreenIcons();
        }
    });
}

const videoFeedControllers = new Map();

function initVideoFeeds() {
    CAMERA_IDS.forEach((camId) => {
        const img = document.getElementById(`feed-${camId}`);
        const wrap = document.getElementById(`video-wrap-${camId}`);
        if (!img || !wrap) return;

        const streamBase = apiUrl(`/video_feed/${camId}`);
        const frameBase = apiUrl(`/api/frame/${camId}`);

        const state = {
            errorCount: 0,
            mode: "mjpeg",
            mjpegLoaded: false,
            retryTimer: null,
            watchdogTimer: null,
            snapshotTimer: null,
            lastUpgradeAttempt: 0,
        };

        function clearTimers() {
            if (state.retryTimer) {
                clearTimeout(state.retryTimer);
                state.retryTimer = null;
            }
            if (state.watchdogTimer) {
                clearTimeout(state.watchdogTimer);
                state.watchdogTimer = null;
            }
        }

        function stopSnapshotLoop() {
            if (state.snapshotTimer) {
                clearInterval(state.snapshotTimer);
                state.snapshotTimer = null;
            }
        }

        function startMjpeg(forceCacheBust = false) {
            clearTimers();
            stopSnapshotLoop();
            state.mode = "mjpeg";
            state.mjpegLoaded = false;
            const target = forceCacheBust
                ? `${streamBase}${streamBase.includes("?") ? "&" : "?"}_t=${Date.now()}`
                : streamBase;
            if (img.getAttribute("src") !== target) {
                img.src = target;
            }
            state.watchdogTimer = setTimeout(() => {
                if (!state.mjpegLoaded && state.mode === "mjpeg") {
                    handleFailure();
                }
            }, 12000);
        }

        function loadSnapshotOnce() {
            const sep = frameBase.includes("?") ? "&" : "?";
            img.src = `${frameBase}${sep}_t=${Date.now()}`;
        }

        function startSnapshotFallback() {
            clearTimers();
            stopSnapshotLoop();
            state.mode = "snapshot";
            state.lastUpgradeAttempt = Date.now();
            diagLog("warn", `${camId} MJPEG stream fell back to snapshot polling (${frameBase})`);
            loadSnapshotOnce();
            state.snapshotTimer = setInterval(() => {
                if (Date.now() - state.lastUpgradeAttempt >= 15000) {
                    startMjpeg(true);
                    return;
                }
                loadSnapshotOnce();
            }, 1000);
        }

        function handleFailure() {
            clearTimers();
            state.errorCount += 1;
            if (state.mode === "mjpeg") {
                wrap.classList.remove("is-loaded");
            }
            if (state.errorCount >= 2) {
                startSnapshotFallback();
                return;
            }
            const delay = Math.min(6000, state.errorCount * 2000);
            state.retryTimer = setTimeout(() => {
                startMjpeg(true);
            }, delay);
        }

        img.addEventListener("load", () => {
            clearTimers();
            const firstLoad = !wrap.classList.contains("is-loaded");
            wrap.classList.add("is-loaded");
            if (state.mode === "mjpeg") {
                state.mjpegLoaded = true;
                state.errorCount = 0;
                stopSnapshotLoop();
            }
            if (firstLoad) {
                diagLog("info", `${camId} feed connected (${state.mode}, ${img.naturalWidth}x${img.naturalHeight})`);
            }
        });

        img.addEventListener("error", () => {
            if (state.mode === "snapshot") {
                return;
            }
            diagLog("warn", `${camId} MJPEG stream error (attempt ${state.errorCount + 1})`);
            handleFailure();
        });

        videoFeedControllers.set(camId, {
            retryIfUnloaded() {
                if (!wrap.classList.contains("is-loaded") && state.mode === "mjpeg") {
                    state.errorCount = 0;
                    startMjpeg(true);
                }
            },
        });

        if (img.complete && img.naturalWidth > 0) {
            state.mjpegLoaded = true;
            wrap.classList.add("is-loaded");
        } else if (img.complete && img.naturalWidth === 0) {
            // Stream failed before DOMContentLoaded attached listeners.
            startMjpeg(true);
        } else {
            startMjpeg(false);
        }
    });
}

function retryUnloadedVideoFeeds() {
    videoFeedControllers.forEach((ctrl) => ctrl.retryIfUnloaded());
}

function makeVerticalGradient(ctx, rgbaTop, rgbaBottom) {
    const grad = ctx.createLinearGradient(0, 0, 0, 260);
    grad.addColorStop(0, rgbaTop);
    grad.addColorStop(1, rgbaBottom);
    return grad;
}

function initCharts() {
    if (typeof Chart === "undefined") {
        return;
    }

    const tooltipStyle = {
        backgroundColor: "rgba(6, 11, 22, 0.94)",
        titleColor: "#f1f5f9",
        bodyColor: "#cbd5e1",
        borderColor: "rgba(34, 211, 238, 0.42)",
        borderWidth: 1,
        padding: 10,
        cornerRadius: 8,
    };

    const trendCanvas = document.getElementById("densityTrendChart");
    if (trendCanvas) {
        const trendCtx = trendCanvas.getContext("2d");
        densityTrendChart = new Chart(trendCtx, {
            type: "line",
            data: {
                labels: [],
                datasets: [
                    {
                        label: "CAM-01 · MG Road",
                        data: [],
                        borderColor: "#22d3ee",
                        backgroundColor: makeVerticalGradient(
                            trendCtx,
                            "rgba(34, 211, 238, 0.24)",
                            "rgba(34, 211, 238, 0.0)"
                        ),
                        fill: true,
                        tension: 0.36,
                        borderWidth: 2.2,
                        pointRadius: 2,
                        pointHoverRadius: 5,
                    },
                    {
                        label: "CAM-02 · Silk Board",
                        data: [],
                        borderColor: "#a855f7",
                        backgroundColor: makeVerticalGradient(
                            trendCtx,
                            "rgba(168, 85, 247, 0.22)",
                            "rgba(168, 85, 247, 0.0)"
                        ),
                        fill: true,
                        tension: 0.36,
                        borderWidth: 2.2,
                        pointRadius: 2,
                        pointHoverRadius: 5,
                    },
                    {
                        label: "CAM-03 · Indiranagar",
                        data: [],
                        borderColor: "#10b981",
                        backgroundColor: makeVerticalGradient(
                            trendCtx,
                            "rgba(16, 185, 129, 0.2)",
                            "rgba(16, 185, 129, 0.0)"
                        ),
                        fill: true,
                        tension: 0.36,
                        borderWidth: 2.2,
                        pointRadius: 2,
                        pointHoverRadius: 5,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                animation: { duration: 240 },
                interaction: { mode: "index", intersect: false },
                scales: {
                    y: {
                        min: 0,
                        max: 100,
                        ticks: { color: "#8ea0bb", font: { size: 11 } },
                        grid: { color: "rgba(148, 163, 184, 0.1)" },
                    },
                    x: {
                        ticks: { color: "#8ea0bb", maxTicksLimit: 8, font: { size: 11 } },
                        grid: { color: "rgba(148, 163, 184, 0.06)" },
                    },
                },
                plugins: {
                    tooltip: tooltipStyle,
                    legend: {
                        labels: {
                            color: "#e2e8f0",
                            usePointStyle: true,
                            boxWidth: 8,
                            font: { size: 11, weight: "600" },
                        },
                    },
                },
            },
        });
    }

    const catCanvas = document.getElementById("categoryChart");
    if (catCanvas) {
        const catCtx = catCanvas.getContext("2d");
        const isNarrow = window.innerWidth <= 760;
        categoryChart = new Chart(catCtx, {
            type: "doughnut",
            data: {
                labels: CATEGORY_LABELS,
                datasets: [
                    {
                        data: [0, 0, 0, 0, 0],
                        backgroundColor: [
                            "#22d3ee",
                            "#3b82f6",
                            "#a855f7",
                            "#f59e0b",
                            "#10b981",
                        ],
                        borderColor: "#081020",
                        borderWidth: 3,
                        hoverOffset: 6,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                cutout: "66%",
                animation: { duration: 320 },
                plugins: {
                    tooltip: tooltipStyle,
                    legend: {
                        position: isNarrow ? "bottom" : "right",
                        labels: {
                            color: "#e2e8f0",
                            usePointStyle: true,
                            padding: 14,
                            font: { size: 12, weight: "500" },
                        },
                    },
                },
            },
        });

        window.addEventListener("resize", () => {
            if (!categoryChart) return;
            const nextPos = window.innerWidth <= 760 ? "bottom" : "right";
            if (categoryChart.options.plugins.legend.position !== nextPos) {
                categoryChart.options.plugins.legend.position = nextPos;
                categoryChart.update("none");
            }
        });
    }
}

function setStatusBadge(online) {
    const badge = document.getElementById("api-status-badge");
    const livePill = document.getElementById("live-monitoring-pill");
    if (badge) {
        if (online) {
            badge.textContent = "SYSTEM NOMINAL";
            badge.className = "badge badge-live";
        } else {
            badge.textContent = "API DELAYED";
            badge.className = "badge badge-offline";
        }
    }
    if (livePill) {
        livePill.classList.toggle("is-delayed", !online);
    }
}

function updateDensityPill(el, category) {
    if (!el) return;
    const cat = (category || "LOW").toUpperCase();
    el.textContent = cat;
    el.classList.remove("density-low", "density-moderate", "density-heavy");
    if (cat === "HEAVY") {
        el.classList.add("density-heavy");
    } else if (cat === "MODERATE") {
        el.classList.add("density-moderate");
    } else {
        el.classList.add("density-low");
    }
}

function highlightActiveConditionButtons(cameraId, activeCond) {
    document
        .querySelectorAll(`.btn-cond[data-camera="${cameraId}"]`)
        .forEach((btn) => {
            btn.classList.toggle("active", Boolean(activeCond) && btn.dataset.condition === activeCond);
        });
}

async function fetchJsonWithStatus(url, options = {}, timeoutMs = 25000) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    const targetUrl = url.startsWith("/") ? apiUrl(url) : url;
    const isCrossOrigin = /^https?:\/\//i.test(targetUrl);
    try {
        const resp = await fetch(targetUrl, {
            cache: "no-store",
            mode: isCrossOrigin ? "cors" : "same-origin",
            ...options,
            signal: controller.signal,
        });
        let data = null;
        try {
            data = await resp.json();
        } catch (parseErr) {
            diagLog("warn", `Failed to parse JSON from ${targetUrl} (HTTP ${resp.status})`, parseErr);
            data = null;
        }
        if (!resp.ok) {
            diagLog("warn", `API error from ${targetUrl}: HTTP ${resp.status}`, data);
        }
        return { ok: resp.ok, status: resp.status, data };
    } finally {
        clearTimeout(timer);
    }
}

async function fetchJsonSafe(url, options = {}, timeoutMs = 25000) {
    const res = await fetchJsonWithStatus(url, options, timeoutMs);
    if (!res.ok) {
        const detail = res.data && res.data.error ? `: ${res.data.error}` : "";
        throw new Error(`HTTP ${res.status}${detail}`);
    }
    if (res.data === null) {
        throw new Error("Invalid JSON response");
    }
    return res.data;
}

function updateCongestionBar(camId, snap) {
    const score = Math.max(0, Math.min(100, Number(snap.density_score ?? 0)));
    const occ = Number(snap.road_occupancy_pct ?? 0);
    const cat = (snap.congestion_category || "LOW").toUpperCase();

    const occEl = document.getElementById(`cong-bar-occ-${camId}`);
    const scoreEl = document.getElementById(`cong-bar-score-${camId}`);
    const pillEl = document.getElementById(`cong-bar-pill-${camId}`);
    const fillEl = document.getElementById(`cong-fill-${camId}`);
    const progEl = document.getElementById(`cong-progress-${camId}`);

    if (occEl) occEl.textContent = `${occ.toFixed(1)}%`;
    if (scoreEl) scoreEl.textContent = score.toFixed(1);
    updateDensityPill(pillEl, cat);

    if (fillEl) {
        fillEl.style.width = `${score}%`;
        fillEl.classList.remove("progress-low", "progress-moderate", "progress-heavy");
        if (cat === "HEAVY") {
            fillEl.classList.add("progress-heavy");
        } else if (cat === "MODERATE") {
            fillEl.classList.add("progress-moderate");
        } else {
            fillEl.classList.add("progress-low");
        }
    }
    if (progEl) {
        progEl.setAttribute("aria-valuenow", String(Math.round(score)));
    }
}

async function refreshAnalytics() {
    const data = await fetchJsonSafe("/api/analytics");

    animateNumericValue(
        document.getElementById("kpi-current-total"),
        data.total_current_vehicles ?? 0
    );
    animateNumericValue(
        document.getElementById("kpi-cumulative-total"),
        data.total_cumulative_vehicles ?? 0
    );

    const ocrNote = document.getElementById("ocr-mode-note");
    const sysOcrEl = document.getElementById("sys-ocr-status");
    if (ocrNote) {
        ocrNote.textContent = data.ocr_enabled
            ? "EasyOCR active (+ explicit synthetic fallback)"
            : "OCR disabled (explicit synthetic fallback only)";
    }
    if (sysOcrEl) {
        sysOcrEl.textContent = data.ocr_enabled ? "EasyOCR Active" : "Fallback Mode";
        sysOcrEl.className = data.ocr_enabled ? "sys-value" : "sys-value is-warn";
    }

    const cameras = data.cameras || {};
    const primaryTs = cameras[CAMERA_IDS[0]] && cameras[CAMERA_IDS[0]].timestamp
        ? String(cameras[CAMERA_IDS[0]].timestamp)
        : null;
    if (primaryTs) {
        if (primaryTs === lastAnalyticsSnapshotTs) {
            stagnantSnapshotPolls += 1;
            if (stagnantSnapshotPolls === 4 && !stagnationWarned) {
                stagnationWarned = true;
                diagLog(
                    "warn",
                    `Backend analytics timestamp has remained unchanged (${primaryTs}) across ${stagnantSnapshotPolls} consecutive polls; backend simulation worker may be stalled.`
                );
            }
        } else {
            lastAnalyticsSnapshotTs = primaryTs;
            stagnantSnapshotPolls = 0;
            stagnationWarned = false;
        }
    }
    const simConds = [];
    const breakdownParts = [];

    CAMERA_IDS.forEach((camId) => {
        const snap = cameras[camId] || {};
        const currentCount = Number(snap.current_vehicle_count ?? 0);
        breakdownParts.push(`${camId}: ${currentCount}`);

        const activeEl = document.getElementById(`active-${camId}`);
        const uniqueEl = document.getElementById(`unique-${camId}`);
        const occEl = document.getElementById(`occ-${camId}`);
        const scoreEl = document.getElementById(`score-${camId}`);
        const overlayCountEl = document.getElementById(`overlay-count-${camId}`);

        if (activeEl) activeEl.textContent = currentCount;
        if (uniqueEl) uniqueEl.textContent = snap.cumulative_unique_count ?? 0;
        if (occEl) occEl.textContent = `${snap.road_occupancy_pct ?? 0}%`;
        if (scoreEl) scoreEl.textContent = snap.density_score ?? 0;
        if (overlayCountEl) {
            overlayCountEl.textContent = `${currentCount} VEHICLE${currentCount === 1 ? "" : "S"}`;
        }

        const simCond = snap.sim_condition || "MODERATE";
        simConds.push(simCond);
        const simCondEl = document.getElementById(`sim-cond-${camId}`);
        if (simCondEl) simCondEl.textContent = simCond;
        highlightActiveConditionButtons(camId, simCond);

        updateDensityPill(
            document.getElementById(`congestion-${camId}`),
            snap.congestion_category
        );
        updateCongestionBar(camId, snap);
    });

    const breakdownEl = document.getElementById("kpi-cam-breakdown");
    if (breakdownEl && breakdownParts.length > 0) {
        breakdownEl.textContent = breakdownParts.join(" · ");
    }

    const unifiedCond = simConds.length > 0 && simConds.every((c) => c === simConds[0])
        ? simConds[0]
        : "";
    highlightActiveConditionButtons("ALL", unifiedCond);

    if (data.combined_distribution) {
        let totalDist = 0;
        const nextValues = CATEGORY_KEYS.map((key) => {
            const val = Number(data.combined_distribution[key] || 0);
            totalDist += val;
            animateNumericValue(document.getElementById(`vstat-${key}`), val);
            return val;
        });
        animateNumericValue(document.getElementById("vstat-total"), totalDist);
        animateNumericValue(document.getElementById("doughnut-center-total"), totalDist);

        const nextSig = nextValues.join(",");
        if (categoryChart && nextSig !== lastDistSignature) {
            lastDistSignature = nextSig;
            categoryChart.data.datasets[0].data = nextValues;
            categoryChart.update();
        }
    }
}

async function refreshHistory() {
    if (!densityTrendChart) return;
    const history = await fetchJsonSafe("/api/history?limit=25");

    const refSeries = CAMERA_IDS.reduce((best, camId) => {
        const series = Array.isArray(history[camId]) ? history[camId] : [];
        return series.length > best.length ? series : best;
    }, []);
    const labels = refSeries.map((pt) => {
        const ts = pt.timestamp || "";
        return ts.includes("T") ? ts.split("T")[1].slice(0, 8) : ts;
    });

    densityTrendChart.data.labels = labels;
    CAMERA_IDS.forEach((camId, idx) => {
        if (!densityTrendChart.data.datasets[idx]) return;
        const series = Array.isArray(history[camId]) ? history[camId] : [];
        densityTrendChart.data.datasets[idx].data = series.map((pt) => pt.density_score ?? 0);
    });
    densityTrendChart.update("none");
}

function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text == null ? "" : String(text);
    return div.innerHTML;
}

function formatAlertTimestamp(isoString) {
    if (!isoString) {
        return { main: "--", sub: "", raw: "" };
    }
    const parsed = new Date(isoString);
    if (Number.isNaN(parsed.getTime())) {
        return { main: isoString, sub: "", raw: isoString };
    }
    const yyyy = parsed.getUTCFullYear();
    const mm = String(parsed.getUTCMonth() + 1).padStart(2, "0");
    const dd = String(parsed.getUTCDate()).padStart(2, "0");
    const hh = String(parsed.getUTCHours()).padStart(2, "0");
    const min = String(parsed.getUTCMinutes()).padStart(2, "0");
    const ss = String(parsed.getUTCSeconds()).padStart(2, "0");

    const diffSec = Math.max(0, Math.floor((Date.now() - parsed.getTime()) / 1000));
    let rel = `${diffSec}s ago`;
    if (diffSec >= 3600) {
        rel = `${Math.floor(diffSec / 3600)}h ago`;
    } else if (diffSec >= 60) {
        rel = `${Math.floor(diffSec / 60)}m ago`;
    }
    return {
        main: `${hh}:${min}:${ss} UTC`,
        sub: `${yyyy}-${mm}-${dd} · ${rel}`,
        raw: isoString,
    };
}

function renderCameraPill(camId) {
    const idx = CAMERA_IDS.indexOf(camId);
    const pillClass = idx >= 0 ? `cam-pill cam-pill-${idx + 1}` : "cam-pill cam-pill-1";
    const shortName = CAMERA_SHORT_NAMES[camId] || "";
    const label = shortName ? `${camId} · ${shortName}` : camId;
    return `<span class="${pillClass}">${escapeHtml(label)}</span>`;
}

function renderConfidenceCell(isFallback, confidence) {
    if (isFallback || confidence == null) {
        return '<span class="confidence-na" title="Synthetic fallback does not produce OCR confidence">— (Fallback)</span>';
    }
    const pct = Math.max(0, Math.min(100, Math.round(Number(confidence) * 100)));
    return `
        <div class="confidence-cell">
            <span class="confidence-track" aria-hidden="true">
                <span class="confidence-fill" style="width: ${pct}%;"></span>
            </span>
            <span>${pct}%</span>
        </div>`;
}

function renderPlatesTable() {
    const platesBody = document.getElementById("plates-table-body");
    if (!platesBody) return;

    const sig = cachedPlates
        .map((p) => `${p.camera_id}:${p.track_id}:${p.plate_number}:${p.vehicle_type}:${p.is_synthetic_fallback}:${p.confidence}`)
        .join("|");
    if (sig === lastPlatesSignature) {
        return;
    }
    lastPlatesSignature = sig;

    if (cachedPlates.length === 0) {
        platesBody.innerHTML = '<tr><td colspan="6" class="empty-cell">Waiting for plate reads...</td></tr>';
    } else {
        platesBody.innerHTML = cachedPlates
            .map((p) => {
                const isFallback = Boolean(p.is_synthetic_fallback);
                const methodLabel = isFallback
                    ? "SYNTHETIC FALLBACK (NOT OCR)"
                    : "EASYOCR";
                const methodClass = isFallback ? "tag-fallback" : "tag-ocr";
                const plateHtml = p.plate_number
                    ? `<button type="button" class="plate-chip plate-chip-clickable" data-search-plate="${escapeHtml(p.plate_number)}" title="Search movement history">${escapeHtml(p.plate_number)}</button>`
                    : `<span class="plate-chip">UNREADABLE</span>`;
                return `
                <tr>
                    <td>${renderCameraPill(p.camera_id)}</td>
                    <td class="mono-cell">${escapeHtml(p.track_id)}</td>
                    <td>${plateHtml}</td>
                    <td><span class="tag tag-normal">${escapeHtml(formatVehicleTypeLabel(p.vehicle_type))}</span></td>
                    <td><span class="tag ${methodClass}">${escapeHtml(methodLabel)}</span></td>
                    <td>${renderConfidenceCell(isFallback, p.confidence)}</td>
                </tr>`;
            })
            .join("");
    }

    renderQuickPlateChips();
}

function renderQuickPlateChips() {
    const bar = document.getElementById("quick-plate-bar");
    const chipsContainer = document.getElementById("quick-plate-chips");
    if (!bar || !chipsContainer) return;

    const seen = new Set();
    const candidates = [];

    cachedPlates.forEach((p) => {
        if (p.plate_number && !seen.has(p.plate_number)) {
            seen.add(p.plate_number);
            candidates.push(p.plate_number);
        }
    });

    const top = candidates.slice(0, 5);
    if (top.length === 0) {
        bar.classList.add("hidden");
        chipsContainer.innerHTML = "";
        return;
    }

    bar.classList.remove("hidden");
    chipsContainer.innerHTML = top
        .map(
            (plate) =>
                `<button type="button" class="plate-chip plate-chip-clickable" data-search-plate="${escapeHtml(plate)}" title="Inspect history for ${escapeHtml(plate)}">${escapeHtml(plate)}</button>`
        )
        .join("");
}

async function refreshAnprPlates() {
    const data = await fetchJsonSafe("/api/alerts?limit=50");
    cachedPlates = data.recent_plates || [];
    renderPlatesTable();
}

async function refreshHealth() {
    const data = await fetchJsonSafe("/api/health");
    const camCount = Array.isArray(data.cameras) ? data.cameras.length : CAMERA_IDS.length;

    const activeCamsEl = document.getElementById("kpi-active-cameras");
    if (activeCamsEl) {
        activeCamsEl.textContent = `${camCount} / ${CAMERA_IDS.length}`;
    }

    const healthBadge = document.getElementById("sys-health-badge");
    if (healthBadge) {
        const ok = data.status === "ok" && Boolean(data.worker_running);
        healthBadge.textContent = ok ? "ALL SYSTEMS ONLINE" : "WORKER STANDBY";
        healthBadge.className = ok ? "badge badge-live" : "badge badge-warn";
    }

    const workerEl = document.getElementById("sys-worker-status");
    if (workerEl) {
        workerEl.textContent = data.worker_running ? "Running (Active)" : "Standby";
        workerEl.className = data.worker_running ? "sys-value" : "sys-value is-warn";
    }

    const camStatusEl = document.getElementById("sys-camera-status");
    if (camStatusEl) {
        camStatusEl.textContent = `${camCount} / ${CAMERA_IDS.length} Active`;
        camStatusEl.className = "sys-value";
    }

    const syncEl = document.getElementById("sys-sync-time");
    if (syncEl) {
        syncEl.textContent = new Date().toLocaleTimeString(undefined, { hour12: false });
        syncEl.className = "sys-value";
    }

    const sourceEl = document.getElementById("sys-data-source");
    if (sourceEl && data.data_source) {
        sourceEl.textContent = `Mode: ${data.data_source} · SQLite persistent`;
    }
}

let refreshLoopTimer = null;
let initialSyncLogged = false;
let lastAnalyticsSnapshotTs = null;
let stagnantSnapshotPolls = 0;
let stagnationWarned = false;

function diagLog(level, message, detail) {
    const fn = typeof console !== "undefined" && typeof console[level] === "function"
        ? console[level].bind(console)
        : null;
    if (!fn) return;
    if (detail !== undefined) {
        fn(`[CityVision] ${message}`, detail);
    } else {
        fn(`[CityVision] ${message}`);
    }
}

function runInitStep(name, fn) {
    try {
        fn();
    } catch (err) {
        diagLog("error", `Initialization step "${name}" failed:`, err);
    }
}

async function refreshDashboard() {
    const taskNames = ["analytics", "history", "alerts", "health"];
    const results = await Promise.allSettled([
        refreshAnalytics(),
        refreshHistory(),
        refreshAnprPlates(),
        refreshHealth(),
    ]);

    results.forEach((res, idx) => {
        if (res.status === "rejected") {
            diagLog("error", `Polling step "${taskNames[idx]}" failed:`, res.reason);
        }
    });

    const anyOk = results.some((r) => r.status === "fulfilled");
    const healthOk = results[3] && results[3].status === "fulfilled";

    if (anyOk && !initialSyncLogged) {
        initialSyncLogged = true;
        diagLog("info", "Initial telemetry sync succeeded", {
            apiBase: API_BASE || "(same-origin)",
            analyticsOk: results[0].status === "fulfilled",
            historyOk: results[1].status === "fulfilled",
            alertsOk: results[2].status === "fulfilled",
            healthOk,
        });
    }

    setStatusBadge(anyOk);
    if (healthOk) {
        retryUnloadedVideoFeeds();
    } else {
        const healthBadge = document.getElementById("sys-health-badge");
        if (healthBadge) {
            healthBadge.textContent = "CONNECTION DELAYED";
            healthBadge.className = "badge badge-offline";
        }
    }
}

async function scheduleDashboardLoop() {
    if (refreshLoopTimer) {
        clearTimeout(refreshLoopTimer);
        refreshLoopTimer = null;
    }
    try {
        await refreshDashboard();
    } catch (err) {
        diagLog("error", "Unexpected dashboard refresh error:", err);
    } finally {
        refreshLoopTimer = setTimeout(scheduleDashboardLoop, 1500);
    }
}

function bindConditionControls() {
    document.querySelectorAll(".btn-cond").forEach((btn) => {
        btn.addEventListener("click", async () => {
            const cameraId = btn.dataset.camera;
            const condition = btn.dataset.condition;
            const feedback = document.getElementById("control-feedback");
            try {
                const res = await fetchJsonSafe("/api/condition", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ camera_id: cameraId, condition }),
                });
                if (feedback) {
                    feedback.textContent = `Updated ${res.camera_id} simulation to ${res.condition}`;
                }
                await refreshAnalytics();
            } catch (err) {
                if (feedback) {
                    feedback.textContent = "Failed to update condition; retrying...";
                }
            }
        });
    });
}

function normalizePlateInput(raw) {
    if (!raw || typeof raw !== "string") return "";
    const trimmed = raw.trim().toUpperCase();
    if (!trimmed) return "";
    const compact = trimmed.replace(/[\s\-_.]+/g, "");
    const match = compact.match(/^([A-Z]{2})(\d{2})([A-Z]{1,2})(\d{4})$/);
    if (match) {
        return `${match[1]} ${match[2]} ${match[3]} ${match[4]}`;
    }
    return trimmed.replace(/\s+/g, " ");
}

function formatRecognitionMethodTag(method, confidence) {
    const normalized = String(method || "").toLowerCase();
    if (normalized === "easyocr") {
        const pct = confidence != null ? ` · ${Math.round(Number(confidence) * 100)}%` : "";
        return `<span class="tag tag-ocr">EASYOCR${escapeHtml(pct)}</span>`;
    }
    return '<span class="tag tag-fallback">SYNTHETIC FALLBACK (NOT OCR)</span>';
}

function formatVehicleTypeLabel(vtype) {
    if (!vtype) return "UNKNOWN";
    return String(vtype).replace(/_/g, " ").toUpperCase();
}

function setSearchFeedback(message, level = "info") {
    const el = document.getElementById("vehicle-search-feedback");
    if (!el) return;
    if (!message) {
        el.textContent = "";
        el.className = "search-feedback hidden";
        return;
    }
    el.textContent = message;
    el.className = "search-feedback";
    if (level === "error") {
        el.classList.add("is-error");
    } else if (level === "warn") {
        el.classList.add("is-warn");
    }
}

function setSearchLoading(loading) {
    const spinner = document.getElementById("search-btn-spinner");
    const btn = document.getElementById("vehicle-search-btn");
    if (spinner) spinner.classList.toggle("hidden", !loading);
    if (btn) btn.disabled = loading;
}

function renderVehicleSearchResult(data) {
    const emptyEl = document.getElementById("vehicle-search-empty");
    const resultsEl = document.getElementById("vehicle-search-results");
    const missingBanner = document.getElementById("vehicle-missing-banner");

    if (missingBanner) {
        if (data.reported_missing && data.missing_report) {
            const repTs = formatAlertTimestamp(data.missing_report.reported_at);
            missingBanner.innerHTML = `
                <div>
                    <span class="tag tag-missing">REPORTED MISSING (SYNTHETIC TEST)</span>
                    <span class="plate-chip plate-chip-stolen" style="margin-left: 0.45rem;">${escapeHtml(data.plate_number)}</span>
                    <span style="margin-left: 0.45rem;">Historical synthetic sightings only. The latest recorded camera does not indicate the vehicle's current location.</span>
                </div>
                <span class="ts-sub">Reported: ${escapeHtml(repTs.main)}</span>
            `;
            missingBanner.classList.remove("hidden");
        } else {
            missingBanner.classList.add("hidden");
            missingBanner.innerHTML = "";
        }
    }

    const sightings = data.sightings || [];
    if (!data.found || sightings.length === 0) {
        resultsEl.classList.add("hidden");
        emptyEl.classList.remove("hidden");
        emptyEl.classList.add("not-found");
        emptyEl.innerHTML = `<p>No recorded sightings found for registration number <strong>"${escapeHtml(data.plate_number)}"</strong> across CAM-01, CAM-02, or CAM-03.</p>`;
        return;
    }

    emptyEl.classList.add("hidden");
    emptyEl.classList.remove("not-found");
    resultsEl.classList.remove("hidden");

    const latest = data.latest_sighting || sightings[sightings.length - 1];
    const first = data.first_sighting || sightings[0];
    const latestTs = formatAlertTimestamp(latest.timestamp);
    const firstTs = formatAlertTimestamp(first.timestamp);

    document.getElementById("vs-latest-perm-id").textContent = data.permanent_vehicle_id || "--";
    document.getElementById("vs-latest-plate").textContent = data.plate_number;
    document.getElementById("vs-latest-type").textContent = formatVehicleTypeLabel(data.vehicle_type);

    const badgesEl = document.getElementById("vs-status-badges");
    const badges = [];
    if (data.reported_missing) {
        badges.push('<span class="tag tag-missing">REPORTED MISSING</span>');
    } else {
        badges.push('<span class="tag tag-normal">SYNTHETIC RECORD</span>');
    }
    badgesEl.innerHTML = badges.join("");

    document.getElementById("vs-latest-cam-pill").innerHTML = renderCameraPill(data.latest_camera_id);
    document.getElementById("vs-latest-location").textContent = data.latest_camera_location || "--";
    document.getElementById("vs-latest-time").textContent = latestTs.sub
        ? `${latestTs.main} (${latestTs.sub})`
        : latestTs.main;
    document.getElementById("vs-latest-track").textContent = latest.track_id || "--";
    document.getElementById("vs-latest-method").innerHTML = formatRecognitionMethodTag(
        latest.recognition_method,
        latest.ocr_confidence
    );
    document.getElementById("vs-location-disclaimer").textContent =
        data.location_disclaimer ||
        "Historical synthetic sightings only. The latest recorded camera does not indicate the vehicle's current location.";

    document.getElementById("vs-sum-perm-id").textContent = data.permanent_vehicle_id || "--";
    document.getElementById("vs-sum-plate").textContent = data.plate_number;
    document.getElementById("vs-sum-type").textContent = formatVehicleTypeLabel(data.vehicle_type);
    document.getElementById("vs-sum-total").textContent = String(data.total_sightings ?? sightings.length);
    document.getElementById("vs-sum-first").textContent = `${first.camera_id} · ${firstTs.main}`;
    document.getElementById("vs-sum-latest").textContent = `${latest.camera_id} · ${latestTs.main}`;
    document.getElementById("vs-sum-cam").textContent = data.latest_camera_id || "--";
    document.getElementById("vs-sum-location").textContent = data.latest_camera_location || "--";

    document.getElementById("vs-history-count").textContent =
        `${sightings.length} chronological sighting${sightings.length === 1 ? "" : "s"}`;

    const historyBody = document.getElementById("vehicle-history-body");
    historyBody.innerHTML = sightings
        .map((s, idx) => {
            const isLatest = idx === sightings.length - 1;
            const ts = formatAlertTimestamp(s.timestamp);
            const rowClass = isLatest ? ' class="sighting-row-latest"' : "";
            const latestTag = isLatest ? '<span class="tag tag-latest">LATEST</span>' : "";
            return `
            <tr${rowClass}>
                <td class="id-cell">${idx + 1}${latestTag}</td>
                <td>${renderCameraPill(s.camera_id)}</td>
                <td>${escapeHtml(s.camera_location)}</td>
                <td title="${escapeHtml(ts.raw)}">
                    <div class="ts-cell">
                        <span class="ts-main">${escapeHtml(ts.main)}</span>
                        <span class="ts-sub">${escapeHtml(ts.sub)}</span>
                    </div>
                </td>
                <td class="mono-cell">${escapeHtml(s.track_id)}</td>
                <td><span class="tag tag-normal">${escapeHtml(formatVehicleTypeLabel(s.vehicle_type))}</span></td>
                <td>${formatRecognitionMethodTag(s.recognition_method, s.ocr_confidence)}</td>
            </tr>`;
        })
        .join("");
}

async function performVehicleSearch(rawInput) {
    const normalized = normalizePlateInput(rawInput);
    const inputEl = document.getElementById("vehicle-plate-input");
    if (inputEl && normalized) {
        inputEl.value = normalized;
    }
    if (!normalized) {
        setSearchFeedback("Please enter a registration number to search.", "error");
        return;
    }

    setSearchFeedback("");
    setSearchLoading(true);
    try {
        const res = await fetchJsonWithStatus(
            `/api/vehicle/search?plate=${encodeURIComponent(normalized)}`
        );
        if (!res.ok) {
            const msg = (res.data && res.data.error) || `Search failed (HTTP ${res.status})`;
            setSearchFeedback(msg, "error");
            return;
        }
        if (!res.data) {
            setSearchFeedback("Invalid response received from vehicle search API.", "error");
            return;
        }
        renderVehicleSearchResult(res.data);
    } catch (err) {
        setSearchFeedback("Unable to query vehicle search API right now.", "error");
    } finally {
        setSearchLoading(false);
    }
}

async function performReportMissing(rawInput) {
    const normalized = normalizePlateInput(rawInput);
    const inputEl = document.getElementById("vehicle-plate-input");
    if (inputEl && normalized) {
        inputEl.value = normalized;
    }
    if (!normalized) {
        setSearchFeedback("Enter a synthetic registration number before marking as missing.", "error");
        return;
    }

    try {
        const res = await fetchJsonWithStatus("/api/vehicle/report-missing", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ plate: normalized }),
        });
        if (!res.ok) {
            const msg = (res.data && res.data.error) || `Failed to report missing (HTTP ${res.status})`;
            setSearchFeedback(msg, "error");
            return;
        }
        if (!res.data) {
            setSearchFeedback("Invalid response received while reporting missing vehicle.", "error");
            return;
        }
        setSearchFeedback(
            `Marked synthetic test vehicle ${res.data.plate_number} as REPORTED MISSING. Displaying historical sightings.`,
            "warn"
        );
        await performVehicleSearch(res.data.plate_number);
    } catch (err) {
        setSearchFeedback("Unable to submit missing-vehicle report right now.", "error");
    }
}

function bindVehicleSearchControls() {
    const form = document.getElementById("vehicle-search-form");
    const input = document.getElementById("vehicle-plate-input");
    const missingBtn = document.getElementById("report-missing-btn");

    if (form && input) {
        form.addEventListener("submit", (evt) => {
            evt.preventDefault();
            performVehicleSearch(input.value);
        });
    }

    if (missingBtn && input) {
        missingBtn.addEventListener("click", () => {
            performReportMissing(input.value);
        });
    }

    document.addEventListener("click", (evt) => {
        const chip = evt.target.closest("[data-search-plate]");
        if (!chip) return;
        const plate = chip.dataset.searchPlate;
        if (!plate) return;
        if (input) {
            input.value = plate;
        }
        performVehicleSearch(plate);
        const section = document.getElementById("vehicle-search-section");
        if (section) {
            section.scrollIntoView({ behavior: "smooth", block: "start" });
        }
    });
}

function initDashboard() {
    diagLog("info", "Initializing dashboard", {
        apiBase: API_BASE || "(same-origin)",
        fetchType: typeof window !== "undefined" ? typeof window.fetch : typeof fetch,
        chartLoaded: typeof Chart !== "undefined",
    });
    runInitStep("clock", initClock);
    runInitStep("sidebar", initSidebarNavigation);
    runInitStep("fullscreen", initFullscreenButtons);
    runInitStep("videoFeeds", initVideoFeeds);
    runInitStep("charts", initCharts);
    runInitStep("conditionControls", bindConditionControls);
    runInitStep("vehicleSearch", bindVehicleSearchControls);
    runInitStep("pollingLoop", scheduleDashboardLoop);
}

if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initDashboard);
} else {
    initDashboard();
}
