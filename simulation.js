/* Real-time renderer.  All positions, rankings and convergence data come from Flask/Python. */
(function () {
    "use strict";

    const FUNCTION_BOUNDS = {
        sphere: [-5, 5],
        rastrigin: [-5.12, 5.12],
        ackley: [-5, 5],
    };
    const FUNCTION_LABELS = { sphere: "Sphere", rastrigin: "Rastrigin", ackley: "Ackley" };
    const ROLE_LABELS = {
        alpha: "ALPHA (α)",
        beta: "BETA (β)",
        delta: "DELTA (δ)",
        omega: "OMEGA (ω)",
    };
    const ROLE_COLORS = { alpha: "#fbbf24", beta: "#3b82f6", delta: "#a855f7", omega: "#9ca3af" };
    const PSO_COLOR = "#38bdf8";
    const GWO_COLOR = "#f59e0b";
    const TICK_MS = 80;
    const TRAIL_LENGTH = 28;

    let sessionId = null;
    let sessionMode = "compare";
    let sessionFunction = "sphere";
    let sessionBounds = [-5, 5];
    let psoState = null;
    let gwoState = null;
    let running = false;
    let paused = false;
    let finished = false;
    let experimentsRunning = false;
    let inFlight = false;
    let timerId = null;
    let renderHandle = null;
    let chart = null;
    let latestAnalysis = null;

    const trails = { pso: [], gwo: [] };
    const landscapeCache = new Map();

    const $ = (id) => document.getElementById(id);
    const canvasPso = () => $("psoCanvas");
    const canvasGwo = () => $("gwoCanvas");

    function escapeHtml(value) {
        return String(value)
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#039;");
    }

    function formatNumber(value, digits = 4) {
        const number = Number(value);
        if (!Number.isFinite(number)) return "—";
        if (number !== 0 && Math.abs(number) < 0.0001) return number.toExponential(3);
        if (Math.abs(number) >= 10000) return number.toExponential(3);
        return Number(number.toFixed(digits)).toString();
    }

    function formatSolution(solution) {
        if (!Array.isArray(solution) || solution.length < 2) return "—";
        return `(${formatNumber(solution[0], 4)}, ${formatNumber(solution[1], 4)})`;
    }

    function formatTime(seconds) {
        const value = Number(seconds) || 0;
        if (value < 1) return `${(value * 1000).toFixed(1)} ms`;
        return `${value.toFixed(3)} s`;
    }

    function setText(id, value) { const element = $(id); if (element) element.textContent = value; }

    function showError(message) {
        const banner = $("error");
        if (!banner) return;
        if (!message) { banner.classList.add("hidden"); banner.textContent = ""; return; }
        banner.textContent = message;
        banner.classList.remove("hidden");
    }

    function setStatus(message, kind) {
        setText("statusText", message);
        const pill = $("statusPill");
        if (!pill) return;
        pill.classList.remove("running", "paused", "finished");
        if (kind) pill.classList.add(kind);
    }

    function currentMode() { return $("mode").value || "compare"; }
    function currentFunction() { return $("function").value || "sphere"; }
    function boundsForFunction(functionName) { return FUNCTION_BOUNDS[functionName] || [-5, 5]; }
    function activeBounds() { return sessionId ? sessionBounds : boundsForFunction(currentFunction()); }
    function activeFunction() { return sessionId ? sessionFunction : currentFunction(); }

    function readInteger(id, label, minimum, maximum) {
        const raw = $(id).value;
        const value = Number(raw);
        if (!Number.isInteger(value) || value < minimum || value > maximum) {
            throw new Error(`${label} must be an integer between ${minimum} and ${maximum}.`);
        }
        return value;
    }

    async function api(url, options = {}) {
        const fetchOptions = { ...options };
        fetchOptions.headers = { "Content-Type": "application/json", ...(options.headers || {}) };
        if (fetchOptions.body && typeof fetchOptions.body !== "string") fetchOptions.body = JSON.stringify(fetchOptions.body);
        let response;
        try { response = await fetch(url, fetchOptions); }
        catch (error) { throw new Error(`Network error: ${error.message}`); }
        let data = null;
        try { data = await response.json(); } catch (_) { /* handled below */ }
        if (!response.ok) throw new Error((data && data.error) || `Request failed (${response.status}).`);
        return data;
    }

    function updateButtons() {
        const controlsLocked = running || paused;
        $("startBtn").disabled = controlsLocked || experimentsRunning || inFlight && !finished;
        $("pauseBtn").disabled = !running || paused || finished || experimentsRunning;
        $("resumeBtn").disabled = !running || !paused || finished || experimentsRunning;
        $("resetBtn").disabled = experimentsRunning;
        $("runExperimentsBtn").disabled = controlsLocked || experimentsRunning;
        for (const id of ["mode", "function", "population", "maxIterations"]) {
            const element = $(id); if (element) element.disabled = controlsLocked;
        }
        $("speed").disabled = experimentsRunning;
        $("speedValue").textContent = `${$("speed").value}x`;
    }

    function stopTimer() { if (timerId !== null) { clearInterval(timerId); timerId = null; } }

    function startTimer() {
        stopTimer();
        timerId = setInterval(() => { void tick(); }, TICK_MS);
    }

    async function tick() {
        if (!sessionId || !running || paused || finished || inFlight) return;
        const activeSessionId = sessionId;
        inFlight = true;
        updateButtons();
        try {
            const steps = Number($("speed").value) || 1;
            const snapshot = await api(`/api/session/${encodeURIComponent(activeSessionId)}/step`, {
                method: "POST", body: JSON.stringify({ steps }),
            });
            if (sessionId !== activeSessionId) return; // A reset/restart replaced this session.
            applySnapshot(snapshot);
            showError("");
        } catch (error) {
            if (sessionId === activeSessionId) { stopTimer(); running = false; paused = false; showError(error.message); setStatus("Error", null); }
        }
        finally { inFlight = false; updateButtons(); }
    }

    function clearTrails() { trails.pso = []; trails.gwo = []; }

    function updateTrails(type, positions) {
        if (!Array.isArray(positions)) return;
        if (!trails[type]) trails[type] = [];
        positions.forEach((position, index) => {
            if (!Array.isArray(position) || position.length < 2) return;
            if (!trails[type][index]) trails[type][index] = [];
            trails[type][index].push([Number(position[0]), Number(position[1])]);
            if (trails[type][index].length > TRAIL_LENGTH) trails[type][index].shift();
        });
    }

    function updateMetricPanel(prefix, state, kind) {
        if (!state) return;
        setText(`${prefix}Iteration`, `${state.iteration} / ${state.max_iterations}`);
        setText(`${prefix}Best`, formatNumber(state.best_fitness, 6));
        setText(`${prefix}BestSolution`, formatSolution(state.best_solution));
        setText(`${prefix}Average`, formatNumber(state.average_fitness, 6));
        setText(`${prefix}Time`, formatTime(state.execution_time));
        const progress = Math.max(0, Math.min(100, Number(state.convergence_progress) || 0));
        setText(`${prefix}ProgressText`, `${formatNumber(progress, 1)}%`);
        const bar = $(`${prefix}Progress`); if (bar) bar.style.width = `${progress}%`;
        if (kind === "pso") {
            setText("psoStatus", state.finished ? "Finished" : paused ? "Paused" : "Running");
        } else {
            const phase = state.phase || "—";
            const a = Number(state.a); const omega = state.omega_count ?? "—";
            setText("gwoPhase", `${phase} · a=${formatNumber(a, 2)} · ω ${omega}`);
        }
    }

    function renderAnalysis(analysis) {
        latestAnalysis = analysis;
        const container = $("analysis"); const badge = $("winnerBadge");
        if (!container) return;
        if (!analysis) { container.innerHTML = '<p class="muted">Finish a simulation to see the result-based comparison.</p>'; badge.classList.add("hidden"); return; }

        const summary = `<p class="analysis-summary">${escapeHtml(analysis.summary || "Analysis complete.")}</p>`;
        const pso = analysis.algorithms && analysis.algorithms.PSO;
        const gwo = analysis.algorithms && analysis.algorithms.GWO;
        let table = "";

        if (pso && gwo) {
            const winners = analysis.metric_winners || {};
            const rows = [
                { key: "best_fitness", label: "Best fitness", lower: true, format: (v) => formatNumber(v, 6) },
                { key: "average_fitness", label: "Average fitness", lower: true, format: (v) => formatNumber(v, 6) },
                { key: "execution_time", label: "Execution time", lower: true, format: formatTime },
                { key: "convergence_speed", label: "Convergence speed", lower: true, format: (v) => `${v} iter` },
                { key: "consistency", label: "Consistency", lower: false, format: (v) => formatNumber(v, 4) },
            ];
            table = `<div class="table-scroll"><table><thead><tr><th>Metric</th><th>PSO</th><th>GWO</th><th>Winner</th></tr></thead><tbody>${rows.map((row) => `
                <tr><td>${row.label}</td>
                <td class="${winners[row.key] === "PSO" ? "winner" : ""}">${escapeHtml(row.format(pso[row.key]))}</td>
                <td class="${winners[row.key] === "GWO" ? "winner" : ""}">${escapeHtml(row.format(gwo[row.key]))}</td>
                <td>${escapeHtml(winners[row.key] || "—")}</td></tr>`).join("")}</tbody></table></div>`;
            badge.textContent = analysis.overall_winner || "Comparable";
            badge.classList.remove("hidden");
        } else {
            const only = pso || gwo || {};
            const name = pso ? "PSO" : "GWO";
            table = `<div class="table-scroll"><table><tbody>
                <tr><td>Best fitness</td><td>${formatNumber(only.best_fitness, 6)}</td></tr>
                <tr><td>Average fitness</td><td>${formatNumber(only.average_fitness, 6)}</td></tr>
                <tr><td>Execution time</td><td>${formatTime(only.execution_time)}</td></tr>
                <tr><td>Convergence speed</td><td>${only.convergence_speed} iterations</td></tr>
                <tr><td>Consistency</td><td>${formatNumber(only.consistency, 4)}</td></tr>
                <tr><td>Algorithm</td><td>${name}</td></tr></tbody></table></div>`;
            badge.textContent = analysis.overall_winner || name;
            badge.classList.remove("hidden");
        }
        container.innerHTML = summary + table;
    }

    function applySnapshot(snapshot) {
        psoState = snapshot.pso;
        gwoState = snapshot.gwo;
        sessionMode = snapshot.mode || sessionMode;
        sessionFunction = snapshot.function || sessionFunction;
        sessionBounds = Array.isArray(snapshot.bounds) ? snapshot.bounds : sessionBounds;
        paused = Boolean(snapshot.paused);
        finished = Boolean(snapshot.finished);

        updateTrails("pso", psoState ? psoState.positions : []);
        updateTrails("gwo", gwoState ? gwoState.positions : []);
        updateMetricPanel("pso", psoState, "pso");
        updateMetricPanel("gwo", gwoState, "gwo");

        const psoHistory = psoState ? psoState.history : [];
        const gwoHistory = gwoState ? gwoState.history : [];
        if (chart) window.ConvergenceChart.updateConvergenceChart(chart, psoHistory, gwoHistory, sessionMode);

        setText("synchronizedBadge", snapshot.synchronized ? "Synchronized" : "Check synchronization");
        updateBoundsInfo();
        renderAnalysis(snapshot.analysis);

        if (snapshot.finished) {
            running = false; paused = false; finished = true; stopTimer(); setStatus("Finished", "finished");
        } else if (snapshot.paused) { paused = true; setStatus("Paused", "paused"); }
        else if (running) { setStatus("Running", "running"); }
        renderAll();
        updateButtons();
    }

    function updateBoundsInfo() {
        const fn = activeFunction();
        const bounds = activeBounds();
        setText(
            "boundsInfo",
            `${FUNCTION_LABELS[fn] || fn} · shared bounds [${formatNumber(bounds[0], 2)}, ${formatNumber(bounds[1], 2)}] · known global optimum f(0,0)=0`
        );
    }

    function renderMode() {
        const mode = sessionMode || currentMode();
        const psoPanel = $("psoPanel"); const gwoPanel = $("gwoPanel"); const grid = $("simulationGrid");
        if (psoPanel) psoPanel.classList.toggle("hidden", mode === "gwo");
        if (gwoPanel) gwoPanel.classList.toggle("hidden", mode === "pso");
        if (grid) grid.classList.toggle("single", mode !== "compare");
    }

    function renderAll() {
        try {
            renderMode();
            renderCanvas(canvasPso(), psoState, "pso");
            renderCanvas(canvasGwo(), gwoState, "gwo");
        } catch (error) { showError(`Rendering error: ${error.message}`); console.error(error); }
    }

    function worldToCanvas(point, bounds, width, height) {
        const [lower, upper] = bounds; const span = upper - lower || 1;
        return [(Number(point[0]) - lower) / span * width, height - ((Number(point[1]) - lower) / span * height)];
    }

    function canvasToWorld(point, bounds, width, height) {
        const [lower, upper] = bounds; const span = upper - lower;
        return [lower + point[0] / width * span, lower + (height - point[1]) / height * span];
    }

    function sphereForRender(x, y) { return x * x + y * y; }
    function rastriginForRender(x, y) { return 20 + x * x - 10 * Math.cos(2 * Math.PI * x) + y * y - 10 * Math.cos(2 * Math.PI * y); }
    function ackleyForRender(x, y) {
        const a = 20, b = 0.2, c = 2 * Math.PI;
        return -a * Math.exp(-b * Math.sqrt((x * x + y * y) / 2)) - Math.exp((Math.cos(c * x) + Math.cos(c * y)) / 2) + a + Math.E;
    }
    function renderFitness(functionName, x, y) {
        if (functionName === "rastrigin") return rastriginForRender(x, y);
        if (functionName === "ackley") return ackleyForRender(x, y);
        return sphereForRender(x, y);
    }

    function landscapeColor(t) {
        const clamped = Math.max(0, Math.min(1, t));
        const hue = 218 - clamped * 174;
        const saturation = 48 + clamped * 32;
        const lightness = 10 + clamped * 36;
        return `hsl(${hue} ${saturation}% ${lightness}%)`;
    }

    function makeLandscape(functionName, bounds, width, height) {
        const key = `${functionName}|${bounds.join(",")}|${width}|${height}`;
        if (landscapeCache.has(key)) return landscapeCache.get(key);
        const offscreen = document.createElement("canvas"); offscreen.width = width; offscreen.height = height;
        const context = offscreen.getContext("2d");
        const samples = 84; const sampleWidth = Math.ceil(width / samples); const sampleHeight = Math.ceil(height / samples);
        let minimum = Infinity; let maximum = -Infinity;
        const values = [];
        for (let row = 0; row < samples; row++) {
            for (let column = 0; column < samples; column++) {
                const x = (column + 0.5) / samples * width; const y = (row + 0.5) / samples * height;
                const world = canvasToWorld([x, y], bounds, width, height); const value = renderFitness(functionName, world[0], world[1]);
                values.push(value); minimum = Math.min(minimum, value); maximum = Math.max(maximum, value);
            }
        }
        const range = maximum - minimum || 1;
        let index = 0;
        for (let row = 0; row < samples; row++) {
            for (let column = 0; column < samples; column++) {
                // Compress high peaks so the global basin remains visible.
                const normalized = Math.log1p(Math.max(0, values[index] - minimum)) / Math.log1p(range);
                context.fillStyle = landscapeColor(normalized); context.fillRect(column * sampleWidth, row * sampleHeight, sampleWidth + 1, sampleHeight + 1); index++;
            }
        }
        landscapeCache.set(key, offscreen); return offscreen;
    }

    function drawKnownOptimum(ctx, bounds, width, height) {
        if (0 < bounds[0] || 0 > bounds[1]) return;
        const point = worldToCanvas([0, 0], bounds, width, height);
        ctx.save(); ctx.strokeStyle = "#4ade80"; ctx.fillStyle = "#4ade80"; ctx.lineWidth = 1.8;
        ctx.beginPath(); ctx.arc(point[0], point[1], 5, 0, Math.PI * 2); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(point[0] - 8, point[1]); ctx.lineTo(point[0] + 8, point[1]); ctx.moveTo(point[0], point[1] - 8); ctx.lineTo(point[0], point[1] + 8); ctx.stroke();
        ctx.font = "11px system-ui"; ctx.fillText("Known optimum (0,0)", point[0] + 9, point[1] - 9); ctx.restore();
    }

    function drawAxes(ctx, bounds, width, height) {
        ctx.save(); ctx.strokeStyle = "rgba(226, 232, 240, 0.22)"; ctx.lineWidth = 1; ctx.setLineDash([4, 5]);
        if (bounds[0] <= 0 && bounds[1] >= 0) {
            const zeroX = worldToCanvas([0, 0], bounds, width, height)[0]; ctx.beginPath(); ctx.moveTo(zeroX, 0); ctx.lineTo(zeroX, height); ctx.stroke();
            const zeroY = worldToCanvas([0, 0], bounds, width, height)[1]; ctx.beginPath(); ctx.moveTo(0, zeroY); ctx.lineTo(width, zeroY); ctx.stroke();
        }
        ctx.setLineDash([]); ctx.strokeStyle = "rgba(148, 163, 184, 0.34)"; ctx.strokeRect(0.5, 0.5, width - 1, height - 1); ctx.restore();
    }

    function drawTrails(ctx, trailSet, bounds, width, height, color) {
        if (!trailSet) return;
        ctx.save(); ctx.lineWidth = 1; ctx.strokeStyle = color; ctx.globalAlpha = 0.20;
        trailSet.forEach((trail) => {
            if (!trail || trail.length < 2) return;
            ctx.beginPath(); trail.forEach((point, index) => { const p = worldToCanvas(point, bounds, width, height); if (index === 0) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]); }); ctx.stroke();
        }); ctx.restore();
    }

    function drawLine(ctx, from, to, color, dashed = false, alpha = 0.35, width = 1) {
        ctx.save(); ctx.strokeStyle = color; ctx.globalAlpha = alpha; ctx.lineWidth = width; if (dashed) ctx.setLineDash([4, 4]);
        ctx.beginPath(); ctx.moveTo(from[0], from[1]); ctx.lineTo(to[0], to[1]); ctx.stroke(); ctx.restore();
    }

    function drawArrow(ctx, from, to, color, alpha = 0.72) {
        if (!Number.isFinite(to[0]) || !Number.isFinite(to[1])) return;
        const angle = Math.atan2(to[1] - from[1], to[0] - from[0]); const head = 5;
        ctx.save(); ctx.strokeStyle = color; ctx.fillStyle = color; ctx.globalAlpha = alpha; ctx.lineWidth = 1.25;
        ctx.beginPath(); ctx.moveTo(from[0], from[1]); ctx.lineTo(to[0], to[1]); ctx.stroke();
        ctx.beginPath(); ctx.moveTo(to[0], to[1]); ctx.lineTo(to[0] - head * Math.cos(angle - Math.PI / 6), to[1] - head * Math.sin(angle - Math.PI / 6)); ctx.lineTo(to[0] - head * Math.cos(angle + Math.PI / 6), to[1] - head * Math.sin(angle + Math.PI / 6)); ctx.closePath(); ctx.fill(); ctx.restore();
    }

    function drawDiamond(ctx, point, color, size = 4) {
        ctx.save(); ctx.fillStyle = color; ctx.strokeStyle = "#e0f2fe"; ctx.lineWidth = 0.6; ctx.beginPath(); ctx.moveTo(point[0], point[1] - size); ctx.lineTo(point[0] + size, point[1]); ctx.lineTo(point[0], point[1] + size); ctx.lineTo(point[0] - size, point[1]); ctx.closePath(); ctx.fill(); ctx.stroke(); ctx.restore();
    }

    function drawStar(ctx, point, color, size = 8) {
        ctx.save(); ctx.fillStyle = color; ctx.strokeStyle = "#fff7ed"; ctx.lineWidth = 1; ctx.beginPath();
        for (let i = 0; i < 10; i++) { const radius = i % 2 === 0 ? size : size * 0.43; const angle = -Math.PI / 2 + i * Math.PI / 5; const x = point[0] + radius * Math.cos(angle); const y = point[1] + radius * Math.sin(angle); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); }
        ctx.closePath(); ctx.fill(); ctx.stroke(); ctx.restore();
    }

    function renderCanvas(canvas, state, type) {
        if (!canvas || canvas.closest(".hidden")) return;
        const ctx = canvas.getContext("2d"); const width = canvas.width; const height = canvas.height;
        const bounds = activeBounds(); const functionName = activeFunction();
        ctx.clearRect(0, 0, width, height); ctx.drawImage(makeLandscape(functionName, bounds, width, height), 0, 0);
        drawAxes(ctx, bounds, width, height);

        if (!state) { drawKnownOptimum(ctx, bounds, width, height); return; }
        const positions = Array.isArray(state.positions) ? state.positions : [];
        drawTrails(ctx, trails[type], bounds, width, height, type === "pso" ? PSO_COLOR : GWO_COLOR);

        if (type === "pso") renderPso(ctx, state, positions, bounds, width, height);
        else renderGwo(ctx, state, positions, bounds, width, height);
        drawKnownOptimum(ctx, bounds, width, height);
    }

    function renderPso(ctx, state, positions, bounds, width, height) {
        const pbest = Array.isArray(state.pbest) ? state.pbest : [];
        const velocities = Array.isArray(state.velocities) ? state.velocities : [];
        const gbest = Array.isArray(state.gbest) ? state.gbest : state.best_solution;
        const gbestPoint = Array.isArray(gbest) && gbest.length >= 2 ? worldToCanvas(gbest, bounds, width, height) : null;

        // Faint links show personal-best and global-best pull; arrows show actual PSO velocity.
        positions.forEach((position, index) => {
            const p = worldToCanvas(position, bounds, width, height);
            if (pbest[index]) { const target = worldToCanvas(pbest[index], bounds, width, height); drawLine(ctx, p, target, PSO_COLOR, true, 0.22); drawDiamond(ctx, target, PSO_COLOR, 3.5); }
            if (gbestPoint && index % 3 === 0) drawLine(ctx, p, gbestPoint, GWO_COLOR, true, 0.08);
            if (velocities[index]) {
                const vx = Number(velocities[index][0]) || 0; const vy = Number(velocities[index][1]) || 0;
                const endWorld = [Number(position[0]) + vx * 0.45, Number(position[1]) + vy * 0.45];
                const end = worldToCanvas(endWorld, bounds, width, height); drawArrow(ctx, p, end, "#e0f2fe", 0.5);
            }
        });

        ctx.save(); ctx.fillStyle = PSO_COLOR; ctx.strokeStyle = "#dff6ff"; ctx.lineWidth = 1;
        positions.forEach((position) => { const p = worldToCanvas(position, bounds, width, height); ctx.beginPath(); ctx.arc(p[0], p[1], 4.4, 0, Math.PI * 2); ctx.fill(); ctx.stroke(); }); ctx.restore();
        if (gbestPoint) { drawStar(ctx, gbestPoint, GWO_COLOR, 9); ctx.save(); ctx.fillStyle = GWO_COLOR; ctx.font = "bold 11px system-ui"; ctx.fillText("gBest", gbestPoint[0] + 10, gbestPoint[1] + 12); ctx.restore(); }
        if (positions.length && pbest[0]) { const p = worldToCanvas(pbest[0], bounds, width, height); ctx.save(); ctx.fillStyle = PSO_COLOR; ctx.font = "10px system-ui"; ctx.fillText("pBest", p[0] + 5, p[1] - 5); ctx.restore(); }
    }

    function renderGwo(ctx, state, positions, bounds, width, height) {
        const wolves = Array.isArray(state.wolves) ? state.wolves : positions.map((position, id) => ({ position, role: "omega", id }));
        const leaders = { alpha: state.alpha_position, beta: state.beta_position, delta: state.delta_position };
        const a = Number(state.a) || 0;

        // Encircling prey: concentric regions around alpha contract as a falls 2 -> 0.
        if (Array.isArray(leaders.alpha)) {
            const center = worldToCanvas(leaders.alpha, bounds, width, height); const radius = Math.max(3, a * Math.min(width, height) * 0.055);
            ctx.save(); ctx.strokeStyle = ROLE_COLORS.alpha; ctx.lineWidth = 1.25; ctx.globalAlpha = 0.42; ctx.setLineDash([5, 5]);
            ctx.beginPath(); ctx.arc(center[0], center[1], radius * 0.55, 0, Math.PI * 2); ctx.stroke(); ctx.beginPath(); ctx.arc(center[0], center[1], radius, 0, Math.PI * 2); ctx.stroke(); ctx.restore();
        }

        // Hunting behaviour: wolves receive guidance from alpha, beta and delta.
        const leaderPoints = Object.values(leaders).filter((p) => Array.isArray(p) && p.length >= 2).map((p) => worldToCanvas(p, bounds, width, height));
        wolves.forEach((wolf) => {
            const point = worldToCanvas(wolf.position || [wolf.x, wolf.y], bounds, width, height);
            if (wolf.role === "omega") leaderPoints.forEach((leader, index) => drawLine(ctx, point, leader, ROLE_COLORS[["alpha", "beta", "delta"][index]], true, 0.10));
        });

        ctx.save();
        wolves.forEach((wolf) => {
            const role = wolf.role || "omega"; const color = ROLE_COLORS[role] || ROLE_COLORS.omega; const p = worldToCanvas(wolf.position || [wolf.x, wolf.y], bounds, width, height);
            ctx.fillStyle = color; ctx.strokeStyle = role === "omega" ? "rgba(241,245,249,0.55)" : "#f8fafc"; ctx.lineWidth = role === "omega" ? 0.7 : 1.5;
            ctx.beginPath(); ctx.arc(p[0], p[1], role === "omega" ? 3.6 : 6.2, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
            if (role !== "omega") {
                const label = ROLE_LABELS[role]; ctx.font = "bold 11px system-ui"; ctx.fillStyle = color; ctx.fillText(label, p[0] + 8, p[1] - 8);
            }
        }); ctx.restore();

        ctx.save(); ctx.fillStyle = "#cbd5e1"; ctx.font = "10px system-ui"; ctx.fillText(state.phase === "Exploration" ? "Exploration · |A| can exceed 1" : "Exploitation · contracting search", 10, height - 12); ctx.restore();
    }

    async function startSimulation() {
        if (running || paused || experimentsRunning) return;
        showError("");
        let populationSize; let maxIterations;
        try {
            populationSize = readInteger("population", "Population size", 4, 200);
            maxIterations = readInteger("maxIterations", "Maximum iterations", 1, 2000);
        } catch (error) { showError(error.message); return; }

        await resetSimulation(false);
        const functionName = currentFunction(); const mode = currentMode();
        const payload = {
            mode,
            function: functionName,
            population_size: populationSize,
            max_iterations: maxIterations,
            bounds: boundsForFunction(functionName),
        };
        try {
            const snapshot = await api("/api/session", { method: "POST", body: payload });
            sessionId = snapshot.session_id;
            sessionMode = snapshot.mode; sessionFunction = snapshot.function; sessionBounds = snapshot.bounds;
            running = true; paused = false; finished = false; setStatus("Running", "running");
            applySnapshot(snapshot); startTimer();
        } catch (error) { showError(error.message); setStatus("Error", null); }
        updateButtons();
    }

    async function pauseSimulation() {
        if (!sessionId || !running || paused || finished) return;
        try { const snapshot = await api(`/api/session/${encodeURIComponent(sessionId)}/pause`, { method: "POST", body: {} }); paused = true; applySnapshot(snapshot); setStatus("Paused", "paused"); }
        catch (error) { showError(error.message); } finally { updateButtons(); }
    }

    async function resumeSimulation() {
        if (!sessionId || !running || !paused || finished) return;
        try { const snapshot = await api(`/api/session/${encodeURIComponent(sessionId)}/resume`, { method: "POST", body: {} }); paused = false; applySnapshot(snapshot); setStatus("Running", "running"); startTimer(); }
        catch (error) { showError(error.message); } finally { updateButtons(); }
    }

    async function resetSimulation(clearError = true) {
        stopTimer();
        const oldSessionId = sessionId;
        sessionId = null; psoState = null; gwoState = null; running = false; paused = false; finished = false; inFlight = false; latestAnalysis = null;
        sessionMode = currentMode(); sessionFunction = currentFunction(); sessionBounds = boundsForFunction(sessionFunction); clearTrails();
        if (chart) window.ConvergenceChart.resetConvergenceChart(chart, sessionMode);
        renderAnalysis(null); setStatus("Ready", null); if (clearError) showError("");
        setText("psoIteration", `0 / ${$("maxIterations").value || 100}`); setText("gwoIteration", `0 / ${$("maxIterations").value || 100}`);
        setText("psoBest", "—"); setText("gwoBest", "—"); setText("psoBestSolution", "—"); setText("gwoBestSolution", "—"); setText("psoAverage", "—"); setText("gwoAverage", "—");
        setText("psoTime", "0.000 s"); setText("gwoTime", "0.000 s"); setText("psoProgressText", "0%"); setText("gwoProgressText", "0%"); setText("psoStatus", "Idle"); setText("gwoPhase", "Idle");
        const psoProgress = $("psoProgress"); if (psoProgress) psoProgress.style.width = "0%"; const gwoProgress = $("gwoProgress"); if (gwoProgress) gwoProgress.style.width = "0%";
        if (oldSessionId) { try { await api(`/api/session/${encodeURIComponent(oldSessionId)}`, { method: "DELETE", body: {} }); } catch (error) { if (clearError) showError(error.message); } }
        updateBoundsInfo(); updateButtons(); renderAll();
    }

    async function runExperiments() {
        if (experimentsRunning) return;
        let populationSize; let maxIterations;
        try { populationSize = readInteger("population", "Population size", 4, 200); maxIterations = readInteger("maxIterations", "Maximum iterations", 1, 2000); }
        catch (error) { showError(error.message); return; }

        experimentsRunning = true; showError(""); setText("experimentsStatus", "Running 10 independent experiments for PSO and GWO…"); $("experimentsResults").innerHTML = ""; updateButtons();
        try {
            await resetSimulation(false); experimentsRunning = true; // reset must not re-enable controls during this request
            const functionName = currentFunction();
            const payload = { function: functionName, population_size: populationSize, max_iterations: maxIterations, bounds: boundsForFunction(functionName) };
            const result = await api("/api/experiments", { method: "POST", body: payload });
            renderExperiments(result); setText("experimentsStatus", `Completed ${result.experiments} independent experiments per algorithm using different random seeds.`); setStatus("10 experiments complete", "finished");
        } catch (error) { showError(error.message); setText("experimentsStatus", "Experiments failed."); }
        finally { experimentsRunning = false; updateButtons(); }
    }

    function renderExperiments(result) {
        const results = result.results || {}; const pso = results.PSO; const gwo = results.GWO; if (!pso || !gwo) throw new Error("Experiment results were incomplete.");
        const metrics = [
            ["average_best_fitness", "Average best fitness", formatNumber],
            ["best_fitness", "Best fitness", formatNumber],
            ["worst_fitness", "Worst fitness", formatNumber],
            ["standard_deviation", "Standard deviation", formatNumber],
            ["average_execution_time", "Average execution time", formatTime],
        ];
        const rows = metrics.map(([key, label, formatter]) => `<tr><td>${label}</td><td>${escapeHtml(formatter(pso[key]))}</td><td>${escapeHtml(formatter(gwo[key]))}</td></tr>`).join("");
        $("experimentsResults").innerHTML = `<div class="table-scroll"><table><thead><tr><th>Metric</th><th>PSO</th><th>GWO</th></tr></thead><tbody>${rows}</tbody></table></div>`;
    }

    async function onFunctionChanged() { await resetSimulation(); updateBoundsInfo(); renderAll(); }
    async function onModeChanged() { await resetSimulation(); renderMode(); }

    function bindEvents() {
        $("startBtn").addEventListener("click", () => { void startSimulation(); });
        $("pauseBtn").addEventListener("click", () => { void pauseSimulation(); });
        $("resumeBtn").addEventListener("click", () => { void resumeSimulation(); });
        $("resetBtn").addEventListener("click", () => { void resetSimulation(); });
        $("runExperimentsBtn").addEventListener("click", () => { void runExperiments(); });
        $("function").addEventListener("change", () => { void onFunctionChanged(); });
        $("mode").addEventListener("change", () => { void onModeChanged(); });
        $("speed").addEventListener("input", () => { $("speedValue").textContent = `${$("speed").value}x`; });
        $("maxIterations").addEventListener("change", () => { if (!sessionId) { setText("psoIteration", `0 / ${$("maxIterations").value}`); setText("gwoIteration", `0 / ${$("maxIterations").value}`); } });
    }

    async function init() {
        bindEvents();
        try { chart = window.ConvergenceChart.createConvergenceChart("convergenceChart"); }
        catch (error) { showError(error.message); }
        try {
            const info = await api("/api/functions");
            const bounds = info.bounds || {};
            for (const [name, value] of Object.entries(bounds)) FUNCTION_BOUNDS[name] = value;
        } catch (_) { /* Built-in matching bounds keep rendering available; start will surface API errors. */ }
        renderMode(); updateBoundsInfo(); updateButtons(); renderAll();
        renderHandle = requestAnimationFrame(function frame() { renderAll(); renderHandle = requestAnimationFrame(frame); });
    }

    document.addEventListener("DOMContentLoaded", () => { void init(); });
})();
