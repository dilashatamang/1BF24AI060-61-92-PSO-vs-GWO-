/* Chart.js convergence chart.  Data always comes from Python algorithm histories. */
(function () {
    "use strict";

    const PSO_COLOR = "#38bdf8";
    const GWO_COLOR = "#f59e0b";
    const GRID_COLOR = "rgba(148, 163, 184, 0.13)";
    const TEXT_COLOR = "#93a4bb";

    function createConvergenceChart(canvasId) {
        if (typeof Chart === "undefined") {
            throw new Error("Chart.js could not be loaded. Check your internet connection or vendor chart.umd.min.js.");
        }
        const canvas = document.getElementById(canvasId);
        if (!canvas) throw new Error(`Canvas '${canvasId}' was not found.`);

        return new Chart(canvas.getContext("2d"), {
            type: "line",
            data: {
                labels: [],
                datasets: [
                    {
                        label: "PSO",
                        data: [],
                        borderColor: PSO_COLOR,
                        backgroundColor: "rgba(56, 189, 248, 0.10)",
                        borderWidth: 2,
                        pointRadius: 0,
                        pointHoverRadius: 3,
                        tension: 0.22,
                        fill: false,
                    },
                    {
                        label: "GWO",
                        data: [],
                        borderColor: GWO_COLOR,
                        backgroundColor: "rgba(245, 158, 11, 0.10)",
                        borderWidth: 2,
                        pointRadius: 0,
                        pointHoverRadius: 3,
                        tension: 0.22,
                        fill: false,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                animation: { duration: 0 },
                normalized: true,
                interaction: { intersect: false, mode: "index" },
                plugins: {
                    legend: {
                        labels: { color: "#dbe7f5", usePointStyle: true, boxWidth: 8, padding: 18 },
                    },
                    tooltip: {
                        backgroundColor: "#111a2b",
                        borderColor: "#334155",
                        borderWidth: 1,
                        titleColor: "#edf4ff",
                        bodyColor: "#cbd5e1",
                    },
                },
                scales: {
                    x: {
                        title: { display: true, text: "Iteration", color: TEXT_COLOR },
                        ticks: { color: TEXT_COLOR, maxTicksLimit: 12, precision: 0 },
                        grid: { color: GRID_COLOR },
                        border: { color: GRID_COLOR },
                    },
                    y: {
                        title: { display: true, text: "Best fitness", color: TEXT_COLOR },
                        ticks: { color: TEXT_COLOR, maxTicksLimit: 8 },
                        grid: { color: GRID_COLOR },
                        border: { color: GRID_COLOR },
                        beginAtZero: true,
                    },
                },
            },
        });
    }

    function updateConvergenceChart(chart, psoHistory, gwoHistory, active) {
        if (!chart) return;
        const pso = Array.isArray(psoHistory) ? psoHistory : [];
        const gwo = Array.isArray(gwoHistory) ? gwoHistory : [];
        const length = Math.max(pso.length, gwo.length);
        chart.data.labels = Array.from({ length }, (_, index) => index);
        chart.data.datasets[0].data = pso;
        chart.data.datasets[1].data = gwo;
        chart.data.datasets[0].hidden = active === "gwo";
        chart.data.datasets[1].hidden = active === "pso";
        chart.update("none");
    }

    function resetConvergenceChart(chart, active) {
        updateConvergenceChart(chart, [], [], active || "compare");
    }

    window.ConvergenceChart = {
        createConvergenceChart,
        updateConvergenceChart,
        resetConvergenceChart,
    };
})();
