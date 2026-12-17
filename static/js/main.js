// VisionSeq AI - Interactive Frontend Controller

let marketChart = null;

// Tab Switching
function switchTab(tabId) {
    document.querySelectorAll('.tab-content').forEach(el => el.classList.add('hidden'));
    document.getElementById(tabId).classList.remove('hidden');

    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.classList.remove('active-tab');
        btn.classList.add('text-slate-400', 'border-transparent');
    });

    const activeBtn = document.getElementById('btn-' + tabId);
    if (activeBtn) {
        activeBtn.classList.add('active-tab');
        activeBtn.classList.remove('text-slate-400', 'border-transparent');
    }

    if (tabId === 'tab-rnn' && marketChart) {
        setTimeout(() => marketChart.resize(), 100);
    }
}

// -------------------------------------------------------------------------
// CNN Vision Triage
// -------------------------------------------------------------------------

async function runCNNInference() {
    const caseSelect = document.getElementById('cnn-case-select');
    const caseId = caseSelect.value;
    const loader = document.getElementById('cnn-img-loader');
    loader.classList.remove('hidden');

    try {
        const res = await fetch('/api/cnn/classify', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ case_id: caseId })
        });
        const data = await res.json();

        // Update Images
        document.getElementById('cnn-input-img').src = data.images.original;
        document.getElementById('cnn-case-title').innerText = data.case_name;
        document.getElementById('cnn-clinical-desc').innerText = data.clinical_note;

        document.getElementById('cnn-fmap1').src = data.images.fmap_conv1;
        document.getElementById('cnn-fmap2').src = data.images.fmap_conv2;
        document.getElementById('cnn-fmap3').src = data.images.fmap_conv3;

        // Diagnosis Output
        const predLabel = document.getElementById('cnn-prediction-label');
        predLabel.innerText = data.prediction;
        if (data.prediction === 'Pneumonia') {
            predLabel.className = 'text-3xl font-extrabold text-rose-400 flex items-center';
        } else {
            predLabel.className = 'text-3xl font-extrabold text-emerald-400 flex items-center';
        }

        document.getElementById('cnn-ground-truth').innerText = data.ground_truth;
        
        const matchBadge = document.getElementById('cnn-match-badge');
        if (data.is_correct) {
            matchBadge.className = 'px-2 py-0.5 text-xs font-bold rounded-full bg-emerald-950 text-emerald-400 border border-emerald-800';
            matchBadge.innerHTML = '<i class="fa-solid fa-circle-check mr-1"></i> Match';
        } else {
            matchBadge.className = 'px-2 py-0.5 text-xs font-bold rounded-full bg-rose-950 text-rose-400 border border-rose-800';
            matchBadge.innerHTML = '<i class="fa-solid fa-circle-xmark mr-1"></i> Misclassification';
        }

        // Probabilities
        document.getElementById('cnn-prob-pneumonia').innerText = data.probabilities.Pneumonia + '%';
        document.getElementById('cnn-bar-pneumonia').style.width = data.probabilities.Pneumonia + '%';

        document.getElementById('cnn-prob-normal').innerText = data.probabilities.Normal + '%';
        document.getElementById('cnn-bar-normal').style.width = data.probabilities.Normal + '%';

        document.getElementById('cnn-confidence-val').innerText = data.confidence + '%';

        // Also update filter input image in Tab 3
        const filterInput = document.getElementById('filter-input-img');
        if (filterInput && (!filterInput.src || filterInput.src.endsWith('#'))) {
            filterInput.src = data.images.original;
        }

    } catch (err) {
        console.error('CNN inference failed:', err);
    } finally {
        loader.classList.add('hidden');
    }
}

// -------------------------------------------------------------------------
// RNN Sequence Forecaster
// -------------------------------------------------------------------------

async function runRNNForecast() {
    const asset = document.getElementById('rnn-asset-select').value;
    const cellType = document.getElementById('rnn-model-select').value;
    const horizon = parseInt(document.getElementById('rnn-horizon-select').value);
    const loader = document.getElementById('rnn-chart-loader');

    loader.classList.remove('hidden');

    try {
        const res = await fetch('/api/rnn/forecast', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                asset: asset,
                cell_type: cellType,
                window_size: 30,
                horizon: horizon
            })
        });
        const data = await res.json();

        // Update badge
        const assetNameMap = {
            'Energy_Index': 'S&P Energy Sector',
            'Crypto_Asset': 'Crypto Volatility Asset',
            'Tech_Index': 'Tech Growth Index'
        };
        document.getElementById('chart-asset-badge').innerText = assetNameMap[data.asset] || data.asset;

        // Render Chart
        updateChart(data);

        // Update Metrics Table
        updateMetricsTable(data.results);

    } catch (err) {
        console.error('RNN forecast failed:', err);
    } finally {
        loader.classList.add('hidden');
    }
}

function updateChart(data) {
    const ctx = document.getElementById('marketForecastChart').getContext('2d');

    const histLen = data.history_prices.length;
    const horizLen = data.ground_truth_prices.length;
    const labels = [...data.history_dates, ...data.forecast_dates];

    // Historical dataset: nulls during future horizon
    const histData = [...data.history_prices, ...Array(horizLen).fill(null)];

    // Ground truth future dataset: connect from last historical point
    const lastHistPrice = data.history_prices[histLen - 1];
    const trueFutureData = Array(histLen - 1).fill(null);
    trueFutureData.push(lastHistPrice);
    trueFutureData.push(...data.ground_truth_prices);

    const datasets = [
        {
            label: 'Historical Window (30 Days)',
            data: histData,
            borderColor: '#22d3ee', // Cyan
            backgroundColor: 'rgba(34, 211, 238, 0.05)',
            fill: true,
            borderWidth: 2,
            tension: 0.15,
            pointRadius: 1
        },
        {
            label: 'Actual Future Ground Truth',
            data: trueFutureData,
            borderColor: '#cbd5e1', // Slate 300
            borderWidth: 2.5,
            tension: 0.15,
            pointRadius: 3,
            pointBackgroundColor: '#ffffff'
        }
    ];

    // Colors for models
    const modelColors = {
        'LSTM': { border: '#34d399', bg: 'rgba(52, 211, 153, 0.1)' },  // Emerald
        'GRU': { border: '#c084fc', bg: 'rgba(192, 132, 252, 0.1)' },   // Purple
        'RNN': { border: '#fbbf24', bg: 'rgba(251, 191, 36, 0.1)', dash: [5, 5] } // Amber dashed
    };

    for (const [mName, mResult] of Object.entries(data.results)) {
        const mSeries = Array(histLen - 1).fill(null);
        mSeries.push(lastHistPrice);
        mSeries.push(...mResult.forecast);

        const col = modelColors[mName] || { border: '#38bdf8' };
        datasets.push({
            label: `${mName} Forecast`,
            data: mSeries,
            borderColor: col.border,
            borderWidth: 2.5,
            borderDash: col.dash || [],
            tension: 0.2,
            pointRadius: 3,
            pointBackgroundColor: col.border
        });
    }

    if (marketChart) {
        marketChart.destroy();
    }

    marketChart = new Chart(ctx, {
        type: 'line',
        data: { labels, datasets },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { mode: 'index', intersect: false },
            plugins: {
                legend: {
                    position: 'top',
                    labels: { color: '#94a3b8', font: { size: 11 } }
                },
                tooltip: {
                    backgroundColor: '#0f172a',
                    titleColor: '#f8fafc',
                    bodyColor: '#cbd5e1',
                    borderColor: '#334155',
                    borderWidth: 1
                }
            },
            scales: {
                x: {
                    grid: { color: '#1e293b' },
                    ticks: { color: '#64748b', maxTicksLimit: 12 }
                },
                y: {
                    grid: { color: '#1e293b' },
                    ticks: {
                        color: '#64748b',
                        callback: val => '$' + val.toFixed(1)
                    }
                }
            }
        }
    });
}

function updateMetricsTable(results) {
    const tbody = document.getElementById('rnn-metrics-body');
    tbody.innerHTML = '';

    const order = ['LSTM', 'GRU', 'RNN'];
    for (const mName of order) {
        if (!results[mName]) continue;
        const res = results[mName];
        const m = res.metrics;

        const tr = document.createElement('tr');
        tr.className = 'hover:bg-slate-900/50 transition';

        let badge = '';
        if (mName === 'LSTM') {
            badge = '<span class="px-2 py-0.5 rounded text-emerald-400 bg-emerald-950 border border-emerald-800 font-bold">LSTM (Hochreiter)</span>';
        } else if (mName === 'GRU') {
            badge = '<span class="px-2 py-0.5 rounded text-purple-400 bg-purple-950 border border-purple-800 font-bold">GRU (Cho et al.)</span>';
        } else {
            badge = '<span class="px-2 py-0.5 rounded text-amber-400 bg-amber-950 border border-amber-800 font-bold">Vanilla RNN (Elman)</span>';
        }

        let gatesBadge = '';
        if (mName === 'LSTM') {
            gatesBadge = '<span class="text-xs text-slate-400">Forget (f_t), Input (i_t), Output (o_t) + Cell</span>';
        } else if (mName === 'GRU') {
            gatesBadge = '<span class="text-xs text-slate-400">Reset (r_t), Update (z_t)</span>';
        } else {
            gatesBadge = '<span class="text-xs text-rose-400">None (Prone to Vanishing Gradient)</span>';
        }

        tr.innerHTML = `
            <td class="px-5 py-3.5 font-semibold">${badge}</td>
            <td class="px-5 py-3.5 text-cyan-300 font-bold">${m.mse.toFixed(4)}</td>
            <td class="px-5 py-3.5 text-slate-200">$${m.rmse.toFixed(2)}</td>
            <td class="px-5 py-3.5 text-slate-200">$${m.mae.toFixed(2)}</td>
            <td class="px-5 py-3.5 text-slate-200">${m.mape.toFixed(2)}%</td>
            <td class="px-5 py-3.5 text-emerald-400 font-bold">${m.dir_acc.toFixed(1)}%</td>
            <td class="px-5 py-3.5">${gatesBadge}</td>
        `;
        tbody.appendChild(tr);
    }
}

// -------------------------------------------------------------------------
// 2D Convolution Kernel Sandbox
// -------------------------------------------------------------------------

const PRESETS = {
    'sobel_horizontal': {
        name: 'Sobel Horizontal (Vertical Edges)',
        desc: 'Detects vertical boundaries and structural edges in the radiograph.',
        matrix: [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
    },
    'sobel_vertical': {
        name: 'Sobel Vertical (Horizontal Edges)',
        desc: 'Detects horizontal rib margins, diaphragm boundaries, and clavicle lines.',
        matrix: [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]
    },
    'edge_laplacian': {
        name: 'Laplacian Edge Detector',
        desc: 'Second-order isotropic derivative isolating edges across all orientations.',
        matrix: [[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]]
    },
    'sharpen': {
        name: 'Pulmonary Texture Sharpening',
        desc: 'Emphasizes fine vascular tree markings and bronchial wall textures.',
        matrix: [[0, -1, 0], [-1, 5, -1], [0, -1, 0]]
    },
    'gaussian_blur': {
        name: 'Gaussian Smoothing Filter',
        desc: 'Suppresses high-frequency sensor noise and anatomical graininess.',
        matrix: [[0.06, 0.12, 0.06], [0.12, 0.25, 0.12], [0.06, 0.12, 0.06]]
    }
};

function selectPresetKernel(presetKey) {
    const p = PRESETS[presetKey];
    if (!p) return;

    document.getElementById('kernel-desc-text').innerText = p.desc;
    for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) {
            document.getElementById(`k${r}${c}`).value = p.matrix[r][c];
        }
    }
    applyCustomFilter();
}

async function applyCustomFilter() {
    const matrix = [];
    for (let r = 0; r < 3; r++) {
        const row = [];
        for (let c = 0; c < 3; c++) {
            const val = parseFloat(document.getElementById(`k${r}${c}`).value) || 0;
            row.push(val);
        }
        matrix.push(row);
    }

    const loader = document.getElementById('filter-loader');
    loader.classList.remove('hidden');

    try {
        const res = await fetch('/api/cnn/filter', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                case_id: 'CASE-101',
                kernel_type: 'custom',
                custom_matrix: matrix
            })
        });
        const data = await res.json();

        document.getElementById('filter-input-img').src = data.input_image;
        document.getElementById('filter-output-img').src = data.filtered_image;

        document.getElementById('filter-stats').innerHTML = `
            <span>Min: ${data.stats.min_val}</span>
            <span>Max: ${data.stats.max_val}</span>
            <span>Mean: ${data.stats.mean_val}</span>
        `;
    } catch (err) {
        console.error('Filter application failed:', err);
    } finally {
        loader.classList.add('hidden');
    }
}

// -------------------------------------------------------------------------
// Initializer
// -------------------------------------------------------------------------

document.addEventListener('DOMContentLoaded', () => {
    // Initial CNN triage
    runCNNInference();

    // Initial RNN forecast
    runRNNForecast();

    // Initial Filter
    applyCustomFilter();

    // Case change listener
    document.getElementById('cnn-case-select').addEventListener('change', runCNNInference);
});
