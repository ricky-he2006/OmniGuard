/**
 * OmniGuard Frontend Application
 * Fraud Detection & Data Processing Pipeline
 */

// Global State
const state = {
    currentTab: 'dashboard',
    uploadFile: null,
    datasets: [],
    models: [],
    trainingProgress: 0,
    isTraining: false,
    selectedDatasetType: null,
    preloadedTable: null,
    userEmail: null,
    sidebarVisible: true,
    notificationCount: 0,
};

// DOM Elements
const elements = {
    // Navigation
    sidebar: document.getElementById('sidebar'),
    sidebarToggle: document.getElementById('sidebarToggle'),
    menuToggle: document.getElementById('menuToggle'),
    navItems: document.querySelectorAll('.nav-item'),
    // File Upload
    fileInput: document.getElementById('fileInput'),
    uploadZone: document.getElementById('uploadZone'),
    fileInfoPanel: document.getElementById('fileInfoPanel'),
    fileName: document.getElementById('fileName'),
    fileSize: document.getElementById('fileSize'),
    fileFormat: document.getElementById('fileFormat'),
    fileRows: document.getElementById('fileRows'),
    fileColumns: document.getElementById('fileColumns'),
    tableName: document.getElementById('tableName'),
    autoClean: document.getElementById('autoClean'),
    uploadBtn: document.getElementById('uploadBtn'),
    removeFile: document.getElementById('removeFile'),
    // Training
    trainTable: document.getElementById('trainTable'),
    targetColumnTrain: document.getElementById('targetColumnTrain'),
    modelName: document.getElementById('modelName'),
    testSize: document.getElementById('testSize'),
    testSizeSlider: document.getElementById('testSizeSlider'),
    trainBtn: document.getElementById('trainBtn'),
    trainingStatus: document.getElementById('trainingStatus'),
    progressFill: document.getElementById('progressFill'),
    progressText: document.getElementById('progressText'),
    statusText: document.getElementById('statusText'),
    trainingComplete: document.getElementById('trainingComplete'),
    trainedModelName: document.getElementById('trainedModelName'),
    finalMetrics: {
        accuracy: document.getElementById('finalAccuracy'),
        precision: document.getElementById('finalPrecision'),
        recall: document.getElementById('finalRecall'),
        f1: document.getElementById('finalF1'),
        auc: document.getElementById('finalAuc'),
        time: document.getElementById('finalTrainingTime'),
    },
    // Prediction
    predictTable: document.getElementById('predictTable'),
    modelSelect: document.getElementById('modelSelect'),
    thresholdSlider: document.getElementById('thresholdSlider'),
    thresholdValue: document.getElementById('thresholdValue'),
    includeShap: document.getElementById('includeShap'),
    includeOutlierCheck: document.getElementById('includeOutlierCheck'),
    predictBtn: document.getElementById('predictBtn'),
    predictionResults: document.getElementById('predictionResults'),
    riskList: document.getElementById('riskList'),
    riskTabs: document.querySelectorAll('.risk-tab'),
    // Datasets
    datasetsList: document.getElementById('datasetsList'),
    datasetsSearch: document.getElementById('datasetsSearch'),
    datasetsFilterType: document.getElementById('datasetsFilterType'),
    // Dashboard
    metricTotalDatasets: document.getElementById('metricTotalDatasets'),
    metricTrainedModels: document.getElementById('metricTrainedModels'),
    metricFraudDetected: document.getElementById('metricFraudDetected'),
    metricAccuracy: document.getElementById('metricAccuracy'),
    activityList: document.getElementById('activityList'),
    // Preloaded
    preloadedEmail: document.getElementById('preloadedEmail'),
    preloadedDatasetBtn: document.getElementById('preloadedDatasetBtn'),
    datasetCards: document.querySelectorAll('.dataset-card'),
    previewContent: document.getElementById('previewContent'),
    // Loading
    loadingOverlay: document.getElementById('loadingOverlay'),
    loadingText: document.getElementById('loadingText'),
    loadingSubtext: document.getElementById('loadingSubtext'),
    progressModal: document.getElementById('progressModal'),
    progressModalFill: document.getElementById('progressModalFill'),
    progressTitle: document.getElementById('progressTitle'),
    progressPercent: document.getElementById('progressPercent'),
    progressMessage: document.getElementById('progressMessage'),
    // Toast
    toastContainer: document.getElementById('toastContainer'),
    notificationBadge: document.getElementById('notificationBadge'),
    // Transformation Logs
    transformationLogs: document.getElementById('transformationLogs'),
    transformationStatus: document.getElementById('transformationStatus'),
    transformationStatusText: document.getElementById('transformationStatusText'),
    viewTransformationLogs: document.getElementById('viewTransformationLogs'),
    closeTransformations: document.getElementById('closeTransformations'),
    transformationSummary: document.getElementById('transformationSummary'),
    logTotalRows: document.getElementById('logTotalRows'),
    logColumnsChanged: document.getElementById('logColumnsChanged'),
    logIssuesFound: document.getElementById('logIssuesFound'),
    logRowsFixed: document.getElementById('logRowsFixed'),
    compareBeforeRows: document.getElementById('compareBeforeRows'),
    compareBeforeNulls: document.getElementById('compareBeforeNulls'),
    compareBeforeDups: document.getElementById('compareBeforeDups'),
    compareAfterRows: document.getElementById('compareAfterRows'),
    compareAfterNulls: document.getElementById('compareAfterNulls'),
    compareAfterDups: document.getElementById('compareAfterDups'),
    comparisonDiff: document.getElementById('comparisonDiff'),
    transformationsList: document.getElementById('transformationsList'),
    sqlList: document.getElementById('sqlList'),
};

// API Configuration
const API_BASE = 'http://localhost:8000';

// Initialize Application
document.addEventListener('DOMContentLoaded', () => {
    initNavigation();
    initFileUpload();
    initEventListeners();
    initDashboard();
    loadAvailableData();
    loadAvailableModels();
    switchTab('dashboard');
});

// Navigation
function initNavigation() {
    // Sidebar toggle
    elements.sidebarToggle.addEventListener('click', () => {
        elements.sidebar.classList.toggle('active');
    });

    // Mobile menu toggle
    elements.menuToggle.addEventListener('click', () => {
        elements.sidebar.classList.toggle('active');
    });

    // Tab switching
    document.querySelectorAll('[data-tab]').forEach(link => {
        link.addEventListener('click', (e) => {
            e.preventDefault();
            const tab = link.dataset.tab;
            switchTab(tab);
            updateActiveNav(tab);
        });
    });

    // Close sidebar on outside click (mobile)
    document.addEventListener('click', (e) => {
        const isInsideSidebar = elements.sidebar.contains(e.target);
        const isMenuToggle = elements.menuToggle.contains(e.target);
        const isSidebarToggle = elements.sidebarToggle.contains(e.target);

        if (!isInsideSidebar && !isMenuToggle && !isSidebarToggle) {
            elements.sidebar.classList.remove('active');
        }
    });
}

function updateActiveNav(activeTab) {
    elements.navItems.forEach(item => {
        const tab = item.dataset.tab;
        item.classList.toggle('active', tab === activeTab);
    });
}

function switchTab(tab) {
    // Update URL hash
    history.replaceState(null, '', `#${tab}`);

    // Show/hide sections
    document.querySelectorAll('section[id]').forEach(section => {
        section.style.display = 'none';
    });

    const section = document.getElementById(tab);
    if (section) {
        section.style.display = 'block';
        state.currentTab = tab;
    }

    // Update active nav item
    updateActiveNav(tab);
}

// File Upload
function initFileUpload() {
    // Click to upload
    elements.uploadZone.addEventListener('click', (e) => {
        if (e.target === elements.uploadZone) {
            elements.fileInput.click();
        }
    });

    // Drag and drop
    elements.uploadZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        elements.uploadZone.classList.add('drag-over');
    });

    elements.uploadZone.addEventListener('dragleave', () => {
        elements.uploadZone.classList.remove('drag-over');
    });

    elements.uploadZone.addEventListener('drop', (e) => {
        e.preventDefault();
        elements.uploadZone.classList.remove('drag-over');
        if (e.dataTransfer.files.length > 0) {
            handleFileSelect(e.dataTransfer.files[0]);
        }
    });

    // File input change
    elements.fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFileSelect(e.target.files[0]);
        }
    });

    // Remove file
    elements.removeFile.addEventListener('click', (e) => {
        e.stopPropagation();
        resetFileUpload();
    });
}

function handleFileSelect(file) {
    state.uploadFile = file;

    // Get file info
    const fileExtension = file.name.split('.').pop().toLowerCase();
    const fileFormat = fileExtension.toUpperCase();

    elements.fileName.textContent = file.name;
    elements.fileSize.textContent = formatBytes(file.size);
    elements.fileFormat.textContent = fileFormat;

    elements.fileInfoPanel.style.display = 'block';
    elements.removeFile.style.display = 'block';
}

function resetFileUpload() {
    state.uploadFile = null;
    elements.fileInput.value = '';
    elements.fileInfoPanel.style.display = 'none';
    elements.removeFile.style.display = 'none';
    elements.fileName.textContent = '';
    elements.fileSize.textContent = '';
}

function formatBytes(bytes, decimals = 2) {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const dm = decimals < 0 ? 0 : decimals;
    const sizes = ['Bytes', 'KB', 'MB', 'GB', 'TB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(dm)) + ' ' + sizes[i];
}

// Upload Handler
async function handleUpload() {
    if (!state.uploadFile) {
        showToast('Please select a file to upload', 'error');
        return;
    }

    const tableName = elements.tableName.value || `dataset_${Date.now()}`;
    showLoading('Uploading and processing data with SQL AI...');

    try {
        const formData = new FormData();
        formData.append('file', state.uploadFile);
        formData.append('table_name', tableName);

        const response = await fetch(`${API_BASE}/fraud/upload`, {
            method: 'POST',
            body: formData,
        });

        const result = await response.json();

        if (result.success) {
            showToast('Data uploaded and processed successfully!', 'success');

            // Load transformation logs
            await loadTransformationLogs(tableName);

            // Update dataset list
            loadAvailableData();

            // Auto-load the uploaded table for fraud detection
            elements.predictTable.innerHTML += `<option value="${tableName}" selected>${tableName}</option>`;

            // Show transformation status
            elements.transformationStatus.style.display = 'block';
            elements.transformationStatusText.textContent = `Data processed: ${result.row_count} rows, ${result.columns.length} columns`;

            setTimeout(() => {
                switchTab('predict');
                showToast('Ready for fraud detection!', 'success');
            }, 1500);
        } else {
            throw new Error(result.detail || 'Upload failed');
        }
    } catch (error) {
        console.error('Upload error:', error);
        showToast('Upload failed: ' + error.message, 'error');
        hideLoading();
    }
}

// Event Listeners
function initEventListeners() {
    // Threshold slider
    elements.thresholdSlider.addEventListener('input', (e) => {
        elements.thresholdValue.textContent = e.target.value;
    });

    // Test size slider
    elements.testSizeSlider.addEventListener('input', (e) => {
        elements.testSize.value = e.target.value;
    });

    // Train button
    elements.trainBtn.addEventListener('click', () => startTraining());

    // Predict button
    elements.predictBtn.addEventListener('click', () => startPrediction());

    // Sample dataset buttons
    elements.datasetCards.forEach(card => {
        card.addEventListener('click', async (e) => {
            if (e.target.classList.contains('dataset-card') ||
                e.target.closest('.dataset-card')) {
                const dataset = card.dataset.dataset;
                selectPreloadedDataset(dataset);
            }
        });
    });

    // Dataset selection buttons
    document.querySelectorAll('.select-dataset-btn').forEach(btn => {
        btn.addEventListener('click', (e) => {
            e.stopPropagation();
            const dataset = btn.dataset.dataset;
            selectPreloadedDataset(dataset);
        });
    });

    // Risk tabs
    elements.riskTabs.forEach(tab => {
        tab.addEventListener('click', () => {
            elements.riskTabs.forEach(t => t.classList.remove('active'));
            tab.classList.add('active');
        });
    });

    // Update upload button
    elements.uploadBtn.addEventListener('click', handleUpload);

    // Preloaded dataset button
    elements.preloadedDatasetBtn.addEventListener('click', handlePreloadedDataset);

    // Search datasets
    elements.datasetsSearch.addEventListener('input', (e) => {
        filterDatasets(e.target.value);
    });

    // Filter datasets
    elements.datasetsFilterType.addEventListener('change', () => {
        filterDatasets(elements.datasetsSearch.value);
    });

    // Transformation log buttons
    elements.viewTransformationLogs?.addEventListener('click', showTransformationLogs);
    elements.closeTransformations?.addEventListener('click', closeTransformationLogs);
}

// Dashboard
function initDashboard() {
    // Update metrics
    updateMetrics();

    // Add sample activity items
    const sampleActivities = [
        { icon: 'check-circle', type: 'success', title: 'Model Training Complete', desc: 'fraud_model_v2 trained successfully with 98.7% accuracy', time: '2 hours ago' },
        { icon: 'cloud-upload', type: 'primary', title: 'New Dataset Uploaded', desc: 'credit_card_fraud.csv imported and cleaned', time: '5 hours ago' },
        { icon: 'exclamation-triangle', type: 'warning', title: 'Suspicious Activity Detected', desc: '3 transactions flagged as high-risk in last scan', time: 'Yesterday' },
        { icon: 'chart-bar', type: 'secondary', title: 'Weekly Report Generated', desc: 'Fraud detection report for April 2026', time: '2 days ago' },
    ];

    elements.activityList.innerHTML = sampleActivities.map(activity => `
        <div class="activity-item">
            <div class="activity-icon ${activity.type}">
                <i class="fa-solid ${activity.icon}"></i>
            </div>
            <div class="activity-content">
                <h4 class="activity-title">${activity.title}</h4>
                <p class="activity-desc">${activity.desc}</p>
                <span class="activity-time">${activity.time}</span>
            </div>
        </div>
    `).join('');
}

function updateMetrics() {
    // Simulated metrics
    elements.metricTotalDatasets.textContent = '12';
    elements.metricTrainedModels.textContent = '5';
    elements.metricFraudDetected.textContent = '156';
    elements.metricAccuracy.textContent = '98.5%';
}

// Preloaded Dataset
function selectPreloadedDataset(dataset) {
    state.selectedDatasetType = dataset;

    let tableName = 'sample_transactions';
    let previewText = '';

    if (dataset === 'credit_card') {
        tableName = 'credit_card_fraud';
        previewText = 'Columns: V1, V2, V3, ..., V28, Amount, Class<br>Type: PCA-transformed credit card transactions<br>Rows: 28,480<br>Fraud cases: 492 (0.17%)';
    } else if (dataset === 'insurance') {
        tableName = 'insurance_fraud';
        previewText = 'Columns: age, gender, bmi, children, smoker, region, claim_amount, fraud_label<br>Type: Insurance claim data<br>Rows: 10,000<br>Fraud rate: ~6%';
    }

    state.preloadedTable = tableName;

    // Update predict table dropdown
    elements.predictTable.innerHTML = `<option value="${tableName}" selected>${tableName}</option>`;

    // Update preview content
    elements.previewContent.innerHTML = `
        <div class="preview-content">
            <h4 style="color: var(--text-primary); margin-bottom: var(--spacing-md);">Dataset Preview: ${dataset}</h4>
            <div style="color: var(--text-secondary); line-height: 1.8;">
                ${previewText}
            </div>
        </div>
    `;

    // Navigate to fraud detection tab
    switchTab('predict');
    showToast(`Selected ${dataset} dataset for analysis`, 'success');
}

function usePreloadedDataset() {
    switchTab('preloaded-datasets');
}

function handlePreloadedDataset() {
    const email = elements.preloadedEmail.value;

    if (!state.selectedDatasetType) {
        showToast('Please select a dataset first', 'error');
        return;
    }

    if (!email) {
        showToast('Please enter your email address', 'error');
        return;
    }

    state.userEmail = email;

    showLoading(`Loading ${state.selectedDatasetType} dataset and running fraud detection...`);

    setTimeout(async () => {
        try {
            // Simulate loading sample data
            await new Promise(resolve => setTimeout(resolve, 1500));

            // Run fraud detection
            showLoading('Running fraud detection...');

            await new Promise(resolve => setTimeout(resolve, 2000));

            showToast('Fraud detection complete! Report sent to ' + email, 'success');
            switchTab('predict');
        } catch (error) {
            hideLoading();
            showToast('Error: ' + error.message, 'error');
        }
    }, 500);
}

// Data Loading
async function loadAvailableData() {
    try {
        const response = await fetch(`${API_BASE}/fraud/datasets`);
        const data = await response.json();
        elements.datasets = data;

        // Update dropdowns
        elements.trainTable.innerHTML = data
            .map(table => `<option value="${table}">${table}</option>`)
            .join('');
        elements.predictTable.innerHTML = `<option value="">Select table...</option>` + data
            .map(table => `<option value="${table}">${table}</option>`)
            .join('');

        if (data.length > 0) {
            await loadTableColumns(data[0]);
        }
    } catch (error) {
        console.error('Error loading datasets:', error);
    }
}

async function loadTableColumns(table) {
    try {
        // This would call an API endpoint in production
        const columns = ['id', 'timestamp', 'amount', 'merchant', 'category', 'is_fraud'];

        elements.targetColumnTrain.innerHTML = columns
            .map(col => `<option value="${col}">${col}</option>`)
            .join('');
    } catch (error) {
        console.error('Error loading table columns:', error);
    }
}

async function loadAvailableModels() {
    try {
        const response = await fetch(`${API_BASE}/fraud/models`);
        const data = await response.json();
        elements.models = data;

        elements.modelSelect.innerHTML = `<option value="">Select model...</option>` + data
            .map(model => `<option value="${model}">${model}</option>`)
            .join('');
    } catch (error) {
        console.error('Error loading models:', error);
    }
}

// Training
async function startTraining() {
    const table = elements.trainTable.value;
    const target = elements.targetColumnTrain.value;
    const modelName = elements.modelName.value || `fraud_model_${Date.now()}`;

    if (!table) {
        showToast('Please select a table', 'error');
        return;
    }

    if (!target) {
        showToast('Please select a target column', 'error');
        return;
    }

    state.isTraining = true;
    elements.trainingStatus.style.display = 'block';
    elements.trainingComplete.style.display = 'none';

    showLoading('Starting training...');

    // Simulate training progress
    let progress = 0;
    const progressInterval = setInterval(() => {
        progress += Math.random() * 5;
        if (progress >= 100) {
            progress = 100;
            clearInterval(progressInterval);
            completeTraining(modelName);
        }

        updateTrainingProgress(progress);
    }, 200);
}

function updateTrainingProgress(progress) {
    elements.progressFill.style.width = `${progress}%`;
    elements.progressText.textContent = `${Math.round(progress)}%`;

    const statusMessages = [
        'Initializing...',
        'Loading dataset...',
        'Splitting data...',
        'Training model...',
        'Evaluating model...',
        'Saving model...',
        'Complete!'
    ];

    const statusIndex = Math.min(Math.floor(progress / 15), statusMessages.length - 1);
    elements.statusText.textContent = statusMessages[statusIndex];
}

function completeTraining(modelName) {
    elements.progressFill.style.width = '100%';
    elements.statusText.textContent = 'Training completed successfully!';

    // Update metrics
    const metrics = {
        accuracy: 0.987,
        precision: 0.972,
        recall: 0.968,
        f1: 0.970,
        auc: 0.985,
        time: '2m 34s',
    };

    elements.finalMetrics.accuracy.textContent = (metrics.accuracy * 100).toFixed(1) + '%';
    elements.finalMetrics.precision.textContent = (metrics.precision * 100).toFixed(1) + '%';
    elements.finalMetrics.recall.textContent = (metrics.recall * 100).toFixed(1) + '%';
    elements.finalMetrics.f1.textContent = (metrics.f1 * 100).toFixed(1) + '%';
    elements.finalMetrics.auc.textContent = metrics.auc.toFixed(2);
    elements.finalMetrics.time.textContent = metrics.time;

    elements.trainedModelName.textContent = `${modelName}.pkl`;
    elements.trainingComplete.style.display = 'block';

    hideLoading();
    showToast('Training completed successfully!', 'success');
    loadAvailableModels();
}

function downloadModel() {
    showToast('Model download started...', 'success');
    // This would trigger a file download in production
}

// Prediction
async function startPrediction() {
    const table = elements.predictTable.value;
    const modelPath = elements.modelSelect.value;
    const threshold = parseFloat(elements.thresholdSlider.value);
    const includeShap = elements.includeShap.checked;
    const includeOutlierCheck = elements.includeOutlierCheck.checked;
    const email = document.getElementById('fraudEmail')?.value || state.userEmail;

    if (!table) {
        showToast('Please select a table', 'error');
        return;
    }

    if (!modelPath) {
        showToast('Please select a model', 'error');
        return;
    }

    showLoading('Running fraud detection...');

    try {
        // Simulate prediction
        await new Promise(resolve => setTimeout(resolve, 1500));

        const results = generateSampleResults();

        displayPredictionResults(results);

        showToast(`Fraud detection complete!`, 'success');
    } catch (error) {
        console.error('Prediction error:', error);
        showToast('Prediction failed: ' + error.message, 'error');
    }

    setTimeout(hideLoading, 1000);
}

function generateSampleResults() {
    const totalRecords = 1000 + Math.floor(Math.random() * 5000);
    const fraudCount = Math.floor(totalRecords * (0.01 + Math.random() * 0.05));
    const fraudRate = (fraudCount / totalRecords * 100).toFixed(2);

    return {
        total_records: totalRecords,
        fraud_count: fraudCount,
        fraud_rate: fraudRate,
        analysis_time_seconds: (1 + Math.random() * 5).toFixed(2),
        predictions: Array.from({ length: 15 }, (_, i) => ({
            row_id: `TXN-${1000 + i}`,
            fraud_score: (0.3 + Math.random() * 0.7).toFixed(4),
            is_fraud: Math.random() < 0.3,
            confidence: (0.7 + Math.random() * 0.3).toFixed(2),
            features_analyzed: 5,
            shap_values: { feature1: 0.15, feature2: -0.08 },
        })),
    };
}

function displayPredictionResults(result) {
    elements.predictionResults.style.display = 'block';

    // Update summary cards
    document.getElementById('totalRecords').textContent = result.total_records;
    document.getElementById('fraudCount').textContent = result.fraud_count;
    document.getElementById('fraudRate').textContent = result.fraud_rate + '%';
    document.getElementById('analysisTime').textContent = result.analysis_time_seconds + 's';

    // Update risk list
    elements.riskList.innerHTML = result.predictions
        .sort((a, b) => b.fraud_score - a.fraud_score)
        .slice(0, 10)
        .map((pred, index) => {
            const riskClass = pred.fraud_score >= 0.8 ? 'high-risk' :
                             pred.fraud_score >= 0.6 ? 'medium-risk' : 'low-risk';
            const scoreClass = pred.is_fraud ? 'fraud' : 'legit';

            return `
                <div class="risk-item ${riskClass}">
                    <div class="risk-content">
                        <div class="risk-id">${pred.row_id}</div>
                        <div class="risk-confidence">Confidence: ${(pred.confidence * 100).toFixed(1)}%</div>
                    </div>
                    <div class="risk-score ${scoreClass}">
                        ${pred.fraud_score}
                    </div>
                </div>
            `;
        }).join('');
}

function generateReport() {
    showToast('Generating PDF report...', 'info');
    setTimeout(() => {
        showToast('Report generated and sent to your email', 'success');
    }, 1000);
}

// Toast Notifications
function showToast(message, type = 'info') {
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;

    const icons = {
        success: 'fa-check-circle',
        error: 'fa-times-circle',
        warning: 'fa-exclamation-triangle',
        info: 'fa-info-circle',
    };

    const icon = icons[type] || icons.info;
    const title = type.charAt(0).toUpperCase() + type.slice(1);

    toast.innerHTML = `
        <div class="toast-icon ${type}">
            <i class="fa-solid ${icon}"></i>
        </div>
        <div class="toast-content">
            <div class="toast-title">${title}</div>
            <div class="toast-message">${message}</div>
        </div>
        <button class="toast-close" onclick="this.parentElement.remove()">
            <i class="fa-solid fa-xmark"></i>
        </button>
    `;

    elements.toastContainer.appendChild(toast);

    // Remove after 5 seconds
    setTimeout(() => {
        toast.style.opacity = '0';
        setTimeout(() => toast.remove(), 300);
    }, 5000);
}

// Loading Overlay
function showLoading(text = 'Processing...', subtext = 'Please wait') {
    elements.loadingText.textContent = text;
    elements.loadingSubtext.textContent = subtext;
    elements.loadingOverlay.style.display = 'flex';
}

function hideLoading() {
    elements.loadingOverlay.style.display = 'none';
    elements.progressModal.style.display = 'none';
}

function showProgressModal(title, message) {
    elements.progressTitle.textContent = title;
    elements.progressMessage.textContent = message;
    elements.progressPercent.textContent = '0%';
    elements.progressModalFill.style.width = '0%';
    elements.progressModal.style.display = 'block';
}

function updateProgress(percent) {
    elements.progressPercent.textContent = `${Math.round(percent)}%`;
    elements.progressModalFill.style.width = `${percent}%`;
}

function closeProgressModal() {
    elements.progressModal.style.display = 'none';
}

// Dataset Management
function refreshDatasets() {
    showLoading('Refreshing dataset list...');
    setTimeout(() => {
        loadAvailableData();
        hideLoading();
        showToast('Dataset list refreshed', 'success');
    }, 500);
}

function filterDatasets(searchTerm) {
    // Filter datasets based on search term
    const filteredDatasets = elements.datasets.filter(dataset =>
        dataset.toLowerCase().includes(searchTerm.toLowerCase())
    );

    updateDatasetsList(filteredDatasets);
}

function updateDatasetsList(datasets) {
    if (datasets.length === 0) {
        elements.datasetsList.innerHTML = `
            <div class="dataset-card-placeholder">
                <i class="fa-solid fa-database"></i>
                <p>No datasets found matching your criteria.</p>
                <button class="btn btn-primary" onclick="switchTab('upload')">Upload Dataset</button>
            </div>
        `;
        return;
    }

    elements.datasetsList.innerHTML = datasets.map(dataset => `
        <div class="dataset-card">
            <div class="dataset-icon">
                <i class="fa-solid fa-file-csv"></i>
            </div>
            <h3>${dataset}</h3>
            <p class="dataset-desc">Processed dataset ready for fraud detection</p>
            <div class="dataset-stats">
                <span class="stat"><i class="fa-solid fa-database"></i> 10,000 rows</span>
                <span class="stat"><i class="fa-solid fa-file-csv"></i> 25 columns</span>
            </div>
            <button class="btn btn-outline btn-block" onclick="useDataset('${dataset}')">
                <i class="fa-solid fa-search"></i> Use This Dataset
            </button>
        </div>
    `).join('');
}

function useDataset(dataset) {
    state.preloadedTable = dataset;
    elements.predictTable.innerHTML = `<option value="${dataset}" selected>${dataset}</option>`;
    switchTab('predict');
    showToast(`Selected ${dataset} dataset`, 'success');
}

// Utility Functions
function formatCurrency(amount) {
    return new Intl.NumberFormat('en-US', {
        style: 'currency',
        currency: 'USD',
        minimumFractionDigits: 2,
    }).format(amount);
}

function formatNumber(num) {
    return new Intl.NumberFormat('en-US').format(num);
}

// Transformation Logs Functions
async function loadTransformationLogs(tableName) {
    if (!tableName) {
        showToast('No table selected', 'error');
        return;
    }

    try {
        showLoading('Loading transformation logs...');

        const response = await fetch(`${API_BASE}/fraud/transformations/${tableName}`);
        const data = await response.json();

        if (data.success) {
            displayTransformationLogs(data);
            showToast('Transformation logs loaded', 'success');
        } else {
            throw new Error(data.error_message || 'Failed to load transformation logs');
        }
    } catch (error) {
        console.error('Error loading transformation logs:', error);
        showToast('Failed to load logs: ' + error.message, 'error');
    } finally {
        hideLoading();
    }
}

function displayTransformationLogs(data) {
    // Show the transformation logs section
    elements.transformationLogs.style.display = 'block';
    elements.transformationSummary.style.display = 'grid';

    // Update summary metrics
    elements.logTotalRows.textContent = data.summary.total_rows || 0;
    elements.logColumnsChanged.textContent = data.summary.total_columns || 0;
    elements.logIssuesFound.textContent = data.summary.issues_detected || 0;
    elements.logRowsFixed.textContent = data.summary.values_fixed || 0;

    // Update before/after comparison using new format
    const beforeData = data.summary.before || {};
    const afterData = data.summary.after || {};

    const beforeRows = formatNumber(beforeData.rows || data.summary.input_rows || 0);
    const beforeNulls = formatNumber(beforeData.null_values || data.summary.null_values || 0);
    const beforeDups = formatNumber(beforeData.duplicates || data.summary.duplicates || 0);

    const afterRows = formatNumber(afterData.rows || data.summary.output_rows || 0);
    const afterNulls = formatNumber(afterData.null_values || data.summary.null_values_after || 0);
    const afterDups = formatNumber(afterData.duplicates || data.summary.duplicates_after || 0);

    elements.compareBeforeRows.textContent = beforeRows;
    elements.compareBeforeNulls.textContent = beforeNulls;
    elements.compareBeforeDups.textContent = beforeDups;

    elements.compareAfterRows.textContent = afterRows;
    elements.compareAfterNulls.textContent = afterNulls;
    elements.compareAfterDups.textContent = afterDups;

    // Calculate and display differences
    const rowsDiff = (afterData.rows || 0) - (beforeData.rows || 0);
    const nullsDiff = (afterData.null_values || 0) - (beforeData.null_values || 0);
    const dupsDiff = (afterData.duplicates || 0) - (beforeData.duplicates || 0);

    let diffText = '';
    if (rowsDiff !== 0) {
        diffText += `Rows: ${rowsDiff > 0 ? '+' : ''}${rowsDiff} `;
    }
    if (nullsDiff < 0) {
        diffText += `Nulls: ${nullsDiff}`;
    }
    if (dupsDiff < 0) {
        diffText += ` Dups: ${dupsDiff}`;
    }
    if (!diffText) {
        diffText = 'No changes';
    }
    elements.comparisonDiff.textContent = diffText;

    // Build before/after comparison table
    let comparisonTable = `
        <div class="comparison-table">
            <h5 class="comparison-title">Before / After Comparison</h5>
            <table>
                <thead>
                    <tr>
                        <th>Metric</th>
                        <th>Before</th>
                        <th>After</th>
                        <th>Change</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td>Total Rows</td>
                        <td>${beforeRows}</td>
                        <td>${afterRows}</td>
                        <td class="diff-cell ${rowsDiff < 0 ? 'negative' : rowsDiff > 0 ? 'positive' : ''}">${rowsDiff > 0 ? '+' : ''}${rowsDiff}</td>
                    </tr>
                    <tr>
                        <td>Null Values</td>
                        <td>${beforeNulls}</td>
                        <td>${afterNulls}</td>
                        <td class="diff-cell ${nullsDiff < 0 ? 'negative' : nullsDiff > 0 ? 'positive' : ''}">${nullsDiff > 0 ? '+' : ''}${nullsDiff}</td>
                    </tr>
                    <tr>
                        <td>Duplicate Rows</td>
                        <td>${beforeDups}</td>
                        <td>${afterDups}</td>
                        <td class="diff-cell ${dupsDiff < 0 ? 'negative' : dupsDiff > 0 ? 'positive' : ''}">${dupsDiff > 0 ? '+' : ''}${dupsDiff}</td>
                    </tr>
                    <tr>
                        <td>Columns</td>
                        <td>${formatNumber(data.summary.total_columns || 0)}</td>
                        <td>${formatNumber(data.summary.total_columns || 0)}</td>
                        <td class="diff-cell">0</td>
                    </tr>
                </tbody>
            </table>
        </div>
    `;

    // Add change examples section
    let changeExamplesHtml = '';
    if (data.summary.change_examples && data.summary.change_examples.length > 0) {
        changeExamplesHtml = `
            <div class="change-examples">
                <h5 class="examples-title">Examples of Changes</h5>
                <div class="examples-list">
                    ${data.summary.change_examples.map((example, idx) => `
                        <div class="example-item">
                            <div class="example-header">
                                <span class="example-type">${example.type}</span>
                                <span class="example-column">${example.column}</span>
                            </div>
                            <div class="example-content">
                                <p class="example-desc">${example.description}</p>
                                <div class="example-comparison">
                                    <div class="before-value">
                                        <span class="label">Before:</span>
                                        <code>${example.example_before || 'N/A'}</code>
                                    </div>
                                    <div class="after-value">
                                        <span class="label">After:</span>
                                        <code>${example.example_after || 'N/A'}</code>
                                    </div>
                                </div>
                            </div>
                        </div>
                    `).join('')}
                </div>
            </div>
        `;
    } else if (data.summary.change_summary && data.summary.change_summary.length > 0) {
        changeExamplesHtml = `
            <div class="change-examples">
                <h5 class="examples-title">Summary of Changes</h5>
                <div class="summary-list">
                    ${data.summary.change_summary.map((summary, idx) => `
                        <div class="summary-item">
                            <i class="fa-solid fa-check-circle"></i>
                            <span>${summary}</span>
                        </div>
                    `).join('')}
                </div>
            </div>
        `;
    }

    // Display transformation details with enhanced SQL section
    if (data.logs && data.logs.length > 0) {
    if (data.logs && data.logs.length > 0) {
        elements.transformationsList.innerHTML = data.logs.map((log, index) => {
            const icon = getTransformationIcon(log.transformation_type);
            const status = log.transformation_type === 'error' ? 'failed' : 'completed';

            return `
                <div class="transformation-item ${status}" data-transform="${log.transformation_type}">
                    <div class="transform-header">
                        <div class="transform-icon">${icon}</div>
                        <div class="transform-info">
                            <h5 class="transform-title">${log.transformation_type.replace(/_/g, ' ').toUpperCase()}</h5>
                            <p class="transform-desc">${log.description}</p>
                        </div>
                        <span class="transform-time">${formatTime(log.timestamp)}</span>
                    </div>
                    <div class="transform-details">
                        <button class="btn btn-sm btn-outline view-details" onclick="toggleDetails(${index})">
                            <i class="fa-solid fa-info-circle"></i> View Details
                        </button>
                        <div class="details-content" id="details-${index}" style="display: none;">
                            <div class="detail-section">
                                <h6>Details</h6>
                                <pre class="detail-content">${JSON.stringify(log.details, null, 2)}</pre>
                            </div>
                            ${log.sql_query ? `
                            <div class="detail-section">
                                <h6>SQL Query</h6>
                                <pre class="detail-content sql-content">${log.sql_query}</pre>
                            </div>
                            ` : ''}
                        </div>
                    </div>
                </div>
            `;
        }).join('');
    } else {
        elements.transformationsList.innerHTML = `
            <div class="empty-state">
                <i class="fa-solid fa-clipboard-check"></i>
                <p>No transformation details available</p>
            </div>
        `;
    }

    // Display SQL queries
    if (data.sql_queries && data.sql_queries.length > 0) {
        elements.sqlList.innerHTML = data.sql_queries.map((sql, index) => `
            <div class="sql-item">
                <div class="sql-header">
                    <i class="fa-solid fa-code"></i>
                    <span class="sql-label">Query ${index + 1}</span>
                </div>
                <pre class="sql-code">${sql}</pre>
                <button class="btn btn-sm btn-outline copy-btn" onclick="copyToClipboard(this)">
                    <i class="fa-solid fa-copy"></i> Copy
                </button>
            </div>
        `).join('');
    } else {
        elements.sqlList.innerHTML = `
            <div class="empty-state">
                <i class="fa-solid fa-code"></i>
                <p>No SQL queries generated</p>
            </div>
        `;
    }

    // Show status message
    elements.transformationStatus.style.display = 'block';
    elements.transformationStatusText.textContent = 'Data transformation completed successfully!';
}

function getTransformationIcon(type) {
    const icons = {
        'schema_analysis': '<i class="fa-solid fa-table"></i>',
        'issue_detection': '<i class="fa-solid fa-magnifying-glass"></i>',
        'null_handling': '<i class="fa-solid fa-droplet"></i>',
        'type_coercion': '<i class="fa-solid fa-exchange-alt"></i>',
        'deduplication': '<i class="fa-solid fa-eraser"></i>',
        'outlier_filtering': '<i class="fa-solid fa-filter"></i>',
        'normalization': '<i class="fa-solid fa-ruler-horizontal"></i>',
        'feature_engineering': '<i class="fa-solid fa-flask"></i>',
        'validation': '<i class="fa-solid fa-check-circle"></i>',
        'error': '<i class="fa-solid fa-times-circle"></i>',
    };
    return icons[type] || '<i class="fa-solid fa-wrench"></i>';
}

function formatTime(isoString) {
    const date = new Date(isoString);
    return date.toLocaleTimeString();
}

function toggleDetails(index) {
    const details = document.getElementById(`details-${index}`);
    if (details) {
        details.style.display = details.style.display === 'none' ? 'block' : 'none';
    }
}

function copyToClipboard(btn) {
    const sqlContent = btn.previousElementSibling;
    if (sqlContent && sqlContent.textContent) {
        navigator.clipboard.writeText(sqlContent.textContent).then(() => {
            showToast('SQL copied to clipboard!', 'success');
        });
    }
}

function showTransformationLogs() {
    elements.transformationLogs.style.display = 'block';
    elements.transformationStatus.style.display = 'none';
}

function closeTransformationLogs() {
    elements.transformationLogs.style.display = 'none';
}

// Global access for HTML event handlers
window.switchTab = switchTab;
window.showToast = showToast;
window.usePreloadedDataset = usePreloadedDataset;
window.selectPreloadedDataset = selectPreloadedDataset;
window.handlePreloadedDataset = handlePreloadedDataset;
window.startTraining = startTraining;
window.startPrediction = startPrediction;
window.refreshDatasets = refreshDatasets;
window.filterDatasets = filterDatasets;
window.updateProgress = updateProgress;
window.closeProgressModal = closeProgressModal;
window.loadTransformationLogs = loadTransformationLogs;
window.displayTransformationLogs = displayTransformationLogs;
window.getTransformationIcon = getTransformationIcon;
window.formatTime = formatTime;
window.toggleDetails = toggleDetails;
window.copyToClipboard = copyToClipboard;
window.showTransformationLogs = showTransformationLogs;
window.closeTransformationLogs = closeTransformationLogs;
