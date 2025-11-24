const userInput = document.getElementById('user-input');
const actionBtn = document.getElementById('action-btn');
const feedContainer = document.getElementById('feed-container');
const inspectorContent = document.getElementById('inspector-content');
const modelNameEl = document.getElementById('model-name');
const newChatBtn = document.getElementById('new-chat-btn');
const clearMemoriesBtn = document.getElementById('clear-memories-btn');
const sessionIdEl = document.getElementById('session-id');
const memoryCountEl = document.getElementById('memory-count');

// State
let currentSessionId = null;

// Update memory count on load
updateMemoryCount();

// Event Listeners
actionBtn.addEventListener('click', handleAction);
newChatBtn.addEventListener('click', handleNewChat);
clearMemoriesBtn.addEventListener('click', handleClearMemories);

// Handlers
async function handleAction() {
    const text = userInput.value.trim();
    if (!text) return;

    // Add User Message
    addMessage('user', text);
    userInput.value = '';

    // Show Loading
    const loadingId = addMessage('system', 'Thinking...', true);

    try {
        const response = await fetch('/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                message: text,
                session_id: currentSessionId
            })
        });

        if (!response.ok) throw new Error(`API Error: ${response.statusText}`);

        const data = await response.json();

        // Update session ID if first message
        if (!currentSessionId && data.session_id) {
            currentSessionId = data.session_id;
            updateSessionDisplay();
        }

        // Remove Loading
        removeMessage(loadingId);

        // Add AI Response
        addMessage('system', data.response);

        // Update Inspector
        renderInspector(data.memories, data.new_memory);

        // Update memory count
        updateMemoryCount();

    } catch (error) {
        removeMessage(loadingId);
        addMessage('system', `Error: ${error.message}`);
    }
}

async function handleNewChat() {
    try {
        const response = await fetch('/session/new', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' }
        });

        if (!response.ok) throw new Error(`API Error: ${response.statusText}`);

        const data = await response.json();

        // Reset state
        currentSessionId = data.session_id;
        feedContainer.innerHTML = '';
        inspectorContent.innerHTML = '<div class="placeholder-text">New session started. Memories persist!</div>';

        // Update display
        updateSessionDisplay();

        // Add welcome message
        addMessage('system', data.message);

    } catch (error) {
        addMessage('system', `Error creating new session: ${error.message}`);
    }
}

function updateSessionDisplay() {
    if (currentSessionId) {
        sessionIdEl.textContent = currentSessionId.substring(0, 8) + '...';
        sessionIdEl.style.color = '#4ade80'; // Green
    } else {
        sessionIdEl.textContent = '-';
        sessionIdEl.style.color = '#94a3b8';
    }
}

// UI Helpers
function addMessage(role, text, isLoading = false) {
    const id = Date.now();
    const msgDiv = document.createElement('div');
    msgDiv.className = `message ${role}-message`;
    msgDiv.id = `msg-${id}`;

    msgDiv.innerHTML = `
        <div class="avatar">${role === 'user' ? 'U' : 'AI'}</div>
        <div class="content">
            <p>${text}</p>
            ${isLoading ? '<div class="loading-dots">...</div>' : ''}
        </div>
    `;

    feedContainer.appendChild(msgDiv);
    feedContainer.scrollTop = feedContainer.scrollHeight;
    return id;
}

function removeMessage(id) {
    const el = document.getElementById(`msg-${id}`);
    if (el) el.remove();
}

function renderInspector(memories, newMemory) {
    inspectorContent.innerHTML = '';

    if (newMemory) {
        const card = document.createElement('div');
        card.className = 'memory-card';
        card.style.borderLeftColor = '#4ade80'; // Green for success

        card.innerHTML = `
            <div class="memory-header">
                <span class="tag">NEW MEMORY</span>
                <span class="tag">${newMemory.intent}</span>
            </div>
            <div class="memory-body">
                ${newMemory.summary}
            </div>
        `;
        inspectorContent.appendChild(card);
    }

    if (!memories || memories.length === 0) {
        if (!newMemory) {
            inspectorContent.innerHTML = '<div class="placeholder-text">No memories retrieved.</div>';
        }
        return;
    }

    memories.forEach(mem => {
        const card = document.createElement('div');
        card.className = `memory-card ${mem.intent === 'correction' ? 'correction' : ''}`;

        // Mark defusion-retrieved memories with special badge
        const sourceTag = mem.source === 'defusion'
            ? '<span class="tag defusion-tag">DEFUSION</span>'
            : '';

        card.innerHTML = `
            <div class="memory-header">
                ${sourceTag}
                <span class="tag">${mem.intent}</span>
                <span>Conf: ${(mem.confidence * 100).toFixed(0)}%</span>
            </div>
            <div class="memory-body">
                ${mem.summary}
            </div>
        `;

        inspectorContent.appendChild(card);
    });
}

async function handleClearMemories() {
    const confirmed = confirm('Are you sure you want to clear ALL memories? This cannot be undone!');

    if (!confirmed) return;

    try {
        const response = await fetch('/memories', {
            method: 'DELETE'
        });

        if (!response.ok) throw new Error(`API Error: ${response.statusText}`);

        const data = await response.json();

        // Update UI
        feedContainer.innerHTML = '';
        inspectorContent.innerHTML = '<div class="placeholder-text">All memories cleared.</div>';
        addMessage('system', `✅ ${data.message}`);

        // Update memory count
        updateMemoryCount();

    } catch (error) {
        addMessage('system', `Error clearing memories: ${error.message}`);
    }
}

async function updateMemoryCount() {
    try {
        const response = await fetch('/health');
        if (!response.ok) return;

        const data = await response.json();
        memoryCountEl.textContent = data.memories_count || 0;

        // Update color based on count
        if (data.memories_count > 0) {
            memoryCountEl.style.color = '#4ade80'; // Green
        } else {
            memoryCountEl.style.color = '#94a3b8'; // Gray
        }
    } catch (error) {
        console.error('Failed to update memory count:', error);
    }
}

// ======= TAB FUNCTIONALITY =======

const tabs = document.querySelectorAll('.tab');
const tabContents = document.querySelectorAll('.tab-content');

tabs.forEach(tab => {
    tab.addEventListener('click', () => {
        const tabName = tab.getAttribute('data-tab');

        // Remove active class from all tabs and contents
        tabs.forEach(t => t.classList.remove('active'));
        tabContents.forEach(tc => tc.classList.remove('active'));

        // Add active class to clicked tab and corresponding content
        tab.classList.add('active');
        document.getElementById(`${tabName}-tab`).classList.add('active');

        // Load data if needed
        if (tabName === 'memories') {
            loadRawMemories();
        } else if (tabName === 'graph') {
            loadGraph();
        } else if (tabName === 'ingest') {
            checkIngestionStatus();
        }
    });
});

// ======= RAW MEMORIES VIEW =======

async function loadRawMemories() {
    const memoriesList = document.getElementById('memories-list');

    try {
        const response = await fetch('/memories');
        if (!response.ok) throw new Error(`API Error: ${response.statusText}`);

        const data = await response.json();

        if (data.count === 0) {
            memoriesList.innerHTML = '<div class="placeholder-text">No memories stored yet.</div>';
            return;
        }

        memoriesList.innerHTML = '';

        data.memories.forEach(mem => {
            const card = document.createElement('div');
            card.className = 'raw-memory-card';

            const timestamp = new Date(mem.timestamp).toLocaleString();
            const entities = mem.entities.join(', ') || 'None';

            card.innerHTML = `
                <div class="raw-memory-header">
                    <span class="raw-memory-id">${mem.id.substring(0, 12)}...</span>
                    <span class="raw-memory-timestamp">${timestamp}</span>
                </div>
                <div class="raw-memory-body">
                    <div class="raw-memory-field">
                        <span class="raw-memory-label">Summary:</span>
                        <span class="raw-memory-value">${mem.summary}</span>
                    </div>
                    <div class="raw-memory-field">
                        <span class="raw-memory-label">Intent:</span>
                        <span class="raw-memory-value">${mem.intent}</span>
                    </div>
                    <div class="raw-memory-field">
                        <span class="raw-memory-label">Importance:</span>
                        <span class="raw-memory-value">${mem.importance}/10</span>
                    </div>
                    <div class="raw-memory-field">
                        <span class="raw-memory-label">Entities:</span>
                        <span class="raw-memory-value">${entities}</span>
                    </div>
                    <div class="raw-memory-field">
                        <span class="raw-memory-label">Deprecated:</span>
                        <span class="raw-memory-value">${mem.deprecated ? 'Yes' : 'No'}</span>
                    </div>
                </div>
            `;

            memoriesList.appendChild(card);
        });

    } catch (error) {
        memoriesList.innerHTML = `<div class="placeholder-text">Error loading memories: ${error.message}</div>`;
    }
}

// ======= GRAPH VISUALIZATION =======

let networkGraph = null;
let graphControlsInitialized = false;

async function loadGraph() {
    try {
        const response = await fetch('/memories');
        if (!response.ok) throw new Error(`API Error: ${response.statusText}`);

        const data = await response.json();

        if (data.count === 0) {
            return;
        }

        buildGraph(data.memories);

        // Initialize controls only once
        if (!graphControlsInitialized) {
            const refreshBtn = document.getElementById('graph-refresh');
            const resetBtn = document.getElementById('graph-reset');

            if (refreshBtn) {
                refreshBtn.addEventListener('click', loadGraph);
            }
            if (resetBtn) {
                resetBtn.addEventListener('click', () => {
                    if (networkGraph) {
                        networkGraph.fit();
                    }
                });
            }
            graphControlsInitialized = true;
        }

    } catch (error) {
        console.error('Error loading graph:', error);
    }
}

function buildGraph(memories) {
    const container = document.getElementById('graph-container');

    if (!container) return;

    // Build nodes and edges
    const nodes = [];
    const edges = [];
    const entityMap = new Map();
    let nodeId = 0;

    memories.forEach((mem, idx) => {
        // Add memory node
        const memoryNodeId = `mem_${idx}`;
        nodes.push({
            id: memoryNodeId,
            label: mem.summary.substring(0, 30) + '...',
            title: mem.summary,
            color: '#ec4899', // Pink for memories
            shape: 'box',
            font: { color: '#f8fafc' }
        });

        // Add entity nodes and relationships
        mem.entities.forEach(entity => {
            if (!entityMap.has(entity)) {
                const entityNodeId = `entity_${nodeId++}`;
                entityMap.set(entity, entityNodeId);
                nodes.push({
                    id: entityNodeId,
                    label: entity,
                    title: entity,
                    color: '#6366f1', // Indigo for entities
                    shape: 'circle',
                    font: { color: '#f8fafc' }
                });
            }

            const entityNodeId = entityMap.get(entity);
            edges.push({
                from: memoryNodeId,
                to: entityNodeId,
                color: { color: '#4ade80' }, // Green for relationships
                width: 2
            });
        });
    });

    const graphData = {
        nodes: new vis.DataSet(nodes),
        edges: new vis.DataSet(edges)
    };

    const options = {
        nodes: {
            borderWidth: 2,
            borderWidthSelected: 4,
            size: 25,
            font: {
                size: 14,
                face: 'Outfit'
            }
        },
        edges: {
            smooth: {
                type: 'continuous'
            }
        },
        physics: {
            stabilization: true,
            barnesHut: {
                gravitationalConstant: -2000,
                springConstant: 0.001,
                springLength: 200
            }
        },
        interaction: {
            hover: true,
            tooltipDelay: 100
        }
    };

    // Destroy existing network if it exists
    if (networkGraph) {
        networkGraph.destroy();
    }

    // Create new network
    networkGraph = new vis.Network(container, graphData, options);
}

// ======= BULK INGESTION =======

let ingestionInterval = null;

// Get UI elements
const startIngestBtn = document.getElementById('start-ingest-btn');
const stopIngestBtn = document.getElementById('stop-ingest-btn');
const datasetSelect = document.getElementById('dataset-select');
const maxSamplesInput = document.getElementById('max-samples-input');
const batchSizeInput = document.getElementById('batch-size-input');
const maxConcurrentInput = document.getElementById('max-concurrent-input');
const ingestProgress = document.getElementById('ingest-progress');
const progressStatus = document.getElementById('progress-status');
const progressBar = document.getElementById('progress-bar');
const statProcessed = document.getElementById('stat-processed');
const statSuccessful = document.getElementById('stat-successful');
const statFailed = document.getElementById('stat-failed');
const statSkipped = document.getElementById('stat-skipped');
const logContent = document.getElementById('log-content');

if (startIngestBtn) {
    startIngestBtn.addEventListener('click', startBulkIngestion);
}

if (stopIngestBtn) {
    stopIngestBtn.addEventListener('click', (e) => {
        e.preventDefault();
        stopBulkIngestion();
    });
}

async function startBulkIngestion() {
    const dataset = datasetSelect.value;
    const maxSamples = parseInt(maxSamplesInput.value);
    const batchSize = parseInt(batchSizeInput.value);
    const maxConcurrent = parseInt(maxConcurrentInput.value);

    if (!dataset || !maxSamples || !batchSize || !maxConcurrent) {
        alert('Please fill in all fields');
        return;
    }

    if (maxSamples < 1 || maxSamples > 10000) {
        alert('Max samples must be between 1 and 10000');
        return;
    }

    if (batchSize < 1 || batchSize > 1000) {
        alert('Batch size must be between 1 and 1000');
        return;
    }

    if (maxConcurrent < 1 || maxConcurrent > 20) {
        alert('Max concurrent requests must be between 1 and 20');
        return;
    }

    try {
        const response = await fetch('/ingest/bulk', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                dataset_name: dataset,
                max_samples: maxSamples,
                batch_size: batchSize,
                max_concurrent: maxConcurrent
            })
        });

        if (!response.ok) throw new Error(`API Error: ${response.statusText}`);

        const data = await response.json();

        if (data.status === 'error') {
            alert(data.message);
            return;
        }

        // Show progress UI
        ingestProgress.style.display = 'block';
        startIngestBtn.disabled = true;
        startIngestBtn.style.opacity = '0.5';
        startIngestBtn.style.display = 'none';

        // Show stop button
        if (stopIngestBtn) {
            stopIngestBtn.style.display = 'block';
        }

        // Start polling for status
        if (ingestionInterval) {
            clearInterval(ingestionInterval);
        }
        ingestionInterval = setInterval(checkIngestionStatus, 2000);

        // Initial check
        checkIngestionStatus();

    } catch (error) {
        alert(`Error starting ingestion: ${error.message}`);
    }
}

async function stopBulkIngestion() {
    if (!confirm('Are you sure you want to stop the ingestion? Progress will be saved.')) {
        return;
    }

    try {
        const response = await fetch('/ingest/stop', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' }
        });

        if (!response.ok) throw new Error(`API Error: ${response.statusText}`);

        const data = await response.json();

        if (data.status === 'not_active') {
            alert('No active ingestion to stop');
        }
    } catch (error) {
        alert(`Error stopping ingestion: ${error.message}`);
    }
}

async function checkIngestionStatus() {
    try {
        const response = await fetch('/ingest/status');
        if (!response.ok) return;

        const data = await response.json();

        // Update UI
        updateIngestionUI(data);

        // Stop polling if not active
        if (!data.active && ingestionInterval) {
            clearInterval(ingestionInterval);
            ingestionInterval = null;

            // Re-enable start button
            if (startIngestBtn) {
                startIngestBtn.disabled = false;
                startIngestBtn.style.opacity = '1';
                startIngestBtn.style.display = 'block';
            }

            // Hide stop button
            if (stopIngestBtn) {
                stopIngestBtn.style.display = 'none';
            }

            // Update memory count
            updateMemoryCount();
        }

    } catch (error) {
        console.error('Error checking ingestion status:', error);
    }
}

function updateIngestionUI(data) {
    // Update status
    if (progressStatus) {
        let statusText = data.status;
        switch (data.status) {
            case 'initializing':
                statusText = 'Initializing...';
                break;
            case 'loading_dataset':
                statusText = 'Loading dataset...';
                break;
            case 'processing':
                statusText = 'Processing conversations...';
                break;
            case 'saving':
                statusText = 'Saving checkpoint...';
                break;
            case 'completed':
                statusText = 'Ingestion completed!';
                break;
            case 'stopped':
                statusText = 'Ingestion stopped by user';
                break;
            case 'error':
                statusText = 'Error occurred';
                break;
            case 'idle':
                statusText = 'Ready to start';
                break;
        }
        progressStatus.textContent = statusText;
        progressStatus.style.color = data.status === 'completed' ? '#4ade80' :
            data.status === 'stopped' ? '#f59e0b' :
                data.status === 'error' ? '#ef4444' :
                    '#f8fafc';
    }

    // Update progress bar
    if (progressBar && data.progress.total > 0) {
        const percentage = (data.progress.processed / data.progress.total) * 100;
        progressBar.style.width = `${percentage}%`;
    }

    // Update stats
    if (statProcessed) {
        statProcessed.textContent = `${data.progress.processed} / ${data.progress.total}`;
    }
    if (statSuccessful) {
        statSuccessful.textContent = data.progress.successful;
    }
    if (statFailed) {
        statFailed.textContent = data.progress.failed;
    }
    if (statSkipped) {
        statSkipped.textContent = data.progress.skipped;
    }

    // Update log
    if (logContent && data.log && data.log.length > 0) {
        logContent.innerHTML = '';
        data.log.forEach(logEntry => {
            const logLine = document.createElement('div');
            logLine.className = 'log-line';
            logLine.textContent = logEntry;
            logContent.appendChild(logLine);
        });
        // Auto-scroll to bottom
        logContent.scrollTop = logContent.scrollHeight;
    }

    // Show progress panel if active or has data
    if (ingestProgress && (data.active || data.status !== 'idle')) {
        ingestProgress.style.display = 'block';
    }
}

// ======= ENGINE SWITCHER =======

const engineSelect = document.getElementById('engine-select');
const engineStatus = document.getElementById('engine-status');

// Load current engine on page load
loadCurrentEngine();

// Handle engine change
if (engineSelect) {
    engineSelect.addEventListener('change', handleEngineChange);
}

async function loadCurrentEngine() {
    try {
        const response = await fetch('/config/engine');
        if (!response.ok) throw new Error(`API Error: ${response.statusText}`);

        const data = await response.json();

        // Set the dropdown to current engine
        if (engineSelect) {
            engineSelect.value = data.engine;
        }

        // Update status indicator
        updateEngineStatus(data.engine, 'active');

        // Update model name display
        const modelNames = {
            'openai': 'gpt-4o-mini',
            'anthropic': 'claude-3-haiku',
            'ollama': 'qwen3:32b (Local)'
        };
        if (modelNameEl) {
            modelNameEl.textContent = modelNames[data.engine] || data.engine;
        }

    } catch (error) {
        console.error('Failed to load current engine:', error);
        updateEngineStatus('unknown', 'error');
    }
}

async function handleEngineChange(event) {
    const newEngine = event.target.value;

    // Confirm change
    const confirmed = confirm(
        `Switch chat model to ${newEngine.toUpperCase()}?\n\n` +
        `Note: This only changes the chat/extraction model.\n` +
        `Embeddings always use Ollama (local, free) for consistency.`
    );

    if (!confirmed) {
        // Revert selection
        loadCurrentEngine();
        return;
    }

    updateEngineStatus(newEngine, 'switching');

    try {
        const response = await fetch('/config/engine', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ engine: newEngine })
        });

        if (!response.ok) throw new Error(`API Error: ${response.statusText}`);

        const data = await response.json();

        // Update status
        updateEngineStatus(newEngine, 'active');

        // Show success message
        addMessage('system', `✅ Chat model switched to ${newEngine.toUpperCase()}. Embeddings remain Ollama (local).`);

        // Update model name display
        const modelNames = {
            'openai': 'gpt-4o-mini',
            'anthropic': 'claude-3-haiku',
            'ollama': 'qwen3:32b (Local)'
        };
        if (modelNameEl) {
            modelNameEl.textContent = modelNames[newEngine] || newEngine;
        }

    } catch (error) {
        updateEngineStatus(newEngine, 'error');
        addMessage('system', `❌ Failed to switch engine: ${error.message}`);
        // Revert selection
        loadCurrentEngine();
    }
}

function updateEngineStatus(engine, status) {
    if (!engineStatus) return;

    const statusIndicator = engineStatus.querySelector('.status-indicator');
    const statusText = engineStatus.querySelector('.status-text');

    if (statusIndicator && statusText) {
        switch (status) {
            case 'active':
                statusIndicator.style.background = '#4ade80'; // Green
                statusText.textContent = `Active: ${engine.toUpperCase()}`;
                statusText.style.color = '#4ade80';
                break;
            case 'switching':
                statusIndicator.style.background = '#f59e0b'; // Orange
                statusText.textContent = 'Switching...';
                statusText.style.color = '#f59e0b';
                break;
            case 'error':
                statusIndicator.style.background = '#ef4444'; // Red
                statusText.textContent = 'Error';
                statusText.style.color = '#ef4444';
                break;
            default:
                statusIndicator.style.background = '#94a3b8'; // Gray
                statusText.textContent = 'Unknown';
                statusText.style.color = '#94a3b8';
        }
    }
}

// ======= JSON VIEWER MODAL =======

const jsonModal = document.getElementById('json-modal');
const jsonViewer = document.getElementById('json-viewer');
const closeModal = document.querySelector('.close-modal');

if (closeModal) {
    closeModal.addEventListener('click', () => {
        jsonModal.style.display = 'none';
    });
}

window.addEventListener('click', (event) => {
    if (event.target === jsonModal) {
        jsonModal.style.display = 'none';
    }
});

async function openMemoryDetails(memoryId) {
    if (!jsonModal || !jsonViewer) return;

    jsonViewer.textContent = 'Loading...';
    jsonModal.style.display = 'block';

    try {
        const response = await fetch(`/memories/${memoryId}`);
        if (!response.ok) throw new Error(`API Error: ${response.statusText}`);

        const data = await response.json();

        // Format JSON nicely
        jsonViewer.textContent = JSON.stringify(data, null, 2);

    } catch (error) {
        jsonViewer.textContent = `Error loading memory details: ${error.message}`;
    }
}

// Update loadRawMemories to add click listeners
const originalLoadRawMemories = loadRawMemories;
loadRawMemories = async function () {
    const memoriesList = document.getElementById('memories-list');

    try {
        const response = await fetch('/memories');
        if (!response.ok) throw new Error(`API Error: ${response.statusText}`);

        const data = await response.json();

        if (data.count === 0) {
            memoriesList.innerHTML = '<div class="placeholder-text">No memories stored yet.</div>';
            return;
        }

        memoriesList.innerHTML = '';

        data.memories.forEach(mem => {
            const card = document.createElement('div');
            card.className = 'raw-memory-card';

            // Add click handler
            card.addEventListener('click', () => openMemoryDetails(mem.id));

            const timestamp = new Date(mem.timestamp).toLocaleString();
            const entities = mem.entities.join(', ') || 'None';

            card.innerHTML = `
                <div class="raw-memory-header">
                    <span class="raw-memory-id">${mem.id.substring(0, 12)}...</span>
                    <span class="raw-memory-timestamp">${timestamp}</span>
                </div>
                <div class="raw-memory-body">
                    <div class="raw-memory-field">
                        <span class="raw-memory-label">Summary:</span>
                        <span class="raw-memory-value">${mem.summary}</span>
                    </div>
                    <div class="raw-memory-field">
                        <span class="raw-memory-label">Intent:</span>
                        <span class="raw-memory-value">${mem.intent}</span>
                    </div>
                    <div class="raw-memory-field">
                        <span class="raw-memory-label">Importance:</span>
                        <span class="raw-memory-value">${mem.importance}/10</span>
                    </div>
                    <div class="raw-memory-field">
                        <span class="raw-memory-label">Entities:</span>
                        <span class="raw-memory-value">${entities}</span>
                    </div>
                    <div class="raw-memory-field">
                        <span class="raw-memory-label">Deprecated:</span>
                        <span class="raw-memory-value">${mem.deprecated ? 'Yes' : 'No'}</span>
                    </div>
                </div>
            `;

            memoriesList.appendChild(card);
        });

    } catch (error) {
        memoriesList.innerHTML = `<div class="placeholder-text">Error loading memories: ${error.message}</div>`;
    }
};

