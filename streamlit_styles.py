"""CSS for the Streamlit chat UI (injected once at startup)."""

APP_CSS = """
    <style>
    .stApp {
        background-color: #0e1117;
        color: #e6edf3;
    }
    .stSidebar {
        background-color: #0b0f14;
    }
    .stMarkdown, .stText, .stCaption, .stCodeBlock {
        color: #e6edf3;
    }
    .node-card {
        padding: 12px;
        border-radius: 8px;
        margin: 8px 0;
        border-left: 4px solid;
        font-size: 14px;
        background-color: #161b22;
        transition: all 0.3s ease;
    }
    .node-pending {
        border-left-color: #8b949e;
        opacity: 0.6;
    }
    .node-processing {
        border-left-color: #d29922;
        background-color: #1c1c1e;
        animation: nodeProcessing 1.5s ease-in-out infinite;
    }
    @keyframes nodeProcessing {
        0%, 100% { box-shadow: 0 0 0 rgba(210, 153, 34, 0); }
        50% { box-shadow: 0 0 15px rgba(210, 153, 34, 0.3); }
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.6; }
    }
    .node-success {
        border-left-color: #3fb950;
        opacity: 1;
    }
    .node-error {
        border-left-color: #f85149;
        background-color: #1a1316;
    }
    .memory-stat {
        padding: 8px;
        background-color: #111827;
        border-radius: 4px;
        margin: 4px 0;
        font-size: 12px;
    }
    .reasoning-step {
        background-color: #111827;
        padding: 12px;
        border-radius: 4px;
        margin: 8px 0;
        border-left: 3px solid #58a6ff;
    }
    .thinking-header {
        background-color: #f8f9fa;
        padding: 12px 16px;
        border-radius: 8px;
        margin: 12px 0;
        display: flex;
        align-items: center;
        gap: 10px;
        border: 1px solid #e0e0e0;
        cursor: pointer;
        transition: background-color 0.2s;
    }
    .thinking-header:hover {
        background-color: #e9ecef;
    }
    .thinking-header.completed {
        background-color: #e7f5ec;
        border-color: #d1e7dd;
    }
    .thinking-text {
        color: #495057;
        font-weight: 500;
        font-size: 14px;
        flex: 1;
    }
    .thinking-text.completed {
        color: #198754;
    }
    .chevron {
        transition: transform 0.2s;
        color: #6c757d;
    }
    .chevron.expanded {
        transform: rotate(90deg);
    }
    .step-content {
        background-color: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        margin: 8px 0 16px 0;
        padding: 16px;
        display: none;
    }
    .step-content.visible {
        display: block;
    }
    .code-preview {
        background-color: #f8f9fa;
        border-left: 3px solid #0d6efd;
        padding: 12px;
        border-radius: 4px;
        margin: 8px 0;
        font-family: 'Monaco', 'Menlo', 'Courier New', monospace;
        font-size: 13px;
        overflow-x: auto;
    }
    .show-code-btn {
        background-color: #0d6efd;
        color: white;
        border: none;
        padding: 6px 12px;
        border-radius: 4px;
        cursor: pointer;
        font-size: 12px;
        margin-top: 8px;
    }
    .show-code-btn:hover {
        background-color: #0b5ed7;
    }
    .chart-container {
        margin: 16px 0;
        padding: 16px;
        background-color: #ffffff;
        border-radius: 8px;
        border: 1px solid #e0e0e0;
    }
    </style>
"""
