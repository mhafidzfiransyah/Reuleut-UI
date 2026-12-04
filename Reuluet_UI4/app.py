import base64
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import cv2
import numpy as np

from src.pipeline import run_pipeline

import threading

PORT = 8000
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
PROCESS_LOCK = threading.Lock()  # output/ dipakai bersama, proses satu per satu
OUTPUT_DIR = "output"
INPUT_DIR = "input"

HTML_UI = """<!DOCTYPE html>
<html lang="id">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>REULEUT UI — Sketch to Digital UI Studio</title>
    <style>
        :root {
            --bg-page: radial-gradient(circle at 12% 10%, #e0e7ff 0%, #f1f5f9 42%, #e2e8f0 100%);
            --surface: #ffffff;
            --surface-soft: #f8fafc;
            --text-main: #0f172a;
            --text-sub: #475569;
            --text-muted: #64748b;
            --border: rgba(148, 163, 184, 0.28);
            --accent: #4f46e5;
            --accent-2: #0284c7;
            --grad: linear-gradient(135deg, #4f46e5 0%, #0284c7 100%);
        }
        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: 'Inter', 'Segoe UI', -apple-system, BlinkMacSystemFont, system-ui, sans-serif;
        }
        body {
            background: var(--bg-page);
            color: var(--text-main);
            min-height: 100vh;
            padding-bottom: 36px;
        }

        /* Navbar */
        .navbar {
            position: sticky;
            top: 0;
            z-index: 30;
            background: rgba(15, 23, 42, 0.9);
            backdrop-filter: blur(14px);
            color: #f8fafc;
            padding: 12px 28px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 16px;
            border-bottom: 1px solid rgba(255, 255, 255, 0.08);
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
        }
        .nav-brand {
            display: flex;
            align-items: center;
            gap: 12px;
        }
        .brand-icon {
            width: 34px;
            height: 34px;
            border-radius: 10px;
            background: var(--grad);
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 6px 16px rgba(79, 70, 229, 0.4);
        }
        .brand-icon svg { width: 18px; height: 18px; color: #ffffff; }
        .nav-brand h1 { font-size: 16px; font-weight: 800; letter-spacing: -0.01em; line-height: 1.2; }
        .nav-brand small { display: block; font-size: 11px; color: #94a3b8; font-weight: 500; }
        .nav-actions {
            display: flex;
            align-items: center;
            gap: 10px;
            flex-wrap: wrap;
        }
        .nav-badge {
            font-size: 11px;
            font-weight: 600;
            color: #c7d2fe;
            background: rgba(99, 102, 241, 0.22);
            border: 1px solid rgba(129, 140, 248, 0.35);
            padding: 5px 12px;
            border-radius: 999px;
        }
        .nav-link-btn {
            text-decoration: none;
            font-size: 12px;
            font-weight: 600;
            color: #f8fafc;
            background: rgba(255, 255, 255, 0.1);
            border: 1px solid rgba(255, 255, 255, 0.16);
            padding: 6px 12px;
            border-radius: 9px;
            transition: background 0.15s ease, transform 0.15s ease;
            display: inline-flex;
            align-items: center;
            gap: 6px;
        }
        .nav-link-btn:hover { background: rgba(255, 255, 255, 0.18); transform: translateY(-1px); }

        /* Layout */
        .container {
            max-width: 1320px;
            margin: 24px auto 0;
            padding: 0 22px;
            display: grid;
            grid-template-columns: 350px 1fr;
            gap: 22px;
            align-items: start;
        }
        .panel {
            background: var(--surface);
            border-radius: 18px;
            padding: 20px;
            border: 1px solid var(--border);
            box-shadow: 0 14px 36px rgba(15, 23, 42, 0.07);
        }
        .panel-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            margin-bottom: 16px;
            padding-bottom: 12px;
            border-bottom: 1px solid var(--border);
        }
        .panel-header h2 {
            font-size: 14px;
            font-weight: 700;
            color: var(--text-main);
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .step-num {
            width: 22px;
            height: 22px;
            border-radius: 7px;
            background: var(--grad);
            color: #ffffff;
            font-size: 11px;
            font-weight: 800;
            display: inline-flex;
            align-items: center;
            justify-content: center;
        }

        /* Upload Box */
        .upload-box {
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            gap: 8px;
            border: 2px dashed #cbd5e1;
            border-radius: 14px;
            padding: 24px 16px;
            text-align: center;
            cursor: pointer;
            background: var(--surface-soft);
            transition: border-color 0.2s, background 0.2s, transform 0.15s;
            margin-bottom: 14px;
        }
        .upload-box:hover, .upload-box.dragover {
            border-color: var(--accent);
            background: #eef2ff;
            transform: translateY(-1px);
        }
        .upload-box input { display: none; }
        .upload-icon {
            width: 42px;
            height: 42px;
            border-radius: 12px;
            background: #e0e7ff;
            color: var(--accent);
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .upload-box strong { font-size: 13px; color: var(--text-main); }
        .upload-box p { font-size: 12px; color: var(--text-muted); }

        .preview-wrap {
            display: none;
            position: relative;
            margin-bottom: 14px;
            border-radius: 12px;
            overflow: hidden;
            border: 1px solid var(--border);
            background: var(--surface-soft);
        }
        #previewInput {
            width: 100%;
            max-height: 240px;
            object-fit: contain;
            display: block;
            background: #f8fafc;
        }
        .preview-meta {
            padding: 7px 10px;
            font-size: 11.5px;
            color: var(--text-sub);
            background: #ffffff;
            border-top: 1px solid var(--border);
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        /* Primary Button */
        .btn-primary {
            width: 100%;
            background: var(--grad);
            color: #ffffff;
            border: none;
            padding: 12px 16px;
            border-radius: 11px;
            font-size: 13.5px;
            font-weight: 700;
            cursor: pointer;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            gap: 8px;
            box-shadow: 0 10px 22px rgba(79, 70, 229, 0.28);
            transition: transform 0.15s ease, box-shadow 0.15s ease, opacity 0.15s ease;
        }
        .btn-primary:hover:not(:disabled) {
            transform: translateY(-1.5px);
            box-shadow: 0 14px 26px rgba(79, 70, 229, 0.36);
        }
        .btn-primary:disabled {
            background: #94a3b8;
            box-shadow: none;
            cursor: not-allowed;
            opacity: 0.8;
        }
        .spinner {
            width: 15px;
            height: 15px;
            border: 2px solid rgba(255, 255, 255, 0.35);
            border-top-color: #ffffff;
            border-radius: 50%;
            animation: spin 0.7s linear infinite;
            display: none;
        }
        .btn-primary.loading .spinner { display: inline-block; }
        @keyframes spin { to { transform: rotate(360deg); } }

        /* Status & Stats */
        .status-box {
            margin-top: 14px;
            padding: 10px 12px;
            border-radius: 10px;
            background: var(--surface-soft);
            border: 1px solid var(--border);
            font-size: 12.5px;
            color: var(--text-sub);
            line-height: 1.5;
        }
        .status-box.ok { background: #ecfdf5; border-color: #a7f3d0; color: #065f46; }
        .status-box.err { background: #fef2f2; border-color: #fecaca; color: #991b1b; }

        .summary-card {
            margin-top: 16px;
            padding-top: 16px;
            border-top: 1px solid var(--border);
        }
        .summary-title {
            font-size: 12px;
            font-weight: 700;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 10px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .total-pill {
            background: #eef2ff;
            color: var(--accent);
            padding: 2px 9px;
            border-radius: 999px;
            font-size: 11px;
            text-transform: none;
            letter-spacing: 0;
        }
        .chip-list {
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
        }
        .chip {
            font-size: 11.5px;
            font-weight: 600;
            padding: 4px 10px;
            border-radius: 999px;
            background: var(--surface-soft);
            border: 1px solid var(--border);
            color: var(--text-main);
        }

        /* Pipeline mini-stepper */
        .pipeline-steps {
            margin-top: 16px;
            padding-top: 16px;
            border-top: 1px solid var(--border);
            display: grid;
            gap: 7px;
        }
        .p-step {
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 12px;
            color: var(--text-sub);
        }
        .p-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #cbd5e1;
            flex-shrink: 0;
        }
        .p-step.done .p-dot { background: #10b981; box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.18); }

        /* Right Panel Tabs */
        .tabs-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            flex-wrap: wrap;
            margin-bottom: 16px;
        }
        .tabs {
            display: inline-flex;
            background: var(--surface-soft);
            padding: 4px;
            border-radius: 12px;
            border: 1px solid var(--border);
            gap: 4px;
            flex-wrap: wrap;
        }
        .tab-btn {
            padding: 8px 14px;
            border: none;
            background: transparent;
            border-radius: 9px;
            font-size: 12.5px;
            font-weight: 600;
            cursor: pointer;
            color: var(--text-sub);
            transition: all 0.15s ease;
        }
        .tab-btn:hover { color: var(--text-main); }
        .tab-btn.active {
            background: #0f172a;
            color: #ffffff;
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.18);
        }
        .tab-content { display: none; }
        .tab-content.active { display: block; }

        iframe {
            width: 100%;
            height: 700px;
            border: 1px solid var(--border);
            border-radius: 14px;
            background: #f1f5f9;
        }

        /* PCD Cards */
        .pcd-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 16px;
        }
        .pcd-card {
            border: 1px solid var(--border);
            border-radius: 14px;
            overflow: hidden;
            background: var(--surface-soft);
            transition: transform 0.18s ease, box-shadow 0.18s ease;
        }
        .pcd-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 12px 24px rgba(15, 23, 42, 0.08);
        }
        .pcd-card-head {
            padding: 11px 14px;
            background: #ffffff;
            border-bottom: 1px solid var(--border);
        }
        .pcd-card-head h3 { font-size: 13px; color: var(--text-main); margin-bottom: 2px; }
        .pcd-card-head p { font-size: 11px; color: var(--text-muted); }
        .pcd-card img {
            width: 100%;
            display: block;
            cursor: zoom-in;
            background: #ffffff;
        }

        /* JSON viewer */
        .json-toolbar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 10px;
        }
        .btn-soft {
            border: 1px solid var(--border);
            background: var(--surface-soft);
            color: var(--text-main);
            padding: 6px 12px;
            border-radius: 8px;
            font-size: 12px;
            font-weight: 600;
            cursor: pointer;
        }
        .btn-soft:hover { background: #e2e8f0; }
        pre {
            background: #0f172a;
            color: #e2e8f0;
            padding: 18px;
            border-radius: 14px;
            overflow: auto;
            max-height: 620px;
            font-size: 12.5px;
            line-height: 1.55;
            font-family: 'Cascadia Code', 'Fira Code', Consolas, monospace;
        }

        /* Lightbox */
        .lightbox {
            display: none;
            position: fixed;
            inset: 0;
            z-index: 60;
            background: rgba(2, 6, 23, 0.85);
            backdrop-filter: blur(6px);
            align-items: center;
            justify-content: center;
            padding: 24px;
            cursor: zoom-out;
        }
        .lightbox.open { display: flex; }
        .lightbox img {
            max-width: 94vw;
            max-height: 90vh;
            border-radius: 12px;
            box-shadow: 0 24px 60px rgba(0, 0, 0, 0.5);
            background: #ffffff;
        }

        @media (max-width: 920px) {
            .container { grid-template-columns: 1fr; }
            iframe { height: 540px; }
        }
    </style>
</head>
<body>
    <header class="navbar">
        <div class="nav-brand">
            <div class="brand-icon">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                    <rect x="3" y="3" width="18" height="18" rx="3"/>
                    <path d="M3 9h18"/><path d="M9 21V9"/>
                </svg>
            </div>
            <div>
                <h1>REULEUT UI Studio</h1>
                <small>Konversi Sketsa Wireframe menjadi Gambar Visual Digital Modern</small>
            </div>
        </div>
        <div class="nav-actions">
            <span class="nav-badge">OpenCV • Geometri • Visual Synthesis</span>
            <a class="nav-link-btn" id="openFullBtn" href="/output/hasil_mockup.png" target="_blank">Buka Gambar ↗</a>
            <a class="nav-link-btn" id="downloadBtn" href="/output/hasil_mockup.png" download="reuleut_mockup.png">Download PNG ↓</a>
            <a class="nav-link-btn" id="downloadSvgBtn" href="/output/hasil_mockup.svg" download="reuleut_mockup.svg">Download SVG ↓</a>
        </div>
    </header>

    <main class="container">
        <!-- Panel Kiri: Input & Ringkasan -->
        <aside class="panel">
            <div class="panel-header">
                <h2><span class="step-num">1</span> Input Sketsa Wireframe</h2>
            </div>

            <label class="upload-box" id="dropZone" for="fileInput">
                <div class="upload-icon">
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
                        <polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/>
                    </svg>
                </div>
                <strong>Tarik & lepas gambar di sini</strong>
                <p>atau klik untuk memilih (.png, .jpg, maks 10 MB)</p>
                <input type="file" id="fileInput" accept="image/*">
            </label>

            <div class="preview-wrap" id="previewWrap">
                <img id="previewInput" alt="Preview Sketsa">
                <div class="preview-meta">
                    <span id="previewName">-</span>
                    <span>Siap diproses</span>
                </div>
            </div>

            <button id="processBtn" class="btn-primary" disabled>
                <span class="spinner"></span>
                <span id="btnLabel">Proses Gambar ke Digital UI</span>
            </button>

            <div id="statusText" class="status-box">Pilih gambar sketsa digital, sketsa tangan, atau foto kertas bergaris untuk memulai.</div>

            <div class="summary-card">
                <div class="summary-title">
                    <span>Ringkasan Deteksi</span>
                    <span class="total-pill" id="totalBadge">0 Elemen</span>
                </div>
                <div class="chip-list" id="chipList">
                    <span class="chip">Belum ada data</span>
                </div>
            </div>

            <div class="pipeline-steps" id="pipelineSteps">
                <div class="p-step done"><span class="p-dot"></span><span>1. Preprocessing (Resize, Blur, Threshold, Morfologi)</span></div>
                <div class="p-step done"><span class="p-dot"></span><span>2. Deteksi Kontur, Hough Cross (X) &amp; Deduplikasi</span></div>
                <div class="p-step done"><span class="p-dot"></span><span>3. Klasifikasi Geometri &amp; Snapping Alignment</span></div>
                <div class="p-step done"><span class="p-dot"></span><span>4. OCR Teks &amp; Sintesis Gambar Digital (PNG + SVG)</span></div>
            </div>
        </aside>

        <!-- Panel Kanan: Output -->
        <section class="panel">
            <div class="panel-header">
                <h2><span class="step-num">2</span> Hasil Digitalisasi &amp; Tahapan PCD</h2>
            </div>

            <div class="tabs-row">
                <div class="tabs">
                    <button class="tab-btn active" onclick="openTab('tab-mockup', this)">✨ Before vs After (Digital Mockup)</button>
                    <button class="tab-btn" onclick="openTab('tab-pcd', this)">🔬 Tahapan Proses PCD</button>
                    <button class="tab-btn" onclick="openTab('tab-json', this)">{ } Data JSON</button>
                </div>
            </div>

            <div id="tab-mockup" class="tab-content active">
                <div class="pcd-grid" style="grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));">
                    <div class="pcd-card">
                        <div class="pcd-card-head">
                            <h3>Before — Sketsa Input</h3>
                            <p>Foto / scan sketsa asli (klik untuk memperbesar)</p>
                        </div>
                        <img id="imgBefore" src="/output/step0_input.png" alt="Sketsa Asli" onclick="openZoom(this.src)">
                    </div>
                    <div class="pcd-card" style="border-color: rgba(79,70,229,0.35);">
                        <div class="pcd-card-head">
                            <h3>After — Gambar Visual Digital Modern</h3>
                            <p>Hasil alignment, sintesis gradien, ikon vektor &amp; OCR (klik untuk zoom)</p>
                        </div>
                        <img id="imgMockup" src="/output/hasil_mockup.png" alt="Digital Mockup" onclick="openZoom(this.src)">
                    </div>
                </div>
            </div>

            <div id="tab-pcd" class="tab-content">
                <div class="pcd-grid">
                    <div class="pcd-card">
                        <div class="pcd-card-head">
                            <h3>Step 1: Grayscale</h3>
                            <p>Normalisasi lebar 1000px & konversi ke abu-abu</p>
                        </div>
                        <img id="imgGray" src="/output/step1_gray.png" alt="Grayscale" onclick="openZoom(this.src)">
                    </div>
                    <div class="pcd-card">
                        <div class="pcd-card-head">
                            <h3>Step 2: Binary + Morfologi</h3>
                            <p>Adaptive Threshold, Opening 2x2 & Closing 5x5</p>
                        </div>
                        <img id="imgBinary" src="/output/step2_binary.png" alt="Binary" onclick="openZoom(this.src)">
                    </div>
                    <div class="pcd-card">
                        <div class="pcd-card-head">
                            <h3>Step 3: Deteksi & Klasifikasi</h3>
                            <p>Bounding box komponen UI hasil penyaringan</p>
                        </div>
                        <img id="imgWireframe" src="/output/hasil_rekonstruksi.png" alt="Wireframe" onclick="openZoom(this.src)">
                    </div>
                </div>
            </div>

            <div id="tab-json" class="tab-content">
                <div class="json-toolbar">
                    <span style="font-size:12px; color:var(--text-muted);">Struktur koordinat, hierarki parent-child, & teks OCR</span>
                    <button class="btn-soft" id="copyJsonBtn" onclick="copyJson()">Salin JSON</button>
                </div>
                <pre id="jsonOutput">Menunggu proses...</pre>
            </div>
        </section>
    </main>

    <div class="lightbox" id="lightbox" onclick="this.classList.remove('open')">
        <img id="lightboxImg" alt="Zoom">
    </div>

    <script>
        let selectedBase64 = null;
        let selectedName = "sketsa_upload.png";

        const fileInput = document.getElementById("fileInput");
        const dropZone = document.getElementById("dropZone");
        const previewWrap = document.getElementById("previewWrap");
        const previewInput = document.getElementById("previewInput");
        const previewName = document.getElementById("previewName");
        const processBtn = document.getElementById("processBtn");
        const btnLabel = document.getElementById("btnLabel");
        const statusText = document.getElementById("statusText");

        function handleFile(file) {
            if (!file) return;
            selectedName = file.name;
            const reader = new FileReader();
            reader.onload = (ev) => {
                selectedBase64 = ev.target.result;
                previewInput.src = selectedBase64;
                previewName.innerText = selectedName;
                previewWrap.style.display = "block";
                processBtn.disabled = false;
                statusText.className = "status-box";
                statusText.innerText = "Gambar siap diproses: " + selectedName;
            };
            reader.readAsDataURL(file);
        }

        fileInput.addEventListener("change", (e) => handleFile(e.target.files[0]));

        ["dragenter", "dragover"].forEach(evt => {
            dropZone.addEventListener(evt, (e) => { e.preventDefault(); dropZone.classList.add("dragover"); });
        });
        ["dragleave", "drop"].forEach(evt => {
            dropZone.addEventListener(evt, (e) => { e.preventDefault(); dropZone.classList.remove("dragover"); });
        });
        dropZone.addEventListener("drop", (e) => {
            if (e.dataTransfer.files && e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
        });

        function renderSummary(jsonData) {
            if (!jsonData || !Array.isArray(jsonData.elements)) return;
            const counts = {};
            jsonData.elements.forEach(el => { counts[el.label] = (counts[el.label] || 0) + 1; });
            document.getElementById("totalBadge").innerText = jsonData.elements.length + " Elemen";
            const list = document.getElementById("chipList");
            list.innerHTML = Object.entries(counts)
                .map(([k, v]) => `<span class="chip">${k}: ${v}</span>`).join("") || '<span class="chip">0 Elemen</span>';
        }

        processBtn.addEventListener("click", async () => {
            if (!selectedBase64) return;
            processBtn.disabled = true;
            processBtn.classList.add("loading");
            btnLabel.innerText = "Memproses Pipeline PCD + OCR...";
            statusText.className = "status-box";
            statusText.innerText = "Menjalankan Preprocessing, Deteksi Kontur, Klasifikasi, dan OCR...";

            try {
                const res = await fetch("/process", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ filename: selectedName, image: selectedBase64 })
                });
                const data = await res.json();
                if (!res.ok) throw new Error(data.error || "Gagal memproses");

                const ts = Date.now();
                document.getElementById("imgBefore").src = "/output/step0_input.png?t=" + ts;
                document.getElementById("imgMockup").src = "/output/hasil_mockup.png?t=" + ts;
                document.getElementById("openFullBtn").href = "/output/hasil_mockup.png?t=" + ts;
                document.getElementById("downloadBtn").href = "/output/hasil_mockup.png?t=" + ts;
                document.getElementById("downloadSvgBtn").href = "/output/hasil_mockup.svg?t=" + ts;
                document.getElementById("imgGray").src = "/output/step1_gray.png?t=" + ts;
                document.getElementById("imgBinary").src = "/output/step2_binary.png?t=" + ts;
                document.getElementById("imgWireframe").src = "/output/hasil_rekonstruksi.png?t=" + ts;
                document.getElementById("jsonOutput").innerText = JSON.stringify(data.json_data, null, 2);
                renderSummary(data.json_data);

                statusText.className = "status-box ok";
                statusText.innerText = "Selesai! Terdeteksi " + data.total_elements + " elemen UI dan berhasil dirender ke Gambar Digital Modern.";
            } catch (err) {
                statusText.className = "status-box err";
                statusText.innerText = "Error: " + err.message;
            } finally {
                processBtn.disabled = false;
                processBtn.classList.remove("loading");
                btnLabel.innerText = "Proses Gambar ke Digital UI";
            }
        });

        function openTab(tabId, btn) {
            document.querySelectorAll(".tab-content").forEach(el => el.classList.remove("active"));
            document.querySelectorAll(".tab-btn").forEach(el => el.classList.remove("active"));
            document.getElementById(tabId).classList.add("active");
            btn.classList.add("active");
        }

        function openZoom(src) {
            document.getElementById("lightboxImg").src = src;
            document.getElementById("lightbox").classList.add("open");
        }

        function copyText(elId, btnId, defaultLabel) {
            const text = document.getElementById(elId).innerText;
            navigator.clipboard.writeText(text).then(() => {
                const btn = document.getElementById(btnId);
                btn.innerText = "Tersalin!";
                setTimeout(() => btn.innerText = defaultLabel, 1500);
            });
        }

        function copyJson() {
            copyText("jsonOutput", "copyJsonBtn", "Salin JSON");
        }

        // Muat JSON awal jika sudah ada output sebelumnya
        fetch("/output/layout_data.json")
            .then(r => r.ok ? r.json() : null)
            .then(d => {
                if (d) {
                    document.getElementById("jsonOutput").innerText = JSON.stringify(d, null, 2);
                    renderSummary(d);
                }
            });
    </script>
</body>
</html>
"""


class ReuleutHandler(BaseHTTPRequestHandler):
    def _send_response(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            self._send_response(200, "text/html; charset=utf-8", HTML_UI.encode("utf-8"))
            return

        if path.startswith("/output/"):
            out_root = os.path.realpath(OUTPUT_DIR)
            file_path = os.path.realpath(os.path.join(out_root, path[len("/output/"):]))
            # Cegah path traversal: file harus berada di dalam folder output/
            if os.path.commonpath([out_root, file_path]) == out_root and os.path.isfile(file_path):
                ext = os.path.splitext(file_path)[1].lower()
                mime = {
                    ".html": "text/html; charset=utf-8",
                    ".png": "image/png",
                    ".svg": "image/svg+xml; charset=utf-8",
                    ".json": "application/json; charset=utf-8",
                }.get(ext, "application/octet-stream")
                with open(file_path, "rb") as f:
                    self._send_response(200, mime, f.read())
                return

        self._send_response(404, "text/plain", b"Not Found")

    def do_POST(self):
        with PROCESS_LOCK:
            self._handle_post()

    def _handle_post(self):
        if self.path != "/process":
            self._send_response(404, "application/json", b'{"error": "Endpoint tidak ditemukan"}')
            return

        try:
            length = int(self.headers.get("Content-Length", 0))
            if length <= 0 or length > MAX_UPLOAD_BYTES:
                self._send_response(413, "application/json; charset=utf-8",
                                    b'{"error": "Ukuran upload tidak valid atau terlalu besar (maks 10 MB)"}')
                return
            raw_body = self.rfile.read(length)
            payload = json.loads(raw_body.decode("utf-8"))

            # Decode gambar base64 dari browser dan simpan ke folder input/
            os.makedirs(INPUT_DIR, exist_ok=True)
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            b64_data = payload["image"].split(",")[-1]
            img_bytes = base64.b64decode(b64_data)
            np_arr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

            if img is None:
                raise ValueError("Format gambar tidak dapat dibaca oleh OpenCV.")

            raw_name = os.path.basename(payload.get("filename", "upload.png"))
            stem = os.path.splitext(raw_name)[0] or "upload_sketsa"
            saved_input = os.path.join(INPUT_DIR, f"{stem}.png")
            cv2.imwrite(saved_input, img)

            # Jalankan pipeline REULEUT UI (satu fungsi bersama dengan main.py)
            result = run_pipeline(saved_input, OUTPUT_DIR)
            elements = result["elements"]
            out_json = result["paths"]["json"]

            with open(out_json, "r", encoding="utf-8") as f:
                json_data = json.load(f)

            response = json.dumps({
                "total_elements": len(elements),
                "json_data": json_data
            }).encode("utf-8")
            self._send_response(200, "application/json; charset=utf-8", response)
        except Exception as e:
            print("Error saat memproses gambar:", e)
            err_body = json.dumps({"error": "Gagal memproses gambar. Pastikan file adalah gambar yang valid."}).encode("utf-8")
            self._send_response(500, "application/json; charset=utf-8", err_body)


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), ReuleutHandler)
    print(f"REULEUT UI berjalan di: http://localhost:{PORT}")
    print("Tekan Ctrl+C untuk berhenti.")
    server.serve_forever()
