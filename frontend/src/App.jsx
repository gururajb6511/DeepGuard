import { useEffect, useState } from "react";
import "./App.css";

const API_URL = "http://127.0.0.1:8000/predict";
const AUDIT_URL = "http://127.0.0.1:8000/audit-summary";

function App() {
    const [selectedFile, setSelectedFile] = useState(null);
    const [previewUrl, setPreviewUrl] = useState("");
    const [isLoading, setIsLoading] = useState(false);
    const [result, setResult] = useState(null);
    const [error, setError] = useState("");
    const [viewMode, setViewMode] = useState("gradcam"); // 'gradcam' | 'original'
    const [auditData, setAuditData] = useState(null);
    const [showAudit, setShowAudit] = useState(false);

    useEffect(() => {
        return () => {
            if (previewUrl) {
                URL.revokeObjectURL(previewUrl);
            }
        };
    }, [previewUrl]);

    // Load audit summary on mount
    useEffect(() => {
        fetch(AUDIT_URL)
            .then((res) => res.json())
            .then((data) => {
                if (data.status === "completed") {
                    setAuditData(data);
                }
            })
            .catch(() => {});
    }, []);

    function handleFileChange(event) {
        const file = event.target.files?.[0];
        setResult(null);
        setError("");

        if (!file) return;

        if (!file.type.startsWith("image/")) {
            setSelectedFile(null);
            setPreviewUrl("");
            setError("Please select a valid image file.");
            event.target.value = "";
            return;
        }

        setSelectedFile(file);
        setPreviewUrl(URL.createObjectURL(file));
    }

    async function handleAnalyze() {
        if (!selectedFile || isLoading) return;

        setIsLoading(true);
        setResult(null);
        setError("");

        try {
            const formData = new FormData();
            formData.append("file", selectedFile);

            const response = await fetch(API_URL, {
                method: "POST",
                body: formData,
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(
                    data.detail || "The server could not process the image."
                );
            }

            if (
                !["HUMAN-CREATED", "AI-GENERATED"].includes(data.prediction) ||
                typeof data.ai_generated_probability !== "number" ||
                typeof data.human_probability !== "number" ||
                typeof data.confidence !== "number"
            ) {
                throw new Error("The server returned an unexpected prediction format.");
            }

            setResult(data);
        } catch (err) {
            setError(
                err instanceof Error ? err.message : "An unexpected error occurred."
            );
        } finally {
            setIsLoading(false);
        }
    }

    function handleReset() {
        setSelectedFile(null);
        setPreviewUrl("");
        setResult(null);
        setError("");
        setIsLoading(false);

        const input = document.getElementById("image-upload");
        if (input) input.value = "";
    }

    return (
        <main className="app">
            <header className="app-header">
                <div className="brand-mark">DG</div>
                <div>
                    <h1>DeepGuard</h1>
                    <p>AI-Powered Deepfake & Image Authenticity Verification</p>
                </div>
            </header>

            <section className="hero">
                <span className="eyebrow">MULTI-SCALE SPATIAL ENSEMBLE · GRAD-CAM XAI</span>
                <h2>Is your image real or AI-generated?</h2>
                <p>
                    DeepGuard analyzes both global composition and localized multi-scale subregions
                    to detect synthetic generation artifacts, post-processing edits, and diffusion anomalies.
                </p>
            </section>

            <section className="detector-card">
                <label className="upload-area" htmlFor="image-upload">
                    {previewUrl ? (
                        <div className="preview-container">
                            {result && result.gradcam_image && viewMode === "gradcam" ? (
                                <img
                                    className="image-preview"
                                    src={result.gradcam_image}
                                    alt="Grad-CAM Heatmap overlay"
                                />
                            ) : (
                                <img
                                    className="image-preview"
                                    src={previewUrl}
                                    alt="Selected preview"
                                />
                            )}
                            {result && result.gradcam_image && (
                                <div className="view-toggle">
                                    <button
                                        type="button"
                                        className={`toggle-btn ${viewMode === "original" ? "active" : ""}`}
                                        onClick={(e) => {
                                            e.preventDefault();
                                            setViewMode("original");
                                        }}
                                    >
                                        Original
                                    </button>
                                    <button
                                        type="button"
                                        className={`toggle-btn ${viewMode === "gradcam" ? "active" : ""}`}
                                        onClick={(e) => {
                                            e.preventDefault();
                                            setViewMode("gradcam");
                                        }}
                                    >
                                        Grad-CAM Heatmap
                                    </button>
                                </div>
                            )}
                        </div>
                    ) : (
                        <div className="upload-placeholder">
                            <span className="upload-icon">↑</span>
                            <h3>Select an image</h3>
                            <p>Drag and drop or browse from your device</p>
                            <span className="file-hint">Supports full images, posters, collages, and portraits</span>
                        </div>
                    )}
                </label>

                <input
                    id="image-upload"
                    className="file-input"
                    type="file"
                    accept="image/*"
                    onChange={handleFileChange}
                    disabled={isLoading}
                />

                {selectedFile && (
                    <div className="selected-file">
                        <span className="file-indicator">✓</span>
                        <div className="file-details">
                            <strong>{selectedFile.name}</strong>
                            <span>{(selectedFile.size / (1024 * 1024)).toFixed(2)} MB</span>
                        </div>
                    </div>
                )}

                <div className="actions">
                    <label
                        className={`button button-secondary ${isLoading ? "button-disabled" : ""}`}
                        htmlFor="image-upload"
                    >
                        Choose Image
                    </label>

                    <button
                        className="button button-primary"
                        type="button"
                        onClick={handleAnalyze}
                        disabled={!selectedFile || isLoading}
                    >
                        {isLoading ? "Running Multi-Scale Analysis..." : "Analyze Authenticity"}
                    </button>
                </div>

                {isLoading && (
                    <div className="status-message" role="status">
                        <span className="spinner" />
                        <p>Analyzing global composition & multi-scale spatial patches...</p>
                    </div>
                )}

                {error && (
                    <div className="error-message" role="alert">
                        <strong>Analysis failed</strong>
                        <p>{error}</p>
                    </div>
                )}

                {result && (
                    <section
                        className={`result-card ${
                            result.prediction === "AI-GENERATED"
                                ? "result-fake"
                                : "result-real"
                        }`}
                        aria-live="polite"
                    >
                        <div className="result-header">
                            <div>
                                <span className="result-label">OVERALL VERDICT</span>
                                <h3>{result.prediction}</h3>
                            </div>
                            <span className="threshold-pill">
                                Decision Threshold: {result.threshold || "0.60"}
                            </span>
                        </div>

                        <div className="result-metrics">
                            <div>
                                <span>Model Confidence</span>
                                <strong>{(result.confidence * 100).toFixed(2)}%</strong>
                            </div>
                            <div>
                                <span>AI-Generated Probability</span>
                                <strong>{(result.ai_generated_probability * 100).toFixed(2)}%</strong>
                            </div>
                            <div>
                                <span>Human-Created Probability</span>
                                <strong>{(result.human_probability * 100).toFixed(2)}%</strong>
                            </div>
                            <div>
                                <span>Analysis Strategy</span>
                                <strong>Multi-Scale Ensemble</strong>
                            </div>
                        </div>

                        {/* Regional Subregion Breakdown */}
                        {result.regions_analyzed && result.regions_analyzed.length > 1 && (
                            <div className="regions-breakdown">
                                <span className="regions-title">Spatial Subregion Breakdown:</span>
                                <div className="regions-grid">
                                    {result.regions_analyzed.map((r, i) => (
                                        <div
                                            key={i}
                                            className={`region-item ${
                                                r.verdict === "AI-GENERATED"
                                                    ? "region-ai"
                                                    : "region-real"
                                            }`}
                                        >
                                            <span className="region-name">{r.region}</span>
                                            <span className="region-val">
                                                {(r.ai_probability * 100).toFixed(1)}% AI · <strong>{r.verdict}</strong>
                                            </span>
                                        </div>
                                    ))}
                                </div>
                            </div>
                        )}

                        {result.explanation && (
                            <div className="explanation-box">
                                <strong>Explainable AI (Grad-CAM Analysis):</strong>
                                <p>{result.explanation}</p>
                            </div>
                        )}
                    </section>
                )}

                <button
                    className="reset-button"
                    type="button"
                    onClick={handleReset}
                    disabled={isLoading && !selectedFile}
                >
                    Clear and start again
                </button>
            </section>

            {/* Audit & Insights Drawer */}
            <section className="audit-section">
                <button
                    type="button"
                    className="audit-toggle"
                    onClick={() => setShowAudit(!showAudit)}
                >
                    {showAudit ? "▲ Hide Model & Dataset Audit Insights" : "▼ Show Model & Dataset Audit Insights"}
                </button>

                {showAudit && (
                    <div className="audit-card">
                        <h3>Model Architecture & Dataset Quality Audit</h3>
                        <p className="audit-desc">
                            DeepGuard was trained on 79,950 images with a balanced class distribution.
                            A systematic audit of 600 sampled images evaluated domain diversity and label integrity.
                        </p>
                        <div className="audit-grid">
                            <div className="audit-stat">
                                <span>Backbone Model</span>
                                <strong>MobileNetV2 (128x128)</strong>
                            </div>
                            <div className="audit-stat">
                                <span>Test Accuracy</span>
                                <strong>90.57% (at τ = 0.60)</strong>
                            </div>
                            <div className="audit-stat">
                                <span>Dataset Audit Clean Rate</span>
                                <strong>{auditData?.estimated_clean_label_rate || "98.33%"}</strong>
                            </div>
                            <div className="audit-stat">
                                <span>Audited Sample Size</span>
                                <strong>600 images</strong>
                            </div>
                        </div>

                        {auditData?.categories_distribution && (
                            <div className="category-chips">
                                <span>Audited Domains:</span>
                                {Object.entries(auditData.categories_distribution).map(([cat, count]) => (
                                    <span key={cat} className="chip">
                                        {cat}: {count}
                                    </span>
                                ))}
                            </div>
                        )}
                    </div>
                )}
            </section>

            <footer className="app-footer">
                DeepGuard · Deepfake Detection & Authenticity Verification · MobileNetV2 + FastAPI + React
            </footer>
        </main>
    );
}

export default App;
