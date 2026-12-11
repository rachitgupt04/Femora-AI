
import { useState } from "react";
import "./App.css";
import CTViewer from "./CTViewer";
const API_URL = "http://127.0.0.1:8000";

function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  const handleFileChange = (event) => {
    const file = event.target.files?.[0];

    if (!file) return;

    const valid = /\.(npy|nii|nii\.gz)$/i.test(file.name);

    if (!valid) {
      setError("Please select a .npy, .nii or .nii.gz file.");
      setSelectedFile(null);
      return;
    }

    setSelectedFile(file);
    setError("");
    setResult(null);
  };

  const handlePrediction = async () => {
    if (!selectedFile) {
      setError("Please select a CT volume first.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const formData = new FormData();
      formData.append("file", selectedFile);

      const response = await fetch(`${API_URL}/predict`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Prediction failed.");
      }

      setResult(data);
    } catch (err) {
      setError(
        err.message === "Failed to fetch"
          ? "Cannot connect to Femora AI backend. Check whether FastAPI is running on port 8000."
          : err.message
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">✳</div>
          <div>
            <h2>FEMORA<span> AI</span></h2>
            <small>FORENSIC INTELLIGENCE</small>
          </div>
        </div>

        <p className="nav-label">WORKSPACE</p>

        <nav>
          <a className="active" href="#overview">◈ Overview</a>
          <a href="#analysis">⌗ New Analysis</a>
          <a href="#attention">◎ Attention Explorer</a>
          <a href="#history">◷ Analysis History</a>
        </nav>

        <div className="sidebar-bottom">
          <div className="system-status">
            <span className="status-dot"></span>
            <div>
              <strong>System Online</strong>
              <small>Research environment</small>
            </div>
          </div>
          <small>FEMORA AI · VERSION 2.0.0</small>
        </div>
      </aside>

      <main className="main-content" id="overview">
        <header className="topbar">
          <div>
            <span className="breadcrumb">WORKSPACE / OVERVIEW</span>
            <h3>Research Dashboard</h3>
          </div>

          <div className="top-actions">
            <span className="live-status">● LIVE SYSTEM</span>
            <div className="avatar">RG</div>
          </div>
        </header>

        <section className="welcome">
          <div>
            <span className="eyebrow">AI-POWERED FORENSIC RESEARCH</span>
            <h1>
              Intelligence meets
              <br />
              <span>precision.</span>
            </h1>
            <p>
              Advanced femoral CT analysis powered by transformer attention.
            </p>
          </div>

          <div className="scan-art">
            <div className="scan-ring ring-one"></div>
            <div className="scan-ring ring-two"></div>
            <div className="scan-core">✳</div>
            <span>NEURAL ENGINE · V2</span>
          </div>
        </section>

        <section className="stats-grid">
          <div className="stat-card">
            <span>MODEL ARCHITECTURE</span>
            <h2>Swin-Tiny</h2>
            <small>+ BiLSTM Attention V2</small>
          </div>

          <div className="stat-card">
            <span>FEATURE DIMENSION</span>
            <h2>768</h2>
            <small>Per CT slice</small>
          </div>

          <div className="stat-card">
            <span>ATTENTION SLICES</span>
            <h2>32</h2>
            <small>Sequential feature fusion</small>
          </div>

          <div className="stat-card">
            <span>INFERENCE DEVICE</span>
            <h2>CPU</h2>
            <small>Local research environment</small>
          </div>
        </section>

        <section className="content-grid">
          <div className="panel upload-panel" id="analysis">
            <div className="panel-heading">
              <div>
                <span className="eyebrow">START ANALYSIS</span>
                <h2>New CT Examination</h2>
              </div>
              <span className="panel-icon">⌗</span>
            </div>

            <div className="upload-zone">
              <div className="upload-icon">↑</div>

              <h3>Upload femoral CT volume</h3>

              <p>Supported formats: NPY, NIfTI (.nii, .nii.gz)</p>

              <input
                id="ct-upload"
                type="file"
                accept=".npy,.nii,.nii.gz"
                hidden
                onChange={handleFileChange}
              />

              <label htmlFor="ct-upload" className="primary-btn">
                Select CT Volume
              </label>

              {selectedFile && (
                <div className="selected-file">
                  <span>✓</span> {selectedFile.name}
                  <small>
                    {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB
                  </small>
                </div>
              )}

              <button
                className="analyze-btn"
                onClick={handlePrediction}
                disabled={!selectedFile || loading}
              >
                {loading ? "Analyzing CT Volume..." : "Run AI Prediction →"}
              </button>

              {loading && (
                <div className="loading-message">
                  <div className="loader"></div>
                  Extracting features and running attention model...
                  <small>CPU inference may take some time. Please wait.</small>
                </div>
              )}

              {error && <div className="error-message">{error}</div>}
            </div>
          </div>

          <div className="panel model-panel">
            <div className="panel-heading">
              <div>
                <span className="eyebrow">MODEL STATUS</span>
                <h2>Neural Engine</h2>
              </div>
              <span className="status-dot"></span>
            </div>

            <div className="model-visual">✳</div>

            <h3>Swin-Tiny + BiLSTM</h3>
            <p>
              Transformer-based feature extraction with attention pooling.
            </p>

            <div className="model-footer">
              <span>CHECKPOINT</span>
              <strong>LOADED · V2.0</strong>
            </div>
          </div>
        </section>
        {selectedFile?.name.toLowerCase().endsWith(".npy") && (
  <CTViewer file={selectedFile} />
)}
        {result && (
          <section className="panel results-panel" id="results">
            <div className="panel-heading">
              <div>
                <span className="eyebrow">AI INFERENCE COMPLETE</span>
                <h2>Prediction Results</h2>
              </div>
              <span className="success-tag">SUCCESS · HTTP 200</span>
            </div>

            <p className="result-filename">
              Input: {result.input_filename}
            </p>

            <div className="result-grid">
              <div className="result-card">
                <span>ESTIMATED AGE</span>
                <h2>
                  {result.prediction.predicted_age_years}
                  <small> years</small>
                </h2>
              </div>

              <div className="result-card">
                <span>PREDICTED SEX</span>
                <h2>{result.prediction.predicted_sex}</h2>
              </div>

              <div className="result-card">
                <span>MALE PROBABILITY</span>
                <h2>
                  {(result.prediction.male_probability * 100).toFixed(2)}%
                </h2>
              </div>

              <div className="result-card">
                <span>FEMALE PROBABILITY</span>
                <h2>
                  {(result.prediction.female_probability * 100).toFixed(2)}%
                </h2>
              </div>
            </div>

            <div className="volume-info">
              <span>VOLUME SHAPE</span>
              <strong>{result.volume_shape.join(" × ")}</strong>
              <span>FEATURE SHAPE</span>
              <strong>{result.prediction.feature_shape.join(" × ")}</strong>
              <span>DEVICE</span>
              <strong>{result.device.toUpperCase()}</strong>
            </div>

            <div className="attention-section" id="attention">
              <span className="eyebrow">MODEL EXPLAINABILITY</span>
              <h3>Attention Distribution</h3>
              <p>
                Relative attention weights across the 32 sampled CT slices.
              </p>

              <div className="attention-bars">
                {result.prediction.attention_weights.map((weight, index) => (
                  <div className="attention-item" key={index}>
                    <div className="attention-bar-track">
                      <div
                        className="attention-bar-fill"
                        style={{
                          height: `${(weight / Math.max(...result.prediction.attention_weights)) * 100}%`,
                        }}
                        title={`Slice ${index + 1}: ${weight}`}
                      ></div>
                    </div>
                    <small>{index + 1}</small>
                  </div>
                ))}
              </div>

              <div className="attention-legend">
                <span>SLICE 01</span>
                <span>SLICE 32</span>
              </div>
            </div>

            <div className="research-disclaimer">
              <strong>Research disclaimer</strong>
              <p>{result.disclaimer}</p>
            </div>
          </section>
        )}

        <section className="panel recent-panel" id="history">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">LATEST ACTIVITY</span>
              <h2>Current Examination</h2>
            </div>
            <span className="record-tag">
              {result ? "LIVE RESULT" : "AWAITING ANALYSIS"}
            </span>
          </div>

          <div className="recent-record">
            <div className="file-icon">CT</div>

            <div className="record-info">
              <strong>{result?.input_filename || "No new examination"}</strong>
              <small>
                {result
                  ? `${result.volume_shape.join(" × ")} · ${result.device} inference`
                  : "Upload a CT volume to begin"}
              </small>
            </div>

            {result && (
              <>
                <div className="record-result">
                  <strong>
                    {result.prediction.predicted_age_years} years
                  </strong>
                  <small>
                    Predicted age · {result.prediction.predicted_sex}
                  </small>
                </div>
                <span className="success-tag">PROCESSED</span>
              </>
            )}
          </div>
        </section>

        <footer>
          FEMORA AI © 2026 · EXPLORATORY RESEARCH PROTOTYPE
          <span>NOT VALIDATED FOR CLINICAL OR FORENSIC DECISIONS</span>
        </footer>
      </main>
    </div>
  );
}

export default App;
