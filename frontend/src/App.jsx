import { useCallback, useEffect, useRef, useState } from "react";

const ACCEPTED_TYPES = ["image/png", "image/jpeg", "image/webp", "image/bmp", "image/tiff"];
const ACCEPTED_EXTENSIONS = [".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"];
const MAX_BYTES = 15 * 1024 * 1024;

const ANALYSIS_STEPS = [
  "Reading the fundus image",
  "Checking image quality",
  "Estimating the diabetic retinopathy grade",
  "Preparing the Grad-CAM explanation",
];

const VIEW_TABS = [
  { id: "original", label: "Original", field: "original_image" },
  { id: "gradcam", label: "Grad-CAM", field: "gradcam_overlay" },
  { id: "heatmap", label: "Heatmap", field: "heatmap" },
];

const GRADE_SCALE = [
  { grade: 0, label: "No DR" },
  { grade: 1, label: "Mild" },
  { grade: 2, label: "Moderate" },
  { grade: 3, label: "Severe" },
  { grade: 4, label: "Proliferative" },
];

function isAccepted(file) {
  const name = file.name.toLowerCase();
  return ACCEPTED_TYPES.includes(file.type) || ACCEPTED_EXTENSIONS.some((ext) => name.endsWith(ext));
}

function formatPercent(value) {
  if (typeof value !== "number" || Number.isNaN(value)) return "—";
  return `${(value * 100).toFixed(1)}%`;
}

function formatSize(bytes) {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function EyeIcon() {
  return (
    <svg viewBox="0 0 32 32" aria-hidden="true" className="brand-icon">
      <path
        d="M2.5 16S7.5 7 16 7s13.5 9 13.5 9S24.5 25 16 25 2.5 16 2.5 16Z"
        fill="none"
        stroke="currentColor"
        strokeWidth="2.2"
        strokeLinejoin="round"
      />
      <circle cx="16" cy="16" r="4.4" fill="currentColor" />
    </svg>
  );
}

function UploadIcon() {
  return (
    <svg viewBox="0 0 48 48" aria-hidden="true" className="upload-icon">
      <rect x="5" y="8" width="38" height="32" rx="6" fill="none" stroke="currentColor" strokeWidth="2.4" />
      <path d="M24 31V17M17.5 23.5 24 17l6.5 6.5" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function CheckIcon() {
  return (
    <svg viewBox="0 0 20 20" aria-hidden="true" className="check-icon">
      <path d="m5 10.5 3.2 3.2L15 6.8" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

export default function App() {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [phase, setPhase] = useState("empty");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [dragging, setDragging] = useState(false);
  const [models, setModels] = useState([]);
  const [model, setModel] = useState("baseline_224");
  const [backendOnline, setBackendOnline] = useState(null);
  const [activeStep, setActiveStep] = useState(0);
  const [view, setView] = useState("original");
  const [announcement, setAnnouncement] = useState("");

  const inputRef = useRef(null);
  const resultHeadingRef = useRef(null);
  const requestRef = useRef(0);
  const tabRefs = useRef([]);
  const dragDepth = useRef(0);

  useEffect(() => {
    let cancelled = false;
    async function loadModels() {
      try {
        const response = await fetch("/api/models");
        if (!response.ok) throw new Error("models unavailable");
        const data = await response.json();
        if (cancelled) return;
        setModels((data.models || []).filter((item) => item.loaded));
        if (data.default_model) setModel(data.default_model);
        setBackendOnline(true);
      } catch {
        if (!cancelled) setBackendOnline(false);
      }
    }
    loadModels();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  useEffect(() => {
    if (phase !== "analyzing") return undefined;
    setActiveStep(0);
    const timer = window.setInterval(() => {
      setActiveStep((step) => Math.min(step + 1, ANALYSIS_STEPS.length - 1));
    }, 700);
    return () => window.clearInterval(timer);
  }, [phase]);

  useEffect(() => {
    if (phase === "result" && resultHeadingRef.current) {
      resultHeadingRef.current.focus({ preventScroll: true });
    }
  }, [phase]);

  const chooseFile = useCallback((nextFile) => {
    if (!nextFile) return;
    requestRef.current += 1;
    if (!isAccepted(nextFile)) {
      setError("Choose a PNG, JPG, JPEG, WEBP, BMP, or TIFF image.");
      setAnnouncement("The selected file is not a supported image.");
      return;
    }
    if (nextFile.size > MAX_BYTES) {
      setError("The image is larger than 15 MB. Choose a smaller file.");
      setAnnouncement("The selected image is too large.");
      return;
    }
    setFile(nextFile);
    setPreviewUrl(URL.createObjectURL(nextFile));
    setResult(null);
    setError("");
    setView("original");
    setPhase("ready");
    setAnnouncement(`${nextFile.name} is ready to analyse.`);
  }, []);

  function reset() {
    requestRef.current += 1;
    setFile(null);
    setPreviewUrl(null);
    setResult(null);
    setError("");
    setView("original");
    setPhase("empty");
    setAnnouncement("Upload cleared.");
    if (inputRef.current) {
      inputRef.current.value = "";
      inputRef.current.focus();
    }
  }

  async function analyse() {
    if (!file || phase === "analyzing") return;
    const requestId = requestRef.current + 1;
    requestRef.current = requestId;
    setPhase("analyzing");
    setError("");
    setResult(null);
    setAnnouncement("Analysis started.");

    const body = new FormData();
    body.append("file", file);
    body.append("model", model);
    body.append("conf_threshold", "0.75");
    body.append("other_threshold", "0.5");

    try {
      const response = await fetch("/api/predict", { method: "POST", body });
      const data = await response.json().catch(() => null);
      if (requestRef.current !== requestId) return;
      if (!response.ok) {
        const detail = data && data.detail;
        const message = typeof detail === "string" ? detail : "The image could not be analysed. Try another image.";
        throw new Error(message);
      }
      setResult(data);
      setView("original");
      setPhase("result");
      setBackendOnline(true);
      if (data.decision === "ABSTAIN") {
        setAnnouncement(`Analysis complete. The model abstained because confidence was ${formatPercent(data.confidence)}. Specialist review is recommended.`);
      } else {
        setAnnouncement(`Analysis complete. Predicted grade ${data.dr_grade}, ${data.dr_grade_label}, with confidence ${formatPercent(data.confidence)}.`);
      }
    } catch (err) {
      if (requestRef.current !== requestId) return;
      const networkFailure = err instanceof TypeError;
      setError(
        networkFailure
          ? "The screening service could not be reached. Start the backend on port 8000 and try again."
          : err.message,
      );
      if (networkFailure) setBackendOnline(false);
      setPhase("ready");
      setAnnouncement("Analysis failed.");
    }
  }

  function onDrop(event) {
    event.preventDefault();
    dragDepth.current = 0;
    setDragging(false);
    if (phase === "analyzing") return;
    const dropped = event.dataTransfer.files && event.dataTransfer.files[0];
    chooseFile(dropped);
  }

  const availableViews = VIEW_TABS.filter((tab) => {
    if (phase !== "result" || !result) return tab.id === "original";
    return Boolean(result[tab.field]);
  });

  function selectView(id) {
    setView(id);
    const tab = VIEW_TABS.find((item) => item.id === id);
    if (tab) setAnnouncement(`${tab.label} view selected.`);
  }

  function onTabKeyDown(event, index) {
    const count = availableViews.length;
    let next = null;
    if (event.key === "ArrowRight" || event.key === "ArrowDown") next = (index + 1) % count;
    if (event.key === "ArrowLeft" || event.key === "ArrowUp") next = (index - 1 + count) % count;
    if (event.key === "Home") next = 0;
    if (event.key === "End") next = count - 1;
    if (next === null) return;
    event.preventDefault();
    selectView(availableViews[next].id);
    tabRefs.current[next]?.focus();
  }

  const shownImage =
    phase === "result" && result
      ? result[VIEW_TABS.find((tab) => tab.id === view)?.field] || result.original_image || previewUrl
      : previewUrl;

  const activeViewIndex = Math.max(0, availableViews.findIndex((tab) => tab.id === view));
  const abstained = result?.decision === "ABSTAIN";
  const selectedModel = models.find((item) => item.id === model);

  return (
    <div className="page">
      <a className="skip-link" href="#screening">Skip to screening</a>
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark"><EyeIcon /></span>
          <span>
            <span className="brand-name">RetinaGuard AI</span>
            <span className="brand-subtitle">Diabetic retinopathy screening</span>
          </span>
        </div>
        <span className={`service-status ${backendOnline === false ? "is-offline" : ""}`}>
          <span className="status-dot" aria-hidden="true" />
          {backendOnline === null ? "Connecting" : backendOnline ? "Screening service ready" : "Screening service offline"}
        </span>
      </header>

      <main id="screening" className="workspace">
        <section className="intro" aria-labelledby="page-title">
          <p className="eyebrow">Fundus image analysis</p>
          <h1 id="page-title">Screen a retinal image</h1>
          <p className="intro-copy">
            Upload a colour fundus photograph to see a diabetic retinopathy grade, the model’s confidence,
            and a Grad-CAM view of the regions that influenced the result.
          </p>
        </section>

        <div className="layout">
          <section className="panel image-panel" aria-labelledby="image-heading">
            <div className="panel-header">
              <div>
                <h2 id="image-heading">Fundus image</h2>
                <p className="panel-note">
                  {file ? `${file.name} · ${formatSize(file.size)}` : "PNG, JPG, WEBP, BMP, or TIFF, up to 15 MB"}
                </p>
              </div>
              {file && (
                <button type="button" className="text-button" onClick={reset} disabled={phase === "analyzing"}>
                  {phase === "result" ? "New image" : "Remove"}
                </button>
              )}
            </div>

            <input
              ref={inputRef}
              id="fundus-file"
              className="visually-hidden"
              type="file"
              accept="image/png,image/jpeg,image/webp,image/bmp,image/tiff,.tif,.tiff"
              disabled={phase === "analyzing"}
              onChange={(event) => {
                chooseFile(event.target.files && event.target.files[0]);
                event.target.value = "";
              }}
            />

            {!file ? (
              <label
                htmlFor="fundus-file"
                className={`dropzone ${dragging ? "is-dragging" : ""}`}
                onDragEnter={(event) => {
                  event.preventDefault();
                  dragDepth.current += 1;
                  setDragging(true);
                }}
                onDragOver={(event) => event.preventDefault()}
                onDragLeave={(event) => {
                  event.preventDefault();
                  dragDepth.current -= 1;
                  if (dragDepth.current <= 0) setDragging(false);
                }}
                onDrop={onDrop}
              >
                <UploadIcon />
                <span className="dropzone-title">{dragging ? "Drop the image here" : "Choose a fundus image"}</span>
                <span className="dropzone-copy">Drag and drop a file here, or browse from your device.</span>
                <span className="button button-primary">Browse images</span>
              </label>
            ) : (
              <div
                className={`viewer ${dragging ? "is-dragging" : ""} ${phase === "analyzing" ? "is-analyzing" : ""}`}
                onDragEnter={(event) => {
                  event.preventDefault();
                  if (phase !== "analyzing") setDragging(true);
                }}
                onDragOver={(event) => event.preventDefault()}
                onDragLeave={() => setDragging(false)}
                onDrop={onDrop}
              >
                {phase === "result" && availableViews.length > 1 && (
                  <div
                    className="segmented"
                    role="tablist"
                    aria-label="Image view"
                    style={{ "--count": availableViews.length, "--index": activeViewIndex }}
                  >
                    <span className="segmented-pill" aria-hidden="true" />
                    {availableViews.map((tab, index) => (
                      <button
                        key={tab.id}
                        ref={(node) => {
                          tabRefs.current[index] = node;
                        }}
                        type="button"
                        role="tab"
                        id={`view-tab-${tab.id}`}
                        aria-selected={view === tab.id}
                        aria-controls="image-view-panel"
                        tabIndex={view === tab.id ? 0 : -1}
                        className="segmented-tab"
                        onClick={() => selectView(tab.id)}
                        onKeyDown={(event) => onTabKeyDown(event, index)}
                      >
                        {tab.label}
                      </button>
                    ))}
                  </div>
                )}

                <div
                  id="image-view-panel"
                  className="image-frame"
                  role={phase === "result" && availableViews.length > 1 ? "tabpanel" : undefined}
                  aria-labelledby={phase === "result" && availableViews.length > 1 ? `view-tab-${view}` : undefined}
                >
                  <div className="image-stack" key={phase === "result" ? view : "preview"}>
                    <img
                      src={shownImage}
                      alt={
                        phase === "result"
                          ? `${VIEW_TABS.find((tab) => tab.id === view)?.label || "Original"} view of ${file.name}`
                          : `Preview of ${file.name}`
                      }
                    />
                  </div>
                  {phase === "analyzing" && (
                    <div className="scan-overlay" aria-hidden="true">
                      <span className="scan-line" />
                    </div>
                  )}
                  {dragging && <div className="drop-hint">Drop to replace this image</div>}
                </div>

                <div className="viewer-actions">
                  <label htmlFor="fundus-file" className={`button button-secondary ${phase === "analyzing" ? "is-disabled" : ""}`}>
                    Replace image
                  </label>
                  {phase !== "result" && (
                    <button type="button" className="button button-primary" onClick={analyse} disabled={phase === "analyzing"}>
                      {phase === "analyzing" ? "Analysing…" : "Analyse image"}
                    </button>
                  )}
                  {phase === "result" && (
                    <button type="button" className="button button-primary" onClick={analyse}>
                      Analyse again
                    </button>
                  )}
                </div>
              </div>
            )}
          </section>

          <section className="panel result-panel" aria-labelledby="result-panel-heading">
            <div className="panel-header">
              <div>
                <h2 id="result-panel-heading">Screening result</h2>
                <p className="panel-note">
                  {selectedModel ? selectedModel.label : "Corrected baseline, 224 px"}
                </p>
              </div>
            </div>

            <div className="model-row">
              <label htmlFor="model-select">Model</label>
              <select
                id="model-select"
                value={model}
                onChange={(event) => setModel(event.target.value)}
                disabled={phase === "analyzing" || models.length === 0}
              >
                {models.length === 0 && <option value="baseline_224">Corrected baseline, 224 px</option>}
                {models.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.label} · QWK {item.validation_qwk.toFixed(4)}
                  </option>
                ))}
              </select>
            </div>

            {error && (
              <div className="alert" role="alert">
                <strong>Could not complete the request.</strong>
                <span>{error}</span>
              </div>
            )}

            {phase === "empty" && (
              <div className="placeholder">
                <p className="placeholder-title">No image selected</p>
                <p>Upload a fundus image to begin. The result will appear here with the grade, confidence, and recommendation.</p>
              </div>
            )}

            {phase === "ready" && !error && (
              <div className="placeholder">
                <p className="placeholder-title">Image ready</p>
                <p>Select “Analyse image” to run the screening model on this photograph.</p>
              </div>
            )}

            {phase === "analyzing" && (
              <div className="analysis" aria-busy="true">
                <p className="analysis-title">Analysing the image</p>
                <ol className="checklist">
                  {ANALYSIS_STEPS.map((step, index) => {
                    const state = index < activeStep ? "done" : index === activeStep ? "active" : "pending";
                    return (
                      <li key={step} className={`check-item is-${state}`} style={{ "--delay": `${index * 70}ms` }}>
                        <span className="check-mark" aria-hidden="true">
                          {state === "done" ? <CheckIcon /> : <span className="check-dot" />}
                        </span>
                        <span>{step}</span>
                      </li>
                    );
                  })}
                </ol>
              </div>
            )}

            {phase === "result" && result && (
              <div className={`result ${abstained ? "is-abstain" : ""}`}>
                <div className="decision-block">
                  <span className={`decision-badge ${abstained ? "badge-abstain" : "badge-predict"}`}>
                    {abstained ? "Abstained" : "Prediction"}
                  </span>
                  <h3 ref={resultHeadingRef} tabIndex={-1} className="result-title">
                    {abstained ? "Specialist review recommended" : `Grade ${result.dr_grade}: ${result.dr_grade_label}`}
                  </h3>
                  <p className="recommendation">{result.recommendation}</p>
                  {abstained && (
                    <p className="abstain-note">
                      The model’s strongest estimate was grade {result.predicted_grade}, {result.predicted_grade_label}.
                      Confidence was below {formatPercent(result.confidence_threshold)}, so no grade is reported.
                    </p>
                  )}
                </div>

                <div className="grade-scale" aria-label={`Severity scale. ${abstained ? "No grade reported" : `Grade ${result.dr_grade}`}`}>
                  {GRADE_SCALE.map((item) => {
                    const current = !abstained && result.dr_grade === item.grade;
                    return (
                      <div key={item.grade} className={`grade-step ${current ? "is-current" : ""}`}>
                        <span className="grade-number">{item.grade}</span>
                        <span className="grade-name">{item.label}</span>
                      </div>
                    );
                  })}
                </div>

                <dl className="metrics">
                  <div className="metric">
                    <dt>Confidence</dt>
                    <dd>{formatPercent(result.confidence)}</dd>
                    <div className="meter" aria-hidden="true">
                      <span style={{ width: `${Math.round((result.confidence || 0) * 100)}%` }} />
                    </div>
                    <p className="metric-note">Abstains below {formatPercent(result.confidence_threshold)}</p>
                  </div>
                  <div className="metric">
                    <dt>Other retinal abnormality</dt>
                    <dd>{result.other_abnormality_flag ? "Flagged" : "Not flagged"}</dd>
                    <div className="meter" aria-hidden="true">
                      <span style={{ width: `${Math.round((result.other_abnormality_prob || 0) * 100)}%` }} />
                    </div>
                    <p className="metric-note">Probability {formatPercent(result.other_abnormality_prob)}</p>
                  </div>
                </dl>

                {result.class_probabilities && (
                  <div className="probabilities">
                    <h4>Grade probabilities</h4>
                    <ul>
                      {GRADE_SCALE.map((item) => {
                        const value = result.class_probabilities[String(item.grade)] || 0;
                        return (
                          <li key={item.grade}>
                            <span className="prob-label">{item.grade} · {item.label}</span>
                            <span className="prob-bar" aria-hidden="true">
                              <span style={{ width: `${Math.round(value * 100)}%` }} />
                            </span>
                            <span className="prob-value">{formatPercent(value)}</span>
                          </li>
                        );
                      })}
                    </ul>
                  </div>
                )}

                {result.coral_threshold_probabilities && (
                  <div className="probabilities">
                    <h4>Ordinal threshold probabilities</h4>
                    <ul>
                      {Object.entries(result.coral_threshold_probabilities).map(([key, value]) => (
                        <li key={key}>
                          <span className="prob-label">Grade above {key.replace("grade_above_", "")}</span>
                          <span className="prob-bar" aria-hidden="true">
                            <span style={{ width: `${Math.round(value * 100)}%` }} />
                          </span>
                          <span className="prob-value">{formatPercent(value)}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                {result.image_quality && (
                  <div className={`quality ${result.image_quality.acceptable ? "" : "has-issues"}`}>
                    <strong>Image quality</strong>
                    {result.image_quality.acceptable ? (
                      <span>No brightness or blur issue was detected.</span>
                    ) : (
                      <span>{result.image_quality.issues.join(" ")}</span>
                    )}
                  </div>
                )}

                {!result.gradcam_available && (
                  <p className="metric-note">The Grad-CAM explanation could not be generated for this image.</p>
                )}
              </div>
            )}

            <p className="disclaimer">
              RetinaGuard AI is a screening aid for research and demonstration. It is not a medical diagnosis.
              Results should be reviewed by a qualified eye-care professional.
            </p>
          </section>
        </div>
      </main>

      <div className="visually-hidden" aria-live="polite" aria-atomic="true">
        {announcement}
      </div>
    </div>
  );
}
