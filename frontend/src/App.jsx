import { useState, useEffect } from 'react';

const LINK_COLORS = [
  { bg: '#ffe082', border: '#f57f17' },
  { bg: '#80deea', border: '#00838f' },
  { bg: '#a5d6a7', border: '#2e7d32' },
  { bg: '#f48fb1', border: '#ad1457' },
  { bg: '#ce93d8', border: '#6a1b9a' },
  { bg: '#ffab91', border: '#d84315' },
  { bg: '#90caf9', border: '#1565c0' },
  { bg: '#e6ee9c', border: '#9e9d24' },
];

function App() {
  const [images, setImages] = useState([]);
  const [selectedImage, setSelectedImage] = useState('');
  const [useCached, setUseCached] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [results, setResults] = useState(null);
  const [hoveredLink, setHoveredLink] = useState(null);
  const [imageScale, setImageScale] = useState(1);

  useEffect(() => {
    fetchImages();
  }, []);

  const fetchImages = async () => {
    try {
      const response = await fetch('/api/images');
      const data = await response.json();
      setImages(data.images);
      if (data.images.length > 0 && !selectedImage) {
        setSelectedImage(data.images[0].id);
      }
    } catch (err) {
      console.error('Failed to fetch images:', err);
    }
  };

  const handleUpload = async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    const formData = new FormData();
    formData.append('file', file);

    try {
      setLoading(true);
      setError(null);
      const response = await fetch('/api/upload', {
        method: 'POST',
        body: formData,
      });
      const data = await response.json();
      await fetchImages();
      setSelectedImage(data.id);
    } catch (err) {
      setError(`Upload failed: ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  const runPipeline = async () => {
    if (!selectedImage) return;

    setLoading(true);
    setError(null);
    setResults(null);

    try {
      const response = await fetch('/api/run-pipeline', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          image_id: selectedImage,
          use_cached: useCached,
        }),
      });

      const data = await response.json();

      if (data.status === 'error') {
        setError(data.error);
      } else {
        setResults(data);
      }
    } catch (err) {
      setError(`Pipeline failed: ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  const getLinkColor = (linkId) => {
    return LINK_COLORS[linkId % LINK_COLORS.length];
  };

  const isTokenLinked = (regionType, boxId, tokenIndex) => {
    if (!results?.linked_data?.links) return null;
    
    for (const link of results.linked_data.links) {
      if (regionType === 'mula' && 
          link.target_mula_box_id === boxId && 
          link.mula_token_indices.includes(tokenIndex)) {
        return link;
      }
      if (regionType === 'tika' && 
          link.tika_box_id === boxId && 
          link.tika_token_indices.includes(tokenIndex)) {
        return link;
      }
    }
    return null;
  };

  const renderImageWithBoxes = () => {
    if (!results?.bridge_data) return null;

    const { image_size, all_detections } = results.bridge_data;
    const imgSrc = `/api/image/${selectedImage}`;

    return (
      <div className="card">
        <h2>📷 Layout Detection</h2>
        <div className="image-viewer">
          <div className="image-wrapper">
            <img 
              src={imgSrc} 
              alt="Page" 
              onLoad={(e) => {
                const scale = e.target.clientWidth / image_size.width;
                setImageScale(scale);
              }}
            />
            {all_detections.map((det, idx) => {
              const [x1, y1, x2, y2] = det.bbox_xyxy;
              const width = x2 - x1;
              const height = y2 - y1;
              
              return (
                <div
                  key={idx}
                  className={`bbox ${det.class}`}
                  style={{
                    left: `${x1 * imageScale}px`,
                    top: `${y1 * imageScale}px`,
                    width: `${width * imageScale}px`,
                    height: `${height * imageScale}px`,
                  }}
                >
                  <div className="bbox-label">{det.class}</div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    );
  };

  const renderToken = (token, regionType, boxId) => {
    const link = isTokenLinked(regionType, boxId, token.index);
    
    if (!link) {
      return (
        <span key={token.index} className="token">
          {token.lemma}
        </span>
      );
    }

    const colors = getLinkColor(link.link_id);
    const isHovered = hoveredLink === link.link_id;

    return (
      <span
        key={token.index}
        className={`token linked ${isHovered ? 'active' : ''}`}
        style={{
          '--link-bg': colors.bg,
          '--link-border': colors.border,
        }}
        onMouseEnter={() => setHoveredLink(link.link_id)}
        onMouseLeave={() => setHoveredLink(null)}
        title={`Link #${link.link_id} • conf: ${link.confidence.toFixed(3)}`}
      >
        {token.lemma}
        <span className="link-id">#{link.link_id}</span>
      </span>
    );
  };

  const renderRegion = (region, type) => {
    return (
      <div key={region.box_id} className={`region-block ${type}`}>
        <div className="region-header">
          <span className={`region-badge ${type}`}>
            {type.toUpperCase()} #{region.box_id}
          </span>
          <span className="region-meta">
            bbox: [{region.bbox_xyxy.join(', ')}]
          </span>
        </div>
        <div className="region-text devanagari">
          {region.devanagari || '(empty)'}
        </div>
        <div className="region-text iast">
          {region.iast || '(empty)'}
        </div>
        <div className="lemma-tokens">
          {region.tokens.map(token => renderToken(token, type, region.box_id))}
        </div>
      </div>
    );
  };

  const renderTextColumns = () => {
    if (!results?.linked_data) return null;

    const { mula_regions, tika_regions } = results.linked_data;

    return (
      <div className="card">
        <h2>📖 Extracted Text with Pratīka Links</h2>
        <div className="text-columns">
          <div className="text-column">
            <h3>Mūla (Root Verse)</h3>
            {mula_regions?.length > 0 ? (
              mula_regions.map(r => renderRegion(r, 'mula'))
            ) : (
              <p style={{ color: 'var(--muted)' }}>No mūla regions detected</p>
            )}
          </div>
          <div className="text-column">
            <h3>Ṭīkā (Commentary)</h3>
            {tika_regions?.length > 0 ? (
              tika_regions.map(r => renderRegion(r, 'tika'))
            ) : (
              <p style={{ color: 'var(--muted)' }}>No ṭīkā regions detected</p>
            )}
          </div>
        </div>
      </div>
    );
  };

  const renderLinksTable = () => {
    if (!results?.linked_data?.links?.length) return null;

    return (
      <div className="card">
        <h2>🔗 Pratīka Alignment Links</h2>
        <table className="links-table">
          <thead>
            <tr>
              <th>Link</th>
              <th>Regions</th>
              <th>Ṭīkā Catchword</th>
              <th>Mūla Target</th>
              <th>Confidence</th>
              <th>Similarity</th>
            </tr>
          </thead>
          <tbody>
            {results.linked_data.links.map(link => {
              const colors = getLinkColor(link.link_id);
              return (
                <tr 
                  key={link.link_id}
                  onMouseEnter={() => setHoveredLink(link.link_id)}
                  onMouseLeave={() => setHoveredLink(null)}
                  style={{ 
                    background: hoveredLink === link.link_id ? '#fafafa' : 'transparent' 
                  }}
                >
                  <td>
                    <span 
                      className="link-pill"
                      style={{
                        background: colors.bg,
                        borderColor: colors.border,
                      }}
                    >
                      #{link.link_id}
                    </span>
                  </td>
                  <td>
                    ṭīkā[{link.tika_box_id}] → mūla[{link.target_mula_box_id}]
                  </td>
                  <td><code>{link.tika_catchword_span}</code></td>
                  <td><code>{link.mula_target_span}</code></td>
                  <td><strong>{link.confidence.toFixed(3)}</strong></td>
                  <td>{link.avg_token_similarity.toFixed(3)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    );
  };

  const renderMetrics = () => {
    if (!results?.report) return null;

    const { phases, timings_sec } = results.report;
    const { ocr, alignment_stats } = phases;

    return (
      <div className="metrics-bar">
        <div className="metric">
          <span className="metric-label">OCR Regions</span>
          <span className="metric-value">
            {ocr.regions_non_empty}/{ocr.regions_ocr_attempted}
          </span>
        </div>
        <div className="metric">
          <span className="metric-label">Mūla Regions</span>
          <span className="metric-value">{alignment_stats.mula_regions}</span>
        </div>
        <div className="metric">
          <span className="metric-label">Ṭīkā Regions</span>
          <span className="metric-value">{alignment_stats.tika_regions}</span>
        </div>
        <div className="metric">
          <span className="metric-label">Pratīka Links</span>
          <span className="metric-value">{alignment_stats.total_links}</span>
        </div>
        <div className="metric">
          <span className="metric-label">Avg Confidence</span>
          <span className="metric-value">
            {alignment_stats.mean_confidence.toFixed(3)}
          </span>
        </div>
        <div className="metric">
          <span className="metric-label">Total Time</span>
          <span className="metric-value">{timings_sec.total.toFixed(1)}s</span>
        </div>
      </div>
    );
  };

  return (
    <div className="app">
      <header>
        <h1>MulaParse</h1>
        <p className="subtitle">
          Sanskrit Commentary Parser — Layout Detection • OCR • ByT5 Lemmatization • Pratīka Linking
        </p>
      </header>

      <div className="card">
        <h2>⚙️ Pipeline Configuration</h2>
        
        <div className="form-row">
          <div className="form-group">
            <label htmlFor="image-select">Select Page Image</label>
            <select
              id="image-select"
              value={selectedImage}
              onChange={(e) => setSelectedImage(e.target.value)}
              disabled={loading}
            >
              <option value="">-- Select an image --</option>
              {images.map(img => (
                <option key={img.id} value={img.id}>
                  {img.filename}
                </option>
              ))}
            </select>
          </div>

          <div className="form-group">
            <label htmlFor="file-upload">Or Upload New Image</label>
            <input
              id="file-upload"
              type="file"
              accept=".jpg,.jpeg"
              onChange={handleUpload}
              disabled={loading}
            />
          </div>
        </div>

        <div className="checkbox-wrapper">
          <input
            type="checkbox"
            id="use-cached"
            checked={useCached}
            onChange={(e) => setUseCached(e.target.checked)}
            disabled={loading}
          />
          <label htmlFor="use-cached">
            Use cached bridge output (skip OCR/ByT5 for faster results)
          </label>
        </div>

        <button
          className="btn btn-primary"
          onClick={runPipeline}
          disabled={!selectedImage || loading}
        >
          {loading ? (
            <>
              <span className="spinner" />
              Processing...
            </>
          ) : (
            <>
              ▶️ Run Pipeline
            </>
          )}
        </button>

        {error && (
          <div className="alert alert-error">
            <strong>Error:</strong> {error}
          </div>
        )}

        {useCached && (
          <div className="alert alert-info" style={{ marginTop: '12px' }}>
            💡 <strong>Cached mode:</strong> Will reuse existing bridge output if available.
            Uncheck to run full OCR + ByT5 (requires SARVAM_API_KEY).
          </div>
        )}
      </div>

      {results && (
        <>
          {renderMetrics()}
          <div className="results-grid">
            {renderImageWithBoxes()}
            <div>
              {renderLinksTable()}
            </div>
          </div>
          {renderTextColumns()}
        </>
      )}

      {!results && !loading && (
        <div className="empty-state">
          <svg fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} 
                  d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
          </svg>
          <p>Select a page image and run the pipeline to see results</p>
        </div>
      )}
    </div>
  );
}

export default App;
