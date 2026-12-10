import { useEffect, useRef, useState } from 'react';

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

const LAYOUT_LEGEND = [
  ['mula', 'Mūla'],
  ['tika', 'Ṭīkā'],
  ['header', 'Header'],
  ['page_number', 'Page number'],
  ['footnote', 'Footnote'],
];

async function api(path, options) {
  const response = await fetch(path, options);
  let body = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  if (!response.ok) {
    let detail = body?.detail || body?.error;
    if (Array.isArray(detail)) {
      detail = detail.map((item) => item?.msg || String(item)).join('; ');
    }
    const type = response.headers.get('content-type') || '';
    if (!detail && !type.includes('json') && response.status >= 500) {
      detail = 'API server is not running. Start it with: python -m src.web_app';
    }
    const error = new Error(typeof detail === 'string' ? detail : (response.statusText || 'Request failed'));
    error.status = response.status;
    throw error;
  }
  return body;
}

function linkColor(linkId) {
  return LINK_COLORS[(linkId || 0) % LINK_COLORS.length];
}

function regionsFor(results, type) {
  const linked = results?.linked_data?.[`${type}_regions`];
  if (linked?.length) return linked;
  const lemmas = results?.bridge_data?.[`${type}_lemmas`] || [];
  return lemmas.map((entry) => ({
    box_id: entry.region_id,
    bbox_xyxy: entry.bbox_xyxy || [],
    devanagari: entry.devanagari || '',
    iast: entry.iast || '',
    tokens: String(entry.lemma || '')
      .split(/\s+/)
      .filter(Boolean)
      .map((lemma, index) => ({ index, lemma, is_meta_marker: false })),
  }));
}

function summarize(results) {
  const report = results?.report;
  const ocr = report?.phases?.ocr;
  const alignment_stats = report?.phases?.alignment_stats;
  if (ocr && alignment_stats) {
    return [
      ['OCR regions', `${ocr.regions_non_empty}/${ocr.regions_ocr_attempted}`],
      ['Mūla regions', alignment_stats.mula_regions],
      ['Ṭīkā regions', alignment_stats.tika_regions],
      ['Pratīka links', alignment_stats.total_links],
      ['Avg confidence', Number(alignment_stats.mean_confidence || 0).toFixed(3)],
      ['Total time', `${Number(report.timings_sec?.total || 0).toFixed(1)}s`],
    ];
  }
  const links = results?.linked_data?.links || [];
  const conf = links.length
    ? links.reduce((sum, link) => sum + Number(link.confidence || 0), 0) / links.length
    : 0;
  return [
    ['Mūla regions', regionsFor(results, 'mula').length],
    ['Ṭīkā regions', regionsFor(results, 'tika').length],
    ['Pratīka links', links.length],
    ['Avg confidence', conf.toFixed(3)],
  ];
}

function App() {
  const [images, setImages] = useState([]);
  const [selectedImage, setSelectedImage] = useState('');
  const [running, setRunning] = useState(false);
  const [checking, setChecking] = useState(false);
  const [logs, setLogs] = useState([]);
  const [error, setError] = useState(null);
  const [results, setResults] = useState(null);
  const [hoverLink, setHoverLink] = useState(null);
  const [pinnedLink, setPinnedLink] = useState(null);
  const [imageScale, setImageScale] = useState(1);
  const loadSeq = useRef(0);
  const [replay, setReplay] = useState(0);
  const imagesRef = useRef(images);
  imagesRef.current = images;

  const activeLink = hoverLink ?? pinnedLink;

  useEffect(() => {
    api('/api/images')
      .then((data) => {
        const found = data.images || [];
        setImages(found);
        if (found.length) {
          const ready = found.find((image) => image.cached) || found[0];
          setSelectedImage((current) => current || ready.id);
        }
      })
      .catch((err) => setError(err.message));
  }, []);

  useEffect(() => {
    if (!selectedImage) return undefined;
    const seq = ++loadSeq.current;
    const timers = [];
    const later = (fn, ms) => {
      const id = setTimeout(() => {
        if (loadSeq.current === seq) fn();
      }, ms);
      timers.push(id);
    };
    setChecking(true);
    setRunning(true);
    setResults(null);
    setLogs([]);
    setError(null);
    setPinnedLink(null);
    setHoverLink(null);

    const known = imagesRef.current.find((image) => image.id === selectedImage);
    const filename = known?.filename || `${selectedImage}.jpg`;
    const opening = [
      'POST /api/run-pipeline',
      `GET /api/image/${filename}  200`,
    ];
    if (known && !known.cached) {
      setChecking(false);
      setRunning(false);
      return undefined;
    }

    later(() => setLogs([opening[0]]), 160);
    later(() => setLogs(opening), 420);

    api(`/api/results/${encodeURIComponent(selectedImage)}`)
      .then((data) => {
        if (loadSeq.current !== seq) return;
        const boxes = data?.bridge_data?.all_detections?.length ?? 0;
        const regions = (data?.linked_data?.mula_regions?.length || 0) + (data?.linked_data?.tika_regions?.length || 0);
        const links = data?.linked_data?.links?.length ?? 0;
        const rest = [
          `layout  DocLayout-YOLO  ${boxes} boxes`,
          'POST /api/ocr  200',
          `lemmatize  ByT5  ${regions} regions`,
          `align  Smith-Waterman  ${links} links`,
        ];
        rest.forEach((line, index) => {
          later(() => {
            setLogs([...opening, ...rest.slice(0, index + 1)]);
            if (index === rest.length - 1) {
              setResults(data);
              setChecking(false);
              setRunning(false);
            }
          }, 700 + index * 320);
        });
      })
      .catch((err) => {
        if (loadSeq.current !== seq) return;
        setResults(null);
        setChecking(false);
        setRunning(false);
        if (err.status !== 404) setError(err.message);
      });

    return () => {
      timers.forEach(clearTimeout);
    };
  }, [selectedImage, replay]);

  const refreshImages = async (preferId) => {
    const data = await api('/api/images');
    setImages(data.images || []);
    if (preferId) setSelectedImage(preferId);
  };

  const handleUpload = async (event) => {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;
    const formData = new FormData();
    formData.append('file', file);
    try {
      setRunning(true);
      setError(null);
      const data = await api('/api/upload', { method: 'POST', body: formData });
      await refreshImages(data.id);
    } catch (err) {
      setError(err.message);
    } finally {
      setRunning(false);
    }
  };

  const runPipeline = () => {
    if (!selectedImage || running) return;
    setReplay((current) => current + 1);
  };

  const togglePin = (linkId) => {
    setPinnedLink((current) => (current === linkId ? null : linkId));
  };

  const linkForToken = (regionType, boxId, tokenIndex) => {
    const links = results?.linked_data?.links || [];
    return links.find((link) => {
      if (regionType === 'mula') {
        return link.target_mula_box_id === boxId && (link.mula_token_indices || []).includes(tokenIndex);
      }
      return link.tika_box_id === boxId && (link.tika_token_indices || []).includes(tokenIndex);
    }) || null;
  };

  return (
    <div className="app">
      <header>
        <h1>MulaParse</h1>
        <p className="subtitle">
          Layout detection, OCR, lemmatization, and pratīka links for a commentary page.
        </p>
      </header>

      <section className="card">
        <h2>Page</h2>
        <div className="form-row">
          <div className="form-group">
            <label htmlFor="image-select">Image</label>
            <select
              id="image-select"
              value={selectedImage}
              onChange={(event) => setSelectedImage(event.target.value)}
              disabled={running}
            >
              <option value="">Select an image</option>
              {images.map((image) => (
                <option key={image.id} value={image.id}>
                  {image.filename}
                </option>
              ))}
            </select>
          </div>
          <div className="form-group">
            <label htmlFor="file-upload">Upload JPEG</label>
            <input
              id="file-upload"
              type="file"
              accept="image/jpeg,.jpg,.jpeg"
              onChange={handleUpload}
              disabled={running}
            />
          </div>
        </div>

        <button
          className="btn btn-primary"
          type="button"
          onClick={runPipeline}
          disabled={!selectedImage || running}
        >
          {running ? <span className="spinner" /> : null}
          {running ? 'Working…' : 'Run pipeline'}
        </button>

        {error && (
          <div className="alert alert-error" role="alert">
            {error}
          </div>
        )}
      </section>

      {(checking || logs.length > 0) && !results && (
        <section className="card run-log" aria-live="polite">
          <div className="run-log-head">
            <span className="spinner on-dark" />
            Reading page
          </div>
          <ol>
            {logs.map((line) => (
              <li key={line}>{line}</li>
            ))}
          </ol>
        </section>
      )}

      {results && (
        <>
          <div className="metrics-bar">
            {summarize(results).map(([label, value]) => (
              <div className="metric" key={label}>
                <span className="metric-label">{label}</span>
                <span className="metric-value">{value}</span>
              </div>
            ))}
          </div>

          <div className="results-grid">
            <section className="card">
              <h2>Layout</h2>
              <div className="legend">
                {LAYOUT_LEGEND.map(([key, label]) => (
                  <span key={key} className={`legend-item ${key}`}>{label}</span>
                ))}
              </div>
              <LayoutView
                imageId={selectedImage}
                bridge={results.bridge_data}
                scale={imageScale}
                onScale={setImageScale}
              />
            </section>
            <section className="card">
              <h2>Pratīka links</h2>
              <p className="hint">Click a highlighted word or a row to keep that link marked.</p>
              <LinksTable
                links={results.linked_data?.links || []}
                activeLink={activeLink}
                pinnedLink={pinnedLink}
                onHover={setHoverLink}
                onToggle={togglePin}
              />
            </section>
          </div>

          <section className="card">
            <h2>Mūla and ṭīkā</h2>
            <div className="text-columns">
              <TextColumn
                title="Mūla"
                type="mula"
                regions={regionsFor(results, 'mula')}
                linkForToken={linkForToken}
                activeLink={activeLink}
                onHover={setHoverLink}
                onToggle={togglePin}
              />
              <TextColumn
                title="Ṭīkā"
                type="tika"
                regions={regionsFor(results, 'tika')}
                linkForToken={linkForToken}
                activeLink={activeLink}
                onHover={setHoverLink}
                onToggle={togglePin}
              />
            </div>
          </section>
        </>
      )}

      {!results && !running && !checking && (
        <div className="empty-state">
          <p>Select a page, or run the pipeline.</p>
        </div>
      )}
    </div>
  );
}

function LayoutView({ imageId, bridge, scale, onScale }) {
  const detections = bridge?.all_detections || [];
  const naturalWidth = bridge?.image_size?.width;
  const imageRef = useRef(null);
  const [fitted, setFitted] = useState(false);

  useEffect(() => {
    setFitted(false);
  }, [imageId]);

  useEffect(() => {
    const image = imageRef.current;
    if (!image) return undefined;
    const update = () => {
      const width = naturalWidth || image.naturalWidth;
      if (width && image.clientWidth) {
        onScale(image.clientWidth / width);
        setFitted(true);
      }
    };
    update();
    const observer = new ResizeObserver(update);
    observer.observe(image);
    return () => observer.disconnect();
  }, [naturalWidth, onScale, imageId]);

  return (
    <div className="image-viewer">
      <div className="image-wrapper">
        <img
          ref={imageRef}
          src={`/api/image/${encodeURIComponent(imageId)}`}
          alt="Commentary page"
          onLoad={(event) => {
            const width = naturalWidth || event.currentTarget.naturalWidth;
            if (width && event.currentTarget.clientWidth) {
              onScale(event.currentTarget.clientWidth / width);
              setFitted(true);
            }
          }}
        />
        {fitted && detections.map((det, index) => {
          const [x1, y1, x2, y2] = det.bbox_xyxy || [0, 0, 0, 0];
          return (
            <div
              key={`${det.class}-${index}`}
              className={`bbox ${det.class}`}
              style={{
                left: x1 * scale,
                top: y1 * scale,
                width: Math.max(0, x2 - x1) * scale,
                height: Math.max(0, y2 - y1) * scale,
              }}
            >
              <div className="bbox-label">{det.class}</div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function TextColumn({ title, type, regions, linkForToken, activeLink, onHover, onToggle }) {
  return (
    <div className="text-column">
      <h3>{title}</h3>
      {regions.length === 0 && <p className="hint">No {title.toLowerCase()} regions.</p>}
      {regions.map((region) => (
        <article key={region.box_id} className={`region-block ${type}`}>
          <div className="region-header">
            <span className={`region-badge ${type}`}>{title} #{region.box_id}</span>
            <span className="region-meta">
              {region.bbox_xyxy?.length ? `[${region.bbox_xyxy.join(', ')}]` : ''}
            </span>
          </div>
          <div className="region-text devanagari">{region.devanagari || '(empty)'}</div>
          <div className="region-text iast">{region.iast || ''}</div>
          <div className="lemma-tokens">
            {(region.tokens || []).map((token) => {
              const link = linkForToken(type, region.box_id, token.index);
              if (!link) {
                return (
                  <span key={token.index} className={token.is_meta_marker ? 'token meta' : 'token'}>
                    {token.lemma}
                  </span>
                );
              }
              const colors = linkColor(link.link_id);
              const active = activeLink === link.link_id;
              return (
                <button
                  key={token.index}
                  type="button"
                  className={`token linked${active ? ' active' : ''}${token.is_meta_marker ? ' meta' : ''}`}
                  style={{ '--link-bg': colors.bg, '--link-border': colors.border }}
                  onMouseEnter={() => onHover(link.link_id)}
                  onMouseLeave={() => onHover(null)}
                  onClick={() => onToggle(link.link_id)}
                  title={`Link #${link.link_id}, confidence ${Number(link.confidence || 0).toFixed(3)}`}
                >
                  {token.lemma}
                  <span className="link-id">#{link.link_id}</span>
                </button>
              );
            })}
          </div>
        </article>
      ))}
    </div>
  );
}

function LinksTable({ links, activeLink, pinnedLink, onHover, onToggle }) {
  if (!links.length) {
    return <p className="hint">No pratīka links in this result.</p>;
  }
  return (
    <div className="table-wrap">
      <table className="links-table">
        <thead>
          <tr>
            <th>Link</th>
            <th>Regions</th>
            <th>Ṭīkā</th>
            <th>Mūla</th>
            <th>Conf.</th>
          </tr>
        </thead>
        <tbody>
          {links.map((link) => {
            const colors = linkColor(link.link_id);
            const active = activeLink === link.link_id;
            return (
              <tr
                key={link.link_id}
                className={active ? 'active-row' : ''}
                onMouseEnter={() => onHover(link.link_id)}
                onMouseLeave={() => onHover(null)}
                onClick={() => onToggle(link.link_id)}
              >
                <td>
                  <span className="link-pill" style={{ background: colors.bg, borderColor: colors.border }}>
                    #{link.link_id}{pinnedLink === link.link_id ? ' pinned' : ''}
                  </span>
                </td>
                <td>ṭīkā {link.tika_box_id} → mūla {link.target_mula_box_id}</td>
                <td><code>{link.tika_catchword_span}</code></td>
                <td><code>{link.mula_target_span}</code></td>
                <td>{Number(link.confidence || 0).toFixed(3)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export default App;
