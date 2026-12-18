'use client';

import React, { useRef } from 'react';
import type { FloorplanImportConfig } from '@/lib/types';

interface ImportPlanModalProps {
  open: boolean;
  hasImage: boolean;
  fileName: string;
  detectedThreshold: number;
  config: FloorplanImportConfig;
  onClose: () => void;
  onSelectFile: (file: File) => void;
  onLoadSampleBlueprint: () => void;
  onUpdateConfig: (next: FloorplanImportConfig) => void;
  onClearPlanImage: () => void;
}

export function ImportPlanModal({
  open,
  hasImage,
  fileName,
  detectedThreshold,
  config,
  onClose,
  onSelectFile,
  onLoadSampleBlueprint,
  onUpdateConfig,
  onClearPlanImage,
}: ImportPlanModalProps) {
  const fileRef = useRef<HTMLInputElement | null>(null);

  if (!open) return null;

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-label="Import floor plan">
      <div className="modal-card">
        <div className="modal-head">
          <div>
            <h2>Import house floor plan</h2>
            <p className="hint">
              Drop any PNG, JPG, WebP, or SVG plan. Walls are extracted in Rust/WASM with clutter cleanup.
            </p>
          </div>
          <button type="button" className="btn" onClick={onClose}>
            Done
          </button>
        </div>

        <div
          className="dropzone"
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            const f = e.dataTransfer.files?.[0];
            if (f) onSelectFile(f);
          }}
        >
          <input
            ref={fileRef}
            type="file"
            accept="image/png,image/jpeg,image/webp,image/svg+xml"
            hidden
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) onSelectFile(f);
              e.target.value = '';
            }}
          />
          <div className="dropzone-actions">
            <button
              type="button"
              className="btn primary"
              onClick={() => fileRef.current?.click()}
            >
              Choose floor plan image
            </button>
            <button type="button" className="btn" onClick={onLoadSampleBlueprint}>
              Try sample blueprint
            </button>
            {hasImage && (
              <button type="button" className="btn" onClick={onClearPlanImage}>
                Clear overlay
              </button>
            )}
          </div>
          <span className="hint">
            {hasImage ? `Loaded: ${fileName}` : 'Or drag & drop an image anywhere on the canvas'}
          </span>
        </div>

        {hasImage && (
          <div className="import-controls">
            <label className="ctrl-row">
              <span>
                Wall threshold{' '}
                <small className="hint">
                  ({config.threshold <= 0.01 ? `Auto ${Math.round(detectedThreshold * 100)}%` : `${Math.round(config.threshold * 100)}%`})
                </small>
              </span>
              <input
                type="range"
                min={0}
                max={0.9}
                step={0.02}
                value={config.threshold}
                onChange={(e) =>
                  onUpdateConfig({ ...config, threshold: parseFloat(e.target.value) })
                }
              />
            </label>

            <label className="ctrl-row">
              <span>Clean text & furniture ({Math.round(config.cleanLevel * 100)}%)</span>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={config.cleanLevel}
                onChange={(e) =>
                  onUpdateConfig({ ...config, cleanLevel: parseFloat(e.target.value) })
                }
              />
            </label>

            <label className="ctrl-row">
              <span>Wall thickness (+{config.thicken})</span>
              <input
                type="range"
                min={0}
                max={2}
                step={1}
                value={config.thicken}
                onChange={(e) =>
                  onUpdateConfig({ ...config, thicken: parseInt(e.target.value, 10) })
                }
              />
            </label>

            <label className="ctrl-row">
              <span>Blueprint trace overlay ({Math.round(config.overlayOpacity * 100)}%)</span>
              <input
                type="range"
                min={0}
                max={0.7}
                step={0.05}
                value={config.overlayOpacity}
                onChange={(e) =>
                  onUpdateConfig({ ...config, overlayOpacity: parseFloat(e.target.value) })
                }
              />
            </label>

            <label className="check-row">
              <input
                type="checkbox"
                checked={config.invert}
                onChange={(e) => onUpdateConfig({ ...config, invert: e.target.checked })}
              />
              <span>Invert dark-background blueprint (light walls on dark paper)</span>
            </label>

            <p className="hint">
              Tip: Place <b>Windows</b> and <b>Doors</b> directly on top of imported walls — they automatically carve clean openings.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
