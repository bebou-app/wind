'use client';

import React from 'react';
import { formatSpeed, formatTemp } from '@/lib/helpers';
import type { PointSample, SensorProbe, UnitSystem } from '@/lib/types';

interface ProbeSparklinesProps {
  probes: SensorProbe[];
  samples: Map<number, PointSample>;
  units?: UnitSystem;
  windTunnel?: boolean;
  maxSpeedRef?: number;
  onRemove: (id: number) => void;
}

function buildPath(values: number[], width: number, height: number, minVal: number, maxVal: number): string {
  if (values.length < 2) return '';
  const span = Math.max(maxVal - minVal, 0.5);
  return values
    .map((v, i) => {
      const x = (i / (values.length - 1)) * width;
      const norm = Math.max(0, Math.min(1, (v - minVal) / span));
      const y = height - norm * (height - 4) - 2;
      return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');
}

export function ProbeSparklines({
  probes,
  samples,
  units = 'metric',
  windTunnel = false,
  maxSpeedRef = 18,
  onRemove,
}: ProbeSparklinesProps) {
  if (probes.length === 0) {
    return (
      <p className="hint">
        {windTunnel
          ? 'Select the Probe tool and click anywhere in the tunnel to track live airspeed curves.'
          : 'Select the Probe tool and click any room to track live temperature, humidity, and airflow curves.'}
      </p>
    );
  }

  return (
    <div className="probe-list">
      {probes.map((p) => {
        const s = samples.get(p.id);
        const tempPath = buildPath(p.historyTemp, 118, 28, 10, 36);
        const rhPath = buildPath(p.historyRh, 118, 28, 15, 95);
        const speedPath = buildPath(p.historySpeed, 118, 28, 0, Math.max(4, maxSpeedRef));
        return (
          <div key={p.id} className="probe-card">
            <div className="probe-head">
              <span className="probe-name">
                <i className="probe-dot" />
                {p.label}
              </span>
              <button
                type="button"
                className="icon-x"
                title="Remove probe"
                aria-label={`Remove ${p.label} probe`}
                onClick={() => onRemove(p.id)}
              >
                ×
              </button>
            </div>
            {windTunnel ? (
              <>
                <div className="probe-metrics">
                  <span className="m-temp">{s ? formatSpeed(s.speed, units, 1) : '—'}</span>
                  <span className="m-spd">
                    {s ? `Vx ${formatSpeed(s.u, units, 1)}` : '—'}
                  </span>
                </div>
                <svg className="spark-svg" width="118" height="28" viewBox="0 0 118 28" aria-hidden="true">
                  {speedPath && (
                    <path d={speedPath} fill="none" stroke="#C42C61" strokeWidth="1.8" />
                  )}
                </svg>
              </>
            ) : (
              <>
                <div className="probe-metrics">
                  <span className="m-temp">{s ? formatTemp(s.temp, units, 1) : '—'}</span>
                  <span className="m-rh">{s ? `${Math.round(s.rh)}%` : '—'}</span>
                  <span className="m-spd">{s ? formatSpeed(s.speed, units, 2) : '—'}</span>
                </div>
                <svg className="spark-svg" width="118" height="28" viewBox="0 0 118 28" aria-hidden="true">
                  {rhPath && (
                    <path d={rhPath} fill="none" stroke="#38BDF8" strokeWidth="1.4" opacity="0.7" />
                  )}
                  {tempPath && (
                    <path d={tempPath} fill="none" stroke="#EA580C" strokeWidth="1.7" />
                  )}
                </svg>
              </>
            )}
          </div>
        );
      })}
    </div>
  );
}
