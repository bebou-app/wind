'use client';

import React, { useRef } from 'react';
import { windCompassCardinal } from '@/lib/helpers';
import type { UnitSystem } from '@/lib/types';

interface WindCompassProps {
  angle: number;
  speed: number;
  units?: UnitSystem;
  onChangeAngle: (angle: number) => void;
}

export function WindCompass({ angle, speed, units = 'metric', onChangeAngle }: WindCompassProps) {
  const svgRef = useRef<SVGSVGElement | null>(null);

  const updateFromPointer = (clientX: number, clientY: number) => {
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const cx = rect.left + rect.width * 0.5;
    const cy = rect.top + rect.height * 0.5;
    const nextAngle = Math.atan2(clientY - cy, clientX - cx);
    onChangeAngle(nextAngle);
  };

  const handlePointerDown = (e: React.PointerEvent<SVGSVGElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    updateFromPointer(e.clientX, e.clientY);
  };

  const handlePointerMove = (e: React.PointerEvent<SVGSVGElement>) => {
    if (e.buttons === 1) {
      updateFromPointer(e.clientX, e.clientY);
    }
  };

  const cx = 46;
  const cy = 46;
  const r = 34;
  const tipX = cx + Math.cos(angle) * (r - 5);
  const tipY = cy + Math.sin(angle) * (r - 5);
  const tailX = cx - Math.cos(angle) * (r - 12);
  const tailY = cy - Math.sin(angle) * (r - 12);
  const deg = Math.round((((angle * 180) / Math.PI) % 360 + 360) % 360);

  return (
    <div className="compass-wrap">
      <svg
        ref={svgRef}
        className="compass-svg"
        width="92"
        height="92"
        viewBox="0 0 92 92"
        role="slider"
        aria-label="Outdoor wind direction"
        aria-valuemin={0}
        aria-valuemax={360}
        aria-valuenow={deg}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
      >
        <circle cx={cx} cy={cy} r={r} className="compass-ring" />
        <circle cx={cx} cy={cy} r={r - 11} className="compass-inner" />
        {[0, 45, 90, 135, 180, 225, 270, 315].map((d) => {
          const rad = (d * Math.PI) / 180;
          const x1 = cx + Math.cos(rad) * (r - 3);
          const y1 = cy + Math.sin(rad) * (r - 3);
          const x2 = cx + Math.cos(rad) * (r + 1);
          const y2 = cy + Math.sin(rad) * (r + 1);
          return <line key={d} x1={x1} y1={y1} x2={x2} y2={y2} className="compass-tick" />;
        })}
        <text x={cx} y={9} textAnchor="middle" className="compass-lbl">
          N
        </text>
        <text x={cx} y={89} textAnchor="middle" className="compass-lbl">
          S
        </text>
        <text x={6} y={cy + 3} textAnchor="middle" className="compass-lbl">
          W
        </text>
        <text x={86} y={cy + 3} textAnchor="middle" className="compass-lbl">
          E
        </text>

        <line
          x1={tailX}
          y1={tailY}
          x2={tipX}
          y2={tipY}
          stroke="var(--accent)"
          strokeWidth="2.6"
          strokeLinecap="round"
        />
        <circle cx={tipX} cy={tipY} r="4.5" fill="var(--sun)" stroke="#18181B" strokeWidth="1.5" />
        <circle cx={cx} cy={cy} r="2.5" fill="var(--ink)" />
      </svg>

      <div className="compass-meta">
        <div className="compass-val">
          {units === 'imperial' ? (speed * 2.236936).toFixed(1) : speed.toFixed(1)}{' '}
          <small>{units === 'imperial' ? 'mph' : 'm/s'}</small>
        </div>
        <div className="compass-sub">
          To {windCompassCardinal(angle)} ({deg}°)
        </div>
        <div className="hint">Drag dial to aim wind</div>
      </div>
    </div>
  );
}
