/**
 * Built-in 60 fps broadcast video recorder: composites the live WebGPU fluid canvas
 * + architectural vector overlay + clean minimal legend strip into a crisp downloadable clip.
 */

export interface ActiveRecording {
  stop: () => Promise<Blob>;
  pushFrame: (
    gpuCanvas: HTMLCanvasElement,
    overlayCanvas: HTMLCanvasElement,
    caption?: string,
    backdropImg?: HTMLImageElement | null
  ) => void;
}

export function startCanvasRecording(width: number, height: number): ActiveRecording | null {
  if (typeof MediaRecorder === 'undefined') return null;

  const comp = document.createElement('canvas');
  comp.width = Math.max(640, Math.round(width / 2) * 2);
  comp.height = Math.max(360, Math.round(height / 2) * 2);
  const ctx = comp.getContext('2d');
  if (!ctx) return null;

  const stream = comp.captureStream(60);
  const candidates = [
    'video/mp4;codecs=avc1.42E01E',
    'video/webm;codecs=vp9',
    'video/webm;codecs=vp8',
    'video/webm',
  ];
  const mimeType = candidates.find((m) => MediaRecorder.isTypeSupported(m)) ?? '';

  const recorder = new MediaRecorder(stream, {
    ...(mimeType ? { mimeType } : {}),
    videoBitsPerSecond: 14_000_000,
  });

  const chunks: BlobPart[] = [];
  recorder.ondataavailable = (e) => {
    if (e.data && e.data.size > 0) chunks.push(e.data);
  };
  recorder.start(250);

  return {
    pushFrame(gpuCanvas, overlayCanvas, caption, backdropImg) {
      ctx.clearRect(0, 0, comp.width, comp.height);
      if (backdropImg && backdropImg.complete && backdropImg.naturalWidth > 0) {
        ctx.drawImage(backdropImg, 0, 0, comp.width, comp.height);
      }
      ctx.drawImage(gpuCanvas, 0, 0, comp.width, comp.height);
      ctx.drawImage(overlayCanvas, 0, 0, comp.width, comp.height);

      // Subtle clean watermark + caption pill for broadcast clips
      ctx.save();
      ctx.font = '600 13px ui-rounded, "SF Pro Rounded", system-ui, sans-serif';
      const tag = caption ? `wind.bebou.app  ·  ${caption}` : 'wind.bebou.app';
      const tw = ctx.measureText(tag).width + 24;
      const x = comp.width - tw - 16;
      const y = comp.height - 38;
      ctx.fillStyle = 'rgba(24, 24, 27, 0.82)';
      ctx.beginPath();
      ctx.roundRect(x, y, tw, 26, 13);
      ctx.fill();
      ctx.fillStyle = '#FFFFFF';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(tag, x + tw * 0.5, y + 13.5);
      ctx.restore();
    },
    stop() {
      return new Promise<Blob>((resolve) => {
        recorder.onstop = () => {
          stream.getTracks().forEach((t) => t.stop());
          resolve(new Blob(chunks, { type: mimeType || 'video/webm' }));
        };
        if (recorder.state !== 'inactive') {
          recorder.stop();
        } else {
          resolve(new Blob(chunks, { type: mimeType || 'video/webm' }));
        }
      });
    },
  };
}

/** Generates a clean sample architectural floorplan PNG data URL so users can test import in 1 click. */
export function generateSampleBlueprintDataUrl(): string {
  const w = 960;
  const h = 600;
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d');
  if (!ctx) return '';

  // White paper background
  ctx.fillStyle = '#FFFFFF';
  ctx.fillRect(0, 0, w, h);

  // Faint furniture/dimension clutter (to demonstrate WASM clutter cleanup!)
  ctx.fillStyle = '#999999';
  ctx.font = '14px sans-serif';
  ctx.fillText('LIVING 28 m²', 210, 220);
  ctx.fillText('BEDROOM 16 m²', 620, 210);
  ctx.fillText('KITCHEN 14 m²', 610, 440);

  // Thick structural walls (dark ink)
  ctx.strokeStyle = '#111111';
  ctx.lineWidth = 14;
  ctx.lineCap = 'square';
  ctx.strokeRect(90, 75, 780, 450);

  // Interior walls with clean architectural doorway openings into all 4 rooms
  ctx.lineWidth = 10;
  ctx.beginPath();
  // Main vertical divider with upper + lower hallway openings
  ctx.moveTo(470, 75);
  ctx.lineTo(470, 210);
  ctx.moveTo(470, 290);
  ctx.lineTo(470, 395);
  ctx.moveTo(470, 470);
  ctx.lineTo(470, 525);
  // Horizontal right divider with doorway between bedroom & kitchen
  ctx.moveTo(470, 310);
  ctx.lineTo(630, 310);
  ctx.moveTo(710, 310);
  ctx.lineTo(870, 310);
  // Left corner study alcove with wide archway
  ctx.moveTo(90, 360);
  ctx.lineTo(290, 360);
  ctx.stroke();

  return c.toDataURL('image/png');
}
