import type { Metadata, Viewport } from 'next';
import './globals.css';

export const metadata: Metadata = {
  title: 'Wind — Real-time 2D indoor airflow, temperature & humidity simulator',
  description:
    'Import any house floor plan, place windows, doors, AC, heaters, or radiant floor heating, and simulate live airflow, temperature, and humidity with Rust/WASM and WebGPU.',
  icons: { icon: '/favicon.svg' },
};

export const viewport: Viewport = {
  width: 'device-width',
  initialScale: 1,
  themeColor: [
    { media: '(prefers-color-scheme: light)', color: '#FBF8FC' },
    { media: '(prefers-color-scheme: dark)', color: '#161117' },
  ],
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
