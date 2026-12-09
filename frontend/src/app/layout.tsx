import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Live Multimodal Coach v1.0 — Real-Time Technical Interview Studio",
  description:
    "Low-latency voice, whiteboard, webcam, and live code streaming assistant powered by FastAPI WebSockets and Next.js 15.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="antialiased selection:bg-red-600/40 selection:text-white">
        {children}
      </body>
    </html>
  );
}
