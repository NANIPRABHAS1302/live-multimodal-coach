"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Camera,
  Eraser,
  Monitor,
  PenTool,
  Radio,
  Send,
  Square,
  Upload,
} from "lucide-react";

interface WhiteboardVisionPanelProps {
  connected: boolean;
  samplingIntervalMs: number;
  onSendFrame: (dataUrl: string) => void;
}

type VisionSource = "whiteboard" | "camera" | "screen";
type DrawTool = "pen" | "box";

const STROKE_COLORS = [
  { name: "Crimson", value: "#ef4444" },
  { name: "Chalk", value: "#f4f4f6" },
  { name: "Amber", value: "#f59e0b" },
  { name: "Emerald", value: "#10b981" },
];

export function WhiteboardVisionPanel({
  connected,
  samplingIntervalMs,
  onSendFrame,
}: WhiteboardVisionPanelProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const [source, setSource] = useState<VisionSource>("whiteboard");
  const [tool, setTool] = useState<DrawTool>("pen");
  const [strokeColor, setStrokeColor] = useState<string>("#ef4444");
  const [autoStream, setAutoStream] = useState<boolean>(false);
  const [cameraError, setCameraError] = useState<string | null>(null);

  const drawingRef = useRef(false);
  const startPtRef = useRef<{ x: number; y: number } | null>(null);
  const snapshotBeforeBoxRef = useRef<ImageData | null>(null);

  const initBoard = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.fillStyle = "#08080c";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // Subtle studio grid
    ctx.strokeStyle = "rgba(255, 255, 255, 0.04)";
    ctx.lineWidth = 1;
    for (let x = 0; x < canvas.width; x += 32) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, canvas.height);
      ctx.stroke();
    }
    for (let y = 0; y < canvas.height; y += 32) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(canvas.width, y);
      ctx.stroke();
    }
  }, []);

  useEffect(() => {
    initBoard();
  }, [initBoard]);

  const stopMediaStream = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  }, []);

  useEffect(() => {
    return () => {
      stopMediaStream();
    };
  }, [stopMediaStream]);

  const activateSource = async (next: VisionSource) => {
    setCameraError(null);
    stopMediaStream();
    setSource(next);

    if (next === "whiteboard") return;

    try {
      const media =
        next === "camera"
          ? await navigator.mediaDevices.getUserMedia({
              video: { width: 640, height: 360 },
              audio: false,
            })
          : await navigator.mediaDevices.getDisplayMedia({
              video: true,
              audio: false,
            });
      streamRef.current = media;
      if (videoRef.current) {
        videoRef.current.srcObject = media;
        await videoRef.current.play();
      }
    } catch (err) {
      setCameraError(
        err instanceof Error
          ? err.message
          : "Unable to access camera/screen stream."
      );
      setSource("whiteboard");
    }
  };

  const captureAndSend = useCallback(() => {
    if (!connected) return;
    if (source === "whiteboard") {
      const canvas = canvasRef.current;
      if (!canvas) return;
      onSendFrame(canvas.toDataURL("image/png"));
      return;
    }
    const video = videoRef.current;
    if (!video || video.videoWidth === 0) return;
    const offscreen = document.createElement("canvas");
    offscreen.width = Math.min(640, video.videoWidth);
    offscreen.height = Math.round(
      (offscreen.width / video.videoWidth) * video.videoHeight
    );
    const ctx = offscreen.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(video, 0, 0, offscreen.width, offscreen.height);
    onSendFrame(offscreen.toDataURL("image/jpeg", 0.78));
  }, [connected, onSendFrame, source]);

  useEffect(() => {
    if (!autoStream || !connected) return;
    const id = window.setInterval(captureAndSend, Math.max(800, samplingIntervalMs));
    return () => window.clearInterval(id);
  }, [autoStream, connected, samplingIntervalMs, captureAndSend]);

  const getPoint = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return { x: 0, y: 0 };
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * canvas.width,
      y: ((e.clientY - rect.top) / rect.height) * canvas.height,
    };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    drawingRef.current = true;
    startPtRef.current = getPoint(e);
    if (tool === "box") {
      snapshotBeforeBoxRef.current = ctx.getImageData(
        0,
        0,
        canvas.width,
        canvas.height
      );
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!drawingRef.current || !startPtRef.current) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const pt = getPoint(e);

    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = 3;
    ctx.lineCap = "round";

    if (tool === "pen") {
      ctx.beginPath();
      ctx.moveTo(startPtRef.current.x, startPtRef.current.y);
      ctx.lineTo(pt.x, pt.y);
      ctx.stroke();
      startPtRef.current = pt;
    } else if (tool === "box" && snapshotBeforeBoxRef.current) {
      ctx.putImageData(snapshotBeforeBoxRef.current, 0, 0);
      ctx.strokeRect(
        startPtRef.current.x,
        startPtRef.current.y,
        pt.x - startPtRef.current.x,
        pt.y - startPtRef.current.y
      );
    }
  };

  const handlePointerUp = () => {
    drawingRef.current = false;
    startPtRef.current = null;
    snapshotBeforeBoxRef.current = null;
  };

  const handleUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        onSendFrame(reader.result);
      }
    };
    reader.readAsDataURL(file);
    e.target.value = "";
  };

  return (
    <div className="rounded-xl border border-obsidian-700 bg-obsidian-850 p-4 flex flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="text-xs font-bold uppercase tracking-widest text-zinc-300">
            Whiteboard &amp; Vision Stream
          </span>
          <div className="flex items-center rounded-lg border border-obsidian-700 bg-obsidian-950 p-0.5 text-xs">
            <button
              type="button"
              onClick={() => activateSource("whiteboard")}
              className={`px-2.5 py-1 rounded-md flex items-center gap-1 transition ${
                source === "whiteboard"
                  ? "bg-crimson-600 text-white"
                  : "text-zinc-400 hover:text-white"
              }`}
            >
              <PenTool className="w-3.5 h-3.5" /> Board
            </button>
            <button
              type="button"
              onClick={() => activateSource("camera")}
              className={`px-2.5 py-1 rounded-md flex items-center gap-1 transition ${
                source === "camera"
                  ? "bg-crimson-600 text-white"
                  : "text-zinc-400 hover:text-white"
              }`}
            >
              <Camera className="w-3.5 h-3.5" /> Webcam
            </button>
            <button
              type="button"
              onClick={() => activateSource("screen")}
              className={`px-2.5 py-1 rounded-md flex items-center gap-1 transition ${
                source === "screen"
                  ? "bg-crimson-600 text-white"
                  : "text-zinc-400 hover:text-white"
              }`}
            >
              <Monitor className="w-3.5 h-3.5" /> Screen
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            className="hidden"
            onChange={handleUpload}
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="px-2.5 py-1.5 rounded-lg border border-obsidian-700 bg-obsidian-800 hover:border-zinc-500 text-xs font-medium flex items-center gap-1.5"
          >
            <Upload className="w-3.5 h-3.5" /> Upload
          </button>
          <button
            type="button"
            onClick={() => setAutoStream((prev) => !prev)}
            className={`px-2.5 py-1.5 rounded-lg border text-xs font-medium flex items-center gap-1.5 transition ${
              autoStream
                ? "border-crimson-500 bg-crimson-600/20 text-red-200"
                : "border-obsidian-700 bg-obsidian-800 text-zinc-300 hover:border-zinc-500"
            }`}
          >
            <Radio className="w-3.5 h-3.5" />
            {autoStream ? `Auto (${samplingIntervalMs}ms)` : "Auto-Sample"}
          </button>
          <button
            type="button"
            disabled={!connected}
            onClick={captureAndSend}
            className="px-3 py-1.5 rounded-lg bg-crimson-600 hover:bg-crimson-700 disabled:opacity-40 text-xs font-semibold text-white flex items-center gap-1.5 shadow-crimson"
          >
            <Send className="w-3.5 h-3.5" /> Send Frame
          </button>
        </div>
      </div>

      {cameraError && (
        <div className="text-xs text-red-300 bg-red-950/50 border border-red-900 rounded-lg px-3 py-2">
          {cameraError}
        </div>
      )}

      {source === "whiteboard" ? (
        <>
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => setTool("pen")}
                className={`px-2 py-1 rounded border flex items-center gap-1 ${
                  tool === "pen"
                    ? "border-crimson-500 bg-crimson-600/20 text-red-200"
                    : "border-obsidian-700 text-zinc-400"
                }`}
              >
                <PenTool className="w-3 h-3" /> Freehand
              </button>
              <button
                type="button"
                onClick={() => setTool("box")}
                className={`px-2 py-1 rounded border flex items-center gap-1 ${
                  tool === "box"
                    ? "border-crimson-500 bg-crimson-600/20 text-red-200"
                    : "border-obsidian-700 text-zinc-400"
                }`}
              >
                <Square className="w-3 h-3" /> Component Box
              </button>
              <div className="flex items-center gap-1.5 ml-2">
                {STROKE_COLORS.map((c) => (
                  <button
                    key={c.value}
                    type="button"
                    aria-label={c.name}
                    onClick={() => setStrokeColor(c.value)}
                    style={{ backgroundColor: c.value }}
                    className={`w-4 h-4 rounded-full border-2 transition ${
                      strokeColor === c.value
                        ? "border-white scale-110"
                        : "border-transparent opacity-70"
                    }`}
                  />
                ))}
              </div>
            </div>
            <button
              type="button"
              onClick={initBoard}
              className="px-2 py-1 rounded border border-obsidian-700 text-zinc-400 hover:text-white flex items-center gap-1"
            >
              <Eraser className="w-3 h-3" /> Clear Canvas
            </button>
          </div>
          <canvas
            ref={canvasRef}
            width={760}
            height={260}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerLeave={handlePointerUp}
            className="w-full h-[240px] rounded-lg border border-dashed border-obsidian-700 bg-obsidian-950 cursor-crosshair touch-none"
          />
        </>
      ) : (
        <div className="relative rounded-lg overflow-hidden border border-obsidian-700 bg-obsidian-950 h-[240px] flex items-center justify-center">
          <video
            ref={videoRef}
            muted
            playsInline
            className="w-full h-full object-contain"
          />
          <span className="absolute top-2 left-2 px-2 py-0.5 rounded bg-crimson-600/90 text-[10px] font-mono font-bold uppercase tracking-wider">
            LIVE {source.toUpperCase()} FEED
          </span>
        </div>
      )}
    </div>
  );
}
