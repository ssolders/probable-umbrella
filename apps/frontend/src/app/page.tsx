"use client";

import { useCallback, useRef, useState } from "react";
import {
  analyzeBlueprint,
  Detection,
  DetectionResponse,
} from "@/lib/detection";

type AnalysisState =
  | { status: "idle" }
  | { status: "loading" }
  | { status: "success"; data: DetectionResponse; imageUrl: string }
  | { status: "error"; message: string };

export default function Home() {
  const [state, setState] = useState<AnalysisState>({ status: "idle" });
  const [isDragOver, setIsDragOver] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFile = useCallback(async (file: File) => {
    const isImage = file.type.startsWith("image/");
    const isPdf = file.type === "application/pdf";
    if (!isImage && !isPdf) {
      setState({ status: "error", message: "Please upload an image or PDF file" });
      return;
    }

    setState({ status: "loading" });

    const imageUrl = URL.createObjectURL(file);

    const result = await analyzeBlueprint(file);

    if (!result.success) {
      setState({
        status: "error",
        message: "error" in result ? result.error : "Analysis failed",
      });
      URL.revokeObjectURL(imageUrl);
      return;
    }

    setState({
      status: "success",
      data: result as DetectionResponse,
      imageUrl,
    });
  }, []);

  const handleDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setIsDragOver(false);

      const file = e.dataTransfer.files[0];
      if (file) handleFile(file);
    },
    [handleFile]
  );

  const handleDragOver = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(true);
  }, []);

  const handleDragLeave = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(false);
  }, []);

  const handleInputChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const file = e.target.files?.[0];
      if (file) handleFile(file);
    },
    [handleFile]
  );

  const handleReset = useCallback(() => {
    if (state.status === "success") {
      URL.revokeObjectURL(state.imageUrl);
    }
    setState({ status: "idle" });
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  }, [state]);

  return (
    <div className="flex min-h-screen items-center justify-center bg-zinc-50 font-sans dark:bg-black">
      <main className="flex min-h-screen w-full max-w-4xl flex-col items-center justify-center gap-8 py-16 px-8">
        <h1 className="text-3xl font-semibold tracking-tight text-black dark:text-zinc-50">
          Blueprint Component Detection
        </h1>
        <p className="text-zinc-600 dark:text-zinc-400 text-center max-w-md">
          Upload a blueprint image to detect electrical wiring components using
          AI-powered analysis.
        </p>

        {state.status === "idle" && (
          <div
            onDrop={handleDrop}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onClick={() => fileInputRef.current?.click()}
            className={`
              flex flex-col items-center justify-center w-full max-w-lg h-64
              border-2 border-dashed rounded-xl cursor-pointer
              transition-colors duration-200
              ${
                isDragOver
                  ? "border-blue-500 bg-blue-50 dark:bg-blue-950/20"
                  : "border-zinc-300 dark:border-zinc-700 hover:border-zinc-400 dark:hover:border-zinc-600"
              }
            `}
          >
            <svg
              className="w-12 h-12 mb-4 text-zinc-400"
              fill="none"
              stroke="currentColor"
              viewBox="0 0 24 24"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={1.5}
                d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z"
              />
            </svg>
            <p className="text-zinc-600 dark:text-zinc-400 mb-2">
              {isDragOver ? "Drop image here" : "Drag and drop a blueprint image"}
            </p>
            <p className="text-sm text-zinc-500 dark:text-zinc-500">
              or click to select a file
            </p>
            <p className="text-xs text-zinc-400 dark:text-zinc-600 mt-4">
              Supports PNG, JPG, TIFF, BMP, PDF
            </p>
            <input
              ref={fileInputRef}
              type="file"
              accept="image/png,image/jpeg,image/jpg,image/tiff,image/bmp,application/pdf"
              onChange={handleInputChange}
              className="hidden"
            />
          </div>
        )}

        {state.status === "loading" && (
          <div className="flex flex-col items-center gap-4">
            <div className="w-8 h-8 border-2 border-zinc-300 border-t-zinc-600 rounded-full animate-spin" />
            <p className="text-zinc-600 dark:text-zinc-400">
              Analyzing blueprint...
            </p>
          </div>
        )}

        {state.status === "error" && (
          <div className="flex flex-col items-center gap-4">
            <div className="p-4 bg-red-50 dark:bg-red-950/20 border border-red-200 dark:border-red-900 rounded-lg">
              <p className="text-red-600 dark:text-red-400">{state.message}</p>
            </div>
            <button
              onClick={handleReset}
              className="px-6 py-2 bg-zinc-900 dark:bg-white text-white dark:text-black rounded-full hover:bg-zinc-700 dark:hover:bg-zinc-200 transition-colors"
            >
              Try Again
            </button>
          </div>
        )}

        {state.status === "success" && (
          <div className="flex flex-col items-center gap-6 w-full">
            <div className="relative w-full max-w-2xl">
              <img
                src={state.imageUrl}
                alt="Uploaded blueprint"
                className="w-full rounded-lg shadow-lg"
              />
              <DetectionOverlay
                detections={state.data.detections}
                imageWidth={state.data.image_width}
                imageHeight={state.data.image_height}
              />
            </div>

            <div className="w-full max-w-2xl bg-white dark:bg-zinc-900 rounded-lg border border-zinc-200 dark:border-zinc-800 p-4">
              <h2 className="font-semibold text-lg mb-3 text-black dark:text-white">
                Detection Results
              </h2>
              <div className="grid grid-cols-2 gap-2 text-sm text-zinc-600 dark:text-zinc-400 mb-4">
                <p>
                  Image size: {state.data.image_width} x {state.data.image_height}
                </p>
                <p>Processing time: {state.data.processing_time_ms}ms</p>
                <p>Model: {state.data.model_version}</p>
                <p>Detections: {state.data.detections.length}</p>
              </div>

              {state.data.detections.length > 0 ? (
                <DetectionSummary detections={state.data.detections} />
              ) : (
                <p className="text-zinc-500 dark:text-zinc-500">
                  No components detected. Try uploading a clearer image or a
                  different blueprint.
                </p>
              )}
            </div>

            <button
              onClick={handleReset}
              className="px-6 py-2 bg-zinc-900 dark:bg-white text-white dark:text-black rounded-full hover:bg-zinc-700 dark:hover:bg-zinc-200 transition-colors"
            >
              Analyze Another Image
            </button>
          </div>
        )}
      </main>
    </div>
  );
}

function getLabelColor(label: string): string {
  let hash = 0;
  for (let i = 0; i < label.length; i++) {
    hash = label.charCodeAt(i) + ((hash << 5) - hash);
  }
  const hue = Math.abs(hash) % 360;
  return `hsl(${hue}, 70%, 50%)`;
}

function DetectionSummary({ detections }: { detections: Detection[] }) {
  const sorted = [...detections].sort((a, b) => b.confidence - a.confidence);

  console.log("Detections", detections);

  return (
    <div className="space-y-2 max-h-96 overflow-y-auto">
      {sorted.map((detection, index) => {
        const color = getLabelColor(detection.label);
        const { x, y, width, height } = detection.bounding_box;
        return (
          <div
            key={index}
            className="flex items-center gap-3 p-3 bg-zinc-50 dark:bg-zinc-800 rounded"
          >
            <div
              className="w-4 h-4 rounded flex-shrink-0"
              style={{ backgroundColor: color }}
            />
            <div className="flex-1 min-w-0">
              <div className="flex items-center justify-between">
                <span className="font-medium text-black dark:text-white">
                  {detection.label}
                </span>
                <span className="text-zinc-500 tabular-nums ml-2">
                  {(detection.confidence * 100).toFixed(1)}%
                </span>
              </div>
              <div className="text-xs text-zinc-500 dark:text-zinc-400 mt-1 font-mono">
                class_id: {detection.class_id} | pos: ({(x * 100).toFixed(1)}%, {(y * 100).toFixed(1)}%) | size: {(width * 100).toFixed(1)}% x {(height * 100).toFixed(1)}%
              </div>
            </div>
          </div>
        );
      })}
    </div>
  );
}

function DetectionOverlay({
  detections,
  imageWidth,
  imageHeight,
}: {
  detections: Detection[];
  imageWidth: number;
  imageHeight: number;
}) {
  if (detections.length === 0) return null;

  return (
    <svg
      className="absolute inset-0 w-full h-full pointer-events-none"
      viewBox={`0 0 ${imageWidth} ${imageHeight}`}
      preserveAspectRatio="none"
    >
      {detections.map((detection, index) => {
        const { x, y, width, height } = detection.bounding_box;
        const pixelX = x * imageWidth;
        const pixelY = y * imageHeight;
        const pixelWidth = width * imageWidth;
        const pixelHeight = height * imageHeight;

        const color = getLabelColor(detection.label);

        return (
          <g key={index}>
            <rect
              x={pixelX}
              y={pixelY}
              width={pixelWidth}
              height={pixelHeight}
              fill="none"
              stroke={color}
              strokeWidth={Math.max(2, imageWidth / 300)}
            />
            <rect
              x={pixelX}
              y={pixelY - imageHeight * 0.025}
              width={pixelWidth}
              height={imageHeight * 0.025}
              fill={color}
            />
            <text
              x={pixelX + 4}
              y={pixelY - imageHeight * 0.008}
              fill="white"
              fontSize={imageWidth * 0.015}
              fontWeight="bold"
            >
              {detection.label} ({(detection.confidence * 100).toFixed(0)}%)
            </text>
          </g>
        );
      })}
    </svg>
  );
}
