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
  const [classifyAttributes, setClassifyAttributes] = useState(true);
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

    const result = await analyzeBlueprint(file, { classifyAttributes });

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
  }, [classifyAttributes]);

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
      <main className="flex min-h-screen w-full max-w-7xl flex-col items-center justify-center gap-8 py-16 px-8">
        <h1 className="text-3xl font-semibold tracking-tight text-black dark:text-zinc-50">
          Blueprint Component Detection
        </h1>
        <p className="text-zinc-600 dark:text-zinc-400 text-center max-w-md">
          Upload a blueprint image to detect electrical wiring components using
          AI-powered analysis.
        </p>

        {state.status === "idle" && (
          <>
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

            <label
              className="flex items-center gap-3 text-sm text-zinc-600 dark:text-zinc-400 cursor-pointer"
              onClick={(e) => e.stopPropagation()}
            >
              <input
                type="checkbox"
                checked={classifyAttributes}
                onChange={(e) => setClassifyAttributes(e.target.checked)}
                className="w-4 h-4 rounded border-zinc-300 dark:border-zinc-600"
              />
              <span>Extract text attributes (OCR)</span>
            </label>
          </>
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
          <SuccessView
            data={state.data}
            imageUrl={state.imageUrl}
            onReset={handleReset}
          />
        )}
      </main>
    </div>
  );
}

function SuccessView({
  data,
  imageUrl,
  onReset,
}: {
  data: DetectionResponse;
  imageUrl: string;
  onReset: () => void;
}) {
  const [hoveredIndex, setHoveredIndex] = useState<number | null>(null);

  return (
    <div className="flex flex-col gap-4 w-full max-w-6xl">
      <div className="flex gap-4">
        {/* Image on the left */}
        <div className="relative flex-1 min-w-0">
          <img
            src={imageUrl}
            alt="Uploaded blueprint"
            className="w-full rounded-lg shadow-lg"
          />
          <DetectionOverlay
            detections={data.detections}
            imageWidth={data.image_width}
            imageHeight={data.image_height}
            hoveredIndex={hoveredIndex}
          />
        </div>

        {/* Detection list on the right */}
        <div className="w-80 flex-shrink-0 bg-white dark:bg-zinc-900 rounded-lg border border-zinc-200 dark:border-zinc-800 p-4 max-h-[80vh] overflow-y-auto">
          <div className="flex items-center justify-between mb-3">
            <h2 className="font-semibold text-lg text-black dark:text-white">
              Detections
            </h2>
            <span className="text-sm text-zinc-500">{data.detections.length} found</span>
          </div>

          {data.detections.length > 0 ? (
            <DetectionList
              detections={data.detections}
              hoveredIndex={hoveredIndex}
              onHover={setHoveredIndex}
            />
          ) : (
            <p className="text-zinc-500 dark:text-zinc-500 text-sm">
              No components detected.
            </p>
          )}
        </div>
      </div>

      {/* Stats and reset button */}
      <div className="flex items-center justify-between bg-white dark:bg-zinc-900 rounded-lg border border-zinc-200 dark:border-zinc-800 p-4">
        <div className="flex gap-6 text-sm text-zinc-600 dark:text-zinc-400">
          <span>Image: {data.image_width} x {data.image_height}</span>
          <span>Time: {data.processing_time_ms}ms</span>
          <span>Model: {data.model_version}</span>
        </div>
        <button
          onClick={onReset}
          className="px-4 py-1.5 bg-zinc-900 dark:bg-white text-white dark:text-black text-sm rounded-full hover:bg-zinc-700 dark:hover:bg-zinc-200 transition-colors"
        >
          Analyze Another
        </button>
      </div>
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

function formatAttributeValue(value: string): string {
  if (value === "unknown") return "";
  // Clean up the value for display
  return value
    .replace(/_/g, " ")
    .replace(/\s+\w+$/, "") // Remove Swedish suffix like "infällt", "jordat"
    .trim();
}

function DetectionList({
  detections,
  hoveredIndex,
  onHover,
}: {
  detections: Detection[];
  hoveredIndex: number | null;
  onHover: (index: number | null) => void;
}) {
  const [expandedIndex, setExpandedIndex] = useState<number | null>(null);

  // Create sorted array with original indices
  const sortedWithIndices = detections
    .map((detection, originalIndex) => ({ detection, originalIndex }))
    .sort((a, b) => b.detection.confidence - a.detection.confidence);

  return (
    <div className="space-y-1">
      {sortedWithIndices.map(({ detection, originalIndex }) => {
        const color = getLabelColor(detection.label);
        const attrs = detection.attributes;
        const isHovered = hoveredIndex === originalIndex;
        const isExpanded = expandedIndex === originalIndex;

        // Build header: "label - raw_code" or just "label"
        const rawCode = attrs?.raw_code;
        const headerText = rawCode
          ? `${detection.label} - ${rawCode}`
          : detection.label;

        return (
          <div
            key={originalIndex}
            className="rounded overflow-hidden"
            onMouseEnter={() => onHover(originalIndex)}
            onMouseLeave={() => onHover(null)}
          >
            {/* Header - always visible */}
            <button
              onClick={() => setExpandedIndex(isExpanded ? null : originalIndex)}
              className={`w-full flex items-center gap-2 px-3 py-2 text-left transition-colors ${
                isHovered
                  ? "bg-zinc-200 dark:bg-zinc-700"
                  : "bg-zinc-50 dark:bg-zinc-800 hover:bg-zinc-100 dark:hover:bg-zinc-750"
              }`}
            >
              <div
                className="w-3 h-3 rounded flex-shrink-0"
                style={{ backgroundColor: color }}
              />
              <span className="flex-1 text-sm font-medium text-black dark:text-white truncate">
                {headerText}
              </span>
              <span className="text-xs text-zinc-500 tabular-nums">
                {(detection.confidence * 100).toFixed(0)}%
              </span>
              <svg
                className={`w-4 h-4 text-zinc-400 transition-transform ${
                  isExpanded ? "rotate-180" : ""
                }`}
                fill="none"
                stroke="currentColor"
                viewBox="0 0 24 24"
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth={2}
                  d="M19 9l-7 7-7-7"
                />
              </svg>
            </button>

            {/* Expandable details */}
            {isExpanded && (
              <DetectionDetails detection={detection} />
            )}
          </div>
        );
      })}
    </div>
  );
}

function DetectionDetails({ detection }: { detection: Detection }) {
  const { x, y, width, height } = detection.bounding_box;
  const attrs = detection.attributes;

  // Build attribute rows
  const details: { label: string; value: string }[] = [];

  if (attrs) {
    if (attrs.raw_code) {
      details.push({ label: "Code", value: attrs.raw_code });
    }
    if (attrs.raw_code_meaning) {
      details.push({ label: "Meaning", value: attrs.raw_code_meaning });
    }
    if (attrs.device_id) {
      details.push({ label: "Device ID", value: attrs.device_id });
    }
    if (attrs.function && attrs.function !== "unknown") {
      details.push({ label: "Function", value: formatAttributeValue(attrs.function) });
    }
    if (attrs.installation_type && attrs.installation_type !== "unknown") {
      details.push({ label: "Installation", value: formatAttributeValue(attrs.installation_type) });
    }
    if (attrs.grounding_type && attrs.grounding_type !== "unknown") {
      details.push({ label: "Grounding", value: formatAttributeValue(attrs.grounding_type) });
    }
    if (attrs.outlet_count && attrs.outlet_count !== "unknown") {
      details.push({ label: "Outlets", value: attrs.outlet_count });
    }
    if (attrs.current_rating && attrs.current_rating !== "unknown") {
      details.push({ label: "Current", value: attrs.current_rating });
    }
    if (attrs.phase_type && attrs.phase_type !== "unknown") {
      details.push({ label: "Phase", value: attrs.phase_type.replace("_", " ") });
    }
    if (attrs.height_ofg_mm) {
      details.push({ label: "Height OFG", value: `${attrs.height_ofg_mm}mm` });
    }
    if (attrs.ip_rating) {
      details.push({ label: "IP Rating", value: attrs.ip_rating });
    }
    if (attrs.phase_string) {
      details.push({ label: "Phase String", value: attrs.phase_string });
    }
    if (attrs.current_a) {
      details.push({ label: "Current (A)", value: `${attrs.current_a}A` });
    }
  }

  // Always show position
  details.push({
    label: "Position",
    value: `${(x * 100).toFixed(1)}%, ${(y * 100).toFixed(1)}%`,
  });
  details.push({
    label: "Size",
    value: `${(width * 100).toFixed(1)}% × ${(height * 100).toFixed(1)}%`,
  });
  details.push({
    label: "Confidence",
    value: `${(detection.confidence * 100).toFixed(1)}%`,
  });
  details.push({
    label: "Class ID",
    value: String(detection.class_id),
  });

  return (
    <div className="px-3 py-2 bg-zinc-100 dark:bg-zinc-850 border-t border-zinc-200 dark:border-zinc-700">
      <dl className="space-y-1">
        {details.map(({ label, value }) => (
          <div key={label} className="flex text-xs">
            <dt className="w-24 flex-shrink-0 text-zinc-500">{label}</dt>
            <dd className="text-zinc-700 dark:text-zinc-300 font-mono">{value}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

function DetectionOverlay({
  detections,
  imageWidth,
  imageHeight,
  hoveredIndex,
}: {
  detections: Detection[];
  imageWidth: number;
  imageHeight: number;
  hoveredIndex: number | null;
}) {
  if (detections.length === 0) return null;

  const padding = imageWidth * 0.015; // Padding for highlight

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
        const isHovered = hoveredIndex === index;

        return (
          <g key={index}>
            {/* Highlight rectangle when hovered */}
            {isHovered && (
              <rect
                x={pixelX - padding}
                y={pixelY - padding}
                width={pixelWidth + padding * 2}
                height={pixelHeight + padding * 2}
                fill={color}
                fillOpacity={0.2}
                stroke={color}
                strokeWidth={Math.max(4, imageWidth / 150)}
                rx={4}
                ry={4}
              />
            )}
            {/* Original detection box */}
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
              {detection.attributes?.raw_code
                ? `${detection.label} - ${detection.attributes.raw_code}`
                : detection.label}{" "}
              ({(detection.confidence * 100).toFixed(0)}%)
            </text>
          </g>
        );
      })}
    </svg>
  );
}
