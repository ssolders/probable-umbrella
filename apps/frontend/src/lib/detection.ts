export interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface ComponentAttributes {
  // Semantic fields
  function: string;
  installation_type: string;
  grounding_type: string;
  outlet_count: string;
  current_rating: string;
  phase_type: string;
  polarity: string;
  control_type: string;
  // OCR-extracted fields
  raw_code?: string | null;           // e.g., "DM", "K/F"
  raw_code_meaning?: string | null;   // e.g., "dishwasher"
  device_id?: string | null;          // e.g., "U1", "DM2"
  height_ofg_mm?: number | null;      // Height above finished floor
  phase_string?: string | null;       // e.g., "3~"
  current_a?: number | null;          // e.g., 16, 32
  ip_rating?: string | null;          // e.g., "IP44"
}

export interface Detection {
  label: string;
  confidence: number;
  bounding_box: BoundingBox;
  class_id: number;
  attributes?: ComponentAttributes | null;
}

export interface DetectionResponse {
  success: boolean;
  image_width: number;
  image_height: number;
  detections: Detection[];
  processing_time_ms: number;
  model_version: string;
}

export interface ErrorResponse {
  success: false;
  error: string;
}

export async function analyzeBlueprint(
  file: File,
  options?: { classifyAttributes?: boolean }
): Promise<DetectionResponse | ErrorResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const params = new URLSearchParams();
  if (options?.classifyAttributes) {
    params.set("classify_attributes", "true");
  }

  const url = params.toString()
    ? `/api/detection/analyze?${params.toString()}`
    : "/api/detection/analyze";

  const response = await fetch(url, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    const errorData = await response.json().catch(() => ({}));
    return {
      success: false,
      error: errorData.detail || `Request failed with status ${response.status}`,
    };
  }

  return response.json();
}

export async function checkHealth(): Promise<{
  status: string;
  model_loaded: boolean;
  model_version: string;
} | null> {
  try {
    const response = await fetch("/api/health");
    if (!response.ok) return null;
    return response.json();
  } catch {
    return null;
  }
}
