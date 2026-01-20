export interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface Detection {
  label: string;
  confidence: number;
  bounding_box: BoundingBox;
  class_id: number;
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
  file: File
): Promise<DetectionResponse | ErrorResponse> {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch("/api/detection/analyze", {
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
