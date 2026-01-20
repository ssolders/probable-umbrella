import { NextResponse } from "next/server";

const PYTHON_SERVICE_URL =
  process.env.PYTHON_SERVICE_URL || "http://localhost:5001";

export async function GET() {
  try {
    const response = await fetch(`${PYTHON_SERVICE_URL}/api/health`);

    if (!response.ok) {
      return NextResponse.json(
        { status: "unhealthy", model_loaded: false, model_version: "unknown" },
        { status: 503 }
      );
    }

    const data = await response.json();
    return NextResponse.json(data);
  } catch {
    return NextResponse.json(
      { status: "unhealthy", model_loaded: false, model_version: "unknown" },
      { status: 503 }
    );
  }
}
