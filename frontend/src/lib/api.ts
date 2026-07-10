import { API_BASE_URL } from "./constants"
import type {
  ModelResponse,
  ArchitectureGraph,
  AnnotatedConfig,
  HardwareEstimate,
  HealthReport,
  AnalysisReport,
  ComparisonResponse,
} from "@/types"

class ApiError extends Error {
  status: number
  constructor(message: string, status: number) {
    super(message)
    this.status = status
    this.name = "ApiError"
  }
}

async function fetchApi<T>(path: string, options?: RequestInit): Promise<T> {
  const url = `${API_BASE_URL}${path}`

  // Retrieve token from localStorage if available (zustand syncs here)
  const token = typeof window !== "undefined" ? localStorage.getItem("hf_token") : null

  const headers: Record<string, string> = {
    "Content-Type": "application/json",
  }
  
  if (token) {
    headers["x-hf-token"] = token
  }

  const response = await fetch(url, {
    ...options,
    headers: {
      ...headers,
      ...options?.headers,
    },
  })

  if (!response.ok) {
    const errorData = await response.json().catch(() => ({ detail: response.statusText }))
    throw new ApiError(
      errorData.detail || `Request failed with status ${response.status}`,
      response.status
    )
  }

  return response.json()
}

export const api = {
  // Model endpoints
  getModel: (repoId: string) =>
    fetchApi<ModelResponse>(`/api/models/${repoId}`),

  getArchitecture: (repoId: string) =>
    fetchApi<ArchitectureGraph>(`/api/models/${repoId}/architecture`),

  getConfig: (repoId: string) =>
    fetchApi<AnnotatedConfig>(`/api/models/${repoId}/config`),

  // AI endpoints
  getAnalysis: (repoId: string) =>
    fetchApi<AnalysisReport>(`/api/models/${repoId}/analysis`),

  getHealthReport: (repoId: string) =>
    fetchApi<HealthReport>(`/api/models/${repoId}/health-report`),

  // Hardware
  getHardware: (repoId: string) =>
    fetchApi<HardwareEstimate>(`/api/models/${repoId}/hardware`),

  // Explain
  explain: (component: string, level: string = "intermediate", context?: Record<string, unknown>) =>
    fetchApi<{ explanation: string }>("/api/explain", {
      method: "POST",
      body: JSON.stringify({ component, level, context }),
    }),

  // Copilot
  copilot: (repoId: string, messages: { role: string; content: string }[], config?: Record<string, unknown>) =>
    fetchApi<{ response: string }>("/api/copilot", {
      method: "POST",
      body: JSON.stringify({ repo_id: repoId, messages, config }),
    }),

  // Compare
  compare: (modelA: string, modelB: string) =>
    fetchApi<ComparisonResponse>("/api/compare", {
      method: "POST",
      body: JSON.stringify({ model_a: modelA, model_b: modelB }),
    }),
}

export { ApiError }
