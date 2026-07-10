/* ── Architecture graph types ── */

export interface NodeParameter {
  name: string
  value: string | number | boolean
  description: string
  importance: number
  impact?: string
  category: string
}

export interface ArchitectureNode {
  id: string
  type: string
  label: string
  description: string
  parameters: NodeParameter[]
  children: string[]
  parent: string | null
  is_repeated: boolean
  repeat_count: number
  is_collapsible: boolean
  is_collapsed: boolean
  position?: { x: number; y: number }
  style?: Record<string, unknown>
  metadata: Record<string, unknown>
}

export interface ArchitectureEdge {
  id: string
  source: string
  target: string
  label: string
  animated: boolean
  style?: Record<string, unknown>
  edge_type: string
}

export interface ArchitectureGraph {
  nodes: ArchitectureNode[]
  edges: ArchitectureEdge[]
  architecture_family: string
  architecture_type: string
  total_parameters: number | null
  summary: string
  features: string[]
}

/* ── Model types ── */

export interface ModelMetadata {
  repo_id: string
  model_name: string
  author: string
  pipeline_tag: string | null
  tags: string[]
  library_name: string | null
  license: string | null
  downloads: number
  likes: number
  created_at: string | null
  last_modified: string | null
  model_card: string | null
  languages: string[]
  datasets: string[]
  base_model: string | null
  model_size: string | null
  safetensors_params: Record<string, unknown> | null
}

export interface ConfigParameter {
  name: string
  value: unknown
  description: string
  importance: number
  impact: string
  category: string
  is_default: boolean
}

export interface AnnotatedConfig {
  raw_config: Record<string, unknown>
  parameters: ConfigParameter[]
  model_type: string
  architecture_class: string
}

export interface ModelResponse {
  metadata: ModelMetadata
  config: AnnotatedConfig
  architecture: ArchitectureGraph
}

/* ── Hardware types ── */

export interface HardwareEstimate {
  total_parameters: number
  fp32_memory_gb: number
  fp16_memory_gb: number
  int8_memory_gb: number
  int4_memory_gb: number
  estimated_cpu_ram_gb: number
  estimated_disk_gb: number
  recommended_gpus: GPURecommendation[]
  estimated_tokens_per_sec: Record<string, number>
}

export interface GPURecommendation {
  name: string
  vram_gb: number
  price_tier: string
  fits_fp16: boolean
  fits_int8: boolean
  fits_int4: boolean
  recommended_precision: string
}

/* ── Health report ── */

export interface HealthReportItem {
  name: string
  status: boolean
  description: string
  importance: string
}

export interface HealthReport {
  items: HealthReportItem[]
  score: number
  summary: string
}

/* ── Analysis ── */

export interface AnalysisReport {
  overview: string
  architecture: string
  training_objective: string
  suitable_tasks: string
  strengths: string
  weaknesses: string
  memory_usage: string
  inference_speed: string
  expected_performance: string
  potential_limitations: string
  educational_notes: string
}

/* ── Comparison ── */

export interface ComparisonDiff {
  field: string
  model_a: unknown
  model_b: unknown
  is_important: boolean
}

export interface ComparisonResponse {
  model_a: ModelResponse
  model_b: ModelResponse
  differences: ComparisonDiff[]
  ai_summary?: string
}

/* ── Dashboard ── */

export type DashboardTab =
  | "overview"
  | "architecture"
  | "config"
  | "analysis"
  | "hardware"
  | "health"
  | "compare"
  | "copilot"
