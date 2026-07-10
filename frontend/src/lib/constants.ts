const getApiBaseUrl = () => {
  if (typeof window !== "undefined") {
    if (!window.location.hostname.includes("localhost")) {
      return ""
    }
  }
  return process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"
}

export const API_BASE_URL = getApiBaseUrl()

export const EXAMPLE_MODELS = [
  { id: "meta-llama/Llama-3.1-8B-Instruct", name: "Llama 3.1 8B", category: "LLM", icon: "🦙" },
  { id: "google-bert/bert-base-uncased", name: "BERT Base", category: "LLM", icon: "📝" },
  { id: "openai/whisper-large-v3", name: "Whisper Large v3", category: "Audio", icon: "🎤" },
  { id: "google/vit-base-patch16-224", name: "ViT Base", category: "Vision", icon: "👁️" },
  { id: "mistralai/Mistral-7B-Instruct-v0.3", name: "Mistral 7B", category: "LLM", icon: "🌀" },
  { id: "microsoft/phi-2", name: "Phi-2", category: "LLM", icon: "🔬" },
  { id: "google/gemma-2-9b-it", name: "Gemma 2 9B", category: "LLM", icon: "💎" },
  { id: "Qwen/Qwen2.5-7B-Instruct", name: "Qwen 2.5 7B", category: "LLM", icon: "🐉" },
]

export const CATEGORIES = [
  { name: "LLM", icon: "🤖", color: "from-violet-500 to-purple-600" },
  { name: "Vision", icon: "👁️", color: "from-blue-500 to-cyan-600" },
  { name: "Multimodal", icon: "🔮", color: "from-pink-500 to-rose-600" },
  { name: "Audio", icon: "🎵", color: "from-green-500 to-emerald-600" },
  { name: "Embedding", icon: "📐", color: "from-amber-500 to-orange-600" },
  { name: "Diffusion", icon: "🎨", color: "from-indigo-500 to-blue-600" },
]

export const NODE_COLORS: Record<string, { bg: string; border: string; text: string; icon: string }> = {
  embedding: { bg: "bg-violet-500/10", border: "border-violet-500/50", text: "text-violet-400", icon: "📦" },
  transformer_stack: { bg: "bg-blue-500/10", border: "border-blue-500/50", text: "text-blue-400", icon: "🔄" },
  attention: { bg: "bg-amber-500/10", border: "border-amber-500/50", text: "text-amber-400", icon: "👁️" },
  feed_forward: { bg: "bg-green-500/10", border: "border-green-500/50", text: "text-green-400", icon: "⚡" },
  normalization: { bg: "bg-cyan-500/10", border: "border-cyan-500/50", text: "text-cyan-400", icon: "📏" },
  output_head: { bg: "bg-rose-500/10", border: "border-rose-500/50", text: "text-rose-400", icon: "🎯" },
  positional_encoding: { bg: "bg-indigo-500/10", border: "border-indigo-500/50", text: "text-indigo-400", icon: "📍" },
  encoder: { bg: "bg-teal-500/10", border: "border-teal-500/50", text: "text-teal-400", icon: "🔒" },
  decoder: { bg: "bg-orange-500/10", border: "border-orange-500/50", text: "text-orange-400", icon: "🔓" },
  cross_attention: { bg: "bg-pink-500/10", border: "border-pink-500/50", text: "text-pink-400", icon: "🔗" },
  pooler: { bg: "bg-slate-500/10", border: "border-slate-500/50", text: "text-slate-400", icon: "🏊" },
  patch_embedding: { bg: "bg-purple-500/10", border: "border-purple-500/50", text: "text-purple-400", icon: "🧩" },
  classifier: { bg: "bg-red-500/10", border: "border-red-500/50", text: "text-red-400", icon: "🏷️" },
  convolution: { bg: "bg-lime-500/10", border: "border-lime-500/50", text: "text-lime-400", icon: "🌊" },
  generic: { bg: "bg-gray-500/10", border: "border-gray-500/50", text: "text-gray-400", icon: "⬜" },
}
