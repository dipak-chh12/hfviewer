"use client"

import { useModelStore } from "@/store/model-store"
import { formatNumber } from "@/lib/utils"
import { ExternalLink, Layers, ShieldCheck, Database, Layout } from "lucide-react"

export default function OverviewPanel() {
  const { modelData } = useModelStore()
  if (!modelData) return null

  const { metadata, architecture } = modelData

  return (
    <div className="p-6 space-y-6 overflow-y-auto h-full bg-[#0B0B0C]">
      {/* Model Title */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between border-b border-[#1F1F22] pb-6 gap-4">
        <div className="space-y-1">
          <h2 className="text-xl font-bold font-mono tracking-tight text-white">
            {metadata.model_name}
          </h2>
          <p className="text-xs text-zinc-500 font-mono">{metadata.repo_id}</p>
        </div>
        <div className="flex items-center gap-3">
          <a
            href={`https://huggingface.co/${metadata.repo_id}`}
            target="_blank"
            rel="noopener noreferrer"
            className="flex items-center gap-1.5 px-3 py-1.5 border border-[#1F1F22] rounded bg-zinc-950 text-xs font-mono text-zinc-400 hover:text-white transition-colors"
          >
            <ExternalLink className="w-3.5 h-3.5" />
            <span>HuggingFace Page</span>
          </a>
        </div>
      </div>

      {/* Grid of Key Info */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {[
          { label: "Family", value: architecture.architecture_family.toUpperCase(), desc: architecture.architecture_type.replace("_", " "), icon: <Layers className="w-4 h-4 text-zinc-500" /> },
          { label: "Parameters", value: metadata.model_size || (architecture.total_parameters ? formatNumber(architecture.total_parameters) : "N/A"), desc: architecture.total_parameters ? `${architecture.total_parameters.toLocaleString()} total` : "", icon: <Database className="w-4 h-4 text-zinc-500" /> },
          { label: "Author", value: metadata.author || "Community", desc: metadata.license || "Open access", icon: <ShieldCheck className="w-4 h-4 text-zinc-500" /> },
          { label: "Library", value: metadata.library_name || "PyTorch", desc: metadata.pipeline_tag || "pipeline", icon: <Layout className="w-4 h-4 text-zinc-500" /> },
        ].map((item, idx) => (
          <div key={idx} className="p-4 rounded-lg border border-[#1F1F22] bg-[#0E0E10] space-y-2">
            <div className="flex items-center gap-2">
              {item.icon}
              <span className="text-[10px] font-mono uppercase tracking-wider text-zinc-500">{item.label}</span>
            </div>
            <p className="text-base font-semibold font-mono text-zinc-200">{item.value}</p>
            {item.desc && <p className="text-[10px] text-zinc-600 font-mono truncate">{item.desc}</p>}
          </div>
        ))}
      </div>

      {/* Architecture summary */}
      <div className="space-y-2">
        <h3 className="text-xs font-mono uppercase tracking-wider text-zinc-500">Summary</h3>
        <div className="p-4 rounded-lg border border-[#1F1F22] bg-zinc-950/50">
          <p className="text-xs text-zinc-400 leading-relaxed font-mono">
            {architecture.summary}
          </p>
        </div>
      </div>

      {/* Detected features */}
      {architecture.features.length > 0 && (
        <div className="space-y-2">
          <h3 className="text-xs font-mono uppercase tracking-wider text-zinc-500">Detected Features</h3>
          <div className="flex flex-wrap gap-2">
            {architecture.features.map((feature, i) => (
              <span
                key={i}
                className="px-2.5 py-1 rounded border border-[#1F1F22] bg-zinc-950 font-mono text-[10px] text-zinc-400"
              >
                {feature}
              </span>
            ))}
          </div>
        </div>
      )}

      {/* Model metadata stats */}
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
        <div className="p-4 rounded-lg border border-[#1F1F22] bg-zinc-950/40 space-y-2 font-mono">
          <h4 className="text-[10px] uppercase text-zinc-500">Popularity</h4>
          <div className="flex justify-between text-xs text-zinc-400">
            <span>Downloads</span>
            <span className="text-zinc-200">{metadata.downloads.toLocaleString()}</span>
          </div>
          <div className="flex justify-between text-xs text-zinc-400">
            <span>Likes</span>
            <span className="text-zinc-200">{metadata.likes.toLocaleString()}</span>
          </div>
        </div>

        {metadata.tags.length > 0 && (
          <div className="p-4 rounded-lg border border-[#1F1F22] bg-zinc-950/40 space-y-2 font-mono">
            <h4 className="text-[10px] uppercase text-zinc-500">Metadata Tags</h4>
            <div className="flex flex-wrap gap-1.5 overflow-hidden max-h-16">
              {metadata.tags.slice(0, 15).map((tag, i) => (
                <span
                  key={i}
                  className="px-1.5 py-0.5 border border-[#1F1F22] bg-[#0E0E10] text-[10px] text-zinc-500 rounded"
                >
                  {tag}
                </span>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
