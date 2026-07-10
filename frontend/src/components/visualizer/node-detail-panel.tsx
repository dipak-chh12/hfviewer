"use client"

import * as React from "react"
import { X, Star, Info } from "lucide-react"
import { cn } from "@/lib/utils"
import type { ArchitectureNode } from "@/types"

interface NodeDetailPanelProps {
  node: ArchitectureNode
  onClose: () => void
}

export default function NodeDetailPanel({ node, onClose }: NodeDetailPanelProps) {
  const [selectedLayer, setSelectedLayer] = React.useState<number | null>(null)

  // Reset selected layer when node changes
  React.useEffect(() => {
    setSelectedLayer(null)
  }, [node])

  return (
    <div className="h-full flex flex-col bg-[#0E0E10] border-l border-[#1F1F22] font-mono">
      {/* Header */}
      <div className="p-4 border-b border-[#1F1F22] bg-[#0B0B0C] shrink-0">
        <div className="flex items-center justify-between mb-2">
          <span className="text-[10px] text-zinc-500 uppercase tracking-wider">{node.type}</span>
          <button
            onClick={onClose}
            className="p-1 rounded hover:bg-zinc-900 border border-transparent hover:border-[#1F1F22] text-zinc-500 hover:text-white"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
        <h3 className="font-bold text-xs text-white">{node.label}</h3>
        <p className="text-[11px] text-zinc-500 mt-1 leading-normal">{node.description}</p>
        
        {node.is_repeated && node.repeat_count > 1 && (
          <div className="mt-2 inline-block px-2 py-0.5 rounded border border-zinc-800 bg-zinc-950 text-[10px] text-zinc-400">
            repeated {node.repeat_count} times
          </div>
        )}
      </div>

      {/* Hidden layers interactive selection */}
      {node.type === "transformer_stack" && (
        <div className="p-4 border-b border-[#1F1F22] bg-[#0B0B0C]/40 space-y-2 shrink-0">
          <h4 className="text-[10px] uppercase tracking-wider text-zinc-500">hidden layers explorer</h4>
          <div className="grid grid-cols-6 gap-1 max-h-32 overflow-y-auto pr-1">
            {Array.from({ length: node.repeat_count || 12 }).map((_, i) => (
              <button
                key={i}
                onClick={() => setSelectedLayer(i)}
                className={cn(
                  "p-1.5 rounded text-center text-[10px] font-mono border transition-all",
                  selectedLayer === i
                    ? "bg-zinc-800 border-zinc-600 text-white"
                    : "bg-zinc-950/40 border-[#1F1F22] text-zinc-500 hover:text-zinc-300"
                )}
              >
                L{i}
              </button>
            ))}
          </div>

          {selectedLayer !== null && (
            <div className="p-3 rounded bg-zinc-950/60 border border-[#1F1F22] text-[11px] text-zinc-400 space-y-1">
              <p className="font-semibold text-zinc-300">Layer {selectedLayer} details</p>
              <p>Type: {node.label.replace(" Stack", " Block")}</p>
              <p className="text-[10px] text-zinc-500 leading-normal">
                This is transformer block #{selectedLayer + 1} at depth {selectedLayer}. It executes multi-head attention followed by a feed-forward step, utilizing residual skip-connections.
              </p>
            </div>
          )}
        </div>
      )}

      {/* Parameter details */}
      <div className="flex-1 overflow-y-auto p-4 space-y-3 min-h-0">
        <h4 className="text-[10px] uppercase tracking-wider text-zinc-500 flex items-center gap-1">
          <Info className="w-3 h-3" />
          parameters
        </h4>

        {node.parameters.length === 0 ? (
          <p className="text-xs text-zinc-600 italic">no variables parsed</p>
        ) : (
          node.parameters.map((param, i) => (
            <div
              key={i}
              className="rounded-md border border-[#1F1F22] bg-zinc-950/40 p-3 space-y-1.5"
            >
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-zinc-300">{param.name}</span>
                <div className="flex items-center gap-0.5">
                  {Array.from({ length: 5 }).map((_, si) => (
                    <Star
                      key={si}
                      className={cn(
                        "w-2.5 h-2.5",
                        si < param.importance
                          ? "fill-zinc-300 text-zinc-300"
                          : "text-zinc-800"
                      )}
                    />
                  ))}
                </div>
              </div>

              <div className="px-2 py-1 rounded bg-[#0B0B0C] border border-[#1F1F22] text-xs text-zinc-400 break-all">
                {String(param.value)}
              </div>

              {param.description && (
                <p className="text-[10px] text-zinc-500 leading-normal">
                  {param.description}
                </p>
              )}
            </div>
          ))
        )}
      </div>
    </div>
  )
}
