"use client"

import { memo } from "react"
import { Handle, Position, type NodeProps } from "@xyflow/react"
import { motion } from "framer-motion"
import { cn } from "@/lib/utils"

interface ArchNodeData {
  id: string
  type: string
  label: string
  description: string
  parameters: { name: string; value: unknown }[]
  is_repeated: boolean
  repeat_count: number
  isHighlighted: boolean
  isChild?: boolean
  showAllParams?: boolean
}

function ArchitectureNodeComponent({ data, selected }: NodeProps) {
  const d = data as unknown as ArchNodeData

  return (
    <div className={cn("group relative transition-all font-mono", d.isChild ? "w-[220px]" : "w-[260px]")}>
      <Handle
        type="target"
        position={Position.Top}
        className="!w-1.5 !h-1.5 !bg-zinc-600 !border-zinc-500"
      />

      <div
        className={cn(
          "rounded-md border p-3 bg-zinc-950/90 text-xs transition-all",
          selected
            ? "border-zinc-300 ring-1 ring-zinc-300 shadow-md"
            : d.isHighlighted
            ? "border-amber-500 ring-1 ring-amber-500"
            : "border-[#1F1F22] hover:border-zinc-700",
          d.isChild && "ml-3"
        )}
      >
        <div className="space-y-1.5">
          {/* Header */}
          <div className="flex items-center justify-between gap-2">
            <h3 className="font-semibold text-zinc-200 truncate flex-1 text-[11px]">
              {d.label}
            </h3>
            {d.is_repeated && d.repeat_count > 1 && (
              <span className="px-1 py-0.2 text-[9px] bg-zinc-900 border border-zinc-800 text-zinc-400 rounded">
                ×{d.repeat_count}
              </span>
            )}
          </div>

          {/* Description */}
          <p className="text-[10px] text-zinc-500 line-clamp-1">
            {d.description}
          </p>

          {/* Parameters */}
          {d.parameters.length > 0 && (
            <div className="flex flex-wrap gap-1 text-[9px] pt-1.5 border-t border-[#1F1F22]">
              {(d.showAllParams ? d.parameters : d.parameters.slice(0, 2)).map((param, i) => (
                <span
                  key={i}
                  className="px-1 py-0.2 bg-zinc-900 text-zinc-400 rounded border border-zinc-800/40"
                >
                  {param.name}: <span className="text-zinc-300 font-semibold">{String(param.value)}</span>
                </span>
              ))}
            </div>
          )}
        </div>
      </div>

      <Handle
        type="source"
        position={Position.Bottom}
        className="!w-1.5 !h-1.5 !bg-zinc-600 !border-zinc-500"
      />
    </div>
  )
}

export default memo(ArchitectureNodeComponent)
