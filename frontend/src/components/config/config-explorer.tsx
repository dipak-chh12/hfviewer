"use client"

import { useState, useMemo } from "react"
import { motion } from "framer-motion"
import { Search, Star } from "lucide-react"
import { useModelStore } from "@/store/model-store"
import { cn } from "@/lib/utils"

export default function ConfigExplorer() {
  const { modelData } = useModelStore()
  const [searchQuery, setSearchQuery] = useState("")
  const [selectedCategory, setSelectedCategory] = useState<string>("All")
  const [sortBy, setSortBy] = useState<"importance" | "name">("importance")

  const parameters = modelData?.config.parameters || []

  const categories = useMemo(() => {
    const cats = new Set(parameters.map((p) => p.category))
    return ["All", ...Array.from(cats).sort()]
  }, [parameters])

  const filtered = useMemo(() => {
    let result = [...parameters]

    if (searchQuery) {
      const q = searchQuery.toLowerCase()
      result = result.filter(
        (p) =>
          p.name.toLowerCase().includes(q) ||
          p.description.toLowerCase().includes(q) ||
          p.category.toLowerCase().includes(q)
      )
    }

    if (selectedCategory !== "All") {
      result = result.filter((p) => p.category === selectedCategory)
    }

    result.sort((a, b) => {
      if (sortBy === "importance") return b.importance - a.importance
      return a.name.localeCompare(b.name)
    })

    return result
  }, [parameters, searchQuery, selectedCategory, sortBy])

  if (!modelData) return null

  return (
    <div className="h-full flex flex-col bg-[#0B0B0C]">
      {/* Header controls */}
      <div className="p-6 border-b border-[#1F1F22] space-y-4 shrink-0">
        <div>
          <h2 className="text-sm font-semibold font-mono">Configuration Parameters</h2>
          <p className="text-xs text-zinc-500 font-mono mt-0.5">
            {modelData.config.architecture_class || modelData.config.model_type} • {parameters.length} params
          </p>
        </div>

        <div className="flex flex-col sm:flex-row gap-3">
          <div className="relative flex-1">
            <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-zinc-500" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search..."
              className="w-full bg-zinc-950 border border-[#1F1F22] rounded-md pl-9 pr-3 py-2 text-xs focus:outline-none focus:border-zinc-700"
            />
          </div>

          <button
            onClick={() => setSortBy(sortBy === "importance" ? "name" : "importance")}
            className="px-3 py-2 rounded border border-[#1F1F22] bg-zinc-950 text-xs font-mono hover:bg-zinc-900 transition-colors"
          >
            Sort: {sortBy === "importance" ? "importance" : "a-z"}
          </button>
        </div>

        {/* Category filters */}
        <div className="flex gap-1.5 overflow-x-auto pb-1 scrollbar-none">
          {categories.map((cat) => (
            <button
              key={cat}
              onClick={() => setSelectedCategory(cat)}
              className={cn(
                "px-2.5 py-1 rounded text-xs font-mono whitespace-nowrap transition-all border",
                selectedCategory === cat
                  ? "bg-zinc-900 border-zinc-700 text-white"
                  : "bg-transparent border-transparent text-zinc-500 hover:text-zinc-300"
              )}
            >
              {cat}
            </button>
          ))}
        </div>
      </div>

      {/* Grid of parameters */}
      <div className="flex-1 overflow-y-auto p-6 min-h-0">
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-3">
          {filtered.map((param) => (
            <div
              key={param.name}
              className="rounded-lg border border-[#1F1F22] bg-zinc-950/40 p-4 space-y-3 flex flex-col justify-between"
            >
              <div className="space-y-1.5">
                <div className="flex items-start justify-between">
                  <span className="font-mono text-xs font-semibold text-zinc-200 truncate pr-2">
                    {param.name}
                  </span>
                  <div className="flex items-center gap-0.5 shrink-0">
                    {Array.from({ length: 5 }).map((_, si) => (
                      <Star
                        key={si}
                        className={cn(
                          "w-2.5 h-2.5",
                          si < param.importance ? "fill-zinc-300 text-zinc-300" : "text-zinc-800"
                        )}
                      />
                    ))}
                  </div>
                </div>

                <div className="font-mono text-xs text-zinc-400 bg-zinc-900/50 border border-[#1F1F22] px-2.5 py-1.5 rounded break-all">
                  {formatValue(param.value)}
                </div>

                {param.description && (
                  <p className="text-[11px] text-zinc-500 leading-normal">
                    {param.description}
                  </p>
                )}
              </div>

              <div className="flex items-center justify-between pt-2 border-t border-[#1F1F22] mt-auto">
                <span className="text-[10px] font-mono text-zinc-600 bg-zinc-900 px-2 py-0.5 rounded border border-[#1F1F22]">
                  {param.category}
                </span>
                {param.is_default && (
                  <span className="text-[9px] font-mono text-zinc-700">default</span>
                )}
              </div>
            </div>
          ))}
        </div>

        {filtered.length === 0 && (
          <div className="text-center py-12 text-xs text-zinc-500 font-mono">
            No variables found
          </div>
        )}
      </div>
    </div>
  )
}

function formatValue(value: unknown): string {
  if (value === null || value === undefined) return "null"
  if (typeof value === "boolean") return value ? "true" : "false"
  if (typeof value === "object") return JSON.stringify(value)
  return String(value)
}
