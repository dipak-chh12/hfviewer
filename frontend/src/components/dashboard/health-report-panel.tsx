"use client"

import { useEffect, useState } from "react"
import { api } from "@/lib/api"
import { ShieldAlert, CheckCircle2, AlertCircle } from "lucide-react"
import { cn } from "@/lib/utils"
import type { HealthReport } from "@/types"

export default function HealthReportPanel({ repoId }: { repoId: string }) {
  const [report, setReport] = useState<HealthReport | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState("")

  useEffect(() => {
    loadReport()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [repoId])

  const loadReport = async () => {
    setLoading(true)
    try {
      const data = await api.getHealthReport(repoId)
      setReport(data)
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Failed to load")
    } finally {
      setLoading(false)
    }
  }

  if (loading) {
    return (
      <div className="p-6 space-y-4 animate-pulse">
        <div className="h-4 w-48 bg-zinc-900 rounded" />
        <div className="h-20 bg-zinc-900 rounded" />
      </div>
    )
  }

  if (error) return <div className="p-6 text-red-400 font-mono text-xs">{error}</div>
  if (!report) return null

  return (
    <div className="p-6 space-y-6 overflow-y-auto h-full bg-[#0B0B0C]">
      <div>
        <h2 className="text-sm font-semibold font-mono flex items-center gap-2">
          <ShieldAlert className="w-4 h-4 text-zinc-400" />
          Best-Practice Checklist
        </h2>
        <p className="text-xs text-zinc-500 font-mono mt-0.5">
          Validation of hyperparameters, configurations, and architecture standards.
        </p>
      </div>

      {/* Score and summary */}
      <div className="p-4 border border-[#1F1F22] rounded-lg bg-[#0E0E10] flex items-center justify-between gap-4 font-mono">
        <div>
          <span className="text-[10px] text-zinc-500 uppercase block">Model Score</span>
          <span className="text-xl font-bold text-zinc-200 mt-1 block">{report.score} / 100</span>
        </div>
        <p className="text-xs text-zinc-400 max-w-sm text-right leading-relaxed">
          {report.summary}
        </p>
      </div>

      {/* Check list */}
      <div className="border border-[#1F1F22] rounded-lg overflow-hidden divide-y divide-[#1F1F22]">
        {report.items.map((item, idx) => (
          <div
            key={idx}
            className="p-4 bg-zinc-950/20 flex items-start gap-3.5 text-xs font-mono"
          >
            <div className="shrink-0 mt-0.5">
              {item.status ? (
                <CheckCircle2 className="w-4 h-4 text-emerald-600" />
              ) : (
                <AlertCircle className="w-4 h-4 text-red-600" />
              )}
            </div>
            <div className="space-y-1">
              <div className="flex items-center gap-2">
                <span className="font-semibold text-zinc-300">{item.name}</span>
                <span className="text-[9px] px-1.5 py-0.2 rounded border border-[#1F1F22] bg-zinc-900 text-zinc-500 uppercase">
                  {item.importance}
                </span>
              </div>
              <p className="text-zinc-500 leading-normal text-[11px]">
                {item.description}
              </p>
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}
