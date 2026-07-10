"use client"

import { useEffect, useState } from "react"
import { api } from "@/lib/api"
import { Cpu } from "lucide-react"
import { cn } from "@/lib/utils"
import type { HardwareEstimate } from "@/types"

export default function HardwarePanel({ repoId }: { repoId: string }) {
  const [hardware, setHardware] = useState<HardwareEstimate | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState("")

  useEffect(() => {
    loadHardware()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [repoId])

  const loadHardware = async () => {
    setLoading(true)
    try {
      const data = await api.getHardware(repoId)
      setHardware(data)
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "Failed")
    } finally {
      setLoading(false)
    }
  }

  if (loading) {
    return (
      <div className="p-6 space-y-4 animate-pulse">
        <div className="h-4 w-48 bg-zinc-900 rounded" />
        <div className="grid grid-cols-4 gap-4">
          {[1, 2, 3, 4].map((i) => <div key={i} className="h-20 bg-zinc-900 rounded" />)}
        </div>
      </div>
    )
  }

  if (error) return <div className="p-6 text-red-400 font-mono text-xs">{error}</div>
  if (!hardware) return null

  return (
    <div className="p-6 space-y-6 overflow-y-auto h-full bg-[#0B0B0C]">
      <div>
        <h2 className="text-sm font-semibold font-mono flex items-center gap-2">
          <Cpu className="w-4 h-4 text-zinc-400" />
          Hardware Estimation
        </h2>
        <p className="text-xs text-zinc-500 font-mono mt-0.5">
          Approximate RAM/VRAM requirements for inference and load.
        </p>
      </div>

      {/* Grid of memory requirements */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        {[
          { label: "FP32 Memory", value: `${hardware.fp32_memory_gb.toFixed(1)} GB` },
          { label: "FP16 Memory", value: `${hardware.fp16_memory_gb.toFixed(1)} GB` },
          { label: "INT8 Memory", value: `${hardware.int8_memory_gb.toFixed(1)} GB` },
          { label: "INT4 Memory", value: `${hardware.int4_memory_gb.toFixed(1)} GB` },
        ].map((item, idx) => (
          <div key={idx} className="p-4 rounded-lg border border-[#1F1F22] bg-[#0E0E10]">
            <span className="text-[10px] font-mono text-zinc-500 block uppercase tracking-wider">{item.label}</span>
            <span className="text-base font-bold font-mono text-zinc-200 mt-1 block">{item.value}</span>
          </div>
        ))}
      </div>

      {/* System specs */}
      <div className="grid grid-cols-2 gap-4">
        <div className="p-4 rounded-lg border border-[#1F1F22] bg-zinc-950/40">
          <span className="text-[10px] font-mono text-zinc-500 block uppercase">Est. CPU RAM Requirement</span>
          <span className="text-sm font-bold font-mono text-zinc-300 mt-1 block">{hardware.estimated_cpu_ram_gb.toFixed(1)} GB</span>
        </div>
        <div className="p-4 rounded-lg border border-[#1F1F22] bg-zinc-950/40">
          <span className="text-[10px] font-mono text-zinc-500 block uppercase">Est. Disk Space Required</span>
          <span className="text-sm font-bold font-mono text-zinc-300 mt-1 block">{hardware.estimated_disk_gb.toFixed(1)} GB</span>
        </div>
      </div>

      {/* Recommended GPUs */}
      <div className="space-y-3">
        <h3 className="text-xs font-mono uppercase tracking-wider text-zinc-500">Supported Devices & Target Speed</h3>
        <div className="border border-[#1F1F22] rounded-lg overflow-hidden divide-y divide-[#1F1F22]">
          {hardware.recommended_gpus.map((gpu, idx) => (
            <div
              key={idx}
              className="flex items-center justify-between p-3.5 bg-zinc-950/20 text-xs font-mono"
            >
              <div>
                <p className="font-semibold text-zinc-300">{gpu.name}</p>
                <p className="text-[10px] text-zinc-500">{gpu.vram_gb} GB VRAM • {gpu.price_tier}</p>
              </div>

              <div className="flex items-center gap-4">
                {hardware.estimated_tokens_per_sec[gpu.name] && (
                  <div className="text-right shrink-0">
                    <span className="text-zinc-400 font-semibold">
                      ~{hardware.estimated_tokens_per_sec[gpu.name]} tokens/s
                    </span>
                  </div>
                )}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
