"use client"

import { useEffect, useState, use } from "react"
import { useRouter } from "next/navigation"
import { motion, AnimatePresence } from "framer-motion"
import {
  ArrowLeft, Zap, Box, Settings, Brain, Cpu, Activity,
  MessageSquare, Heart, Download, Tag, ExternalLink, Settings2
} from "lucide-react"
import { useModelStore } from "@/store/model-store"
import { api } from "@/lib/api"
import { cn, formatNumber } from "@/lib/utils"
import type { DashboardTab } from "@/types"
import ArchitectureVisualizer from "@/components/visualizer/architecture-graph"
import ConfigExplorer from "@/components/config/config-explorer"
import OverviewPanel from "@/components/dashboard/overview-panel"
import HealthReportPanel from "@/components/dashboard/health-report-panel"
import HardwarePanel from "@/components/dashboard/hardware-panel"
import AnalysisPanel from "@/components/dashboard/analysis-panel"
import CopilotPanel from "@/components/dashboard/copilot-panel"
import NodeDetailPanel from "@/components/visualizer/node-detail-panel"

const NAV_ITEMS: { id: DashboardTab; label: string; icon: React.ReactNode }[] = [
  { id: "overview", label: "Overview", icon: <Settings className="w-3.5 h-3.5" /> },
  { id: "architecture", label: "Architecture", icon: <Box className="w-3.5 h-3.5" /> },
  { id: "config", label: "Configuration", icon: <Settings2 className="w-3.5 h-3.5" /> },
  { id: "analysis", label: "AI Analysis", icon: <Brain className="w-3.5 h-3.5" /> },
  { id: "hardware", label: "Hardware", icon: <Cpu className="w-3.5 h-3.5" /> },
  { id: "health", label: "Health Report", icon: <Activity className="w-3.5 h-3.5" /> },
  { id: "copilot", label: "AI Copilot", icon: <MessageSquare className="w-3.5 h-3.5" /> },
]

export default function ModelDashboard({
  params,
}: {
  params: Promise<{ repo: string[] }>
}) {
  const resolvedParams = use(params)
  const repoId = resolvedParams.repo.map(decodeURIComponent).join("/")
  const router = useRouter()
  const {
    modelData, isLoading, error, activeTab, selectedNode,
    setModelData, setLoading, setError, setActiveTab, setSelectedNode, reset
  } = useModelStore()

  useEffect(() => {
    reset()
    fetchModel()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [repoId])

  const fetchModel = async () => {
    setLoading(true)
    try {
      const data = await api.getModel(repoId)
      setModelData(data)
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : "Failed to load model"
      setError(message)
    }
  }

  const renderContent = () => {
    if (isLoading) return <LoadingSkeleton />
    if (error) return <ErrorState error={error} onRetry={fetchModel} />
    if (!modelData) return null

    switch (activeTab) {
      case "overview":
        return <OverviewPanel />
      case "architecture":
        return <ArchitectureVisualizer />
      case "config":
        return <ConfigExplorer />
      case "analysis":
        return <AnalysisPanel repoId={repoId} />
      case "hardware":
        return <HardwarePanel repoId={repoId} />
      case "health":
        return <HealthReportPanel repoId={repoId} />
      case "copilot":
        return <CopilotPanel repoId={repoId} />
      default:
        return <OverviewPanel />
    }
  }

  return (
    <div className="h-screen bg-[#0B0B0C] text-white flex flex-col overflow-hidden font-sans">
      {/* Top Header */}
      <header className="border-b border-[#1F1F22] bg-[#0B0B0C] shrink-0">
        <div className="flex items-center gap-4 px-6 py-3.5">
          <button
            onClick={() => router.push("/")}
            className="p-1.5 rounded-lg border border-[#1F1F22] hover:bg-zinc-900 transition-colors"
          >
            <ArrowLeft className="w-4 h-4 text-zinc-400" />
          </button>
          
          <div className="flex items-center gap-3">
            <div>
              <h1 className="font-mono text-sm font-semibold text-zinc-100">
                {modelData?.metadata.model_name || repoId.split("/").pop()}
              </h1>
              <p className="text-[10px] text-zinc-500 font-mono tracking-tight">{repoId}</p>
            </div>
          </div>

          {modelData && (
            <div className="hidden md:flex items-center gap-3 ml-auto text-xs font-mono">
              {modelData.metadata.model_size && (
                <span className="px-2 py-1 rounded bg-zinc-900 border border-[#1F1F22] text-zinc-300">
                  {modelData.metadata.model_size}
                </span>
              )}
              {modelData.metadata.pipeline_tag && (
                <span className="px-2 py-1 rounded bg-zinc-900 border border-[#1F1F22] text-zinc-400">
                  {modelData.metadata.pipeline_tag}
                </span>
              )}
              <span className="text-zinc-500 flex items-center gap-1">
                <Heart className="w-3.5 h-3.5" /> {formatNumber(modelData.metadata.likes)}
              </span>
              <span className="text-zinc-500 flex items-center gap-1">
                <Download className="w-3.5 h-3.5" /> {formatNumber(modelData.metadata.downloads)}
              </span>
              <a
                href={`https://huggingface.co/${repoId}`}
                target="_blank"
                rel="noopener noreferrer"
                className="text-zinc-400 hover:text-white flex items-center gap-1 transition-colors border border-[#1F1F22] px-2 py-1 rounded bg-zinc-900/50"
              >
                <ExternalLink className="w-3.5 h-3.5" />
                <span>HF</span>
              </a>
            </div>
          )}
        </div>
      </header>

      {/* Main Layout Area */}
      <div className="flex flex-1 min-h-0 overflow-hidden">
        
        {/* Navigation Sidebar */}
        <aside className="w-48 border-r border-[#1F1F22] bg-[#0B0B0C] shrink-0 overflow-y-auto hidden md:block">
          <nav className="p-3 space-y-1">
            {NAV_ITEMS.map((item) => (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className={cn(
                  "w-full flex items-center gap-2.5 px-3 py-2 rounded-lg text-xs font-mono transition-all",
                  activeTab === item.id
                    ? "bg-zinc-900 border border-[#2F2F32] text-white"
                    : "text-zinc-400 hover:text-white hover:bg-zinc-900/50 border border-transparent"
                )}
              >
                {item.icon}
                <span>{item.label}</span>
              </button>
            ))}
          </nav>
        </aside>

        {/* Content Body */}
        <main className="flex-1 min-h-0 overflow-hidden relative">
          <AnimatePresence mode="wait">
            <motion.div
              key={activeTab}
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.15 }}
              className="h-full w-full overflow-hidden"
            >
              {renderContent()}
            </motion.div>
          </AnimatePresence>
        </main>

        {/* Details Slideout Panel */}
        <AnimatePresence>
          {selectedNode && activeTab === "architecture" && (
            <motion.aside
              initial={{ x: "100%" }}
              animate={{ x: 0 }}
              exit={{ x: "100%" }}
              transition={{ type: "tween", duration: 0.2 }}
              className="w-80 border-l border-[#1F1F22] bg-[#0E0E10] h-full overflow-y-auto shrink-0 hidden lg:block z-20"
            >
              <NodeDetailPanel node={selectedNode} onClose={() => setSelectedNode(null)} />
            </motion.aside>
          )}
        </AnimatePresence>

      </div>
    </div>
  )
}

function LoadingSkeleton() {
  return (
    <div className="p-6 space-y-6 h-full overflow-y-auto">
      <div className="h-6 w-48 rounded bg-zinc-900 animate-pulse" />
      <div className="grid grid-cols-3 gap-4">
        {[1, 2, 3].map((i) => (
          <div key={i} className="h-24 rounded bg-zinc-900 animate-pulse" />
        ))}
      </div>
      <div className="h-64 rounded bg-zinc-900 animate-pulse" />
    </div>
  )
}

function ErrorState({ error, onRetry }: { error: string; onRetry: () => void }) {
  return (
    <div className="flex items-center justify-center h-full p-6 text-center">
      <div className="max-w-xs space-y-4">
        <p className="text-sm text-red-400 font-mono">Error: {error}</p>
        <button
          onClick={onRetry}
          className="px-4 py-2 rounded bg-zinc-900 border border-[#1F1F22] hover:bg-zinc-800 text-xs font-mono"
        >
          Retry
        </button>
      </div>
    </div>
  )
}
