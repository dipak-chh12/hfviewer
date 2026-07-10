"use client"

import { useState } from "react"
import { useRouter } from "next/navigation"
import { motion, AnimatePresence } from "framer-motion"
import { Search, Settings, Command, Zap } from "lucide-react"
import { EXAMPLE_MODELS } from "@/lib/constants"
import { cn } from "@/lib/utils"
import { useModelStore } from "@/store/model-store"

export default function HomePage() {
  const [modelInput, setModelInput] = useState("")
  const [isSearching, setIsSearching] = useState(false)
  const [showSettings, setShowSettings] = useState(false)
  const router = useRouter()
  
  const { hfToken, setHfToken } = useModelStore()

  const handleAnalyze = () => {
    const repoId = modelInput.trim()
    if (!repoId) return
    setIsSearching(true)
    router.push(`/model/${encodeURIComponent(repoId)}`)
  }

  const handleExampleClick = (modelId: string) => {
    router.push(`/model/${encodeURIComponent(modelId)}`)
  }

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Enter") handleAnalyze()
  }

  return (
    <div className="min-h-screen bg-[#0B0B0C] text-white flex flex-col justify-between font-sans selection:bg-violet-500/30 selection:text-white">
      {/* Top Bar */}
      <header className="border-b border-[#1F1F22] px-6 py-4 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <div className="w-6 h-6 rounded bg-violet-600 flex items-center justify-center">
            <Zap className="w-3.5 h-3.5 text-white" />
          </div>
          <span className="font-mono text-sm tracking-tight font-semibold">hf-viewer</span>
        </div>
        <button
          onClick={() => setShowSettings(!showSettings)}
          className="text-xs text-zinc-400 hover:text-white flex items-center gap-1.5 transition-colors border border-[#1F1F22] px-2.5 py-1.5 rounded-lg bg-zinc-900/50"
        >
          <Settings className="w-3.5 h-3.5" />
          Config
        </button>
      </header>

      {/* Main Container */}
      <main className="flex-1 flex flex-col items-center justify-center px-6 max-w-lg mx-auto w-full py-12">
        <div className="w-full space-y-8">
          
          {/* Header text */}
          <div className="space-y-2 text-center">
            <h1 className="text-2xl font-semibold tracking-tight font-mono">AI Model Explorer</h1>
            <p className="text-sm text-zinc-400">
              Interactive architecture visualizer & config analyzer for HuggingFace models.
            </p>
          </div>

          {/* Search Box */}
          <div className="space-y-4">
            <div className="relative flex items-center bg-zinc-950 border border-[#1F1F22] focus-within:border-zinc-700 rounded-lg overflow-hidden transition-all">
              <Search className="w-4 h-4 text-zinc-500 ml-4 shrink-0" />
              <input
                type="text"
                value={modelInput}
                onChange={(e) => setModelInput(e.target.value)}
                onKeyDown={handleKeyDown}
                placeholder="meta-llama/Llama-3.1-8B-Instruct"
                className="flex-1 bg-transparent text-sm text-zinc-100 placeholder:text-zinc-600 px-3 py-3.5 focus:outline-none"
              />
              <button
                onClick={handleAnalyze}
                disabled={!modelInput.trim() || isSearching}
                className="mr-2 px-3 py-1.5 rounded bg-zinc-900 border border-[#2F2F32] hover:bg-zinc-800 disabled:opacity-50 text-xs font-mono transition-all flex items-center gap-1.5"
              >
                {isSearching ? (
                  <div className="w-3 h-3 border-2 border-white/30 border-t-white rounded-full animate-spin" />
                ) : (
                  <>
                    <Command className="w-3 h-3 text-zinc-400" />
                    <span>Enter</span>
                  </>
                )}
              </button>
            </div>

            {/* Token settings */}
            <AnimatePresence>
              {showSettings && (
                <motion.div
                  initial={{ opacity: 0, y: -10 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -10 }}
                  className="p-4 rounded-lg border border-[#1F1F22] bg-zinc-950 space-y-3"
                >
                  <div>
                    <label className="block text-xs font-mono text-zinc-400 mb-1">HF Token (Optional)</label>
                    <input
                      type="password"
                      value={hfToken}
                      onChange={(e) => setHfToken(e.target.value)}
                      placeholder="hf_..."
                      className="w-full bg-zinc-900 border border-[#1F1F22] rounded-md px-3 py-2 text-xs font-mono focus:outline-none focus:border-zinc-600"
                    />
                  </div>
                  <p className="text-[11px] text-zinc-500">
                    Required for gated models (e.g. Llama-3) and private repos. Saved locally.
                  </p>
                </motion.div>
              )}
            </AnimatePresence>
          </div>

          {/* Quick Examples */}
          <div className="space-y-2">
            <span className="text-[11px] font-mono uppercase tracking-wider text-zinc-500 block">Examples</span>
            <div className="grid grid-cols-2 gap-2">
              {EXAMPLE_MODELS.slice(0, 6).map((model) => (
                <button
                  key={model.id}
                  onClick={() => handleExampleClick(model.id)}
                  className="text-left px-3 py-2.5 rounded-lg border border-[#1F1F22] bg-zinc-950 hover:bg-zinc-900/50 text-xs text-zinc-400 hover:text-zinc-100 transition-all flex items-center justify-between"
                >
                  <span className="truncate">{model.name}</span>
                  <span className="text-[10px] text-zinc-600 font-mono">{model.category}</span>
                </button>
              ))}
            </div>
          </div>

        </div>
      </main>

      {/* Footer */}
      <footer className="border-t border-[#1F1F22] px-6 py-4 text-center">
        <span className="text-[11px] font-mono text-zinc-500">
          made for developers • view any weights configuration visually
        </span>
      </footer>
    </div>
  )
}
