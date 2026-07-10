"use client"

import { create } from "zustand"
import type { ModelResponse, DashboardTab, ArchitectureNode } from "@/types"

interface ModelStore {
  // Model data
  modelData: ModelResponse | null
  isLoading: boolean
  error: string | null

  // Dashboard state
  activeTab: DashboardTab
  selectedNode: ArchitectureNode | null
  searchQuery: string
  isCopilotOpen: boolean
  hfToken: string
  granularity: "block" | "detailed" | "fine" | "level4"

  // Actions
  setModelData: (data: ModelResponse | null) => void
  setLoading: (loading: boolean) => void
  setError: (error: string | null) => void
  setActiveTab: (tab: DashboardTab) => void
  setSelectedNode: (node: ArchitectureNode | null) => void
  setSearchQuery: (query: string) => void
  setGranularity: (g: "block" | "detailed" | "fine" | "level4") => void
  toggleCopilot: () => void
  setHfToken: (token: string) => void
  reset: () => void
}

export const useModelStore = create<ModelStore>((set) => ({
  modelData: null,
  isLoading: false,
  error: null,
  activeTab: "overview",
  selectedNode: null,
  searchQuery: "",
  isCopilotOpen: false,
  hfToken: typeof window !== "undefined" ? localStorage.getItem("hf_token") || "" : "",
  granularity: "detailed",

  setModelData: (data) => set({ modelData: data, error: null, isLoading: false }),
  setLoading: (loading) => set({ isLoading: loading }),
  setError: (error) => set({ error, isLoading: false }),
  setActiveTab: (tab) => set({ activeTab: tab }),
  setSelectedNode: (node) => set({ selectedNode: node }),
  setSearchQuery: (query) => set({ searchQuery: query }),
  setGranularity: (g) => set({ granularity: g }),
  toggleCopilot: () => set((state) => ({ isCopilotOpen: !state.isCopilotOpen })),
  setHfToken: (token) => {
    if (typeof window !== "undefined") {
      localStorage.setItem("hf_token", token)
    }
    set({ hfToken: token })
  },
  reset: () =>
    set({
      modelData: null,
      isLoading: false,
      error: null,
      activeTab: "overview",
      selectedNode: null,
      searchQuery: "",
      granularity: "detailed",
    }),
}))
