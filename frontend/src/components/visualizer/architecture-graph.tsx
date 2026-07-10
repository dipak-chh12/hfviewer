"use client"

import { useCallback, useEffect } from "react"
import {
  ReactFlow,
  Background,
  Controls,
  MiniMap,
  useNodesState,
  useEdgesState,
  type Node,
  type Edge,
  BackgroundVariant,
  Position,
  MarkerType,
} from "@xyflow/react"
import "@xyflow/react/dist/style.css"
import { useModelStore } from "@/store/model-store"
import ArchitectureNode from "./custom-nodes/architecture-node"
import type { ArchitectureNode as ArchNode } from "@/types"
import { Search } from "lucide-react"

const nodeTypes = {
  architectureNode: ArchitectureNode,
}

export default function ArchitectureVisualizer() {
  const {
    modelData, searchQuery, granularity,
    setSelectedNode, setSearchQuery, setGranularity
  } = useModelStore()
  const [nodes, setNodes, onNodesChange] = useNodesState<Node>([])
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>([])

  useEffect(() => {
    if (!modelData?.architecture) return

    const rawNodes = modelData.architecture.nodes
    const rawEdges = modelData.architecture.edges
    const archType = modelData.architecture.architecture_type

    const nodeWidth = 260
    const nodeHeight = 85
    const gapY = 35

    let filteredNodes: ArchNode[] = []
    let filteredEdges: typeof rawEdges = []

    if (granularity === "block") {
      // 1. BLOCK LEVEL: Hide all child nodes and show only high-level blocks
      filteredNodes = rawNodes.filter((n) => !n.parent)
      
      const topLevelIds = new Set(filteredNodes.map(n => n.id))
      filteredNodes.forEach((node) => {
        const outgoingEdges = rawEdges.filter(e => e.source === node.id)
        outgoingEdges.forEach(edge => {
          let targetId = edge.target
          const targetNode = rawNodes.find(n => n.id === targetId)
          if (targetNode?.parent) {
            const parentOutEdges = rawEdges.filter(e => e.source === targetNode.parent)
            parentOutEdges.forEach(pe => {
              if (topLevelIds.has(pe.target)) {
                filteredEdges.push({
                  id: `e-block-${node.id}-${pe.target}`,
                  source: node.id,
                  target: pe.target,
                  label: "",
                  animated: true,
                  edge_type: "flow"
                })
              }
            })
          } else if (topLevelIds.has(targetId)) {
            filteredEdges.push(edge)
          }
        })
      })
      
      // Deduplicate edges
      const edgeKeys = new Set<string>()
      filteredEdges = filteredEdges.filter(e => {
        const key = `${e.source}->${e.target}`
        if (edgeKeys.has(key)) return false
        edgeKeys.add(key)
        return true
      })

    } else if (granularity === "level4") {
      // 2. LEVEL 4: Expand the repeated stack blocks (show first, middle placeholder, last)
      const expandedNodes: ArchNode[] = []
      const expandedEdges: typeof rawEdges = []

      rawNodes.forEach((node) => {
        if (node.is_repeated && node.repeat_count > 1) {
          const totalLayers = node.repeat_count
          const childrenOfStack = rawNodes.filter(c => c.parent === node.id)

          // 1. First Layer (Layer 0)
          expandedNodes.push({
            ...node,
            id: `${node.id}_first`,
            label: `${node.label} (Layer 0)`,
            is_repeated: false,
            children: childrenOfStack.map(c => `${c.id}_first`),
          })

          childrenOfStack.forEach(child => {
            expandedNodes.push({
              ...child,
              id: `${child.id}_first`,
              label: `${child.label} (L0)`,
              parent: `${node.id}_first`,
            })
          })

          // 2. Placeholder
          expandedNodes.push({
            id: `${node.id}_placeholder`,
            type: "generic",
            label: `... (${totalLayers - 2} hidden layers)`,
            description: `Intermediary hidden states matching block dimensions`,
            parameters: [],
            children: [],
            parent: null,
            is_repeated: false,
            repeat_count: 1,
            is_collapsible: false,
            is_collapsed: false,
            metadata: {},
          })

          // 3. Last Layer (Layer N-1)
          expandedNodes.push({
            ...node,
            id: `${node.id}_last`,
            label: `${node.label} (Layer ${totalLayers - 1})`,
            is_repeated: false,
            children: childrenOfStack.map(c => `${c.id}_last`),
          })

          childrenOfStack.forEach(child => {
            expandedNodes.push({
              ...child,
              id: `${child.id}_last`,
              label: `${child.label} (L${totalLayers - 1})`,
              parent: `${node.id}_last`,
            })
          })

          // Connect First Layer to Placeholder, and Placeholder to Last Layer
          expandedEdges.push({
            id: `e-${node.id}-first-placeholder`,
            source: `${node.id}_first`,
            target: `${node.id}_placeholder`,
            label: "",
            animated: true,
            edge_type: "flow",
          })
          expandedEdges.push({
            id: `e-${node.id}-placeholder-last`,
            source: `${node.id}_placeholder`,
            target: `${node.id}_last`,
            label: "",
            animated: true,
            edge_type: "flow",
          })

          // Inner children connections
          const connectVirtualBlock = (suffix: string) => {
            expandedEdges.push({
              id: `e-virtual-stack-attn-${suffix}`,
              source: `${node.id}_${suffix}`,
              target: `attention_${suffix}`,
              label: "",
              animated: false,
              edge_type: "flow",
            })
            // standard connections + residual connections
            const possibleInner = ["attention", "post_attn_norm", "feed_forward", "post_ffn_norm", "attention_norm", "ffn_norm"]
            possibleInner.forEach((src) => {
              const edgesToMatch = rawEdges.filter(e => e.source === src)
              edgesToMatch.forEach(edgeToMatch => {
                if (possibleInner.includes(edgeToMatch.target)) {
                  expandedEdges.push({
                    ...edgeToMatch,
                    id: `${edgeToMatch.id}_${suffix}`,
                    source: `${edgeToMatch.source}_${suffix}`,
                    target: `${edgeToMatch.target}_${suffix}`,
                  })
                }
              })
            })
          }

          connectVirtualBlock("first")
          connectVirtualBlock("last")

        } else if (!node.parent) {
          expandedNodes.push(node)
        } else {
          expandedNodes.push(node)
        }
      })

      // Rewrite edges that point to/from the stack to point to first/last
      rawEdges.forEach((edge) => {
        const srcStack = rawNodes.find(n => n.id === edge.source && n.is_repeated)
        const tgtStack = rawNodes.find(n => n.id === edge.target && n.is_repeated)

        let newSrc = edge.source
        let newTgt = edge.target
        let validEdge = true

        if (srcStack) {
          newSrc = `${edge.source}_last`
        }
        if (tgtStack) {
          newTgt = `${edge.target}_first`
        }

        const isInternalSrc = rawNodes.find(n => n.id === edge.source)?.parent
        const isInternalTgt = rawNodes.find(n => n.id === edge.target)?.parent
        if (isInternalSrc && isInternalTgt && isInternalSrc === isInternalTgt) {
          validEdge = false
        }

        if (validEdge) {
          expandedEdges.push({
            ...edge,
            id: `e-rewritten-${edge.id}`,
            source: newSrc,
            target: newTgt,
          })
        }
      })

      filteredNodes = expandedNodes
      filteredEdges = expandedEdges

    } else {
      // 3. DETAILED & FINE (Standard layouts)
      filteredNodes = rawNodes
      filteredEdges = rawEdges
    }

    // Convert filtered nodes/edges to React Flow components with advanced layouts
    const flowNodes: Node[] = []
    let currentY = 40

    const isEncDec = archType === "encoder_decoder"

    // Layout configuration
    // Left column for Encoder, Right column for Decoder
    const getXPosition = (node: ArchNode) => {
      const isEncoderNode = node.id.includes("encoder") || node.id.includes("input") || (node.parent && node.parent.includes("encoder"))
      const isDecoderNode = node.id.includes("decoder") || node.id.includes("output") || (node.parent && node.parent.includes("decoder"))
      
      if (isEncDec) {
        if (isEncoderNode) {
          // Encoder stack
          if (node.type === "attention" || node.type === "feed_forward" || node.id.includes("attention") || node.id.includes("feed_forward")) {
            return 260 // Branch right inside encoder column
          }
          return 80 // Main encoder trunk
        } else if (isDecoderNode) {
          // Decoder stack
          if (node.type === "attention" || node.type === "feed_forward" || node.id.includes("attention") || node.id.includes("feed_forward")) {
            return 600 // Branch right inside decoder column
          }
          return 420 // Main decoder trunk
        }
      }

      // Single trunk layout (Decoder-only/Encoder-only)
      if (node.type === "attention" || node.type === "feed_forward" || node.id.includes("attention") || node.id.includes("feed_forward")) {
        return 380 // branch to the right for operations
      }
      return 180 // straight vertical trunk
    }

    const topLevel = filteredNodes.filter((n) => !n.parent)
    const children = filteredNodes.filter((n) => n.parent)

    // Layout coordinates
    let encY = 40
    let decY = 40

    topLevel.forEach((node) => {
      const nodeChildren = children.filter((c) => c.parent === node.id)
      const isEncoderNode = node.id.includes("encoder") || node.id.includes("input")

      let y = isEncDec ? (isEncoderNode ? encY : decY) : currentY
      const x = getXPosition(node)

      const isHighlighted = searchQuery
        ? node.label.toLowerCase().includes(searchQuery.toLowerCase()) ||
          node.description.toLowerCase().includes(searchQuery.toLowerCase())
        : false

      flowNodes.push({
        id: node.id,
        type: "architectureNode",
        position: { x, y },
        data: {
          ...node,
          isHighlighted,
          hasChildren: nodeChildren.length > 0,
          showAllParams: granularity === "fine",
        },
        sourcePosition: isEncDec ? (isEncoderNode ? Position.Right : Position.Bottom) : Position.Bottom,
        targetPosition: Position.Top,
      })

      let nextY = y + nodeHeight + gapY

      if (nodeChildren.length > 0) {
        nodeChildren.forEach((child) => {
          const childHighlighted = searchQuery
            ? child.label.toLowerCase().includes(searchQuery.toLowerCase()) ||
              child.description.toLowerCase().includes(searchQuery.toLowerCase())
            : false

          const childX = getXPosition(child)
          const childY = y + (nodeHeight / 2) + 10

          flowNodes.push({
            id: child.id,
            type: "architectureNode",
            position: { x: childX, y: childY },
            data: {
              ...child,
              isHighlighted: childHighlighted,
              hasChildren: false,
              isChild: true,
              showAllParams: granularity === "fine",
            },
            sourcePosition: Position.Bottom,
            targetPosition: Position.Top,
          })

          y += (nodeHeight - 10) + (gapY - 10)
        })
        nextY = y + nodeHeight + gapY
      }

      if (isEncDec) {
        if (isEncoderNode) encY = nextY
        else decY = nextY
      } else {
        currentY = nextY
      }
    })

    // Convert edges
    const flowEdges: Edge[] = filteredEdges.map((edge) => {
      const isResidual = edge.id.includes("residual")
      const isCross = edge.id.includes("cross") || edge.label?.toLowerCase().includes("cross")

      return {
        id: edge.id,
        source: edge.source,
        target: edge.target,
        label: edge.label || undefined,
        animated: edge.animated || isResidual,
        style: {
          stroke: isResidual ? "#71717A" : isCross ? "#8B5CF6" : "#2F2F32",
          strokeWidth: isResidual ? 1.2 : 1.5,
          strokeDasharray: isResidual ? "4 4" : undefined,
        },
        markerEnd: {
          type: MarkerType.ArrowClosed,
          color: isResidual ? "#71717A" : isCross ? "#8B5CF6" : "#2F2F32",
          width: 10,
          height: 10,
        },
        labelStyle: {
          fill: isResidual ? "#52525B" : "#71717A",
          fontSize: 9,
          fontWeight: 400,
          fontFamily: "monospace",
        },
        labelBgStyle: {
          fill: "#0B0B0C",
        },
        labelBgPadding: [4, 2] as [number, number],
        labelBgBorderRadius: 2,
      }
    })

    setNodes(flowNodes)
    setEdges(flowEdges)
  }, [modelData, searchQuery, granularity, setNodes, setEdges])

  const onNodeClick = useCallback(
    (_: React.MouseEvent, node: Node) => {
      const archNode = nodes.find((n) => n.id === node.id)?.data as unknown as ArchNode
      if (archNode) setSelectedNode(archNode)
    },
    [nodes, setSelectedNode]
  )

  if (!modelData) return null

  return (
    <div className="h-full w-full flex flex-col relative bg-[#0B0B0C]">
      {/* Top search & toggles */}
      <div className="p-3 border-b border-[#1F1F22] flex flex-col sm:flex-row items-stretch sm:items-center justify-between gap-3 shrink-0 bg-[#0B0B0C] z-10 font-mono">
        <div className="relative w-full sm:w-64">
          <Search className="absolute left-2.5 top-1/2 -translate-y-1/2 w-3.5 h-3.5 text-zinc-500" />
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search nodes..."
            className="w-full bg-zinc-950 border border-[#1F1F22] rounded pl-8 pr-3 py-1.5 text-xs focus:outline-none focus:border-zinc-700"
          />
        </div>

        {/* Granularity Toggles */}
        <div className="flex items-center gap-1 border border-[#1F1F22] p-0.5 rounded bg-zinc-950/40">
          {(["block", "detailed", "fine", "level4"] as const).map((level) => (
            <button
              key={level}
              onClick={() => setGranularity(level)}
              className={`px-2.5 py-1 text-[10px] uppercase font-semibold rounded transition-all ${
                granularity === level
                  ? "bg-zinc-900 border border-[#2F2F32] text-white"
                  : "text-zinc-500 hover:text-zinc-300"
              }`}
            >
              {level === "level4" ? "level 4" : level}
            </button>
          ))}
        </div>
      </div>

      {/* Canvas */}
      <div className="flex-1 w-full min-h-0 relative">
        <ReactFlow
          nodes={nodes}
          edges={edges}
          onNodesChange={onNodesChange}
          onEdgesChange={onEdgesChange}
          onNodeClick={onNodeClick}
          nodeTypes={nodeTypes}
          fitView
          fitViewOptions={{ padding: 0.2 }}
          minZoom={0.1}
          maxZoom={2}
          colorMode="dark"
          proOptions={{ hideAttribution: true }}
        >
          <Background
            variant={BackgroundVariant.Dots}
            gap={20}
            size={1}
            color="#1F1F22"
          />
          <Controls
            showInteractive={false}
            className="!shadow-none !border-[#1F1F22] !bg-[#0E0E10] [&>button]:!bg-[#0E0E10] [&>button]:!border-t [&>button]:!border-[#1F1F22] [&>button]:hover:!bg-zinc-900 [&_svg]:!fill-zinc-400"
          />
          <MiniMap
            nodeColor="#1F1F22"
            maskColor="rgba(11, 11, 12, 0.9)"
            className="!rounded-md !border-[#1F1F22] !bg-[#0E0E10]"
          />
        </ReactFlow>
      </div>
    </div>
  )
}
