"use client"

import { useState, useRef, useEffect } from "react"
import { api } from "@/lib/api"
import { useModelStore } from "@/store/model-store"
import { Send, Bot, User, Loader2, Sparkles, MessageSquare } from "lucide-react"
import { cn } from "@/lib/utils"

interface Message {
  role: "user" | "assistant"
  content: string
}

const SUGGESTED_QUESTIONS = [
  "Explain the architecture in simple terms",
  "Why does this model use GQA?",
  "Can this run on an RTX 4090?",
  "What tasks is this model best for?",
]

export default function CopilotPanel({ repoId }: { repoId: string }) {
  const { modelData } = useModelStore()
  const [messages, setMessages] = useState<Message[]>([])
  const [input, setInput] = useState("")
  const [isLoading, setIsLoading] = useState(false)
  const scrollRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    scrollToBottom()
  }, [messages])

  const scrollToBottom = () => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight
    }
  }

  const sendMessage = async (content?: string) => {
    const text = content || input.trim()
    if (!text || isLoading) return

    const userMessage: Message = { role: "user", content: text }
    const newMessages = [...messages, userMessage]
    setMessages(newMessages)
    setInput("")
    setIsLoading(true)

    try {
      const response = await api.copilot(
        repoId,
        newMessages.map((m) => ({ role: m.role, content: m.content })),
        modelData?.config.raw_config
      )
      setMessages([...newMessages, { role: "assistant", content: response.response }])
    } catch (e: unknown) {
      setMessages([
        ...newMessages,
        {
          role: "assistant",
          content: `Error: ${e instanceof Error ? e.message : "Unknown error"}. Check config key.`,
        },
      ])
    } finally {
      setIsLoading(false)
    }
  }

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault()
      sendMessage()
    }
  }

  return (
    <div className="h-full flex flex-col bg-[#0B0B0C]">
      {/* Header */}
      <div className="p-4 border-b border-[#1F1F22] shrink-0">
        <h2 className="text-xs font-semibold font-mono flex items-center gap-1.5">
          <MessageSquare className="w-3.5 h-3.5 text-zinc-400" />
          AI Copilot
        </h2>
        <p className="text-[10px] text-zinc-500 font-mono mt-0.5">
          Ask details about {modelData?.metadata.model_name || repoId}
        </p>
      </div>

      {/* Message history */}
      <div ref={scrollRef} className="flex-1 overflow-y-auto p-4 space-y-4 min-h-0">
        {messages.length === 0 ? (
          <div className="flex flex-col items-center justify-center h-full gap-4 font-mono text-center">
            <span className="text-[11px] text-zinc-600 uppercase">Suggested questions</span>
            <div className="w-full max-w-xs space-y-1">
              {SUGGESTED_QUESTIONS.map((q, i) => (
                <button
                  key={i}
                  onClick={() => sendMessage(q)}
                  className="w-full text-left px-3 py-2 rounded border border-[#1F1F22] bg-zinc-950/40 text-xs text-zinc-500 hover:text-zinc-300 transition-colors"
                >
                  {q}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="space-y-4">
            {messages.map((msg, i) => (
              <div
                key={i}
                className={cn(
                  "flex flex-col gap-1 text-xs font-mono",
                  msg.role === "user" ? "items-end" : "items-start"
                )}
              >
                <span className="text-[9px] text-zinc-600 uppercase tracking-tight">
                  {msg.role === "user" ? "user" : "assistant"}
                </span>
                <div
                  className={cn(
                    "max-w-[90%] rounded-md px-3.5 py-2.5 leading-relaxed border",
                    msg.role === "user"
                      ? "bg-zinc-900 border-[#2F2F32] text-white"
                      : "bg-zinc-950/50 border-[#1F1F22] text-zinc-400"
                  )}
                >
                  <p className="whitespace-pre-wrap">{msg.content}</p>
                </div>
              </div>
            ))}

            {isLoading && (
              <div className="flex items-center gap-1.5 text-[10px] font-mono text-zinc-600">
                <Loader2 className="w-3 h-3 animate-spin" />
                <span>generating...</span>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Input */}
      <div className="p-4 border-t border-[#1F1F22] bg-[#0E0E10] shrink-0">
        <div className="flex items-center bg-zinc-950 border border-[#1F1F22] focus-within:border-zinc-700 rounded-md overflow-hidden">
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Type a message..."
            disabled={isLoading}
            className="flex-1 bg-transparent text-xs font-mono text-zinc-200 placeholder:text-zinc-700 px-3 py-2.5 focus:outline-none"
          />
          <button
            onClick={() => sendMessage()}
            disabled={!input.trim() || isLoading}
            className="p-2 mr-1 rounded text-zinc-400 hover:text-white disabled:opacity-30"
          >
            <Send className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>
    </div>
  )
}
