import type { Metadata } from "next"
import { ThemeProvider } from "@/components/theme-provider"
import "./globals.css"

export const metadata: Metadata = {
  title: "AI Model Explorer — Understand Any HuggingFace Model Visually",
  description:
    "Interactive architecture visualization, AI-powered analysis, and hardware estimation for any HuggingFace model. Paste a model repo and explore its architecture.",
  keywords: [
    "HuggingFace",
    "AI Model",
    "Architecture Visualization",
    "Transformer",
    "LLM",
    "Machine Learning",
    "Model Explorer",
  ],
}

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode
}>) {
  return (
    <html lang="en" className="dark">
      <head>
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
      </head>
      <body className="antialiased">
        <ThemeProvider>
          {children}
        </ThemeProvider>
      </body>
    </html>
  )
}
