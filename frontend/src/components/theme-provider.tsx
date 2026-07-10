"use client"

import * as React from "react"

export function ThemeProvider({
  children,
  ...props
}: {
  children: React.ReactNode
  [key: string]: any
}) {
  // Since we are dark-mode only, we can just ensure 'dark' class is on HTML,
  // but it's already set on html body by default. We just return children.
  return <>{children}</>
}
