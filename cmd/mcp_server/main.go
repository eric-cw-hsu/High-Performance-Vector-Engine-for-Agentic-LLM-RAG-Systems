package main

import (
	"log"
	"omniagent-core/internal/mcp"
	"os"
)

func main() {
	// Redirect internal logs to Stderr because Stdout is strictly reserved
	// for handling structured JSON-RPC 2.0 communication over the OS Pipe.
	log.SetOutput(os.Stderr)
	log.Println("🤖 Local MCP Tooling Server initiated via Stdio Pipe transport layer...")

	server := mcp.NewMCPServer()
	server.Start()
}
