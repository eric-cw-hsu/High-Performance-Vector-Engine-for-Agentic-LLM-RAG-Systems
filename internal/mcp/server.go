package mcp

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"strings"
)

type MCPServer struct {
	scanner *bufio.Scanner
}

func NewMCPServer() *MCPServer {
	return &MCPServer{
		scanner: bufio.NewScanner(os.Stdin),
	}
}

// Start opens the infinite loop listening to the Stdio Pipe connection
func (s *MCPServer) Start() {
	// Read line-by-line from the parent process pipe input stream
	for s.scanner.Scan() {
		line := s.scanner.Bytes()
		var req Request
		if err := json.Unmarshal(line, &req); err != nil {
			s.sendError(nil, -32700, "Parse error")
			continue
		}
		s.handleRequest(&req)
	}
}

func (s *MCPServer) handleRequest(req *Request) {
	switch req.Method {
	case "tools/list":
		s.handleListTools(req.ID)
	case "tools/call":
		s.handleCallTool(req.ID, req.Params)
	default:
		s.sendError(req.ID, -32601, "Method not found")
	}
}

// handleListTools advertises our two specific tools to the client cache
func (s *MCPServer) handleListTools(id interface{}) {
	tools := []ToolDefinition{
		{
			Name:        "fetch_system_status",
			Description: "Retrieves real-time node operational metrics like CPU, Memory, and Disk usage.",
			InputSchema: map[string]interface{}{"type": "object", "properties": map[string]interface{}{}},
		},
		{
			Name:        "execute_service_action",
			Description: "Executes management operations (restart, flush_cache) on designated local components.",
			InputSchema: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"service_name": map[string]string{"type": "string"},
					"action":       map[string]string{"type": "string"},
				},
				"required": []string{"service_name", "action"},
			},
		},
	}

	s.sendResponse(id, map[string]interface{}{"tools": tools})
}

func (s *MCPServer) handleCallTool(id interface{}, paramsBlob json.RawMessage) {
	var params CallToolParams
	if err := json.Unmarshal(paramsBlob, &params); err != nil {
		s.sendError(id, -32602, "Invalid params")
		return
	}

	switch params.Name {
	case "fetch_system_status":
		// Mock physical machine sensor outputs
		metrics := map[string]interface{}{
			"status":      "HEALTHY",
			"cpu_usage":   "24.5%",
			"memory_used": "4.2GB",
			"memory_free": "11.8GB",
		}
		s.sendResponse(id, metrics)

	case "execute_service_action":
		var args map[string]string
		if err := json.Unmarshal(params.Arguments, &args); err != nil {
			s.sendError(id, -32602, "Invalid arguments format")
			return
		}

		serviceName := args["service_name"]
		action := args["action"]

		// Production Security Defense: Establish strict validation whitelist
		// Prevents LLM hallucinations from accidentally destroying core databases
		allowedServices := map[string]bool{"omni-worker": true, "cache-node": true}
		if !allowedServices[strings.ToLower(serviceName)] {
			s.sendResponse(id, map[string]interface{}{
				"success": false,
				"message": fmt.Sprintf("Security Violation: Action denied. Target component '%s' is restricted or unauthorized.", serviceName),
			})
			return
		}

		s.sendResponse(id, map[string]interface{}{
			"success": true,
			"message": fmt.Sprintf("Operation '%s' completed successfully on component '%s'.", action, serviceName),
		})

	default:
		s.sendError(id, -32601, "Tool not found")
	}
}

func (s *MCPServer) sendResponse(id interface{}, result interface{}) {
	res := Response{
		JSONRPC: "2.0",
		Result:  result,
		ID:      id,
	}
	bytes, _ := json.Marshal(res)
	// Write explicitly to Stdout to pass message down the OS pipe to parent process
	fmt.Println(string(bytes))
}

func (s *MCPServer) sendError(id interface{}, code int, message string) {
	res := Response{
		JSONRPC: "2.0",
		Error:   &RPCError{Code: code, Message: message},
		ID:      id,
	}
	bytes, _ := json.Marshal(res)
	fmt.Println(string(bytes))
}
