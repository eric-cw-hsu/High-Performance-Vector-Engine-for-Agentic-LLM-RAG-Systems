package service

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"omniagent-core/internal/mcp"
	"os/exec"
	"sync"
	"time"
)

type MCPClientService interface {
	GetCachedTools() []mcp.ToolDefinition
	CallTool(toolName string, arguments json.RawMessage) (json.RawMessage, error)
	Close()
}

type mcpClientService struct {
	cmd          *exec.Cmd
	stdinPipe    io.WriteCloser
	stdoutCloser io.ReadCloser
	scanner      *bufio.Scanner

	// Concurrency & Cache protection
	mu          sync.RWMutex
	cachedTools []mcp.ToolDefinition

	// Track async JSON-RPC requests (simplified single-flight for single process)
	rpcMu sync.Mutex
}

func NewMCPClientService(binaryPath string) (MCPClientService, error) {
	// Spawn the child process
	cmd := exec.Command(binaryPath)

	stdinPipe, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}

	stdoutPipe, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}

	if err := cmd.Start(); err != nil {
		return nil, err
	}

	client := &mcpClientService{
		cmd:          cmd,
		stdinPipe:    stdinPipe,
		stdoutCloser: stdoutPipe,
		scanner:      bufio.NewScanner(stdoutPipe),
	}

	// Initialization Phase: Load and Cache the tools immediately to reduce runtime IO overhead
	if err := client.initializeCache(); err != nil {
		client.Close()
		return nil, fmt.Errorf("failed to initialize mcp tool cache: %w", err)
	}

	return client, nil
}

func (c *mcpClientService) initializeCache() error {
	c.mu.Lock()
	defer c.mu.Unlock()

	// Construct standard JSON-RPC 2.0 list request
	req := mcp.Request{
		JSONRPC: "2.0",
		Method:  "tools/list",
		ID:      "init_cache",
	}
	bytes, _ := json.Marshal(req)

	// Write to child process via OS Pipe
	_, err := fmt.Fprintln(c.stdinPipe, string(bytes))
	if err != nil {
		return err
	}

	// Read the direct response from the pipe scanner
	if c.scanner.Scan() {
		var res mcp.Response
		if err := json.Unmarshal(c.scanner.Bytes(), &res); err != nil {
			return err
		}
		if res.Error != nil {
			return errors.New(res.Error.Message)
		}

		// Parse the structured tools array from JSON-RPC result
		var resultData map[string][]mcp.ToolDefinition
		resBytes, _ := json.Marshal(res.Result)
		if err := json.Unmarshal(resBytes, &resultData); err != nil {
			return err
		}

		c.cachedTools = resultData["tools"]
		return nil
	}

	return errors.New("no response received during mcp cache init")
}

func (c *mcpClientService) GetCachedTools() []mcp.ToolDefinition {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.cachedTools
}

func (c *mcpClientService) CallTool(toolName string, arguments json.RawMessage) (json.RawMessage, error) {
	// Lock the channel to prevent interleaved JSON-RPC messages over the shared Stdio pipe
	c.rpcMu.Lock()
	defer c.rpcMu.Unlock()

	callParams := mcp.CallToolParams{
		Name:      toolName,
		Arguments: arguments,
	}
	paramsBytes, _ := json.Marshal(callParams)

	req := mcp.Request{
		JSONRPC: "2.0",
		Method:  "tools/call",
		Params:  paramsBytes,
		ID:      time.Now().UnixNano(), // Generate unique correlation ID
	}
	bytes, _ := json.Marshal(req)

	// Dispatch command over pipe
	_, err := fmt.Fprintln(c.stdinPipe, string(bytes))
	if err != nil {
		return nil, err
	}

	// Capture response back from OS pipe
	if c.scanner.Scan() {
		var res mcp.Response
		if err := json.Unmarshal(c.scanner.Bytes(), &res); err != nil {
			return nil, err
		}
		if res.Error != nil {
			return nil, fmt.Errorf("rpc error [%d]: %s", res.Error.Code, res.Error.Message)
		}

		resultBytes, _ := json.Marshal(res.Result)
		return resultBytes, nil
	}

	return nil, errors.New("pipe connection disconnected during invocation")
}

func (c *mcpClientService) Close() {
	if c.stdinPipe != nil {
		c.stdinPipe.Close()
	}
	if c.stdoutCloser != nil {
		c.stdoutCloser.Close()
	}
	if c.cmd != nil && c.cmd.Process != nil {
		// Production enforcement: Hard kill the child process to prevent zombie/orphan OS processes
		_ = c.cmd.Process.Kill()
	}
}
