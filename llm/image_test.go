package llm

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestImageBlockAnthropicShape(t *testing.T) {
	b, err := json.Marshal(ImageBlock("image/png", "aGVsbG8="))
	if err != nil {
		t.Fatal(err)
	}
	want := `"type":"image"`
	if !strings.Contains(string(b), want) || !strings.Contains(string(b), `"media_type":"image/png"`) || !strings.Contains(string(b), `"data":"aGVsbG8="`) {
		t.Fatalf("image block JSON = %s", b)
	}
}

func TestOpenAIChatToolResultCarriesImage(t *testing.T) {
	msgs := []Message{{Role: RoleUser, Content: []ContentBlock{{
		Type: BlockToolResult, ToolUseID: "call_1",
		Content: []ContentBlock{TextBlock("workspace screenshot"), ImageBlock("image/png", "aGVsbG8=")},
	}}}}
	out := toOpenAIMessages("", msgs)
	if len(out) != 2 || out[0].Role != "tool" || out[1].Role != "user" {
		t.Fatalf("messages = %#v, want tool followed by image user message", out)
	}
	b, err := json.Marshal(out[1])
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(b), `"type":"image_url"`) || !strings.Contains(string(b), `data:image/png;base64,aGVsbG8=`) {
		t.Fatalf("vision message JSON = %s", b)
	}
}

func TestOpenAIResponsesToolResultCarriesImage(t *testing.T) {
	msgs := []Message{{Role: RoleUser, Content: []ContentBlock{{
		Type: BlockToolResult, ToolUseID: "call_1",
		Content: []ContentBlock{ImageBlock("image/jpeg", "aGVsbG8=")},
	}}}}
	out := toResponsesInput(msgs)
	if len(out) != 2 || out[0].Type != "function_call_output" || out[1].Role != "user" {
		t.Fatalf("responses input = %#v", out)
	}
	b, err := json.Marshal(out[1])
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(b), `"type":"input_image"`) || !strings.Contains(string(b), `data:image/jpeg;base64,aGVsbG8=`) {
		t.Fatalf("responses vision JSON = %s", b)
	}
}
