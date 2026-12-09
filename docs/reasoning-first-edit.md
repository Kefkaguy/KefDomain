# First bounded local reasoning edit

Source baseline: contributor's run-t1gwycu6 report. Five image points from Molmo grounded to five distinct crowns (tree IDs 11, 31, 25, 63, 13), 5/5 hit rate for this single task. Blender measured surface positions, world normals and camera optical-axis depth. This is not a general perception accuracy benchmark.

Next experiment: Qwen3 8B Q4_K_M through Ollama local chat API. This is a configurable initial baseline, not a claim of best model. Run sequentially after the Molmo process exits; keep_alive=0 requests model unload. No arbitrary AI-generated code execution. JSON schema restricts proposed changes to tree_count and relief; PlanetSpec and bounded scatter validate them before generating a full spec. All other fields are preserved. The explicit acceptance test checks a user request for 100 trees and 0.08 relief. No semantic accuracy claim beyond this test; no autonomous multi-step correction, external-reference reconstruction or MCP integration yet. A separate Blender invocation consumes the accepted spec and preserves original output. Local runtime verification pending.

References: https://ollama.com/library/qwen3/tags and https://docs.ollama.com/api/chat
