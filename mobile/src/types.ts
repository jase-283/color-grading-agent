export interface StyleCard {
  id: string;
  slug: string;
  name: string;
  category: string;
  description: string;
  scene_tags: string[];
  lighting_tags: string[];
  sample_image_url: string | null;
  base_params: Record<string, any>;
  is_builtin: boolean;
}

export interface ContextPruningMetrics {
  prompt_tokens?: number;
  completion_tokens?: number;
  raw_estimated_tokens: number;
  pruned_estimated_tokens: number;
  saved_tokens: number;
  saved_ratio: number;
  active_images_count: number;
  pruned_images_count: number;
}

export interface CheckpointItem {
  id: string;
  checkpoint_id?: string;
  session_id?: string;
  version_num: number;
  trigger_type?: string;
  user_instruction?: string | null;
  matched_style_name?: string | null;
  finished_image_url: string | null;
  preview_image_url: string | null;
  lut_cube_url: string | null;
  params: Record<string, any>;
  param_diff: Record<string, any>;
  agent_summary?: string;
  token_metrics?: ContextPruningMetrics;
}

export interface HarnessSSEEvent {
  event:
    | "session_started"
    | "context_pruned"
    | "agent_thinking"
    | "tool_called"
    | "tool_result"
    | "subagent_started"
    | "subagent_finished"
    | "checkpoint_saved"
    | "memory_updated"
    | "agent_completed"
    | "error";
  step: number;
  data: Record<string, any>;
  timestamp: string;
}

export interface SessionDetail {
  session_id: string;
  user_id: string;
  status: string;
  original_image_url: string;
  matched_style_id: string | null;
  matched_style_name: string | null;
  latest_checkpoint: CheckpointItem | null;
  checkpoints: CheckpointItem[];
}

export interface AestheticMemoryItem {
  id: string;
  rule_summary: string;
  preferred_tags: string[];
  param_tendencies: Record<string, string>;
  source_instruction: string;
  confidence: number;
}
