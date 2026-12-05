export interface RunInfo {
  id: string;
  path: string;
  rel?: string;
  task: string;
  status: string | null;
  started_at: string | null;
  finished_at: string | null;
  duration_seconds?: number | null;
  dataset_root: string | null;
  dataset_yaml?: string | null;
  dataset_sha?: string | null;
  split_fingerprint?: string | null;
  params: number | null;
  act: Record<string, number>;
  best_sha256?: string | null;
  has_weights?: boolean;
  weights_path?: string | null;
  git: Record<string, unknown> | null;
  packages: Record<string, unknown>;
  train_metrics: Record<string, number>;
  val_profiles: string[];
  export_files: string[];
  tags?: Record<string, unknown>;
}

export interface RunGroup {
  id: string;
  dataset_root: string;
  dataset_sha?: string | null;
  split_fingerprint?: string | null;
  task?: string;
  compatible: boolean;
  issues: string[];
  runs: RunInfo[];
}

export interface ValJob {
  id: string;
  status: string;
  created?: string;
  started?: string | null;
  finished?: string | null;
  config?: string;
  out?: string;
  error?: string;
  result?: string;
  log?: string[];
}

export interface ValPreflight {
  ok: boolean;
  code: number;
  config: Record<string, unknown>;
  stdout?: string;
  stderr?: string;
  error?: string;
}

export interface TrainJob {
  id: string;
  status: string;
  created?: string;
  started?: string | null;
  finished?: string | null;
  config?: string;
  run_dir?: string;
  error?: string;
  returncode?: number;
  log?: string[];
}

export interface TrainPreflight {
  ok: boolean;
  code: number;
  config: Record<string, unknown>;
  stdout?: string;
  stderr?: string;
  error?: string;
}

export interface ModelInfo { path: string; name: string; kind: string; size: number; source?: string; }
export interface ExportInfo {
  run: string; run_path: string; format: string | null; status: string | null;
  artifact: string | null; artifact_name: string | null; kind: string | null;
  size: number | null; sha256: string | null; meta_path: string; error: string | null;
}
export interface DataItem { path: string; name: string; kind: string; size: number; }

export interface DataField {
  name: string;
  label: string;
  type: "text" | "path" | "float" | "int" | "bool" | "select";
  default: string | number | boolean;
  required?: boolean;
  help?: string;
  options?: { value: string; label: string }[];
}
export interface DataOperation {
  id: string;
  label: string;
  group: string;
  description: string;
  fields: DataField[];
}
export interface DataJob {
  id: string;
  op: string;
  label: string;
  status: string;
  created?: number;
  started?: number;
  finished?: number;
  error?: string;
  result?: {
    message?: string;
    stats?: Record<string, unknown>;
    preview?: { name: string; path: string; url: string; boxes?: number }[];
    outputs?: { path: string; name: string; size: number; image: boolean; url: string }[];
  };
  log?: string[];
}
export interface BrowseEntry {
  path: string;
  parent: string;
  dirs: { name: string; path: string }[];
  files: { name: string; path: string }[];
  images: number;
  labels: number;
}
export interface Overview { runs: number; groups: number; models: number; exports: number; val_results: number; data: number; }
export interface FileInfo { name: string; path: string; url: string; is_image: boolean; }
export interface ValModel { run: string; model: string; status: string; params: number | null; "mAP50-95": string; mAP50: string; precision: string; recall: string; infer_ms: string; error: string; save_dir: string; files?: FileInfo[]; }
export interface ValGroup { id: string; dataset: string; data_config: string; models: ValModel[]; comparison_files?: FileInfo[]; }
export interface ValResult { out: string; status: string; mode: string; profile: string; groups: ValGroup[]; models_ok?: number; models_total?: number; }
