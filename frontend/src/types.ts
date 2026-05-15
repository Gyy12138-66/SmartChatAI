export type Citation = {
  document_id: string;
  chunk_id: string;
  title: string;
  score: number;
  snippet: string;
};

export type Session = {
  id: string;
  visitor_id?: string | null;
  status: string;
  created_at: string;
  updated_at: string;
};

export type Message = {
  id: string;
  session_id: string;
  role: "user" | "assistant";
  content: string;
  citations: Citation[];
  created_at: string;
};

export type ChatResponse = {
  session: Session;
  user_message: Message;
  assistant_message: Message;
  citations: Citation[];
  handoff: boolean;
  handoff_reason: string | null;
  confidence: number;
};

export type DocumentRecord = {
  id: string;
  filename: string;
  content_type: string;
  path: string;
  status: string;
  error?: string | null;
  created_at: string;
  updated_at: string;
};

export type HandoffTicket = {
  id: string;
  session_id: string;
  reason: string;
  status: string;
  created_at: string;
  resolved_at?: string | null;
};

export type ConversationPayload = {
  sessions: Session[];
  handoffs: HandoffTicket[];
};

export type StreamEvent =
  | { event: "metadata"; data: Partial<ChatResponse> & { citations?: Citation[] } }
  | { event: "token"; data: { content: string } }
  | { event: "done"; data: Partial<ChatResponse> & { citations?: Citation[] } };
