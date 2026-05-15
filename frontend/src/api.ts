import type {
  ChatResponse,
  ConversationPayload,
  DocumentRecord,
  Message,
  Session,
  StreamEvent
} from "./types";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000";

type Envelope<T> = { data: T };

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers: {
      ...(init?.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
      ...init?.headers
    }
  });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(detail || `Request failed with ${response.status}`);
  }
  const payload = (await response.json()) as Envelope<T>;
  return payload.data;
}

export function createSession(visitorId?: string): Promise<Session> {
  return request<Session>("/api/chat/sessions", {
    method: "POST",
    body: JSON.stringify({ visitor_id: visitorId ?? null })
  });
}

export function listMessages(sessionId: string): Promise<Message[]> {
  return request<Message[]>(`/api/chat/sessions/${sessionId}/messages`);
}

export function sendMessage(sessionId: string, content: string): Promise<ChatResponse> {
  return request<ChatResponse>(`/api/chat/sessions/${sessionId}/messages`, {
    method: "POST",
    body: JSON.stringify({ content, stream: false })
  });
}

export async function sendMessageStream(
  sessionId: string,
  content: string,
  onEvent: (event: StreamEvent) => void
): Promise<void> {
  const response = await fetch(`${API_BASE_URL}/api/chat/sessions/${sessionId}/messages`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ content, stream: true })
  });
  if (!response.ok || !response.body) {
    throw new Error(await response.text());
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() ?? "";
    for (const part of parts) {
      const parsed = parseSse(part);
      if (parsed) onEvent(parsed);
    }
  }
}

export function submitFeedback(
  sessionId: string,
  messageId: string,
  rating: "positive" | "negative" | "neutral",
  comment?: string
) {
  return request(`/api/chat/sessions/${sessionId}/feedback`, {
    method: "POST",
    body: JSON.stringify({ message_id: messageId, rating, comment })
  });
}

export function uploadDocument(file: File): Promise<DocumentRecord> {
  const form = new FormData();
  form.append("file", file);
  return request<DocumentRecord>("/api/admin/knowledge/documents", {
    method: "POST",
    body: form
  });
}

export function listDocuments(): Promise<DocumentRecord[]> {
  return request<DocumentRecord[]>("/api/admin/knowledge/documents");
}

export function reindexDocument(documentId: string): Promise<DocumentRecord> {
  return request<DocumentRecord>(`/api/admin/knowledge/documents/${documentId}/reindex`, {
    method: "POST"
  });
}

export function deleteDocument(documentId: string): Promise<{ deleted: boolean }> {
  return request<{ deleted: boolean }>(`/api/admin/knowledge/documents/${documentId}`, {
    method: "DELETE"
  });
}

export function listConversations(): Promise<ConversationPayload> {
  return request<ConversationPayload>("/api/admin/conversations");
}

export function markHandoff(sessionId: string, reason = "manual"): Promise<unknown> {
  return request(`/api/admin/conversations/${sessionId}/handoff`, {
    method: "POST",
    body: JSON.stringify({ reason })
  });
}

export function agentReply(sessionId: string, content: string): Promise<Message> {
  return request<Message>(`/api/admin/conversations/${sessionId}/agent-reply`, {
    method: "POST",
    body: JSON.stringify({ content })
  });
}

function parseSse(raw: string): StreamEvent | null {
  const eventLine = raw.split("\n").find((line) => line.startsWith("event:"));
  const dataLine = raw.split("\n").find((line) => line.startsWith("data:"));
  if (!eventLine || !dataLine) return null;
  const event = eventLine.replace("event:", "").trim() as StreamEvent["event"];
  const data = JSON.parse(dataLine.replace("data:", "").trim());
  if (event === "metadata" || event === "token" || event === "done") {
    return { event, data } as StreamEvent;
  }
  return null;
}
