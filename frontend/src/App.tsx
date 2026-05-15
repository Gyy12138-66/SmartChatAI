import { useEffect, useMemo, useState } from "react";
import {
  Bot,
  CheckCircle2,
  FileText,
  Hand,
  MessageSquare,
  RefreshCw,
  Send,
  ThumbsDown,
  ThumbsUp,
  Trash2,
  Upload,
  UserRound
} from "lucide-react";
import {
  agentReply,
  createSession,
  deleteDocument,
  listConversations,
  listDocuments,
  listMessages,
  markHandoff,
  reindexDocument,
  sendMessageStream,
  submitFeedback,
  uploadDocument
} from "./api";
import type { Citation, ConversationPayload, DocumentRecord, Message, Session } from "./types";

type Tab = "chat" | "admin";

export function App() {
  const [tab, setTab] = useState<Tab>("chat");

  return (
    <main className="shell">
      <aside className="nav">
        <div className="brand">
          <Bot size={24} />
          <span>RAG Support</span>
        </div>
        <button className={tab === "chat" ? "active" : ""} onClick={() => setTab("chat")}>
          <MessageSquare size={18} />
          Chat
        </button>
        <button className={tab === "admin" ? "active" : ""} onClick={() => setTab("admin")}>
          <FileText size={18} />
          Admin
        </button>
      </aside>
      <section className="workspace">{tab === "chat" ? <ChatPanel /> : <AdminPanel />}</section>
    </main>
  );
}

function ChatPanel() {
  const [session, setSession] = useState<Session | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [draft, setDraft] = useState("");
  const [pending, setPending] = useState(false);
  const [streamingText, setStreamingText] = useState("");
  const [streamCitations, setStreamCitations] = useState<Citation[]>([]);
  const [status, setStatus] = useState("Ready");

  useEffect(() => {
    createSession()
      .then((created) => {
        setSession(created);
        return listMessages(created.id);
      })
      .then(setMessages)
      .catch((error) => setStatus(error.message));
  }, []);

  async function handleSend() {
    if (!session || !draft.trim() || pending) return;
    const content = draft.trim();
    setDraft("");
    setPending(true);
    setStreamingText("");
    setStreamCitations([]);
    setMessages((current) => [
      ...current,
      {
        id: crypto.randomUUID(),
        session_id: session.id,
        role: "user",
        content,
        citations: [],
        created_at: new Date().toISOString()
      }
    ]);
    try {
      await sendMessageStream(session.id, content, (event) => {
        if (event.event === "metadata") {
          setStreamCitations(event.data.citations ?? []);
          setStatus(event.data.handoff ? "Human handoff" : "Answering");
        }
        if (event.event === "token") {
          setStreamingText((current) => current + event.data.content);
        }
        if (event.event === "done") {
          setStatus(event.data.handoff ? "Routed to human" : "Answered");
        }
      });
      const refreshed = await listMessages(session.id);
      setMessages(refreshed);
      setStreamingText("");
    } catch (error) {
      setStatus(error instanceof Error ? error.message : "Request failed");
    } finally {
      setPending(false);
    }
  }

  async function handleFeedback(messageId: string, rating: "positive" | "negative") {
    if (!session) return;
    await submitFeedback(session.id, messageId, rating);
    setStatus(rating === "positive" ? "Positive feedback saved" : "Negative feedback saved");
  }

  return (
    <div className="chat-layout">
      <header className="toolbar">
        <div>
          <h1>Customer Chat</h1>
          <p>{session ? `Session ${shortId(session.id)}` : "Starting session"}</p>
        </div>
        <span className={`status ${status.toLowerCase().replaceAll(" ", "-")}`}>{status}</span>
      </header>

      <div className="message-list">
        {messages.length === 0 && (
          <div className="empty-state">
            <Bot size={28} />
            <span>Ask a product, policy, or support question.</span>
          </div>
        )}
        {messages.map((message) => (
          <article className={`message ${message.role}`} key={message.id}>
            <div className="avatar">{message.role === "user" ? <UserRound /> : <Bot />}</div>
            <div className="bubble">
              <p>{message.content}</p>
              {message.citations?.length > 0 && <Citations citations={message.citations} />}
              {message.role === "assistant" && (
                <div className="feedback">
                  <button title="Helpful" onClick={() => handleFeedback(message.id, "positive")}>
                    <ThumbsUp size={16} />
                  </button>
                  <button title="Not helpful" onClick={() => handleFeedback(message.id, "negative")}>
                    <ThumbsDown size={16} />
                  </button>
                </div>
              )}
            </div>
          </article>
        ))}
        {pending && streamingText && (
          <article className="message assistant">
            <div className="avatar">
              <Bot />
            </div>
            <div className="bubble">
              <p>{streamingText}</p>
              {streamCitations.length > 0 && <Citations citations={streamCitations} />}
            </div>
          </article>
        )}
      </div>

      <footer className="composer">
        <textarea
          value={draft}
          placeholder="Type a customer question..."
          onChange={(event) => setDraft(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.shiftKey) {
              event.preventDefault();
              handleSend();
            }
          }}
        />
        <button title="Send" onClick={handleSend} disabled={!draft.trim() || pending || !session}>
          <Send size={20} />
        </button>
      </footer>
    </div>
  );
}

function AdminPanel() {
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [conversations, setConversations] = useState<ConversationPayload>({
    sessions: [],
    handoffs: []
  });
  const [selectedSessionId, setSelectedSessionId] = useState<string | null>(null);
  const [agentDraft, setAgentDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("Ready");

  const selectedSession = useMemo(
    () => conversations.sessions.find((item) => item.id === selectedSessionId) ?? null,
    [conversations.sessions, selectedSessionId]
  );

  async function refresh() {
    setBusy(true);
    try {
      const [docs, convos] = await Promise.all([listDocuments(), listConversations()]);
      setDocuments(docs);
      setConversations(convos);
      setNotice("Synced");
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "Sync failed");
    } finally {
      setBusy(false);
    }
  }

  useEffect(() => {
    refresh();
  }, []);

  async function handleUpload(file: File | null) {
    if (!file) return;
    setBusy(true);
    try {
      await uploadDocument(file);
      await refresh();
      setNotice("Document indexed");
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "Upload failed");
    } finally {
      setBusy(false);
    }
  }

  async function handleAgentReply() {
    if (!selectedSession || !agentDraft.trim()) return;
    await agentReply(selectedSession.id, agentDraft.trim());
    setAgentDraft("");
    await refresh();
    setNotice("Reply sent");
  }

  return (
    <div className="admin-layout">
      <header className="toolbar">
        <div>
          <h1>Operations Console</h1>
          <p>Knowledge, conversations, handoff queue</p>
        </div>
        <button className="icon-button" title="Refresh" onClick={refresh} disabled={busy}>
          <RefreshCw size={18} />
        </button>
      </header>

      <section className="admin-grid">
        <div className="panel">
          <div className="panel-header">
            <h2>Knowledge</h2>
            <label className="upload-button">
              <Upload size={16} />
              Upload
              <input
                type="file"
                accept=".txt,.md,.markdown,.pdf,.docx"
                onChange={(event) => handleUpload(event.target.files?.[0] ?? null)}
              />
            </label>
          </div>
          <div className="table">
            {documents.map((document) => (
              <div className="table-row" key={document.id}>
                <FileText size={18} />
                <div>
                  <strong>{document.filename}</strong>
                  <span>{document.status}</span>
                  {document.error && <em>{document.error}</em>}
                </div>
                <button title="Reindex" onClick={() => reindexDocument(document.id).then(refresh)}>
                  <RefreshCw size={16} />
                </button>
                <button title="Delete" onClick={() => deleteDocument(document.id).then(refresh)}>
                  <Trash2 size={16} />
                </button>
              </div>
            ))}
            {documents.length === 0 && <div className="empty-row">No documents indexed.</div>}
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <h2>Conversations</h2>
            <span>{conversations.sessions.length}</span>
          </div>
          <div className="table">
            {conversations.sessions.map((session) => (
              <button
                className={`session-row ${selectedSessionId === session.id ? "selected" : ""}`}
                key={session.id}
                onClick={() => setSelectedSessionId(session.id)}
              >
                <MessageSquare size={17} />
                <div>
                  <strong>{shortId(session.id)}</strong>
                  <span>{session.status}</span>
                </div>
              </button>
            ))}
            {conversations.sessions.length === 0 && <div className="empty-row">No conversations.</div>}
          </div>
        </div>

        <div className="panel action-panel">
          <div className="panel-header">
            <h2>Handoff</h2>
            <span>{notice}</span>
          </div>
          {selectedSession ? (
            <>
              <div className="selected-session">
                <CheckCircle2 size={18} />
                <span>{shortId(selectedSession.id)}</span>
                <span>{selectedSession.status}</span>
              </div>
              <div className="action-buttons">
                <button onClick={() => markHandoff(selectedSession.id).then(refresh)}>
                  <Hand size={16} />
                  Take over
                </button>
              </div>
              <textarea
                value={agentDraft}
                placeholder="Agent reply..."
                onChange={(event) => setAgentDraft(event.target.value)}
              />
              <button disabled={!agentDraft.trim()} onClick={handleAgentReply}>
                <Send size={16} />
                Send reply
              </button>
            </>
          ) : (
            <div className="empty-row">Select a conversation.</div>
          )}
        </div>
      </section>
    </div>
  );
}

function Citations({ citations }: { citations: Citation[] }) {
  return (
    <div className="citations">
      {citations.map((citation) => (
        <details key={citation.chunk_id}>
          <summary>
            {citation.title}
            <span>{citation.score.toFixed(2)}</span>
          </summary>
          <p>{citation.snippet}</p>
        </details>
      ))}
    </div>
  );
}

function shortId(id: string) {
  return id.slice(0, 8);
}
