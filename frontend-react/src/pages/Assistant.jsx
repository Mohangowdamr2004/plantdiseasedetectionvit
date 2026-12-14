import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useLocation } from "react-router-dom";
import { api } from "../api/client.js";
import { useAuth } from "../auth/AuthContext.jsx";
import { ExternalLink } from "../components/ExternalLink.jsx";
import Icon from "../components/Icon.jsx";
import { ago } from "../components/tier.jsx";
import { Banner, ErrorBanner, RichText } from "../components/widgets.jsx";
import { ConsentPanel, useAiStatus } from "../components/AiVision.jsx";

const stamp = () => new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
const clock = (epoch) => new Date(epoch * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

// In-app links only (a path on this site): anything else a reply might carry is not rendered as a link.
const localPath = (to) => typeof to === "string" && /^\/[A-Za-z0-9/_\-.]*$/.test(to) && !to.startsWith("//");
const EVIDENCE_BADGE = { user_data: "badge--info", knowledge_base_checked: "badge--ok", knowledge_base: "badge--ok", care_guidance: "badge--warn", general_ai: "badge--warn", ai_sources: "badge--warn", ai_records: "badge--warn", ai_vision: "badge--warn", ai_vision_sources: "badge--warn", assistant: "badge--muted", none: "badge--muted" };

function downloadText(doc) {
  const url = URL.createObjectURL(new Blob([doc.text], { type: "text/markdown;charset=utf-8" }));
  const a = document.createElement("a");
  a.href = url; a.download = doc.filename || "plantify-report.md";
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// A stored assistant message -> the shape the chat renders. Only what was really stored is shown: a message without sources has none (nothing is reconstructed).
function fromStored(m) {
  if (m.sender === "user") return { role: "user", text: m.text, at: clock(m.at) };
  const meta = m.meta || {};
  return { role: "bot", at: clock(m.at), reply: { answer: m.text, grounded: Boolean(m.grounded), sources: m.sources || [], notes: meta.notes || [], follow_ups: meta.follow_ups || [], conflicts: meta.conflicts || [], understanding: meta.understanding || null, suggestions: meta.suggestions || null,
    category: meta.category || null, evidence: meta.evidence || null, actions: meta.actions || [], document: meta.document || null, data_source: meta.data_source || null,
    verified: meta.verified || null, ai: meta.ai || null, ai_status: meta.ai_status || null, image_count: meta.image_count || 0 } };
}

function Conversations({ list, activeId, onOpen, onNew, onRename, onDelete, query, setQuery, loading }) {
  const [editing, setEditing] = useState(null);
  const [title, setTitle] = useState("");
  return (
    <aside className="convs" aria-label="Your conversations">
      <button className="btn btn--block" onClick={onNew}><Icon name="plus" size={18} />New conversation</button>
      <label className="convs__search"><Icon name="search" size={16} /><span className="sr-only">Search conversations</span>
        <input type="search" placeholder="Search conversations" value={query} onChange={(e) => setQuery(e.target.value)} maxLength={80} /></label>
      {loading && <p className="muted small">Loading…</p>}
      {!loading && list.length === 0 && <p className="muted small">{query ? "No conversation matches your search." : "Your conversations will be listed here."}</p>}
      <ul>
        {list.map((c) => (
          <li key={c.id} className={c.id === activeId ? "is-active" : ""}>
            {editing === c.id ? (
              <form onSubmit={(e) => { e.preventDefault(); if (title.trim()) onRename(c.id, title.trim()); setEditing(null); }}>
                <input autoFocus value={title} onChange={(e) => setTitle(e.target.value)} maxLength={120} aria-label="Conversation title" onBlur={() => setEditing(null)} onKeyDown={(e) => { if (e.key === "Escape") setEditing(null); }} />
              </form>
            ) : (
              <>
                <button className="convs__open" onClick={() => onOpen(c.id)} aria-current={c.id === activeId ? "true" : undefined}><strong>{c.title}</strong><small>{ago(c.updated_at)} · {c.message_count} msg</small></button>
                <span className="convs__tools">
                  <button aria-label={`Rename ${c.title}`} title="Rename" onClick={() => { setEditing(c.id); setTitle(c.title); }}><Icon name="edit" size={15} /></button>
                  <button aria-label={`Delete ${c.title}`} title="Delete" onClick={() => onDelete(c.id, c.title)}><Icon name="trash" size={15} /></button>
                </span>
              </>
            )}
          </li>
        ))}
      </ul>
    </aside>
  );
}

export default function Assistant() {
  const { user } = useAuth();
  const { state } = useLocation();
  const [context, setContext] = useState(state && state.contextLabel ? { label: state.contextLabel, name: state.contextName } : null);
  const [messages, setMessages] = useState([]);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState(null);
  const [suggest, setSuggest] = useState(null);
  const endRef = useRef(null);
  const lastQuestion = useRef(null);
  // signed-in mode: stored conversations
  const [convs, setConvs] = useState([]);
  const [convsLoading, setConvsLoading] = useState(Boolean(user));
  const [active, setActive] = useState(null);           // conversation id (created lazily on the first question)
  const [query, setQuery] = useState("");
  const [showList, setShowList] = useState(false);       // phone: the list is a drawer

  const [aiInfo, setAiInfo] = useState(null);           // { enabled, provider, model, shares_user_data, ... } - never a key
  // photographs attached to THIS conversation: held by the server (memory, expiring, owner-only) so follow-up questions do not need a second upload
  const { status: aiStatus, reload: reloadAiStatus } = useAiStatus(Boolean(user));
  const vision = aiStatus && aiStatus.image && aiStatus.image.enabled ? aiStatus.image : null;
  const [attached, setAttached] = useState([]);          // [{ id, url (local preview), name }]
  const [pendingFile, setPendingFile] = useState(null);  // chosen before consent: uploaded only after the user agrees
  const [uploading, setUploading] = useState(false);
  const [reportPid, setReportPid] = useState(state && state.reportPredictionId ? state.reportPredictionId : null);   // arriving from "Ask the assistant to explain" on a result page
  const fileRef = useRef(null);
  const maxImages = vision ? vision.limits.max_images_per_message : 2;
  useEffect(() => { api.suggestions().then(setSuggest).catch(() => {}); }, []);
  useEffect(() => { api.chatbotStatus().then((d) => setAiInfo(d && d.ai)).catch(() => {}); }, []);
  const loadList = useCallback(() => {
    if (!user) return Promise.resolve();
    return api.me.conversations(query.trim()).then((d) => setConvs(d.items)).catch(() => {}).finally(() => setConvsLoading(false));
  }, [user, query]);
  useEffect(() => { const t = setTimeout(loadList, query ? 250 : 0); return () => clearTimeout(t); }, [loadList, query]);

  const open = useCallback(async (id) => {
    setError(null); setShowList(false);
    try {
      const c = await api.me.conversation(id);
      setActive(c.id);
      setMessages(c.messages.map(fromStored));
      if (c.context_label) setContext({ label: c.context_label, name: c.context_label.replace(/___/g, " — ").replace(/_/g, " ") });
    } catch (e) { setError(e); }
  }, []);
  const opened = useRef(false);
  useEffect(() => { if (user && state && state.open && !opened.current) { opened.current = true; open(state.open); } }, [user, state, open]);
  const asked = useRef(false);
  useEffect(() => { // e.g. arriving from a rejected image with "Ask the assistant about photo requirements"
    if (state && state.initialQuestion && !asked.current) { asked.current = true; send(state.initialQuestion); }
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { endRef.current && endRef.current.scrollIntoView && endRef.current.scrollIntoView({ behavior: "smooth", block: "end" }); }, [messages, busy]);

  const send = async (q) => {
    const question = (q ?? text).trim();
    if (!question || busy) return;                       // never two requests at once: a second submit would duplicate the answer
    lastQuestion.current = question;
    setText("");
    setError(null);
    const sentImages = user ? attached : [];
    setMessages((m) => [...m, { role: "user", text: question, at: stamp(), images: sentImages.map((a) => a.url) }]);
    setBusy(true);
    try {
      let reply;
      if (user) {
        let id = active;
        if (!id) { const c = await api.me.createConversation(context ? { context_label: context.label } : {}); id = c.id; setActive(id); }
        reply = (await api.me.ask(id, question, context && context.label, { imageIds: sentImages.map((a) => a.id), reportPredictionId: reportPid })).reply;
        loadList();
      } else {
        reply = await api.ask(question, context && context.label);
      }
      if (reply && reply.ai_status && ["image_expired", "needs_consent"].includes(reply.ai_status.state)) {          // the server no longer holds the photographs (or consent was withdrawn): drop them here too
        setAttached((cur) => { cur.forEach((a) => URL.revokeObjectURL && URL.revokeObjectURL(a.url)); return []; });
        reloadAiStatus();
      }
      setMessages((m) => [...m, { role: "bot", reply, at: stamp() }]);
    } catch (err) {
      setMessages((m) => m.slice(0, -1));                // the question was not answered: take it back out of the conversation and return it to the input, so retrying never duplicates it
      setText(question);
      setError(err);
    } finally {
      setBusy(false);
    }
  };

  const dropImage = (a, tellServer = true) => {
    if (tellServer) api.ai.deleteChatImage(a.id).catch(() => {});
    URL.revokeObjectURL && URL.revokeObjectURL(a.url);
    setAttached((cur) => cur.filter((x) => x.id !== a.id));
  };
  const upload = async (file) => {
    setError(null); setUploading(true);
    try {
      const r = await api.ai.uploadChatImage(file);
      setAttached((cur) => [...cur, { id: r.image_id, url: URL.createObjectURL(file), name: file.name }].slice(-maxImages));
    } catch (e) {
      if (e.code === "consent_required") setPendingFile(file); else setError(e);
    } finally { setUploading(false); }
  };
  const choose = (e) => {
    const f = e.target.files && e.target.files[0];
    e.target.value = "";
    if (!f) return;
    if (!(vision.consent && vision.consent.granted)) setPendingFile(f); else upload(f);       // consent first: nothing is uploaded before the user agrees
  };
  const fresh = () => { attached.forEach((a) => dropImage(a)); setReportPid(null); setPendingFile(null); setActive(null); setMessages([]); setError(null); setShowList(false); };
  const rename = async (id, title) => { try { await api.me.renameConversation(id, title); loadList(); } catch (e) { setError(e); } };
  const remove = async (id, title) => {
    if (!window.confirm(`Delete the conversation “${title}”? This cannot be undone.`)) return;
    try { await api.me.deleteConversation(id); if (id === active) fresh(); loadList(); } catch (e) { setError(e); }
  };

  return (
    <section className={user ? "container assistant assistant--signed" : "container narrow"}>
      <div className="page-head">
        <div className="row">
          <h1>Agricultural assistant</h1>
          {user && <button className="btn btn--ghost assistant__listbtn" onClick={() => setShowList(!showList)} aria-expanded={showList}><Icon name="history" size={18} />Conversations</button>}
        </div>
        <p className="muted">
          Ask about crop diseases, plant care, or (when signed in) your own detections and profile. Every answer says where it comes from: the cited knowledge base, general care
          guidance, or your saved records. If nothing supports an answer, the assistant says so instead of guessing. It never gives chemical dosages.
        </p>
        {aiInfo && aiInfo.enabled && (
          <p className="small" data-testid="ai-mode">
            <span className="badge badge--warn">AI-assisted answers {user ? "on" : "need sign-in"}</span>{" "}
            <span className="muted">{user
              ? `Model: ${aiInfo.model}. AI-written text is labelled and never replaces the cited or computed text. ${aiInfo.shares_user_data ? "A de-identified summary of your own records may be sent to the AI provider to personalise answers." : "Your records are not sent to the AI provider; answers about them are computed by Plantify."}`
              : "Sign in to use the AI model for general questions and follow-ups."}</span>
          </p>
        )}
        {user && vision && (
          <p className="small" data-testid="vision-mode">
            <span className="badge badge--warn">Photo questions on</span>{" "}
            <span className="muted">Attach a leaf photograph ({vision.model}). It is sent to an external AI provider only after you agree, is held in server memory for up to {vision.limits.retention_minutes} minutes for follow-up questions, and the AI's description is an opinion, not a diagnosis. {aiStatus.history_sharing && aiStatus.history_sharing.enabled ? "Your detection history can be shared (de-identified) when you ask about it." : "Your detection history is not sent to the provider."}</span>
          </p>
        )}
      </div>
      {reportPid && (
        <Banner kind="info" title="Using your saved AI visual assessment">
          Questions are answered with the ML result and the AI visual assessment saved for that detection. <button className="link" onClick={() => setReportPid(null)}>Clear</button>
        </Banner>
      )}
      {context && (
        <Banner kind="info" title="Using your latest diagnosis">
          Questions without a crop named are answered for <strong>{context.name || context.label}</strong>.{" "}
          <button className="link" onClick={() => setContext(null)}>Clear</button>
        </Banner>
      )}

      <div className={user ? "assistant__layout" : undefined}>
        {user && (
          <div className={`assistant__side ${showList ? "is-open" : ""}`}>
            <Conversations list={convs} activeId={active} onOpen={open} onNew={fresh} onRename={rename} onDelete={remove} query={query} setQuery={setQuery} loading={convsLoading} />
          </div>
        )}
        <div className="assistant__main">
          <div className="chat-shell">
            <div className="chat" aria-live="polite" aria-label="Conversation">
              {messages.length === 0 && (
                <div className="chat__empty">
                  <p><strong>Ask about plant diseases, plant care{user ? ", or your own Plantify data" : ""}.</strong> Try one of these:</p>
                  {suggest && suggest.groups ? suggest.groups.filter((g) => user || !/sign in/.test(g.title)).map((g) => (
                    <div key={g.title}><p className="muted small chat__group">{g.title.replace(" (sign in)", "")}</p><div className="chips">{g.questions.map((q) => <button key={q} className="chip" onClick={() => send(q)}>{q}</button>)}</div></div>
                  )) : (
                    <div className="chips">
                      {((suggest && suggest.example_questions) || []).map((q) => (
                        <button key={q} className="chip" onClick={() => send(q)}>{q}</button>
                      ))}
                    </div>
                  )}
                  {suggest && suggest.crops && <p className="muted small">Crops covered: {suggest.crops.join(", ")}.</p>}
                </div>
              )}
              {messages.map((m, i) => (m.role === "user" ? (
                <div key={i} className="turn turn--user">
                  <span className="avatar avatar--user" aria-hidden="true">You</span>
                  <div className="msg msg--user">
                    {(m.images || []).length > 0 && <div className="msg__thumbs">{m.images.map((u, k) => <img key={k} src={u} alt={`Attached photograph ${k + 1}`} className="thumb" />)}</div>}
                    {m.text}<span className="msg__time">{m.at}</span>
                  </div>
                </div>
              ) : (
                <div key={i} className="turn turn--bot">
                  <span className="avatar avatar--bot" aria-hidden="true">P</span>
                  <div className={`msg msg--bot ${m.reply.grounded ? "" : "is-fallback"}`}>
                    <span className={`badge ${m.reply.evidence ? EVIDENCE_BADGE[m.reply.evidence.level] || "badge--muted" : m.reply.grounded ? "badge--ok" : "badge--muted"}`} title={m.reply.evidence ? m.reply.evidence.meaning : undefined} data-testid="evidence-badge">
                      {m.reply.evidence ? m.reply.evidence.label : m.reply.grounded ? "From the knowledge base" : "No grounded answer"}
                    </span>
                    {m.reply.ai && <p className="ai-line" data-testid="ai-line">Written by an AI model ({m.reply.ai.model}){m.reply.ai.images ? ` from ${m.reply.ai.images} photograph${m.reply.ai.images > 1 ? "s" : ""} you attached (an opinion, not a diagnosis)` : ""}{m.reply.ai.used_report ? " and your saved detection result" : ""}{m.reply.ai.used_records ? " using your records" : ""}{m.reply.ai.retrieved_sources ? ` and ${m.reply.ai.retrieved_sources} retrieved source${m.reply.ai.retrieved_sources > 1 ? "s" : ""}` : ""}. Not verified.</p>}
                    <RichText text={m.reply.answer} />
                    {m.reply.verified && m.reply.verified.answer && (
                      <details className="verified" open={m.reply.category === "personal"} data-testid="verified-block">
                        <summary>{m.reply.category === "personal" ? "Verified: computed from your saved records" : "Verified: the retrieved text this answer is built on"}
                          {m.reply.verified.evidence ? ` (${m.reply.verified.evidence.label})` : ""}</summary>
                        <RichText text={m.reply.verified.answer} />
                      </details>
                    )}
                    {(m.reply.actions || []).filter((a) => localPath(a.to)).length > 0 && (
                      <div className="chat__actions" data-testid="reply-actions">
                        {m.reply.actions.filter((a) => localPath(a.to)).map((a) => <Link key={a.to + a.label} className="btn btn--ghost btn--sm" to={a.to}>{a.label}</Link>)}
                      </div>
                    )}
                    {m.reply.document && <p><button className="btn btn--ghost btn--sm" onClick={() => downloadText(m.reply.document)}><Icon name="download" size={16} />Download this report</button></p>}
                    {(m.reply.notes || []).map((n, j) => <p key={j} className="note">{n}</p>)}
                    {m.reply.ai_status && m.reply.ai_status.message && !(m.reply.notes || []).includes(m.reply.ai_status.message) && <p className="note" data-testid="ai-status">{m.reply.ai_status.message}</p>}
                    {m.reply.data_source && <p className="muted small">Source: {m.reply.data_source}.</p>}
                    {(m.reply.conflicts || []).map((c) => (
                      <div key={c.id} className="banner banner--warn" role="note" data-testid="source-conflict">
                        <strong>Sources differ on this point.</strong> The knowledge base says: {c.kb_claim}. {c.conflict}. <em>{c.status}.</em>
                      </div>
                    ))}
                    {m.reply.sources && m.reply.sources.length > 0 && (
                      <details className="sources">
                        <summary>Sources ({m.reply.sources.length})</summary>
                        <ul>{m.reply.sources.map((s, j) => (
                          <li key={j}>#{s.rank || j + 1} {s.title} — {s.section}<br /><code>{s.evidence_id || s.document}</code>
                            {s.external_sources && s.external_sources.length > 0 && (
                              <span className="muted small"><br />Read the source page{s.external_sources.length > 1 ? "s" : ""} (provenance, not a guarantee): {s.external_sources.map((x, k) => (
                                <span key={k}>{k > 0 && "; "}<ExternalLink href={x.url} title={x.verification || undefined}>{x.publisher}</ExternalLink>{x.title ? ` — ${x.title}` : ""}</span>))}</span>)}
                          </li>))}</ul>
                        {m.reply.understanding && m.reply.understanding.intent && (
                          <p className="small">
                            Understood as: <strong>{m.reply.understanding.intent}</strong> (
                            {m.reply.understanding.method === "gru" ? "RNN (GRU) intent model" : "keyword rules"}); {m.reply.ai ? "the wording above was written by an AI model; the verified text it is built on is shown in the box above." : "the text above is stored text or your own data, not generated."}{m.reply.evidence ? ` Evidence level: ${m.reply.evidence.label}.` : ""}
                          </p>
                        )}
                      </details>
                    )}
                    {m.reply.follow_ups && m.reply.follow_ups.length > 0 && (
                      <div className="chips" aria-label="Follow-up questions">
                        <span className="muted small">You could also ask:</span>
                        {m.reply.follow_ups.map((f) => <button key={f.question} className="chip" onClick={() => send(f.question)}>{f.question}</button>)}
                      </div>
                    )}
                    {!m.reply.grounded && m.reply.suggestions && m.reply.suggestions.example_questions && (
                      <div className="chips">
                        {m.reply.suggestions.example_questions.map((q) => <button key={q} className="chip" onClick={() => send(q)}>{q}</button>)}
                      </div>
                    )}
                    <span className="msg__time">{m.at}</span>
                  </div>
                </div>
              )))}
              {busy && (
                <div className="turn turn--bot" role="status">
                  <span className="avatar avatar--bot" aria-hidden="true">P</span>
                  <div className="msg msg--pending" style={{ background: "var(--card)", border: "1px solid var(--line)" }}>
                    <span className="typing" aria-hidden="true"><i /><i /><i /></span> <span className="muted small">Looking this up…</span>
                  </div>
                </div>
              )}
              <div ref={endRef} />
            </div>

            {pendingFile && vision && (
              <ConsentPanel notice={vision.consent_notice} onCancel={() => setPendingFile(null)} onAccepted={async () => { const f = pendingFile; setPendingFile(null); await reloadAiStatus(); upload(f); }} />
            )}
            {attached.length > 0 && (
              <div className="attached" data-testid="attached-images" aria-label="Photographs attached to this conversation">
                {attached.map((a) => (
                  <figure key={a.id} className="attached__item">
                    <img src={a.url} alt={`Preview of ${a.name}`} />
                    <button type="button" className="attached__x" aria-label={`Remove ${a.name}`} onClick={() => dropImage(a)}><Icon name="x" size={14} /></button>
                  </figure>
                ))}
                <p className="muted small">Attached: you can ask several follow-up questions about {attached.length > 1 ? "these photographs" : "this photograph"} without uploading again. Each question sends {attached.length > 1 ? "them" : "it"} to the AI provider.</p>
                <div className="chips">{(attached.length > 1 ? ["Compare these two images", "Explain the visible symptoms"] : ["Analyse this uploaded leaf", "Explain the visible symptoms", "Compare this with my previous detection", "How can I prevent this?"]).map((q) => <button key={q} type="button" className="chip" onClick={() => send(q)} disabled={busy}>{q}</button>)}</div>
              </div>
            )}
            <form className="chat__form" onSubmit={(e) => { e.preventDefault(); send(); }}>
              {user && vision && (
                <>
                  <input ref={fileRef} type="file" accept="image/jpeg,image/png,image/webp" className="sr-only" onChange={choose} aria-label="Attach a leaf photograph" data-testid="chat-file" tabIndex={-1} />
                  <button type="button" className="btn btn--ghost chat__attach" onClick={() => fileRef.current && fileRef.current.click()} disabled={busy || uploading || attached.length >= maxImages} title={attached.length >= maxImages ? `At most ${maxImages} photographs` : "Attach a leaf photograph"} aria-label="Attach a photograph"><Icon name="image" size={20} /></button>
                </>
              )}
              <input value={text} onChange={(e) => setText(e.target.value)} maxLength={500} placeholder={user ? "Ask about a disease, plant care, or your own results…" : "Ask about a crop disease or plant care…"}
                aria-label="Your question" />
              <button className="btn" disabled={busy || !text.trim()} type="submit">Ask</button>
            </form>
          </div>

          <div style={{ marginTop: ".8rem" }}>
            <ErrorBanner error={error} onRetry={error && lastQuestion.current ? () => send(lastQuestion.current) : undefined} />
          </div>
          {messages.length > 0 && !busy && !user && (
            <p className="small"><button className="link" onClick={() => { setMessages([]); setError(null); }}>Clear conversation</button></p>
          )}
          {user && <p className="muted small">Conversations are saved to your account. Disease and care answers are stored, cited text; answers about you are computed from your own saved records, only for your account. Nothing is generated unless the server owner has connected an external AI model; such text is always labelled, and the verified text it was built on stays visible.</p>}
        </div>
      </div>
    </section>
  );
}
