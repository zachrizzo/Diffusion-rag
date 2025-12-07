import { useCallback, useEffect, useMemo, useState } from 'react'
import type { FormEvent } from 'react'
import './App.css'
import NepVisualization from './NepVisualization'

const API_BASE = import.meta.env.VITE_API_BASE ?? 'http://localhost:8000'

type ViewMode = 'chat' | '3d'

const makeId = () => {
  if (typeof crypto !== 'undefined' && 'randomUUID' in crypto) {
    return crypto.randomUUID()
  }
  return `${Date.now()}-${Math.random().toString(16).slice(2)}`
}

const makeLabel = (index: number) => `Conversation ${index}`

const shortId = (id: string) => {
  if (id.startsWith('nep:sha256:')) {
    return `nep:...${id.slice(-8)}`
  }
  return id.length > 20 ? `${id.slice(0, 12)}...${id.slice(-8)}` : id
}

const createConversation = (
  index: number,
  options?: { sessionId?: string | null; label?: string }
) => ({
  id: makeId(),
  label: options?.label ?? makeLabel(index),
  sessionId: options?.sessionId ?? null,
  turns: [] as Turn[],
  nepHistory: [] as Message[],
  mem0History: [] as Message[],
  userHistory: [] as Message[],
})

type Message = {
  role: 'user' | 'assistant'
  content: string
}

type NepRetrieval = {
  nep: { nep_id: string; summary: string; claims?: { value: string }[] }
  score: number
  reason?: string
}

type Mem0Memory = {
  memory?: string
  score?: number
}

type Turn = {
  id: string
  user: string
  nepResponse?: string
  mem0Response?: string
  nepRetrievals?: NepRetrieval[]
  mem0Memories?: Mem0Memory[]
  newNep?: { nep_id: string; summary: string }
  requestTime?: number
  nepResponseTime?: number
  mem0ResponseTime?: number
  nepDurationMs?: number
  mem0DurationMs?: number
}

type Conversation = ReturnType<typeof createConversation>

type ConversationState = {
  list: Conversation[]
  activeId: string
}

const createInitialState = (): ConversationState => {
  const initial = createConversation(1)
  return { list: [initial], activeId: initial.id }
}

function App() {
  const [input, setInput] = useState('')
  const [conversationState, setConversationState] = useState<ConversationState>(createInitialState)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [status, setStatus] = useState<string | null>(null)
  const [nepStore, setNepStore] = useState<any[]>([])
  const [resetting, setResetting] = useState(false)
  const [refreshingNeps, setRefreshingNeps] = useState(false)
  const [selectedNep, setSelectedNep] = useState<any | null>(null)
  const [viewMode, setViewMode] = useState<ViewMode>('chat')
  const [showGenerateModal, setShowGenerateModal] = useState(false)
  const [generateCount, setGenerateCount] = useState(1000)
  const [includeDeprecated, setIncludeDeprecated] = useState(true)
  const [isGenerating, setIsGenerating] = useState(false)
  const [generateStatus, setGenerateStatus] = useState<string | null>(null)

  const conversations = conversationState.list
  const activeConversation = useMemo(() => {
    return conversations.find((conv) => conv.id === conversationState.activeId) ?? conversations[0]
  }, [conversations, conversationState.activeId])

  const refreshNepStore = useCallback(async () => {
    try {
      setRefreshingNeps(true)
      const res = await fetch(`${API_BASE}/api/neps`)
      if (!res.ok) throw new Error(await res.text())
      const data = await res.json()
      setNepStore(data || [])
    } catch (err) {
      console.error('Failed to load NEPs', err)
    } finally {
      setRefreshingNeps(false)
    }
  }, [])

  useEffect(() => {
    refreshNepStore()
    // Auto-refresh every 5 seconds to catch any updates
    const interval = setInterval(() => {
      refreshNepStore()
    }, 5000)
    return () => clearInterval(interval)
  }, [refreshNepStore])

  useEffect(() => {
    setInput('')
    setError(null)
  }, [conversationState.activeId])

  const updateConversation = useCallback((updated: Conversation) => {
    setConversationState((prev) => ({
      ...prev,
      list: prev.list.map((conv) => (conv.id === updated.id ? updated : conv)),
    }))
  }, [])

  const addConversation = useCallback(() => {
    setConversationState((prev) => {
      const nextIndex = prev.list.length + 1
      const convo = createConversation(nextIndex)
      return { list: [...prev.list, convo], activeId: convo.id }
    })
    setStatus(null)
    setInput('')
  }, [])

  const addLinkedConversation = useCallback(() => {
    if (!activeConversation?.sessionId) {
      addConversation()
      return
    }
    setConversationState((prev) => {
      const nextIndex = prev.list.length + 1
      const convo = createConversation(nextIndex, {
        sessionId: activeConversation.sessionId,
        label: `${makeLabel(nextIndex)} (linked)`,
      })
      return { list: [...prev.list, convo], activeId: convo.id }
    })
    setStatus('New conversation linked to existing memories.')
    setInput('')
  }, [activeConversation?.sessionId, addConversation])

  const setActiveConversation = useCallback((id: string) => {
    setConversationState((prev) => ({ ...prev, activeId: id }))
  }, [])

  const resetConversations = useCallback(() => {
    setConversationState(createInitialState())
    setInput('')
  }, [])

  const submitMessage = async (evt: FormEvent) => {
    evt.preventDefault()
    if (!input.trim() || !activeConversation) return
    setLoading(true)
    setError(null)
    setStatus(null)

    const userMsg: Message = { role: 'user', content: input.trim() }
    const pendingNepHistory = [...activeConversation.nepHistory, userMsg]
    const pendingMem0History = [...activeConversation.mem0History, userMsg]
    const pendingUserHistory = [...activeConversation.userHistory, userMsg]

    try {
      const res = await fetch(`${API_BASE}/api/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message: userMsg.content,
          session_id: activeConversation.sessionId ?? undefined,
          history: pendingUserHistory,
          nep_history: pendingNepHistory,
          mem0_history: pendingMem0History,
        }),
      })
      if (!res.ok) {
        throw new Error(await res.text())
      }
      const data = await res.json()
      const nextSession = data.session_id as string
      const nepResponse = data.nep?.response ?? ''
      const mem0Response = data.mem0?.response ?? ''
      const retrievals = data.nep?.neps ?? []
      const mem0Memories = data.mem0?.memories ?? []
      const newNep = data.nep?.new_nep ?? null

      // Extract timing information
      const requestTime = data.nep?.request_time ?? Date.now() / 1000
      const nepResponseTime = data.nep?.response_time
      const mem0ResponseTime = data.mem0?.response_time
      const nepDurationMs = data.nep?.duration_ms
      const mem0DurationMs = data.mem0?.duration_ms

      const updatedConversation: Conversation = {
        ...activeConversation,
        sessionId: nextSession,
        turns: [
          ...activeConversation.turns,
          {
            id: makeId(),
            user: userMsg.content,
            nepResponse,
            mem0Response,
            nepRetrievals: retrievals,
            mem0Memories,
            newNep,
            requestTime,
            nepResponseTime,
            mem0ResponseTime,
            nepDurationMs,
            mem0DurationMs,
          },
        ],
        nepHistory: [...pendingNepHistory, { role: 'assistant', content: nepResponse }],
        mem0History: [...pendingMem0History, { role: 'assistant', content: mem0Response }],
        userHistory: pendingUserHistory,
      }
      updateConversation(updatedConversation)
      setInput('')
      // Always refresh NEP store after a response, with a small delay to ensure backend persistence
      setTimeout(() => {
        refreshNepStore()
      }, 500)
    } catch (err: any) {
      console.error(err)
      setError(err.message ?? 'Unknown error')
    } finally {
      setLoading(false)
    }
  }

  const handleResetMemories = async () => {
    setResetting(true)
    setError(null)
    setStatus(null)
    try {
      const res = await fetch(`${API_BASE}/api/reset`, { method: 'POST' })
      if (!res.ok) throw new Error(await res.text())
      const data = await res.json()
      setStatus(`Cleared ${data.nep_deleted} NEPs; mem0 ${data.mem0_status?.status ?? 'skipped'}`)
      resetConversations()
      setNepStore([])
    } catch (err: any) {
      console.error(err)
      setError(err.message ?? 'Failed to reset memories')
    } finally {
      setResetting(false)
    }
  }

  const handleBulkGenerate = async () => {
    setIsGenerating(true)
    setGenerateStatus(null)
    try {
      const res = await fetch(`${API_BASE}/api/neps/bulk-generate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          count: generateCount,
          include_deprecated: includeDeprecated
        })
      })
      if (!res.ok) throw new Error(await res.text())
      const data = await res.json()
      setGenerateStatus(`Generated ${data.total_generated} memories (${data.deprecated_count} deprecated, ${data.mem0_added} added to mem0) in ${data.duration_seconds}s`)
      setShowGenerateModal(false)
      await refreshNepStore()
      setViewMode('3d')
    } catch (err: any) {
      setError(err.message ?? 'Failed to generate test data')
    } finally {
      setIsGenerating(false)
    }
  }

  const disableSend = loading || !input.trim()
  const activeTurns = activeConversation?.turns ?? []

  // If in 3D view mode, render the visualization instead
  if (viewMode === '3d') {
    return <NepVisualization onBack={() => setViewMode('chat')} />
  }

  return (
    <div className="app-shell">
      <header>
        <div>
          <h1>Neural Evidence Packs vs. mem0</h1>
          <p>Single prompt, two memory stacks – powered by LangChain, LangGraph, LangSmith.</p>
        </div>
        <div className="header-actions">
          <button className="ghost" onClick={() => setViewMode('3d')}>
            3D View
          </button>
          <button className="ghost" onClick={() => setShowGenerateModal(true)}>
            Generate Test Data
          </button>
          <button className="ghost" onClick={handleResetMemories} disabled={resetting}>
            {resetting ? 'Clearing…' : 'Clear Memories'}
          </button>
          <div className="status">
            <span className={loading ? 'dot live' : 'dot'} />
            {loading ? 'Running' : 'Idle'}
          </div>
        </div>
      </header>

      <ConversationTabs
        conversations={conversations}
        activeId={conversationState.activeId}
        onSelect={setActiveConversation}
        onAdd={addConversation}
        onAddLinked={activeConversation?.sessionId ? addLinkedConversation : undefined}
      />

      {error && <div className="error">{error}</div>}
      {status && <div className="status-info">{status}</div>}
      {generateStatus && <div className="status-info">{generateStatus}</div>}

      <div className="main-layout">
        <div className="content-area">
          <div className="panes">
            <AgentPanel
              title="Neural Evidence Packs"
              subtitle="NEPs + PDR"
              turns={activeTurns}
              variant="nep"
            />
            <AgentPanel title="mem0" subtitle="Vector memory" turns={activeTurns} variant="mem0" />
          </div>
        </div>

        <aside className="nep-sidebar">
          <div className="nep-store-header">
            <h2>Stored Memories</h2>
            <button 
              onClick={refreshNepStore} 
              title="Refresh memory store"
              className={refreshingNeps ? 'refreshing' : ''}
            >
              ↻
            </button>
          </div>
          <p className="sidebar-hint">
            NEPs created and stored in the system. These are facts the agent remembers.
          </p>
          <div className="nep-list">
            {nepStore.map((item) => (
              <article
                key={item.nep_id}
                title="Click to view full JSON"
                onClick={() => setSelectedNep(item)}
                className="nep-item clickable"
              >
                <div className="nep-id">{shortId(item.nep_id)}</div>
                <p className="nep-summary">{item.summary}</p>
                {item.claims && item.claims.length > 0 && (
                  <div className="nep-claims">
                    <strong>Claims:</strong>
                    <ul>
                      {item.claims.map((claim: any) => (
                        <li key={claim.id}>{claim.value}</li>
                      ))}
                    </ul>
                  </div>
                )}
              </article>
            ))}
            {!nepStore.length && !refreshingNeps && <p className="empty">No memories stored yet.</p>}
            {refreshingNeps && nepStore.length === 0 && <p className="empty">Loading memories...</p>}
          </div>
        </aside>
      </div>

      <form className="input-row fixed-bottom" onSubmit={submitMessage}>
        <input
          value={input}
          placeholder="Ask something worth remembering…"
          onChange={(evt) => setInput(evt.target.value)}
          disabled={loading}
        />
        <button type="submit" disabled={disableSend}>
          {loading ? 'Thinking…' : 'Send'}
        </button>
      </form>

      {showGenerateModal && (
        <div className="modal-overlay" onClick={() => !isGenerating && setShowGenerateModal(false)}>
          <div className="modal-content generate-modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h3>Generate Test Data</h3>
              <button className="modal-close" onClick={() => setShowGenerateModal(false)} disabled={isGenerating}>
                ×
              </button>
            </div>
            <div className="modal-body">
              <div className="generate-form">
                <div className="form-group">
                  <label>Number of Memories: {generateCount}</label>
                  <input
                    type="range"
                    min="100"
                    max="2000"
                    step="100"
                    value={generateCount}
                    onChange={(e) => setGenerateCount(Number(e.target.value))}
                    disabled={isGenerating}
                    className="generate-slider"
                  />
                  <div className="slider-labels">
                    <span>100</span>
                    <span>2000</span>
                  </div>
                </div>
                <div className="form-group">
                  <label>
                    <input
                      type="checkbox"
                      checked={includeDeprecated}
                      onChange={(e) => setIncludeDeprecated(e.target.checked)}
                      disabled={isGenerating}
                    />
                    Include deprecated memories (~12%)
                  </label>
                </div>
                <div className="estimate">
                  Estimated time: ~{Math.round(generateCount * 0.02)}s
                </div>
                {nepStore.length > 0 && (
                  <div className="warning">
                    Warning: {nepStore.length} memories already exist. Consider clearing first.
                  </div>
                )}
              </div>
              <div className="modal-actions">
                <button onClick={() => setShowGenerateModal(false)} disabled={isGenerating}>
                  Cancel
                </button>
                <button onClick={handleBulkGenerate} disabled={isGenerating} className="primary">
                  {isGenerating ? 'Generating...' : 'Generate'}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {selectedNep && (
        <div className="modal-overlay" onClick={() => setSelectedNep(null)}>
          <div className="modal-content" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h3>NEP Details</h3>
              <button className="modal-close" onClick={() => setSelectedNep(null)}>
                ×
              </button>
            </div>
            <div className="modal-body">
              <div className="json-display">
                <pre>{JSON.stringify(selectedNep, null, 2)}</pre>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

type AgentPanelProps = {
  title: string
  subtitle: string
  turns: Turn[]
  variant: 'nep' | 'mem0'
}

function formatTime(timestamp?: number): string {
  if (!timestamp) return ''
  const date = new Date(timestamp * 1000)
  return date.toLocaleTimeString('en-US', {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    fractionalSecondDigits: 1
  })
}

function AgentPanel({ title, subtitle, turns, variant }: AgentPanelProps) {
  return (
    <section className="panel">
      <header>
        <h2>{title}</h2>
        <p>{subtitle}</p>
      </header>
      <div className="panel-body">
        {turns.map((turn) => {
          const responseTime = variant === 'nep' ? turn.nepResponseTime : turn.mem0ResponseTime
          const durationMs = variant === 'nep' ? turn.nepDurationMs : turn.mem0DurationMs

          return (
            <div className="turn" key={turn.id}>
              <div className="bubble user">
                <div className="bubble-header">
                  <span className="bubble-label">You</span>
                  {turn.requestTime && (
                    <span className="timestamp" title="Message sent">
                      {formatTime(turn.requestTime)}
                    </span>
                  )}
                </div>
                <p>{turn.user}</p>
              </div>
              <div className="bubble assistant">
                <div className="bubble-header">
                  <span className="bubble-label">{variant === 'nep' ? 'NEP' : 'mem0'}</span>
                  {responseTime && (
                    <span className="timestamp" title="Response received">
                      {formatTime(responseTime)}
                      {durationMs && <span className="duration"> ({durationMs}ms)</span>}
                    </span>
                  )}
                </div>
                <p>{variant === 'nep' ? turn.nepResponse || '…' : turn.mem0Response || '…'}</p>
              {variant === 'nep' ? (
                <>
                  {turn.nepRetrievals && turn.nepRetrievals.length > 0 && (
                    <details>
                      <summary>Retrieved NEPs ({turn.nepRetrievals.length})</summary>
                      <ul>
                        {turn.nepRetrievals.map((item, idx) => (
                          <li key={`${turn.id}-nep-${idx}`} title={item.nep?.nep_id}>
                            <strong>{shortId(item.nep?.nep_id || '')}</strong>: {item.nep?.summary}
                          </li>
                        ))}
                      </ul>
                    </details>
                  )}
                  {turn.newNep && (
                    <div className="badge" title={turn.newNep.nep_id}>
                      ✓ NEP Created: {turn.newNep.summary}
                    </div>
                  )}
                </>
              ) : (
                <>
                  {turn.mem0Memories && turn.mem0Memories.length > 0 && (
                    <details>
                      <summary>mem0 hits ({turn.mem0Memories.length})</summary>
                      <ul>
                        {turn.mem0Memories.map((mem, idx) => {
                          const score =
                            typeof mem.score === 'number'
                              ? mem.score.toFixed(2)
                              : mem.score ?? ''
                          return (
                            <li key={`${turn.id}-mem-${idx}`}>
                              {mem.memory} {score ? <span>(score {score})</span> : null}
                            </li>
                          )
                        })}
                      </ul>
                    </details>
                  )}
                </>
              )}
              </div>
            </div>
          )
        })}
        {!turns.length && <p className="empty">No turns yet. Start with a question.</p>}
      </div>
    </section>
  )
}

type ConversationTabsProps = {
  conversations: Conversation[]
  activeId: string
  onSelect: (id: string) => void
  onAdd: () => void
  onAddLinked?: () => void
}

function ConversationTabs({
  conversations,
  activeId,
  onSelect,
  onAdd,
  onAddLinked,
}: ConversationTabsProps) {
  return (
    <div className="conversation-tabs">
      <div className="tab-list">
        {conversations.map((conversation) => (
          <button
            key={conversation.id}
            className={conversation.id === activeId ? 'tab active' : 'tab'}
            type="button"
            onClick={() => onSelect(conversation.id)}
          >
            {conversation.label}
          </button>
        ))}
      </div>
      <button className="tab new" type="button" onClick={onAdd}>
        + New
      </button>
      {onAddLinked && (
        <button className="tab new secondary" type="button" onClick={onAddLinked}>
          + New w/ Memory
        </button>
      )}
    </div>
  )
}

export default App
