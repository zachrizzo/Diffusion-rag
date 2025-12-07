import { Canvas } from '@react-three/fiber'
import { OrbitControls, Html, Line } from '@react-three/drei'
import { useEffect, useState, useRef } from 'react'
import * as THREE from 'three'

const API_BASE = import.meta.env.VITE_API_BASE ?? 'http://localhost:8000'

type NepNode = {
  nep_id: string
  summary: string
  state: string
  position: [number, number, number]
  strength: number
  recency: number
  neighbors: string[]
  reuse_count: number
  learned_at: string
}

type NepEdge = {
  source: string
  target: string
}

type VisualizationData = {
  nodes: NepNode[]
  edges: NepEdge[]
  explained_variance?: number[]
}

type NepSphereProps = {
  node: NepNode
  isHovered: boolean
  isSelected: boolean
  onHover: (nodeId: string | null) => void
  onClick: (node: NepNode) => void
}

const shortId = (id: string) => {
  if (id.startsWith('nep:sha256:')) {
    return `...${id.slice(-8)}`
  }
  return id.length > 20 ? `${id.slice(0, 8)}...${id.slice(-8)}` : id
}

function NepSphere({ node, isHovered, isSelected, onHover, onClick }: NepSphereProps) {
  const meshRef = useRef<THREE.Mesh>(null)
  const [hovered, setHovered] = useState(false)

  // Color based on state
  const baseColor =
    node.state === 'DEPRECATED'
      ? '#ff4444' // Red for deprecated
      : '#4488ff' // Blue for active

  // Adjust color intensity based on strength and recency
  const intensity = Math.max(0.3, (node.strength + node.recency) / 2)

  // Size based on strength (0.1 to 0.5 scale)
  const size = 0.15 + node.strength * 0.35

  useEffect(() => {
    if (meshRef.current) {
      meshRef.current.scale.setScalar(isHovered || isSelected ? 1.3 : 1)
    }
  }, [isHovered, isSelected])

  return (
    <group position={node.position}>
      <mesh
        ref={meshRef}
        onPointerOver={(e) => {
          e.stopPropagation()
          setHovered(true)
          onHover(node.nep_id)
        }}
        onPointerOut={(e) => {
          e.stopPropagation()
          setHovered(false)
          onHover(null)
        }}
        onClick={(e) => {
          e.stopPropagation()
          onClick(node)
        }}
      >
        <sphereGeometry args={[size, 32, 32]} />
        <meshStandardMaterial
          color={baseColor}
          emissive={baseColor}
          emissiveIntensity={intensity * (isHovered || isSelected ? 1.5 : 0.5)}
          transparent
          opacity={node.state === 'DEPRECATED' ? 0.4 : 0.9}
        />
      </mesh>
      {(hovered || isSelected) && (
        <Html distanceFactor={10}>
          <div className="nep-tooltip">
            <div className="tooltip-id">{shortId(node.nep_id)}</div>
            <div className="tooltip-summary">{node.summary}</div>
            <div className="tooltip-meta">
              Strength: {node.strength.toFixed(2)} | Recency: {node.recency.toFixed(2)}
            </div>
            <div className="tooltip-meta">Reused: {node.reuse_count}x</div>
          </div>
        </Html>
      )}
    </group>
  )
}

type ConnectionLineProps = {
  start: [number, number, number]
  end: [number, number, number]
  isHighlighted: boolean
}

function ConnectionLine({ start, end, isHighlighted }: ConnectionLineProps) {
  return (
    <Line
      points={[start, end]}
      color={isHighlighted ? '#88ccff' : '#334466'}
      lineWidth={isHighlighted ? 2 : 1}
      transparent
      opacity={isHighlighted ? 0.8 : 0.3}
    />
  )
}

type SceneProps = {
  data: VisualizationData
  hoveredNodeId: string | null
  selectedNode: NepNode | null
  onHover: (nodeId: string | null) => void
  onSelectNode: (node: NepNode) => void
}

function Scene({ data, hoveredNodeId, selectedNode, onHover, onSelectNode }: SceneProps) {
  // Create position lookup
  const nodePositions = new Map<string, [number, number, number]>()
  data.nodes.forEach((node) => {
    nodePositions.set(node.nep_id, node.position)
  })

  // Determine which edges to highlight
  const highlightedEdges = new Set<string>()
  if (hoveredNodeId || selectedNode) {
    const targetId = selectedNode?.nep_id || hoveredNodeId
    data.edges.forEach((edge) => {
      if (edge.source === targetId || edge.target === targetId) {
        highlightedEdges.add(`${edge.source}-${edge.target}`)
      }
    })
  }

  return (
    <>
      <ambientLight intensity={0.3} />
      <pointLight position={[10, 10, 10]} intensity={0.8} />
      <pointLight position={[-10, -10, -10]} intensity={0.4} />

      {/* Render connection lines */}
      {data.edges.map((edge, idx) => {
        const start = nodePositions.get(edge.source)
        const end = nodePositions.get(edge.target)
        if (!start || !end) return null

        const edgeKey = `${edge.source}-${edge.target}`
        const isHighlighted = highlightedEdges.has(edgeKey)

        return <ConnectionLine key={idx} start={start} end={end} isHighlighted={isHighlighted} />
      })}

      {/* Render NEP spheres */}
      {data.nodes.map((node) => (
        <NepSphere
          key={node.nep_id}
          node={node}
          isHovered={hoveredNodeId === node.nep_id}
          isSelected={selectedNode?.nep_id === node.nep_id}
          onHover={onHover}
          onClick={onSelectNode}
        />
      ))}

      <OrbitControls
        enablePan
        enableZoom
        enableRotate
        minDistance={1}
        maxDistance={50}
        autoRotate
        autoRotateSpeed={0.5}
      />
    </>
  )
}

type NepVisualizationProps = {
  onBack: () => void
}

export default function NepVisualization({ onBack }: NepVisualizationProps) {
  const [data, setData] = useState<VisualizationData | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [hoveredNodeId, setHoveredNodeId] = useState<string | null>(null)
  const [selectedNode, setSelectedNode] = useState<NepNode | null>(null)

  const fetchVisualizationData = async () => {
    try {
      setLoading(true)
      setError(null)
      const res = await fetch(`${API_BASE}/api/neps/visualization`)
      if (!res.ok) throw new Error(await res.text())
      const vizData = await res.json()
      setData(vizData)
    } catch (err: any) {
      console.error('Failed to load visualization data:', err)
      setError(err.message ?? 'Failed to load visualization')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    fetchVisualizationData()
  }, [])

  if (loading) {
    return (
      <div className="viz-container">
        <div className="viz-loading">Loading 3D visualization...</div>
      </div>
    )
  }

  if (error) {
    return (
      <div className="viz-container">
        <div className="viz-error">
          <p>Error: {error}</p>
          <button onClick={fetchVisualizationData}>Retry</button>
        </div>
      </div>
    )
  }

  if (!data || data.nodes.length === 0) {
    return (
      <div className="viz-container">
        <div className="viz-empty">
          <p>No memories to visualize yet.</p>
          <p>Start a conversation to create some NEPs!</p>
          <button onClick={onBack}>Back to Chat</button>
        </div>
      </div>
    )
  }

  return (
    <div className="viz-container">
      <div className="viz-header">
        <div className="viz-title">
          <h2>NEP Memory Space</h2>
          <p>
            {data.nodes.length} memories visualized in 3D
            {data.explained_variance && (
              <span className="variance-info">
                {' '}
                (explained variance:{' '}
                {data.explained_variance.map((v) => (v * 100).toFixed(1)).join('%, ')}%)
              </span>
            )}
          </p>
        </div>
        <div className="viz-controls">
          <button onClick={fetchVisualizationData} title="Refresh visualization">
            ↻ Refresh
          </button>
          <button onClick={onBack}>← Back to Chat</button>
        </div>
      </div>

      <div className="viz-legend">
        <div className="legend-item">
          <span className="legend-color active"></span>
          <span>Active (Blue)</span>
        </div>
        <div className="legend-item">
          <span className="legend-color deprecated"></span>
          <span>Deprecated (Red/Faded)</span>
        </div>
        <div className="legend-item">
          <span className="legend-text">Size = Strength</span>
        </div>
        <div className="legend-item">
          <span className="legend-text">Lines = Connections</span>
        </div>
      </div>

      <div className="viz-canvas">
        <Canvas
          camera={{ position: [5, 5, 5], fov: 75 }}
          style={{ background: '#0a0e1a' }}
        >
          <Scene
            data={data}
            hoveredNodeId={hoveredNodeId}
            selectedNode={selectedNode}
            onHover={setHoveredNodeId}
            onSelectNode={setSelectedNode}
          />
        </Canvas>
      </div>

      {selectedNode && (
        <div className="viz-details">
          <div className="details-header">
            <h3>Selected Memory</h3>
            <button onClick={() => setSelectedNode(null)}>×</button>
          </div>
          <div className="details-body">
            <div className="detail-row">
              <strong>ID:</strong> <span className="detail-id">{shortId(selectedNode.nep_id)}</span>
            </div>
            <div className="detail-row">
              <strong>Summary:</strong> {selectedNode.summary}
            </div>
            <div className="detail-row">
              <strong>State:</strong>{' '}
              <span className={`state-badge ${selectedNode.state.toLowerCase()}`}>
                {selectedNode.state}
              </span>
            </div>
            <div className="detail-row">
              <strong>Strength:</strong> {selectedNode.strength.toFixed(3)}
            </div>
            <div className="detail-row">
              <strong>Recency:</strong> {selectedNode.recency.toFixed(3)}
            </div>
            <div className="detail-row">
              <strong>Reuse Count:</strong> {selectedNode.reuse_count}
            </div>
            <div className="detail-row">
              <strong>Created:</strong> {new Date(selectedNode.learned_at).toLocaleString()}
            </div>
            <div className="detail-row">
              <strong>Connections:</strong> {selectedNode.neighbors.length}
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
