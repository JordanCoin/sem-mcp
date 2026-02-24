/**
 * Core types for Semantic Memory MCP Server
 */

export interface Belief {
  id: string;
  content: string;
  source?: string;
  confidence: number;        // 0-1, how confident we are
  acceptance: number;        // 0-1, soft logical state (can be relaxed)
  embedding?: number[];      // 384d vector
  createdAt: string;
  accessCount: number;
  lastAccessed?: string;
  
  // Computed
  logicalStrain: number;
  geometricStrain: number;
  totalStrain: number;
  status: 'stable' | 'needs_review' | 'high_tension';
}

export interface Edge {
  sourceId: string;
  targetId: string;
  relation: RelationType;
  weight: number;
  restLength: number;        // Cosine distance at creation
  createdAt: string;
  
  // Computed
  currentLength: number;
  logicalViolation: number;
  geometricViolation: number;
}

export type RelationType = 
  | 'contradicts'     // Negative: can't both be true
  | 'supersedes'      // Negative: new replaces old
  | 'elaborates'      // Positive: extends/details
  | 'related'         // Weak positive
  | 'caused'          // Positive: A caused B
  | 'caused_by';      // Positive: A was caused by B

export interface MemoryStats {
  totalBeliefs: number;
  totalEdges: number;
  stable: number;
  needsReview: number;
  highTension: number;
  totalEnergy: number;
  logicalEnergy: number;
  geometricEnergy: number;
}

export interface Contradiction {
  belief1: { id: string; content: string };
  belief2: { id: string; content: string };
  strain: number;
  relation: RelationType;
}

export interface AddBeliefResult {
  id: string;
  autoLinked: Array<{
    targetId: string;
    relation: RelationType;
    similarity: number;
  }>;
  contradictions: Contradiction[];
}

export interface QueryResult {
  beliefs: Array<Belief & { relevance: number }>;
  contradictions: Contradiction[];
}
