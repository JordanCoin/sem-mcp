/**
 * Hybrid Geometric-Logical Energy System
 * 
 * E_total = E_logic(a) + λ E_geom(x, a)
 * 
 * Where:
 * - E_logic: Constraint satisfaction (coherence between beliefs)
 * - E_geom: Spring energy (structural distortion in embedding space)
 * - Coupling: Geometry depends on logical state
 */

import type { Belief, Edge, RelationType, MemoryStats, Contradiction } from './types.js';
import { cosineDistance } from './embeddings.js';

// Hyperparameters
const LAMBDA_GEOM = 0.5;       // Weight of geometric energy
const GAMMA_REJECTED = 0.1;    // Spring weakening for rejected beliefs
const MAX_AGG_ALPHA = 0.7;     // Max-weighted aggregation: α*max + (1-α)*mean

// Relation weights
const RELATION_WEIGHTS: Record<RelationType, { weight: number; negative: boolean }> = {
  contradicts: { weight: 1.0, negative: true },
  supersedes: { weight: 0.7, negative: true },
  elaborates: { weight: 0.3, negative: false },
  related: { weight: 0.2, negative: false },
  caused: { weight: 0.4, negative: false },
  caused_by: { weight: 0.4, negative: false },
};

export function isNegativeRelation(relation: RelationType): boolean {
  return RELATION_WEIGHTS[relation].negative;
}

export function getRelationWeight(relation: RelationType): number {
  return RELATION_WEIGHTS[relation].weight;
}

/**
 * Compute logical energy (constraint satisfaction)
 * 
 * Positive constraints: penalize disagreement (a_i - a_j)²
 * Negative constraints: penalize co-acceptance (a_i * a_j)
 */
export function computeLogicalEnergy(
  beliefs: Map<string, Belief>,
  edges: Edge[]
): { energy: number; violations: Map<Edge, number> } {
  let E = 0;
  const violations = new Map<Edge, number>();
  
  for (const edge of edges) {
    const b_i = beliefs.get(edge.sourceId);
    const b_j = beliefs.get(edge.targetId);
    if (!b_i || !b_j) continue;
    
    const a_i = b_i.acceptance;
    const a_j = b_j.acceptance;
    const w = edge.weight;
    
    let violation: number;
    if (isNegativeRelation(edge.relation)) {
      // Negative: penalize co-acceptance
      violation = w * a_i * a_j;
    } else {
      // Positive: penalize disagreement
      violation = w * Math.pow(a_i - a_j, 2);
    }
    
    violations.set(edge, violation);
    E += violation;
  }
  
  return { energy: E, violations };
}

/**
 * Compute geometric energy (spring distortion)
 * 
 * k_eff = k * f(a_i, a_j)
 * f = 1 if both accepted, γ otherwise
 */
export function computeGeometricEnergy(
  beliefs: Map<string, Belief>,
  edges: Edge[]
): { energy: number; violations: Map<Edge, number> } {
  let E = 0;
  const violations = new Map<Edge, number>();
  
  for (const edge of edges) {
    const b_i = beliefs.get(edge.sourceId);
    const b_j = beliefs.get(edge.targetId);
    if (!b_i || !b_j || !b_i.embedding || !b_j.embedding) continue;
    
    // Current distance in embedding space
    const d_ij = cosineDistance(b_i.embedding, b_j.embedding);
    edge.currentLength = d_ij;
    
    // Effective stiffness (coupled to logical state)
    const bothAccepted = b_i.acceptance > 0.5 && b_j.acceptance > 0.5;
    const k_eff = bothAccepted ? 1.0 : GAMMA_REJECTED;
    
    // Spring energy
    const violation = k_eff * Math.pow(d_ij - edge.restLength, 2);
    violations.set(edge, violation);
    E += violation;
  }
  
  return { energy: E, violations };
}

/**
 * Compute total energy and per-belief strain
 */
export function computeEnergyAndStrain(
  beliefs: Map<string, Belief>,
  edges: Edge[]
): MemoryStats {
  const logical = computeLogicalEnergy(beliefs, edges);
  const geometric = computeGeometricEnergy(beliefs, edges);
  
  // Aggregate strain per belief using max-weighted aggregation
  for (const belief of beliefs.values()) {
    const logicalViolations: number[] = [];
    const geometricViolations: number[] = [];
    
    for (const edge of edges) {
      if (edge.sourceId === belief.id || edge.targetId === belief.id) {
        const logV = logical.violations.get(edge) || 0;
        const geomV = geometric.violations.get(edge) || 0;
        logicalViolations.push(logV);
        geometricViolations.push(geomV);
      }
    }
    
    // Max-weighted aggregation
    if (logicalViolations.length > 0) {
      const max = Math.max(...logicalViolations);
      const mean = logicalViolations.reduce((a, b) => a + b, 0) / logicalViolations.length;
      belief.logicalStrain = MAX_AGG_ALPHA * max + (1 - MAX_AGG_ALPHA) * mean;
    } else {
      belief.logicalStrain = 0.15; // Isolation penalty
    }
    
    if (geometricViolations.length > 0) {
      const max = Math.max(...geometricViolations);
      const mean = geometricViolations.reduce((a, b) => a + b, 0) / geometricViolations.length;
      belief.geometricStrain = MAX_AGG_ALPHA * max + (1 - MAX_AGG_ALPHA) * mean;
    } else {
      belief.geometricStrain = 0;
    }
    
    // Total strain
    belief.totalStrain = belief.logicalStrain + LAMBDA_GEOM * belief.geometricStrain;
    
    // Status classification
    if (belief.totalStrain > 0.5) {
      belief.status = 'high_tension';
    } else if (belief.totalStrain > 0.25) {
      belief.status = 'needs_review';
    } else {
      belief.status = 'stable';
    }
  }
  
  // Count by status
  let stable = 0, needsReview = 0, highTension = 0;
  for (const b of beliefs.values()) {
    if (b.status === 'stable') stable++;
    else if (b.status === 'needs_review') needsReview++;
    else highTension++;
  }
  
  return {
    totalBeliefs: beliefs.size,
    totalEdges: edges.length,
    stable,
    needsReview,
    highTension,
    totalEnergy: logical.energy + LAMBDA_GEOM * geometric.energy,
    logicalEnergy: logical.energy,
    geometricEnergy: geometric.energy,
  };
}

/**
 * Find explicit contradictions (negative constraints with co-acceptance)
 */
export function findContradictions(
  beliefs: Map<string, Belief>,
  edges: Edge[]
): Contradiction[] {
  const contradictions: Contradiction[] = [];
  
  for (const edge of edges) {
    if (!isNegativeRelation(edge.relation)) continue;
    
    const b1 = beliefs.get(edge.sourceId);
    const b2 = beliefs.get(edge.targetId);
    if (!b1 || !b2) continue;
    
    // Both accepted = contradiction
    if (b1.acceptance > 0.5 && b2.acceptance > 0.5) {
      contradictions.push({
        belief1: { id: b1.id, content: b1.content },
        belief2: { id: b2.id, content: b2.content },
        strain: b1.acceptance * b2.acceptance * edge.weight,
        relation: edge.relation,
      });
    }
  }
  
  return contradictions.sort((a, b) => b.strain - a.strain);
}

/**
 * Gradient descent relaxation of acceptance states
 * 
 * Minimizes E_logic by adjusting soft acceptance values
 */
export function relaxAcceptanceStates(
  beliefs: Map<string, Belief>,
  edges: Edge[],
  options: {
    learningRate?: number;
    numSteps?: number;
    minAcceptance?: number;
    maxAcceptance?: number;
  } = {}
): number[] {
  const {
    learningRate = 0.1,
    numSteps = 100,
    minAcceptance = 0.01,
    maxAcceptance = 0.99,
  } = options;
  
  const history: number[] = [];
  
  for (let step = 0; step < numSteps; step++) {
    const { energy } = computeLogicalEnergy(beliefs, edges);
    history.push(energy);
    
    // Compute gradients
    const gradients = new Map<string, number>();
    for (const b of beliefs.values()) {
      gradients.set(b.id, 0);
    }
    
    for (const edge of edges) {
      const b_i = beliefs.get(edge.sourceId);
      const b_j = beliefs.get(edge.targetId);
      if (!b_i || !b_j) continue;
      
      const w = edge.weight;
      
      if (isNegativeRelation(edge.relation)) {
        // ∂/∂a_i of w * a_i * a_j = w * a_j
        gradients.set(edge.sourceId, (gradients.get(edge.sourceId) || 0) + w * b_j.acceptance);
        gradients.set(edge.targetId, (gradients.get(edge.targetId) || 0) + w * b_i.acceptance);
      } else {
        // ∂/∂a_i of w * (a_i - a_j)² = 2w(a_i - a_j)
        const diff = b_i.acceptance - b_j.acceptance;
        gradients.set(edge.sourceId, (gradients.get(edge.sourceId) || 0) + 2 * w * diff);
        gradients.set(edge.targetId, (gradients.get(edge.targetId) || 0) + 2 * w * (-diff));
      }
    }
    
    // Update
    for (const [id, grad] of gradients) {
      const belief = beliefs.get(id)!;
      belief.acceptance -= learningRate * grad;
      belief.acceptance = Math.max(minAcceptance, Math.min(maxAcceptance, belief.acceptance));
    }
    
    // Early stopping
    if (history.length > 1 && Math.abs(history[history.length - 1] - history[history.length - 2]) < 1e-6) {
      break;
    }
  }
  
  return history;
}
