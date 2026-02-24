#!/usr/bin/env node
/**
 * Standalone validation - no external deps except Node.js
 * Uses existing embeddings from memory-v2
 */

import * as fs from 'fs';
import * as path from 'path';
import { fileURLToPath } from 'url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

const MEMORY_INDEX = process.env.MEMORY_INDEX || 
  path.join(process.env.HOME || '', '.openclaw/workspace/memory/index/memory-index.jsonl');

// ============================================================================
// Types (inline)
// ============================================================================

// RelationType: 'contradicts' | 'supersedes' | 'elaborates' | 'related' | 'caused' | 'caused_by'

const RELATION_WEIGHTS = {
  contradicts: { weight: 1.0, negative: true },
  supersedes: { weight: 0.7, negative: true },
  elaborates: { weight: 0.3, negative: false },
  related: { weight: 0.2, negative: false },
  caused: { weight: 0.4, negative: false },
  caused_by: { weight: 0.4, negative: false },
};

// ============================================================================
// Utilities
// ============================================================================

function decodeEmbedding(b64) {
  const buffer = Buffer.from(b64, 'base64');
  const floats = new Float32Array(buffer.buffer, buffer.byteOffset, buffer.length / 4);
  return Array.from(floats);
}

function cosineSimilarity(a, b) {
  if (a.length !== b.length) return 0;
  let dot = 0, normA = 0, normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom === 0 ? 0 : dot / denom;
}

function cosineDistance(a, b) {
  return 1 - cosineSimilarity(a, b);
}

function isNegativeRelation(relation) {
  return RELATION_WEIGHTS[relation]?.negative || false;
}

function getRelationWeight(relation) {
  return RELATION_WEIGHTS[relation]?.weight || 0.2;
}

// ============================================================================
// Energy Computation
// ============================================================================

const LAMBDA_GEOM = 0.5;
const GAMMA_REJECTED = 0.1;
const MAX_AGG_ALPHA = 0.7;

function computeLogicalEnergy(beliefs, edges) {
  let E = 0;
  const violations = new Map();
  
  for (const edge of edges) {
    const b_i = beliefs.get(edge.sourceId);
    const b_j = beliefs.get(edge.targetId);
    if (!b_i || !b_j) continue;
    
    const a_i = b_i.acceptance;
    const a_j = b_j.acceptance;
    const w = edge.weight;
    
    let violation;
    if (isNegativeRelation(edge.relation)) {
      violation = w * a_i * a_j;
    } else {
      violation = w * Math.pow(a_i - a_j, 2);
    }
    
    violations.set(edge, violation);
    E += violation;
  }
  
  return { energy: E, violations };
}

function computeGeometricEnergy(beliefs, edges) {
  let E = 0;
  const violations = new Map();
  
  for (const edge of edges) {
    const b_i = beliefs.get(edge.sourceId);
    const b_j = beliefs.get(edge.targetId);
    if (!b_i || !b_j || !b_i.embedding || !b_j.embedding) continue;
    
    const d_ij = cosineDistance(b_i.embedding, b_j.embedding);
    edge.currentLength = d_ij;
    
    const bothAccepted = b_i.acceptance > 0.5 && b_j.acceptance > 0.5;
    const k_eff = bothAccepted ? 1.0 : GAMMA_REJECTED;
    
    const violation = k_eff * Math.pow(d_ij - edge.restLength, 2);
    violations.set(edge, violation);
    E += violation;
  }
  
  return { energy: E, violations };
}

function computeEnergyAndStrain(beliefs, edges) {
  const logical = computeLogicalEnergy(beliefs, edges);
  const geometric = computeGeometricEnergy(beliefs, edges);
  
  for (const belief of beliefs.values()) {
    const logicalViolations = [];
    const geometricViolations = [];
    
    for (const edge of edges) {
      if (edge.sourceId === belief.id || edge.targetId === belief.id) {
        const logV = logical.violations.get(edge) || 0;
        const geomV = geometric.violations.get(edge) || 0;
        logicalViolations.push(logV);
        geometricViolations.push(geomV);
      }
    }
    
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
    
    belief.totalStrain = belief.logicalStrain + LAMBDA_GEOM * belief.geometricStrain;
    
    if (belief.totalStrain > 0.5) {
      belief.status = 'high_tension';
    } else if (belief.totalStrain > 0.25) {
      belief.status = 'needs_review';
    } else {
      belief.status = 'stable';
    }
  }
  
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

function findContradictions(beliefs, edges) {
  const contradictions = [];
  
  for (const edge of edges) {
    if (!isNegativeRelation(edge.relation)) continue;
    
    const b1 = beliefs.get(edge.sourceId);
    const b2 = beliefs.get(edge.targetId);
    if (!b1 || !b2) continue;
    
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

function relaxAcceptanceStates(beliefs, edges, options = {}) {
  const {
    learningRate = 0.1,
    numSteps = 100,
    minAcceptance = 0.01,
    maxAcceptance = 0.99,
  } = options;
  
  const history = [];
  
  for (let step = 0; step < numSteps; step++) {
    const { energy } = computeLogicalEnergy(beliefs, edges);
    history.push(energy);
    
    const gradients = new Map();
    for (const b of beliefs.values()) {
      gradients.set(b.id, 0);
    }
    
    for (const edge of edges) {
      const b_i = beliefs.get(edge.sourceId);
      const b_j = beliefs.get(edge.targetId);
      if (!b_i || !b_j) continue;
      
      const w = edge.weight;
      
      if (isNegativeRelation(edge.relation)) {
        gradients.set(edge.sourceId, (gradients.get(edge.sourceId) || 0) + w * b_j.acceptance);
        gradients.set(edge.targetId, (gradients.get(edge.targetId) || 0) + w * b_i.acceptance);
      } else {
        const diff = b_i.acceptance - b_j.acceptance;
        gradients.set(edge.sourceId, (gradients.get(edge.sourceId) || 0) + 2 * w * diff);
        gradients.set(edge.targetId, (gradients.get(edge.targetId) || 0) + 2 * w * (-diff));
      }
    }
    
    for (const [id, grad] of gradients) {
      const belief = beliefs.get(id);
      belief.acceptance -= learningRate * grad;
      belief.acceptance = Math.max(minAcceptance, Math.min(maxAcceptance, belief.acceptance));
    }
    
    if (history.length > 1 && Math.abs(history[history.length - 1] - history[history.length - 2]) < 1e-6) {
      break;
    }
  }
  
  return history;
}

// ============================================================================
// Load Memory V2
// ============================================================================

function loadMemoryV2() {
  const beliefs = new Map();
  const edges = [];
  
  const lines = fs.readFileSync(MEMORY_INDEX, 'utf-8').split('\n').filter(l => l.trim());
  const relationsByBelief = new Map();
  
  for (const line of lines) {
    try {
      const record = JSON.parse(line);
      if (record._meta) continue;
      
      let embedding;
      if (record.embedding) {
        try {
          embedding = decodeEmbedding(record.embedding);
        } catch {
          continue;
        }
      }
      
      const belief = {
        id: record.id,
        content: record.content,
        source: record.type,
        confidence: record.importance / 10,
        acceptance: 1.0,
        embedding,
        createdAt: record.timestamp || new Date().toISOString(),
        accessCount: record.accessCount || 0,
        lastAccessed: record.lastAccessed,
        logicalStrain: 0,
        geometricStrain: 0,
        totalStrain: 0,
        status: 'stable',
      };
      
      beliefs.set(belief.id, belief);
      
      if (record.relations) {
        relationsByBelief.set(belief.id, record.relations);
      }
    } catch (e) {
      // Skip malformed lines
    }
  }
  
  // Build edges
  for (const [sourceId, relations] of relationsByBelief) {
    const source = beliefs.get(sourceId);
    if (!source) continue;
    
    for (const rel of relations) {
      const target = beliefs.get(rel.id);
      if (!target) continue;
      
      const relation = rel.type || 'related';
      
      let restLength = 0.5;
      if (source.embedding && target.embedding) {
        restLength = cosineDistance(source.embedding, target.embedding);
      }
      
      edges.push({
        sourceId,
        targetId: rel.id,
        relation,
        weight: getRelationWeight(relation),
        restLength,
        createdAt: source.createdAt,
        currentLength: restLength,
        logicalViolation: 0,
        geometricViolation: 0,
      });
    }
  }
  
  return { beliefs, edges };
}

function baselineScore(belief) {
  const age = Date.now() - new Date(belief.createdAt).getTime();
  const ageDays = age / (1000 * 60 * 60 * 24);
  const importance = belief.confidence * 10;
  return (ageDays / 30) * 0.3 + importance * 0.1;
}

// ============================================================================
// Main
// ============================================================================

console.log('='.repeat(60));
console.log('SEM VALIDATION - Real Memory Data');
console.log('='.repeat(60));
console.log();

// Load data
console.log(`Loading from: ${MEMORY_INDEX}`);
const { beliefs, edges } = loadMemoryV2();
console.log(`Loaded: ${beliefs.size} beliefs, ${edges.length} edges`);
console.log();

// Count beliefs with embeddings
let withEmbeddings = 0;
for (const b of beliefs.values()) {
  if (b.embedding) withEmbeddings++;
}
console.log(`Embeddings: ${withEmbeddings}/${beliefs.size} (${Math.round(withEmbeddings/beliefs.size*100)}%)`);
console.log();

// Compute energy and strain
console.log('Computing energy and strain...');
const stats = computeEnergyAndStrain(beliefs, edges);

console.log(`
📊 ENERGY STATS
─────────────────────────────────
Total Energy:     ${stats.totalEnergy.toFixed(4)}
  Logical:        ${stats.logicalEnergy.toFixed(4)}
  Geometric:      ${stats.geometricEnergy.toFixed(4)}

STATUS DISTRIBUTION
─────────────────────────────────
  🟢 Stable:        ${stats.stable}
  🟡 Needs Review:  ${stats.needsReview}
  🔴 High Tension:  ${stats.highTension}
`);

// Find contradictions
const contradictions = findContradictions(beliefs, edges);
console.log(`\n❌ CONTRADICTIONS: ${contradictions.length}`);
if (contradictions.length > 0) {
  console.log('─────────────────────────────────');
  for (const c of contradictions.slice(0, 5)) {
    console.log(`  [${c.belief1.id}]`);
    console.log(`    "${c.belief1.content.slice(0, 60)}..."`);
    console.log(`  ${c.relation.toUpperCase()} (strain: ${c.strain.toFixed(3)})`);
    console.log(`  [${c.belief2.id}]`);
    console.log(`    "${c.belief2.content.slice(0, 60)}..."`);
    console.log();
  }
}

// Top strain beliefs
const sortedByStrain = Array.from(beliefs.values())
  .filter(b => b.embedding)
  .sort((a, b) => b.totalStrain - a.totalStrain);

console.log('\n⚠️  TOP 10 HIGH-STRAIN BELIEFS');
console.log('─────────────────────────────────');
for (const b of sortedByStrain.slice(0, 10)) {
  const emoji = b.status === 'high_tension' ? '🔴' : b.status === 'needs_review' ? '🟡' : '🟢';
  console.log(`${emoji} [${b.id}] strain=${b.totalStrain.toFixed(4)}`);
  console.log(`   ${b.content.slice(0, 70)}...`);
  console.log(`   logic=${b.logicalStrain.toFixed(4)} geom=${b.geometricStrain.toFixed(4)}`);
  console.log();
}

// Test relaxation
console.log('\n🔄 TESTING RELAXATION (100 steps)');
console.log('─────────────────────────────────');
const beforeEnergy = stats.logicalEnergy;
const history = relaxAcceptanceStates(beliefs, edges, { numSteps: 100 });
const afterEnergy = history[history.length - 1];

console.log(`E_logic before: ${beforeEnergy.toFixed(4)}`);
console.log(`E_logic after:  ${afterEnergy.toFixed(4)}`);
console.log(`Reduction:      ${((1 - afterEnergy/beforeEnergy) * 100).toFixed(1)}%`);
console.log(`Steps:          ${history.length}`);

// Count rejected after relaxation
let rejected = 0;
const rejectedBeliefs = [];
for (const b of beliefs.values()) {
  if (b.acceptance < 0.5) {
    rejected++;
    rejectedBeliefs.push(b);
  }
}
console.log(`\nBeliefs rejected (a < 0.5): ${rejected}`);
if (rejectedBeliefs.length > 0) {
  console.log('─────────────────────────────────');
  for (const b of rejectedBeliefs.slice(0, 5)) {
    console.log(`  [${b.id}] a=${b.acceptance.toFixed(3)}`);
    console.log(`    ${b.content.slice(0, 60)}...`);
  }
}

// Compare to baseline
console.log('\n📈 BASELINE COMPARISON');
console.log('─────────────────────────────────');

const strainRanked = sortedByStrain.slice(0, 20).map(b => b.id);
const baselineRanked = Array.from(beliefs.values())
  .map(b => ({ ...b, baseline: baselineScore(b) }))
  .sort((a, b) => b.baseline - a.baseline)
  .slice(0, 20)
  .map(b => b.id);

const overlap = strainRanked.filter(id => baselineRanked.includes(id)).length;
console.log(`Top-20 overlap (strain vs baseline): ${overlap}/20 (${overlap*5}%)`);
console.log('  → Low overlap suggests strain captures different signal than age×importance');

// Summary
console.log('\n' + '='.repeat(60));
console.log('VALIDATION SUMMARY');
console.log('='.repeat(60));
console.log(`
✅ Loaded ${beliefs.size} real beliefs from memory-v2
✅ Computed strain on ${withEmbeddings} embedded beliefs
✅ Found ${contradictions.length} explicit contradictions
✅ ${stats.needsReview + stats.highTension} beliefs flagged for review
✅ Relaxation reduced E_logic by ${((1 - afterEnergy/beforeEnergy) * 100).toFixed(1)}%
✅ ${rejected} beliefs auto-rejected by relaxation
`);
