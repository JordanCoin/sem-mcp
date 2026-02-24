#!/usr/bin/env tsx
/**
 * Validation script - runs against real memory data
 * 
 * Tests:
 * 1. Load real memory-v2 index
 * 2. Convert to sem format
 * 3. Compute strain
 * 4. Detect contradictions
 * 5. Compare to baseline
 */

import * as fs from 'fs';
import * as path from 'path';
import { computeEnergyAndStrain, findContradictions, relaxAcceptanceStates } from '../src/energy.js';
import type { Belief, Edge, RelationType } from '../src/types.js';

// Inline decode - no transformers needed for validation
function decodeEmbedding(b64: string): number[] {
  const buffer = Buffer.from(b64, 'base64');
  const floats = new Float32Array(buffer.buffer, buffer.byteOffset, buffer.length / 4);
  return Array.from(floats);
}

function cosineSimilarity(a: number[], b: number[]): number {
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

const MEMORY_INDEX = process.env.MEMORY_INDEX || 
  path.join(process.env.HOME || '', '.openclaw/workspace/memory/index/memory-index.jsonl');

interface MemoryV2Record {
  id: string;
  content: string;
  type: string;
  importance: number;
  timestamp?: string;
  embedding?: string;
  relations?: Array<{ id: string; type: string }>;
  accessCount?: number;
  lastAccessed?: string;
}

async function loadMemoryV2(): Promise<{ beliefs: Map<string, Belief>; edges: Edge[] }> {
  const beliefs = new Map<string, Belief>();
  const edges: Edge[] = [];
  
  const lines = fs.readFileSync(MEMORY_INDEX, 'utf-8').split('\n').filter(l => l.trim());
  const relationsByBelief = new Map<string, Array<{ id: string; type: string }>>();
  
  for (const line of lines) {
    try {
      const record = JSON.parse(line) as MemoryV2Record;
      if ((record as any)._meta) continue;
      
      let embedding: number[] | undefined;
      if (record.embedding) {
        try {
          embedding = decodeEmbedding(record.embedding);
        } catch {
          continue;
        }
      }
      
      const belief: Belief = {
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
  const relationMap: Record<string, RelationType> = {
    'contradicts': 'contradicts',
    'supersedes': 'supersedes',
    'elaborates': 'elaborates',
    'related': 'related',
    'caused': 'caused',
    'caused_by': 'caused_by',
  };
  
  const weightMap: Record<RelationType, number> = {
    'contradicts': 1.0,
    'supersedes': 0.7,
    'elaborates': 0.3,
    'related': 0.2,
    'caused': 0.4,
    'caused_by': 0.4,
  };
  
  for (const [sourceId, relations] of relationsByBelief) {
    const source = beliefs.get(sourceId);
    if (!source) continue;
    
    for (const rel of relations) {
      const target = beliefs.get(rel.id);
      if (!target) continue;
      
      const relation = relationMap[rel.type] || 'related';
      
      let restLength = 0.5;
      if (source.embedding && target.embedding) {
        restLength = 1 - cosineSimilarity(source.embedding, target.embedding);
      }
      
      edges.push({
        sourceId,
        targetId: rel.id,
        relation,
        weight: weightMap[relation],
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

function baselineScore(belief: Belief): number {
  // Baseline: age × importance + isolation penalty
  const age = Date.now() - new Date(belief.createdAt).getTime();
  const ageDays = age / (1000 * 60 * 60 * 24);
  const importance = belief.confidence * 10;
  
  // Older + more important = higher baseline score
  return (ageDays / 30) * 0.3 + importance * 0.1;
}

async function main() {
  console.log('='.repeat(60));
  console.log('SEM VALIDATION - Real Memory Data');
  console.log('='.repeat(60));
  console.log();
  
  // Load data
  console.log(`Loading from: ${MEMORY_INDEX}`);
  const { beliefs, edges } = await loadMemoryV2();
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
  const rejectedBeliefs: Belief[] = [];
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
  
  // Overlap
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
}

main().catch(console.error);
