/**
 * Memory Store - persists beliefs and edges to JSONL
 */

import * as fs from 'fs';
import * as path from 'path';
import type { Belief, Edge, RelationType, AddBeliefResult, QueryResult, Contradiction } from './types.js';
import { embed, cosineSimilarity, encodeEmbedding, decodeEmbedding } from './embeddings.js';
import { computeEnergyAndStrain, findContradictions, isNegativeRelation, getRelationWeight } from './energy.js';

const AUTO_LINK_THRESHOLD = 0.55;
const CONTRADICTION_THRESHOLD = 0.75; // High similarity + opposing semantics

interface StoredBelief {
  id: string;
  content: string;
  source?: string;
  confidence: number;
  acceptance: number;
  embedding?: string; // base64
  createdAt: string;
  accessCount: number;
  lastAccessed?: string;
  relations?: Array<{ id: string; type: RelationType }>;
}

export class MemoryStore {
  private beliefs: Map<string, Belief> = new Map();
  private edges: Edge[] = [];
  private indexPath: string;
  private dirty = false;
  
  constructor(dataDir: string = './.sem-data') {
    if (!fs.existsSync(dataDir)) {
      fs.mkdirSync(dataDir, { recursive: true });
    }
    this.indexPath = path.join(dataDir, 'memory-index.jsonl');
  }
  
  async load(): Promise<void> {
    if (!fs.existsSync(this.indexPath)) {
      console.error('[sem] No existing index, starting fresh');
      return;
    }
    
    const lines = fs.readFileSync(this.indexPath, 'utf-8').split('\n').filter(l => l.trim());
    
    // First pass: load beliefs
    const relationsByBelief = new Map<string, Array<{ id: string; type: RelationType }>>();
    
    for (const line of lines) {
      try {
        const record = JSON.parse(line);
        if (record._meta) continue;
        
        const belief: Belief = {
          id: record.id,
          content: record.content,
          source: record.source,
          confidence: record.confidence ?? 0.5,
          acceptance: record.acceptance ?? 1.0,
          embedding: record.embedding ? decodeEmbedding(record.embedding) : undefined,
          createdAt: record.createdAt || new Date().toISOString(),
          accessCount: record.accessCount || 0,
          lastAccessed: record.lastAccessed,
          logicalStrain: 0,
          geometricStrain: 0,
          totalStrain: 0,
          status: 'stable',
        };
        
        this.beliefs.set(belief.id, belief);
        
        if (record.relations) {
          relationsByBelief.set(belief.id, record.relations);
        }
      } catch (e) {
        console.error('[sem] Failed to parse line:', e);
      }
    }
    
    // Second pass: build edges from relations
    for (const [sourceId, relations] of relationsByBelief) {
      for (const rel of relations) {
        const source = this.beliefs.get(sourceId);
        const target = this.beliefs.get(rel.id);
        if (!source || !target) continue;
        
        // Compute rest length
        let restLength = 0.5;
        if (source.embedding && target.embedding) {
          restLength = 1 - cosineSimilarity(source.embedding, target.embedding);
        }
        
        this.edges.push({
          sourceId,
          targetId: rel.id,
          relation: rel.type,
          weight: getRelationWeight(rel.type),
          restLength,
          createdAt: source.createdAt,
          currentLength: restLength,
          logicalViolation: 0,
          geometricViolation: 0,
        });
      }
    }
    
    // Compute initial strain
    computeEnergyAndStrain(this.beliefs, this.edges);
    
    console.error(`[sem] Loaded ${this.beliefs.size} beliefs, ${this.edges.length} edges`);
  }
  
  async save(): Promise<void> {
    if (!this.dirty) return;
    
    const lines: string[] = [];
    
    // Meta header
    lines.push(JSON.stringify({
      _meta: true,
      version: '1.0',
      lastUpdated: new Date().toISOString(),
      embeddingModel: 'Xenova/all-MiniLM-L6-v2',
    }));
    
    // Build relations map
    const relationsByBelief = new Map<string, Array<{ id: string; type: RelationType }>>();
    for (const edge of this.edges) {
      if (!relationsByBelief.has(edge.sourceId)) {
        relationsByBelief.set(edge.sourceId, []);
      }
      relationsByBelief.get(edge.sourceId)!.push({
        id: edge.targetId,
        type: edge.relation,
      });
    }
    
    // Beliefs
    for (const belief of this.beliefs.values()) {
      const record: StoredBelief = {
        id: belief.id,
        content: belief.content,
        source: belief.source,
        confidence: belief.confidence,
        acceptance: belief.acceptance,
        embedding: belief.embedding ? encodeEmbedding(belief.embedding) : undefined,
        createdAt: belief.createdAt,
        accessCount: belief.accessCount,
        lastAccessed: belief.lastAccessed,
        relations: relationsByBelief.get(belief.id),
      };
      lines.push(JSON.stringify(record));
    }
    
    fs.writeFileSync(this.indexPath, lines.join('\n') + '\n');
    this.dirty = false;
    console.error(`[sem] Saved ${this.beliefs.size} beliefs`);
  }
  
  private generateId(): string {
    return `sem_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
  }
  
  async add(
    content: string,
    options: { source?: string; confidence?: number } = {}
  ): Promise<AddBeliefResult> {
    const id = this.generateId();
    const embedding = await embed(content);
    
    const belief: Belief = {
      id,
      content,
      source: options.source,
      confidence: options.confidence ?? 0.5,
      acceptance: 1.0,
      embedding,
      createdAt: new Date().toISOString(),
      accessCount: 0,
      logicalStrain: 0,
      geometricStrain: 0,
      totalStrain: 0,
      status: 'stable',
    };
    
    // Auto-link to similar beliefs
    const autoLinked: AddBeliefResult['autoLinked'] = [];
    const contradictions: Contradiction[] = [];
    
    for (const existing of this.beliefs.values()) {
      if (!existing.embedding) continue;
      
      const sim = cosineSimilarity(embedding, existing.embedding);
      
      if (sim >= AUTO_LINK_THRESHOLD) {
        // High similarity - likely related or contradicting
        // For now, mark as 'related'. Agent can refine to 'contradicts' if needed.
        const relation: RelationType = 'related';
        
        autoLinked.push({
          targetId: existing.id,
          relation,
          similarity: sim,
        });
        
        // Create edge
        this.edges.push({
          sourceId: id,
          targetId: existing.id,
          relation,
          weight: getRelationWeight(relation),
          restLength: 1 - sim,
          createdAt: belief.createdAt,
          currentLength: 1 - sim,
          logicalViolation: 0,
          geometricViolation: 0,
        });
        
        // Flag potential contradiction if very high similarity
        // (Agent should verify - semantic similarity doesn't mean agreement)
        if (sim >= CONTRADICTION_THRESHOLD) {
          contradictions.push({
            belief1: { id, content },
            belief2: { id: existing.id, content: existing.content },
            strain: sim,
            relation: 'related', // Potential contradiction
          });
        }
      }
    }
    
    this.beliefs.set(id, belief);
    this.dirty = true;
    
    // Recompute strain
    computeEnergyAndStrain(this.beliefs, this.edges);
    
    return { id, autoLinked, contradictions };
  }
  
  async query(topic: string, limit = 10): Promise<QueryResult> {
    const queryEmbedding = await embed(topic);
    
    // Score all beliefs
    const scored: Array<Belief & { relevance: number }> = [];
    
    for (const belief of this.beliefs.values()) {
      if (!belief.embedding) continue;
      
      const relevance = cosineSimilarity(queryEmbedding, belief.embedding);
      scored.push({ ...belief, relevance });
    }
    
    // Sort by relevance
    scored.sort((a, b) => b.relevance - a.relevance);
    
    // Get contradictions among top results
    const topIds = new Set(scored.slice(0, limit * 2).map(b => b.id));
    const relevantEdges = this.edges.filter(
      e => topIds.has(e.sourceId) && topIds.has(e.targetId)
    );
    const contradictions = findContradictions(this.beliefs, relevantEdges);
    
    // Update access counts
    const now = new Date().toISOString();
    for (const result of scored.slice(0, limit)) {
      const belief = this.beliefs.get(result.id);
      if (belief) {
        belief.accessCount++;
        belief.lastAccessed = now;
        this.dirty = true;
      }
    }
    
    return {
      beliefs: scored.slice(0, limit),
      contradictions,
    };
  }
  
  contradictions(): Contradiction[] {
    return findContradictions(this.beliefs, this.edges);
  }
  
  stats() {
    return computeEnergyAndStrain(this.beliefs, this.edges);
  }
  
  async forget(id: string): Promise<boolean> {
    if (!this.beliefs.has(id)) return false;
    
    this.beliefs.delete(id);
    this.edges = this.edges.filter(e => e.sourceId !== id && e.targetId !== id);
    this.dirty = true;
    
    return true;
  }
  
  async link(
    sourceId: string,
    targetId: string,
    relation: RelationType
  ): Promise<boolean> {
    const source = this.beliefs.get(sourceId);
    const target = this.beliefs.get(targetId);
    if (!source || !target) return false;
    
    // Remove existing edge if any
    this.edges = this.edges.filter(
      e => !(e.sourceId === sourceId && e.targetId === targetId)
    );
    
    // Compute rest length
    let restLength = 0.5;
    if (source.embedding && target.embedding) {
      restLength = 1 - cosineSimilarity(source.embedding, target.embedding);
    }
    
    this.edges.push({
      sourceId,
      targetId,
      relation,
      weight: getRelationWeight(relation),
      restLength,
      createdAt: new Date().toISOString(),
      currentLength: restLength,
      logicalViolation: 0,
      geometricViolation: 0,
    });
    
    this.dirty = true;
    
    // Recompute strain
    computeEnergyAndStrain(this.beliefs, this.edges);
    
    return true;
  }
  
  getBelief(id: string): Belief | undefined {
    return this.beliefs.get(id);
  }
  
  allBeliefs(): Belief[] {
    return Array.from(this.beliefs.values());
  }
}
