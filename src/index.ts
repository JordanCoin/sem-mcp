#!/usr/bin/env node
/**
 * Semantic Memory MCP Server
 * 
 * Coherent memory for LLM agents - detects contradictions, surfaces strain.
 * 
 * Tools:
 *   memory.add(belief, source?, confidence?) → {id, autoLinked, contradictions}
 *   memory.query(topic) → beliefs with strain scores
 *   memory.contradictions() → pairs that need review
 *   memory.forget(id) → removes belief
 *   memory.stats() → energy and status counts
 *   memory.link(sourceId, targetId, relation) → explicit relation
 */

import { Server } from '@modelcontextprotocol/sdk/server/index.js';
import { StdioServerTransport } from '@modelcontextprotocol/sdk/server/stdio.js';
import {
  CallToolRequestSchema,
  ListToolsRequestSchema,
  ToolSchema,
} from '@modelcontextprotocol/sdk/types.js';
import { z } from 'zod';
import { MemoryStore } from './store.js';
import { initEmbedder } from './embeddings.js';
import type { RelationType } from './types.js';

// Tool schemas
const AddBeliefSchema = z.object({
  belief: z.string().describe('The belief/fact to remember'),
  source: z.string().optional().describe('Where this came from'),
  confidence: z.number().min(0).max(1).optional().describe('How confident (0-1)'),
});

const QuerySchema = z.object({
  topic: z.string().describe('What to search for'),
  limit: z.number().optional().default(10).describe('Max results'),
});

const ForgetSchema = z.object({
  id: z.string().describe('Belief ID to forget'),
});

const LinkSchema = z.object({
  sourceId: z.string().describe('Source belief ID'),
  targetId: z.string().describe('Target belief ID'),
  relation: z.enum([
    'contradicts',
    'supersedes',
    'elaborates',
    'related',
    'caused',
    'caused_by',
  ]).describe('Relation type'),
});

// Initialize
const store = new MemoryStore(process.env.SEM_DATA_DIR || './.sem-data');

const server = new Server(
  {
    name: 'sem-memory',
    version: '0.1.0',
  },
  {
    capabilities: {
      tools: {},
    },
  }
);

// List tools
server.setRequestHandler(ListToolsRequestSchema, async () => {
  return {
    tools: [
      {
        name: 'memory_add',
        description: 'Add a belief to memory. Returns auto-linked related beliefs and potential contradictions.',
        inputSchema: {
          type: 'object',
          properties: {
            belief: { type: 'string', description: 'The belief/fact to remember' },
            source: { type: 'string', description: 'Where this came from' },
            confidence: { type: 'number', description: 'How confident (0-1)' },
          },
          required: ['belief'],
        },
      },
      {
        name: 'memory_query',
        description: 'Search memory for beliefs related to a topic. Returns beliefs with strain scores indicating coherence issues.',
        inputSchema: {
          type: 'object',
          properties: {
            topic: { type: 'string', description: 'What to search for' },
            limit: { type: 'number', description: 'Max results (default 10)' },
          },
          required: ['topic'],
        },
      },
      {
        name: 'memory_contradictions',
        description: 'Get all current contradictions that need review.',
        inputSchema: {
          type: 'object',
          properties: {},
        },
      },
      {
        name: 'memory_forget',
        description: 'Remove a belief from memory.',
        inputSchema: {
          type: 'object',
          properties: {
            id: { type: 'string', description: 'Belief ID to forget' },
          },
          required: ['id'],
        },
      },
      {
        name: 'memory_stats',
        description: 'Get memory statistics: total beliefs, energy levels, status counts.',
        inputSchema: {
          type: 'object',
          properties: {},
        },
      },
      {
        name: 'memory_link',
        description: 'Explicitly link two beliefs with a relation (contradicts, supersedes, elaborates, related, caused, caused_by).',
        inputSchema: {
          type: 'object',
          properties: {
            sourceId: { type: 'string', description: 'Source belief ID' },
            targetId: { type: 'string', description: 'Target belief ID' },
            relation: {
              type: 'string',
              enum: ['contradicts', 'supersedes', 'elaborates', 'related', 'caused', 'caused_by'],
              description: 'Relation type',
            },
          },
          required: ['sourceId', 'targetId', 'relation'],
        },
      },
    ],
  };
});

// Handle tool calls
server.setRequestHandler(CallToolRequestSchema, async (request) => {
  const { name, arguments: args } = request.params;
  
  try {
    switch (name) {
      case 'memory_add': {
        const { belief, source, confidence } = AddBeliefSchema.parse(args);
        const result = await store.add(belief, { source, confidence });
        await store.save();
        
        return {
          content: [
            {
              type: 'text',
              text: JSON.stringify({
                success: true,
                id: result.id,
                autoLinked: result.autoLinked,
                contradictions: result.contradictions,
                note: result.contradictions.length > 0
                  ? '⚠️ Potential contradictions detected - please review'
                  : result.autoLinked.length > 0
                    ? `Linked to ${result.autoLinked.length} related beliefs`
                    : 'Added as isolated belief',
              }, null, 2),
            },
          ],
        };
      }
      
      case 'memory_query': {
        const { topic, limit } = QuerySchema.parse(args);
        const result = await store.query(topic, limit);
        await store.save();
        
        return {
          content: [
            {
              type: 'text',
              text: JSON.stringify({
                beliefs: result.beliefs.map(b => ({
                  id: b.id,
                  content: b.content,
                  relevance: Math.round(b.relevance * 100) / 100,
                  strain: Math.round(b.totalStrain * 1000) / 1000,
                  status: b.status,
                  confidence: b.confidence,
                  source: b.source,
                })),
                contradictions: result.contradictions,
              }, null, 2),
            },
          ],
        };
      }
      
      case 'memory_contradictions': {
        const contradictions = store.contradictions();
        
        return {
          content: [
            {
              type: 'text',
              text: JSON.stringify({
                count: contradictions.length,
                contradictions: contradictions.map(c => ({
                  belief1: c.belief1,
                  belief2: c.belief2,
                  strain: Math.round(c.strain * 1000) / 1000,
                  relation: c.relation,
                })),
                note: contradictions.length > 0
                  ? 'These beliefs may conflict - consider resolving with memory_link(contradicts) or memory_forget'
                  : 'No contradictions detected',
              }, null, 2),
            },
          ],
        };
      }
      
      case 'memory_forget': {
        const { id } = ForgetSchema.parse(args);
        const success = await store.forget(id);
        await store.save();
        
        return {
          content: [
            {
              type: 'text',
              text: JSON.stringify({
                success,
                note: success ? 'Belief removed' : 'Belief not found',
              }),
            },
          ],
        };
      }
      
      case 'memory_stats': {
        const stats = store.stats();
        
        return {
          content: [
            {
              type: 'text',
              text: JSON.stringify({
                ...stats,
                totalEnergy: Math.round(stats.totalEnergy * 1000) / 1000,
                logicalEnergy: Math.round(stats.logicalEnergy * 1000) / 1000,
                geometricEnergy: Math.round(stats.geometricEnergy * 1000) / 1000,
              }, null, 2),
            },
          ],
        };
      }
      
      case 'memory_link': {
        const { sourceId, targetId, relation } = LinkSchema.parse(args);
        const success = await store.link(sourceId, targetId, relation as RelationType);
        await store.save();
        
        // Get updated stats
        const stats = store.stats();
        
        return {
          content: [
            {
              type: 'text',
              text: JSON.stringify({
                success,
                relation,
                stats: {
                  totalEnergy: Math.round(stats.totalEnergy * 1000) / 1000,
                  highTension: stats.highTension,
                  needsReview: stats.needsReview,
                },
                note: success
                  ? `Linked ${sourceId} → ${targetId} as '${relation}'`
                  : 'One or both beliefs not found',
              }, null, 2),
            },
          ],
        };
      }
      
      default:
        return {
          content: [{ type: 'text', text: `Unknown tool: ${name}` }],
          isError: true,
        };
    }
  } catch (error) {
    return {
      content: [
        {
          type: 'text',
          text: `Error: ${error instanceof Error ? error.message : String(error)}`,
        },
      ],
      isError: true,
    };
  }
});

// Main
async function main() {
  console.error('[sem] Starting Semantic Memory MCP Server...');
  
  // Initialize embedder
  await initEmbedder();
  
  // Load existing data
  await store.load();
  
  // Start server
  const transport = new StdioServerTransport();
  await server.connect(transport);
  
  console.error('[sem] Server running');
  
  // Save on exit
  process.on('SIGINT', async () => {
    console.error('[sem] Shutting down...');
    await store.save();
    process.exit(0);
  });
}

main().catch((error) => {
  console.error('[sem] Fatal error:', error);
  process.exit(1);
});
