#!/usr/bin/env node
/**
 * Semantic Memory CLI
 * 
 * For humans debugging their agent's beliefs.
 * 
 * Usage:
 *   sem add "The user likes dark mode" --source "settings"
 *   sem query "user preferences"
 *   sem contradictions
 *   sem stats
 *   sem forget sem_123
 *   sem link sem_123 sem_456 contradicts
 *   sem list [--status needs_review]
 *   sem wake
 */

import { MemoryStore } from './store.js';
import { initEmbedder } from './embeddings.js';
import type { RelationType } from './types.js';

const store = new MemoryStore(process.env.SEM_DATA_DIR || './.sem-data');

async function main() {
  const args = process.argv.slice(2);
  const command = args[0];
  
  if (!command || command === 'help' || command === '--help') {
    console.log(`
Semantic Memory CLI

Usage:
  sem add <belief> [--source <source>] [--confidence <0-1>]
  sem query <topic> [--limit <n>]
  sem contradictions
  sem stats
  sem forget <id>
  sem link <sourceId> <targetId> <relation>
  sem list [--status <stable|needs_review|high_tension>]
  sem wake

Relations: contradicts, supersedes, elaborates, related, caused, caused_by

Environment:
  SEM_DATA_DIR  Data directory (default: ./.sem-data)
`);
    process.exit(0);
  }
  
  // Initialize
  await initEmbedder();
  await store.load();
  
  switch (command) {
    case 'add': {
      const belief = args[1];
      if (!belief) {
        console.error('Usage: sem add <belief>');
        process.exit(1);
      }
      
      const sourceIdx = args.indexOf('--source');
      const confIdx = args.indexOf('--confidence');
      
      const source = sourceIdx > 0 ? args[sourceIdx + 1] : undefined;
      const confidence = confIdx > 0 ? parseFloat(args[confIdx + 1]) : undefined;
      
      const result = await store.add(belief, { source, confidence });
      await store.save();
      
      console.log(`✅ Added: ${result.id}`);
      if (result.autoLinked.length > 0) {
        console.log(`   Linked to ${result.autoLinked.length} related beliefs`);
      }
      if (result.contradictions.length > 0) {
        console.log(`   ⚠️  ${result.contradictions.length} potential contradiction(s)`);
        for (const c of result.contradictions) {
          console.log(`      - "${c.belief2.content.slice(0, 60)}..." (sim: ${c.strain.toFixed(2)})`);
        }
      }
      break;
    }
    
    case 'query': {
      const topic = args[1];
      if (!topic) {
        console.error('Usage: sem query <topic>');
        process.exit(1);
      }
      
      const limitIdx = args.indexOf('--limit');
      const limit = limitIdx > 0 ? parseInt(args[limitIdx + 1]) : 10;
      
      const result = await store.query(topic, limit);
      await store.save();
      
      console.log(`Found ${result.beliefs.length} beliefs:\n`);
      for (const b of result.beliefs) {
        const statusEmoji = b.status === 'high_tension' ? '🔴' : b.status === 'needs_review' ? '🟡' : '🟢';
        console.log(`${statusEmoji} [${b.id}] (rel: ${b.relevance.toFixed(2)}, strain: ${b.totalStrain.toFixed(3)})`);
        console.log(`   ${b.content}`);
        if (b.source) console.log(`   Source: ${b.source}`);
        console.log();
      }
      
      if (result.contradictions.length > 0) {
        console.log(`\n⚠️  Contradictions among results:`);
        for (const c of result.contradictions) {
          console.log(`   "${c.belief1.content.slice(0, 40)}..." vs "${c.belief2.content.slice(0, 40)}..."`);
        }
      }
      break;
    }
    
    case 'contradictions': {
      const contradictions = store.contradictions();
      
      if (contradictions.length === 0) {
        console.log('✅ No contradictions detected');
      } else {
        console.log(`⚠️  ${contradictions.length} contradiction(s):\n`);
        for (const c of contradictions) {
          console.log(`[${c.belief1.id}] "${c.belief1.content.slice(0, 60)}..."`);
          console.log(`   ${c.relation.toUpperCase()}`);
          console.log(`[${c.belief2.id}] "${c.belief2.content.slice(0, 60)}..."`);
          console.log(`   Strain: ${c.strain.toFixed(3)}`);
          console.log();
        }
      }
      break;
    }
    
    case 'stats': {
      const stats = store.stats();
      
      console.log(`
📊 Memory Statistics
═══════════════════════════════════
Beliefs:  ${stats.totalBeliefs}
Edges:    ${stats.totalEdges}

Status:
  🟢 Stable:       ${stats.stable}
  🟡 Needs Review: ${stats.needsReview}
  🔴 High Tension: ${stats.highTension}

Energy:
  Total:     ${stats.totalEnergy.toFixed(4)}
  Logical:   ${stats.logicalEnergy.toFixed(4)}
  Geometric: ${stats.geometricEnergy.toFixed(4)}
`);
      break;
    }
    
    case 'forget': {
      const id = args[1];
      if (!id) {
        console.error('Usage: sem forget <id>');
        process.exit(1);
      }
      
      const success = await store.forget(id);
      await store.save();
      
      if (success) {
        console.log(`✅ Removed: ${id}`);
      } else {
        console.log(`❌ Not found: ${id}`);
      }
      break;
    }
    
    case 'link': {
      const sourceId = args[1];
      const targetId = args[2];
      const relation = args[3] as RelationType;
      
      if (!sourceId || !targetId || !relation) {
        console.error('Usage: sem link <sourceId> <targetId> <relation>');
        console.error('Relations: contradicts, supersedes, elaborates, related, caused, caused_by');
        process.exit(1);
      }
      
      const validRelations = ['contradicts', 'supersedes', 'elaborates', 'related', 'caused', 'caused_by'];
      if (!validRelations.includes(relation)) {
        console.error(`Invalid relation: ${relation}`);
        console.error(`Valid: ${validRelations.join(', ')}`);
        process.exit(1);
      }
      
      const success = await store.link(sourceId, targetId, relation);
      await store.save();
      
      if (success) {
        console.log(`✅ Linked: ${sourceId} → ${targetId} (${relation})`);
        const stats = store.stats();
        console.log(`   Energy now: ${stats.totalEnergy.toFixed(4)}`);
      } else {
        console.log(`❌ Failed: one or both beliefs not found`);
      }
      break;
    }
    
    case 'list': {
      const statusIdx = args.indexOf('--status');
      const filterStatus = statusIdx > 0 ? args[statusIdx + 1] : undefined;
      
      let beliefs = store.allBeliefs();
      
      if (filterStatus) {
        beliefs = beliefs.filter(b => b.status === filterStatus);
      }
      
      // Sort by strain descending
      beliefs.sort((a, b) => b.totalStrain - a.totalStrain);
      
      console.log(`${beliefs.length} belief(s):\n`);
      for (const b of beliefs) {
        const statusEmoji = b.status === 'high_tension' ? '🔴' : b.status === 'needs_review' ? '🟡' : '🟢';
        console.log(`${statusEmoji} [${b.id}] strain: ${b.totalStrain.toFixed(3)}`);
        console.log(`   ${b.content.slice(0, 80)}${b.content.length > 80 ? '...' : ''}`);
      }
      break;
    }
    
    case 'wake': {
      // Wake query: what needs attention?
      const stats = store.stats();
      const contradictions = store.contradictions();
      const allBeliefs = store.allBeliefs();
      
      const needsReview = allBeliefs
        .filter(b => b.status !== 'stable')
        .sort((a, b) => b.totalStrain - a.totalStrain)
        .slice(0, 5);
      
      console.log(`
🌅 WAKE-UP REPORT
═══════════════════════════════════
📊 ${stats.totalBeliefs} beliefs, ${stats.totalEdges} edges
   Energy: ${stats.totalEnergy.toFixed(3)} (logic: ${stats.logicalEnergy.toFixed(3)}, geom: ${stats.geometricEnergy.toFixed(3)})
   Status: ${stats.stable} stable, ${stats.needsReview} needs_review, ${stats.highTension} high_tension
`);
      
      if (needsReview.length > 0) {
        console.log(`⚠️  HIGH STRAIN (needs attention):`);
        for (const b of needsReview) {
          const emoji = b.status === 'high_tension' ? '🔴' : '🟡';
          console.log(`   ${emoji} ${b.content.slice(0, 60)}...`);
          console.log(`      strain=${b.totalStrain.toFixed(3)} (logic=${b.logicalStrain.toFixed(3)}, geom=${b.geometricStrain.toFixed(3)})`);
        }
        console.log();
      }
      
      if (contradictions.length > 0) {
        console.log(`❌ CONTRADICTIONS (${contradictions.length}):`);
        for (const c of contradictions.slice(0, 3)) {
          console.log(`   • "${c.belief1.content.slice(0, 40)}..." vs "${c.belief2.content.slice(0, 40)}..."`);
        }
        if (contradictions.length > 3) {
          console.log(`   ... and ${contradictions.length - 3} more`);
        }
      } else {
        console.log(`✅ No contradictions`);
      }
      break;
    }
    
    default:
      console.error(`Unknown command: ${command}`);
      console.error('Run "sem help" for usage');
      process.exit(1);
  }
}

main().catch((error) => {
  console.error('Error:', error.message);
  process.exit(1);
});
